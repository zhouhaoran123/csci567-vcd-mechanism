"""Evaluate one POPE split per process with the pinned LLaVA/VCD implementation."""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from study import (DATA, DATASETS, EXTENSIONS, METHODS, REPRODUCTION, ROOT,
                   SEEDS, SETTINGS, SOURCE, matrix, questions, score, sha256)

ALPHA = 1.0
BETA = 0.1
PILOT_METHODS = ("baseline", "matched", "noisy_only_T999", "vcd_T999")


def stable_seed(seed, stream, *identity):
    """Independent streams used only for the 300-question appendix pilot."""
    key = json.dumps([seed, stream, *identity], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63 - 1)


def pilot_subset(rows):
    images = {row["image"] for row in rows}
    chosen = set(sorted(images, key=lambda x: stable_seed(20261119, "selection", x))[:50])
    selected = [q for q in rows if q["image"] in chosen]
    if len(selected) != 300 or sum(q["label"] == "yes" for q in selected) != 150:
        raise ValueError("Pilot selection does not match the original split")
    return selected


def matched_hook(module, inputs, output):
    """Apply the clean part of VCD before the sampler's processors and warpers."""
    import torch

    clean = output.logits[:, -1, :]
    cutoff = torch.log(torch.tensor(BETA)) + clean.max(dim=-1, keepdim=True).values
    output.logits[:, -1, :] = ((1 + ALPHA) * clean).masked_fill(clean < cutoff, -float("inf"))


def load_evaluator():
    path = SOURCE / "experiments/eval/object_hallucination_vqa_llava.py"
    if sha256(path) != "921a257d2f24cf6f4fead393be2e3d8da417909afbfc54dba43a525c60b698c4":
        raise ValueError("Unexpected VCD evaluator revision")
    sys.path[:0] = [str(SOURCE), str(SOURCE / "experiments")]
    spec = importlib.util.spec_from_file_location("pope_llava", path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)  # Installs the upstream VCD sampling function.
    return evaluator


def configure(evaluator, method, step, seed, pilot, rows):
    import torch

    load = evaluator.load_pretrained_model
    noise = evaluator.add_diffusion_noise
    index = 0

    def make_noise(image, noise_step):
        if not pilot:
            return noise(image, noise_step)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                stable_seed(seed, "noise", rows[index]["image"])
            )
            return noise(image, noise_step)

    def load_model(*args, **kwargs):
        tokenizer, model, processor, context = load(*args, **kwargs)
        model.eval()
        if any(not p.is_cuda or p.dtype != torch.float16 for p in model.parameters()):
            raise RuntimeError("The protocol requires the entire model on one GPU in FP16")
        if method == "matched":
            model.register_forward_hook(matched_hook)
        if method.startswith("noisy_only"):
            preprocess = processor.preprocess

            def noisy_input(*args, **kwargs):
                batch = preprocess(*args, **kwargs)
                # Noise is applied on the CPU before the evaluator's FP16 conversion.
                batch["pixel_values"] = make_noise(batch["pixel_values"][0], step).unsqueeze(0)
                return batch

            processor.preprocess = noisy_input

        generate = model.generate

        def generate_answer(*args, **kwargs):
            nonlocal index
            if pilot:
                q = rows[index]
                torch.manual_seed(stable_seed(seed, "decode", "coco", "random",
                                              q["question_id"], q["image"]))
            if index == 0:
                with torch.random.fork_rng(devices=[0]):
                    generate(*args, **kwargs)
            result = generate(*args, **kwargs)
            index += 1
            return result

        model.generate = generate_answer
        return tokenizer, model, processor, context

    evaluator.add_diffusion_noise = make_noise
    evaluator.load_pretrained_model = load_model


def evaluate(method, dataset, setting, seed, pilot):
    import torch
    import transformers

    if torch.cuda.device_count() != 1 or transformers.__version__ != "4.31.0":
        raise RuntimeError("Expose a single GPU and use transformers 4.31.0")
    rows = questions(dataset, setting)
    if pilot:
        rows = pilot_subset(rows)
    folder = ROOT / ("pilot_answers" if pilot else "answers") / method
    folder.mkdir(exist_ok=True, parents=True)
    output = folder / f"{dataset}_{setting}_seed{seed}.jsonl"
    if output.exists():
        counts = score(rows, [json.loads(line) for line in output.read_bytes().splitlines()])
        print("Already complete", output, counts)
        return

    transformers.set_seed(seed)
    evaluator = load_evaluator()
    arm, _, level = method.partition("_T")
    step = int(level) if level else None
    configure(evaluator, method, step, seed, pilot, rows)
    with TemporaryDirectory(dir=folder) as tmp:
        question_file = Path(tmp) / "questions.jsonl"
        question_file.write_text("".join(json.dumps(q) + "\n" for q in rows), encoding="utf-8")
        answers = Path(tmp) / "answers.jsonl"
        evaluator.eval_model(argparse.Namespace(
            model_path=str(DATA / "llava-v1.5-7b"), model_base=None,
            image_folder=str(DATA / "images"), question_file=str(question_file),
            answers_file=str(answers), conv_mode="llava_v1", seed=seed,
            temperature=1.0, top_p=1.0, top_k=None, noise_step=step,
            use_cd=arm == "vcd", cd_alpha=ALPHA, cd_beta=BETA,
        ))
        counts = score(rows, [json.loads(line) for line in answers.read_bytes().splitlines()])
        answers.replace(output)
        print(output, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=METHODS)
    mode.add_argument("--suite", choices=("reproduction", "extensions", "all", "pilot"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--setting", choices=SETTINGS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--pilot", action="store_true", help="Single appendix run")
    parser.add_argument("--list", action="store_true", help="List suite jobs without running them")
    args = parser.parse_args()
    if args.method:
        if args.list:
            parser.error("--list requires --suite")
        args.dataset = args.dataset or "coco"
        args.setting = args.setting or "random"
        args.seed = args.seed or 42
        if args.pilot and (args.method not in PILOT_METHODS or
                           (args.dataset, args.setting, args.seed) != ("coco", "random", 42)):
            parser.error("The pilot uses COCO random, seed 42 and T=999 for noisy methods")
        evaluate(args.method, args.dataset, args.setting, args.seed, args.pilot)
        return
    if args.pilot or args.dataset or args.setting or args.seed:
        parser.error("Use --method to select an individual run")
    if args.suite == "pilot":
        jobs = [(m, "coco", "random", 42) for m in PILOT_METHODS]
    else:
        jobs = matrix({"reproduction": REPRODUCTION, "extensions": EXTENSIONS,
                       "all": METHODS}[args.suite])
    for method, dataset, setting, seed in jobs:
        command = [sys.executable, str(Path(__file__).resolve()), "--method", method,
                   "--dataset", dataset, "--setting", setting, "--seed", str(seed)]
        if args.suite == "pilot":
            command.append("--pilot")
        if args.list:
            print(method, dataset, setting, seed)
        else:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
