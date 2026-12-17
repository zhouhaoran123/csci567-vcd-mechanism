"""Shared definition of the formal experiment and the POPE scoring rule."""
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "VCD"
DATA = ROOT / "data"
LOCK = json.loads((ROOT / "sources.json").read_text())
STEPS = (200, 500, 800, 999)
SEEDS = (42, 43, 44)
DATASETS = ("coco", "aokvqa", "gqa")
SETTINGS = ("random", "popular", "adversarial")
REPRODUCTION = ("baseline", "vcd_T999")
EXTENSIONS = ("matched",) + tuple(f"noisy_only_T{t}" for t in STEPS) + tuple(
    f"vcd_T{t}" for t in STEPS[:-1]
)
METHODS = REPRODUCTION + EXTENSIONS
FIELDS = ("method", "dataset", "setting", "seed", "TP", "TN", "FP", "FN")


def matrix(methods=METHODS):
    return itertools.product(methods, DATASETS, SETTINGS, SEEDS)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def questions(dataset, setting):
    name = f"experiments/data/POPE/{dataset}/{dataset}_pope_{setting}.json"
    file = SOURCE / name
    if sha256(file) != LOCK["questions"][name]:
        raise ValueError(f"Unexpected POPE file: {file}")
    rows = [json.loads(line) for line in file.read_bytes().splitlines()]
    if len({q["question_id"] for q in rows}) != 3000 or Counter(
        q["label"] for q in rows
    ) != {"yes": 1500, "no": 1500}:
        raise ValueError(f"Incomplete or unbalanced split: {file}")
    return rows


def score(items, answers):
    """Match the pinned eval_pope.py, including noncanonical model responses."""
    if len(items) != len(answers):
        raise ValueError("Incomplete predictions")
    counts = dict(TP=0, TN=0, FP=0, FN=0)
    for q, answer in zip(items, answers):
        if (q["question_id"], q["image"], q["text"]) != (
            answer["question_id"], answer["image"], answer["prompt"]
        ):
            raise ValueError(f"Question mismatch at {q['question_id']}")
        text = answer["text"].strip().lower()
        if q["label"] == "yes":
            key = "TP" if "yes" in text else "FN"
        else:
            key = "TN" if "no" in text else "FP"
        counts[key] += 1
    return counts
