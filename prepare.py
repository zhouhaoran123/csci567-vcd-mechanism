"""Fetch the pinned model files and the images used by the nine POPE splits."""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import urlopen

from study import DATA, DATASETS, LOCK, SETTINGS, SOURCE, questions, sha256

IMAGE_DIGEST = "68b07a8c650af6bee7b14ec1f26fd934b1afab3517815dce757bd930d8e74ea5"


def fetch_image(name):
    from PIL import Image

    target = DATA / "images" / name
    if not target.is_file():
        if name.startswith("COCO_val2014_"):
            urls = [f"https://s3.amazonaws.com/images.cocodataset.org/val2014/{name}"]
        else:
            urls = [f"https://cs.stanford.edu/people/rak248/{folder}/{name}"
                    for folder in ("VG_100K_2", "VG_100K")]
        for url in urls:
            for attempt in range(3):
                with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    part = Path(stream.name)
                try:
                    with urlopen(url, timeout=45) as source, part.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    with Image.open(part) as image:
                        image.verify()
                    part.replace(target)
                    break
                except OSError as exc:
                    if isinstance(exc, HTTPError) and exc.code == 404:
                        break
                    if attempt < 2:
                        time.sleep(2)
                finally:
                    part.unlink(missing_ok=True)
            if target.exists():
                break
    if not target.is_file():
        raise FileNotFoundError(f"Supply {name} under {target.parent} and retry")
    return f"{name} {sha256(target)}\n"


def prepare_models():
    from huggingface_hub import hf_hub_download

    for model in LOCK["models"]:
        directory = DATA / model["repo"].split("/")[-1]
        for name, expected in model["files"].items():
            # Keep the upstream config separate from the locally redirected copy.
            local = directory / "upstream" if name == "config.json" and directory.name == "llava-v1.5-7b" else directory
            path = Path(hf_hub_download(
                model["repo"], name, revision=model["revision"],
                local_dir=local, local_dir_use_symlinks=False
            ))
            if sha256(path) != expected:
                raise ValueError(f"Checksum mismatch: {path}")
    # Redirect the vision tower in the local LLaVA copy only.
    config = DATA / "llava-v1.5-7b/config.json"
    settings = json.loads((config.parent / "upstream/config.json").read_text())
    settings["mm_vision_tower"] = str(DATA / "clip-vit-large-patch14-336")
    updated = config.with_suffix(".tmp")
    updated.write_text(json.dumps(settings, indent=2))
    updated.replace(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions-only", action="store_true")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != LOCK["vcd_revision"]:
        raise ValueError("Check out the VCD revision in sources.json")
    images = {q["image"] for ds, setting in product(DATASETS, SETTINGS)
              for q in questions(ds, setting)}
    print(f"Verified 9 question files, {len(images)} unique images")
    if args.questions_only:
        return
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = "".join(pool.map(fetch_image, sorted(images)))
    if hashlib.sha256(records.encode()).hexdigest() != IMAGE_DIGEST:
        raise ValueError("Image bytes differ from the archived experiment")
    prepare_models()
    print("Image and model checks passed")


if __name__ == "__main__":
    main()
