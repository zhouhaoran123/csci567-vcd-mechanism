"""Rebuild the tables and error plot from counts or a directory of model responses."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from study import (DATASETS, FIELDS, METHODS, ROOT, SEEDS, SETTINGS, STEPS,
                   matrix, questions, score)


def read_counts(path):
    runs = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["method"], row["dataset"], row["setting"], int(row["seed"])
            if key in runs:
                raise ValueError(f"Duplicate run: {key}")
            runs[key] = {name: int(row[name]) for name in FIELDS[4:]}
    return runs


def evaluate_answers(folder):
    splits = {(d, s): questions(d, s) for d, s in product(DATASETS, SETTINGS)}
    runs = {}
    for method, dataset, setting, seed in matrix():
        path = folder / method / f"{dataset}_{setting}_seed{seed}.jsonl"
        with path.open(encoding="utf-8") as stream:
            predictions = [json.loads(line) for line in stream]
        runs[method, dataset, setting, seed] = score(splits[dataset, setting], predictions)
    return runs


def metrics(counts):
    tp, tn, fp, fn = (counts[k] for k in FIELDS[4:])
    if min(counts.values()) < 0 or tp + fn != 1500 or tn + fp != 1500:
        raise ValueError(f"Invalid POPE confusion counts: {counts}")
    return {
        "accuracy": 100 * (tp + tn) / 3000,
        "F1": 200 * tp / (2 * tp + fp + fn),
        "FP_share": 100 * fp / 3000,
        "FN_share": 100 * fn / 3000,
        "FPR": 100 * fp / (fp + tn),
        "FNR": 100 * fn / (fn + tp),
    }


def summarize(values, method, splits):
    # The three seed means are the observations used to estimate variability.
    summary = {}
    for metric in next(iter(values.values())):
        samples = [
            mean(values[method, d, s, seed][metric] for d, s in splits)
            for seed in SEEDS
        ]
        summary[metric] = mean(samples)
        summary[metric + "_sd"] = stdev(samples)
    return summary


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--answers", type=Path, help="Rescore all 270 prediction files")
    inputs.add_argument("--counts", type=Path, default=ROOT / "counts.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--plot", action="store_true", help="Also generate PDF and PNG figures")
    args = parser.parse_args()
    runs = evaluate_answers(args.answers) if args.answers else read_counts(args.counts)
    if set(runs) != set(matrix()):
        raise ValueError("Expected exactly 10 methods × 9 settings × 3 seeds")
    values = {key: metrics(counts) for key, counts in runs.items()}
    splits = list(product(DATASETS, SETTINGS))
    overall = {m: summarize(values, m, splits) for m in METHODS}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.answers:
        rows = [dict(zip(FIELDS[:4], key), **runs[key]) for key in sorted(runs)]
        write_table(args.output / "counts.csv", rows)
    write_table(args.output / "summary.csv", [dict(method=m, **overall[m]) for m in METHODS])
    rows = [dict(method=m, dataset=d, setting=s, **summarize(values, m, [(d, s)]))
            for m in METHODS for d, s in splits]
    write_table(args.output / "by_setting.csv", rows)
    print("Method              Accuracy (%)     FP / all (%)     FN / all (%)")
    for method, row in overall.items():
        print(f"{method:18}", *(f"{row[k]:6.2f} +/- {row[k + '_sd']:.2f}"
                                for k in ("accuracy", "FP_share", "FN_share")))
    if args.plot:
        from plot import draw

        points = {(arm, error): [overall[f"{arm}_T{t}"][error + "_share"] for t in STEPS]
                  for arm in ("vcd", "noisy_only") for error in ("FN", "FP")}
        draw(points, args.output / "noise_trends")


if __name__ == "__main__":
    main()
