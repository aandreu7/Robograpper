"""Aggregate scripts/run_benchmark.sh results into a CSV and Markdown tables.

    python scripts/summarize_benchmark.py BENCHMARK_DIRECTORY examples/benchmark/summary.csv
"""
import collections
import csv
import json
from pathlib import Path
import sys

CONFIGS = {
    "full": "Full method (two cameras)",
    "right_only": "Right camera only",
    "no_refine": "No re-observation during insertion",
    "oracle": "Perception oracle (exact fruit centres)",
}


def load(directory):
    runs = {}
    for config in CONFIGS:
        for path in sorted((directory/config).glob("*.json"), key=lambda p: int(p.stem)):
            runs[config, int(path.stem)] = json.loads(path.read_text())
    return runs


def main(directory, csv_path):
    runs = load(directory)
    seeds = sorted({seed for _, seed in runs})
    with open(csv_path, "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["config", "seed", "fruit", "in_basket", "attempts", "failed_attempts"])
        for (config, seed), r in sorted(runs.items()):
            failed = sum(a["outcome"] != "released" for a in r["attempts"])
            writer.writerow([config, seed, r["total"], r["basket"], len(r["attempts"]), failed])

    print("| Seed | " + " | ".join(CONFIGS[c] for c in CONFIGS) + " |")
    print("|---:|" + "---:|"*len(CONFIGS))
    for seed in seeds:
        cells = [f"{runs[c, seed]['basket']}/{runs[c, seed]['total']}" if (c, seed) in runs else "–"
                 for c in CONFIGS]
        print(f"| {seed} | " + " | ".join(cells) + " |")
    print()
    print("| Configuration | Fruit in basket | Success | Attempts | Failed attempts |")
    print("|---|---:|---:|---:|---:|")
    for c, label in CONFIGS.items():
        rs = [runs[c, s] for s in seeds if (c, s) in runs]
        if not rs:
            continue
        got, total = sum(r["basket"] for r in rs), sum(r["total"] for r in rs)
        attempts = sum(len(r["attempts"]) for r in rs)
        failed = sum(a["outcome"] != "released" for r in rs for a in r["attempts"])
        print(f"| {label} | {got}/{total} | {100*got/total:.1f}% | {attempts} | {failed} |")
    print()
    print("Missed fruit by cause (runs with a per-fruit diagnosis):")
    for c in CONFIGS:
        causes = collections.Counter(d["status"] for s in seeds if (c, s) in runs
                                     for d in runs[c, s].get("fruit_diagnosis", {}).values()
                                     if d["status"] != "in_basket")
        outcomes = collections.Counter(a["outcome"].split(":")[0] for s in seeds if (c, s) in runs
                                       for a in runs[c, s]["attempts"] if a["outcome"] != "released")
        print(f"  {c}: {dict(causes)}  failed attempts: {dict(outcomes)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
