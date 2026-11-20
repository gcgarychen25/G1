#!/usr/bin/env python3
"""Join paired Muse verifier results to the archived Qwen baseline."""

import argparse
import csv
import json
import math
from pathlib import Path


def load_muse(path, expected):
    rows = json.loads(path.read_text())
    indexed = {row["task_id"]: row for row in rows}
    if len(rows) != len(expected) or indexed.keys() != expected:
        raise ValueError(f"{path} does not contain exactly the archived task IDs")
    scores = {}
    for task, row in indexed.items():
        value = row.get("return")
        if row.get("valid") is not True or type(value) not in (int, float):
            raise ValueError(f"{path}: missing verifier score for {task}")
        if not math.isfinite(value):
            raise ValueError(f"{path}: non-finite verifier score for {task}")
        scores[task] = value
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen", "base", "tuned", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    with args.qwen.open() as stream:
        rows = list(csv.DictReader(stream))
    qwen = {row["task_id"]: float(row["return"]) for row in rows if row["valid"] == "True"}
    if len(qwen) != 10 or len(rows) != 10:
        raise ValueError("Expected ten valid Qwen baseline results")
    base = load_muse(args.base, qwen.keys())
    tuned = load_muse(args.tuned, qwen.keys())
    with args.output.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task_id", "qwen_4b", "muse_base", "muse_tuned", "muse_delta"))
        for task, score in qwen.items():
            writer.writerow((task, score, base[task], tuned[task], tuned[task] - base[task]))
    for label, scores in (("Qwen 4B", qwen), ("Muse base", base), ("Muse tuned", tuned)):
        print(f"{label}: {sum(v == 1 for v in scores.values())}/10 solved, "
              f"mean verifier reward {sum(scores.values()) / 10:.3f}")


if __name__ == "__main__":
    main()
