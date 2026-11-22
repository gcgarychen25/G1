#!/usr/bin/env python3
"""Compare trajectory survivors and token counts between two native exports."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1.contracts import ContractError, hash_file, write_json
from g1.training.data import load_examples


def _percentile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def _summarize(export):
    rows = load_examples(export)
    by_id = {}
    for row in rows:
        trajectory_id = row.get("trajectory_id")
        if not isinstance(trajectory_id, str) or not trajectory_id:
            raise ContractError("Export row is missing its trajectory_id")
        entry = by_id.setdefault(trajectory_id, {"prompt_tokens": 0, "supervised_tokens": 0, "steps": 0})
        entry["prompt_tokens"] += row["prompt_tokens"]
        entry["supervised_tokens"] += row["supervised_tokens"]
        entry["steps"] += 1
    return by_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-export", required=True)
    parser.add_argument("--second-export", required=True)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        first_path, second_path = Path(args.first_export), Path(args.second_export)
        first, second = _summarize(first_path), _summarize(second_path)
        common = sorted(set(first) & set(second))
        only_first = sorted(set(first) - set(second))
        only_second = sorted(set(second) - set(first))
        if common:
            totals = [first[t]["prompt_tokens"] + first[t]["supervised_tokens"] for t in common]
            deltas = [first[t]["supervised_tokens"] - second[t]["supervised_tokens"] for t in common]
            total_stats = {
                "min": min(totals), "p50": _percentile(totals, 0.50),
                "p95": _percentile(totals, 0.95), "p99": _percentile(totals, 0.99),
                "max": max(totals), "over_limit": sum(total > args.max_length for total in totals),
                "max_length": args.max_length,
            }
            delta_stats = {
                "min": min(deltas), "p50": _percentile(deltas, 0.50),
                "p95": _percentile(deltas, 0.95), "p99": _percentile(deltas, 0.99),
                "max": max(deltas),
            }
        else:
            total_stats = delta_stats = None
        report = {
            "schema_version": 1, "status": "PASS" if common else "BLOCKED",
            "first_export": str(first_path), "first_hash": hash_file(first_path),
            "second_export": str(second_path), "second_hash": hash_file(second_path),
            "first_trajectories": len(first), "second_trajectories": len(second),
            "shared_trajectories": len(common),
            "only_first": only_first, "only_second": only_second,
            "shared_total_tokens": total_stats,
            "supervised_token_delta": delta_stats,
        }
        if args.output:
            write_json(args.output, report)
        print(json.dumps({"status": report["status"], "shared": len(common),
                          "only_first": len(only_first), "only_second": len(only_second),
                          "over_limit": total_stats["over_limit"] if total_stats else None}, sort_keys=True))
        return 0 if common else 2
    except (ContractError, OSError, ValueError) as exc:
        print(f"compare_export_survivors: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
