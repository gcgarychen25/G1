#!/usr/bin/env python3
"""Inspect local G0 prerequisites without starting a VM or model server."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1.contracts import ContractError, load_config, write_json
from g1.runtime import doctor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/runtime/g0.json")
    parser.add_argument("--verify-weights", action="store_true", help="hash all model weight bytes")
    parser.add_argument("--output", help="write a new immutable JSON report")
    args = parser.parse_args()
    try:
        report = doctor(load_config(args.config), verify_weights=args.verify_weights)
        if args.output:
            write_json(args.output, report)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "PASS" else 2
    except (ContractError, OSError) as exc:
        print(f"doctor: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
