#!/usr/bin/env python3
"""Preflight by default. --execute trains on an already provisioned cloud host."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1.contracts import ContractError, load_config, write_json
from g1.training import preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sft/g0.json")
    parser.add_argument("--check-processor", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume-from")
    parser.add_argument("--report")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.execute:
            from g1.training.runner import train
            result = train(config, args.resume_from)
        else:
            if args.resume_from:
                parser.error("--resume-from requires --execute")
            result = preflight(config, args.check_processor)
        if args.report:
            write_json(args.report, result)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] in {"PASS", "PARTIAL"} else 2
    except (ContractError, OSError, ImportError) as exc:
        result = {"schema_version": 1, "status": "BLOCKED", "error_type": type(exc).__name__,
                  "training_executed": "UNKNOWN" if args.execute else False, "cloud_compatibility": "NOT_VERIFIED"}
        if args.report and not Path(args.report).exists():
            write_json(args.report, result)
        print(json.dumps(result), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
