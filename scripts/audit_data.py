#!/usr/bin/env python3
"""Audit staged native CUA data without downloading data or making paid calls."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1.contracts import ContractError, load_config, write_json
from g1.data import audit_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/manifests/train.jsonl")
    parser.add_argument("--tasks", default="data/manifests/tasks.jsonl")
    parser.add_argument("--protocol", default="configs/eval/protocol.draft.json")
    parser.add_argument("--config", default="configs/data/recipe.json")
    parser.add_argument("--root", default=".")
    parser.add_argument("--native", action="store_true", help="Validate with pinned upstream CUA schemas and processor")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        validator = None
        if args.native:
            from g1.data.native import NativeRenderer
            validator = NativeRenderer(config["renderer"]).validate
        report = audit_manifest(args.manifest, args.tasks, load_config(args.protocol),
                                root=args.root, allowed_licenses=config["approved_licenses"],
                                native_validator=validator,
                                near_duplicate_threshold=config["near_duplicate_threshold"])
        write_json(args.output, report)
        print(json.dumps({key: report[key] for key in ("accepted", "sample_count", "accepted_count", "quarantined_count", "exclusions_frozen", "native_validated")}, indent=2))
        return 0 if report["accepted"] else 2
    except (ContractError, OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f"audit_data: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
