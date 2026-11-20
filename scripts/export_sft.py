#!/usr/bin/env python3
"""Export audited native CUA demonstrations using the pinned real processor."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1.contracts import ContractError, load_config
from g1.data import export_sft
from g1.data.native import NativeRenderer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/manifests/train.jsonl")
    parser.add_argument("--tasks", default="data/manifests/tasks.jsonl")
    parser.add_argument("--protocol", default="configs/eval/protocol.frozen.json")
    parser.add_argument("--config", default="configs/data/recipe.json")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Mark synthetic fixtures unaccepted for training")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        protocol = load_config(args.protocol)
        renderer = NativeRenderer(config["renderer"])
        result = export_sft(args.manifest, args.tasks, protocol, args.output, renderer,
                            root=args.root, allowed_licenses=config["approved_licenses"],
                            seed=config["seed"], max_trajectories=config["max_trajectories"],
                            grounding_fraction=config["grounding_fraction"], synthetic=args.synthetic)
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0
    except (ContractError, OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f"export_sft: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
