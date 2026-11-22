#!/usr/bin/env python3
"""Prepare exact Lite.ScaleCUA GPT-5.5 successful trajectories for LoRA SFT."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from g1.contracts import ContractError, load_config
from g1.data.scalecua import prepare_scalecua


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data/scalecua.reasoning.json")
    parser.add_argument("--shard-root", required=True, help="Staged exact source shards; hashes are checked against pinned catalog")
    parser.add_argument("--stage", choices=("smoke", "overfit", "general", "manifest_pilot"), default="smoke")
    parser.add_argument("--selection-manifest", help="Immutable selection for --stage manifest_pilot")
    parser.add_argument("--output", required=True, help="New immutable artifact directory")
    parser.add_argument("--heldout-manifest", help="Explicit frozen Lite.OSWorld inventory, including any reviewed paper mismatch")
    parser.add_argument("--family-overlap-policy", choices=("diagnostic_only", "reject", "documented_external_reference_mismatch"))
    parser.add_argument("--family-policy-decision", help="Review record authorizing the selected family policy")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        for name in ("heldout_manifest", "family_overlap_policy", "family_policy_decision"):
            if getattr(args, name) is not None:
                config[name] = getattr(args, name)
        if args.stage == "manifest_pilot":
            if not args.selection_manifest:
                parser.error("--selection-manifest is required for manifest_pilot")
            result = prepare_scalecua(config, args.shard_root, args.output, stage=args.stage,
                                      selection_manifest=args.selection_manifest)
        else:
            if args.selection_manifest:
                parser.error("--selection-manifest requires --stage manifest_pilot")
            result = prepare_scalecua(config, args.shard_root, args.output, stage=args.stage)
    except (ContractError, OSError, ImportError) as exc:
        print(f"prepare_scalecua: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: result[key] for key in ("stage", "accepted", "trajectory_count", "sample_count",
                                                  "supervised_tokens", "complete_source_pool", "leakage_status")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
