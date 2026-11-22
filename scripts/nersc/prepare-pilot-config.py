"""Resolve a relocated G1 pilot config while preserving resume identity."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from g1.contracts import BudgetLedger, load_config, write_json
from g1.training.config import validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("native_export", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--target", required=True, type=int)
    parser.add_argument("--seconds", required=True, type=int)
    parser.add_argument("--reservation-note", default="User-authorized Perlmutter Slurm continuation")
    args = parser.parse_args()

    config = load_config(args.original)
    recipe = args.run_dir / "config.json"
    policy_path, ledger_path = (args.run_dir / name for name in ("budget-policy.json", "ledger.jsonl"))
    config.update(
        run_id=args.run_dir.name, job_id=args.run_dir.name, output_dir=str(args.run_dir / "results"),
        export_path=str(args.native_export / "train.jsonl"),
        export_metadata_path=str(args.native_export / "train.jsonl.manifest.json"),
        budget_policy=str(policy_path), ledger_path=str(ledger_path),
        save_steps=1, stop_after_step=args.target, max_seconds=args.seconds,
    )
    validate_config(config)
    if recipe.exists() or ledger_path.exists():
        raise SystemExit(f"Run already prepared: {args.run_dir}")
    write_json(policy_path, {"cap_usd": 0, "protected_evaluation_usd": 0})
    BudgetLedger(ledger_path, 0, 0).reserve(
        config["job_id"], "W4", "nersc", args.reservation_note, 0)
    write_json(recipe, config)


if __name__ == "__main__":
    main()
