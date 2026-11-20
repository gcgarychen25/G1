#!/usr/bin/env python3
"""Manage task manifests, measured cost cases, protocol freeze and evaluation."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1.contracts import ContractError, canonical_json, load_config, read_jsonl, write_json
from g1.evaluation import (choose_scope, freeze_protocol, import_osworld,
                           run_evaluation, select_stratified_tasks, validate_splits)
from g1.evaluation.splits import OSWORLD_REVISION


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    imp = commands.add_parser("import-tasks", help="Import an exact official checkout; unknown lineage is quarantined")
    imp.add_argument("--checkout", required=True)
    imp.add_argument("--lineage", help="Reviewed task_id -> {family_id,parent_ids,review_evidence,split} JSON")
    imp.add_argument("--revision", default=OSWORLD_REVISION)
    imp.add_argument("--output", required=True)
    val = commands.add_parser("validate-splits")
    val.add_argument("--tasks", required=True)
    sel = commands.add_parser("select", help="Propose deterministic metadata-only subset; does not freeze scope")
    sel.add_argument("--tasks", required=True)
    sel.add_argument("--count", type=int, default=50)
    sel.add_argument("--seed", type=int, default=20261025)
    sel.add_argument("--output", required=True)
    cost = commands.add_parser("cost", help="Compare full/50-task cost from an actual W1 timing profile")
    cost.add_argument("--profile", required=True)
    cost.add_argument("--full-count", type=int, default=369)
    cost.add_argument("--budget-usd", type=float, default=100)
    cost.add_argument("--output", required=True)
    freeze = commands.add_parser("freeze", help="Freeze only after measured affordability and lineage checks")
    for field in ("protocol", "tasks", "runtime", "profile", "output"):
        freeze.add_argument("--" + field, required=True)
    run = commands.add_parser("run", help="Execute the official W1 environment/model bridge")
    for field in ("protocol", "tasks", "runtime", "run-id"):
        run.add_argument("--" + field, required=True)
    run.add_argument("--output-root", default="results")
    run.add_argument("--split", choices=("dev", "final"), default="dev")
    run.add_argument("--role", choices=("development", "baseline", "candidate"), default="development")
    run.add_argument("--candidate-hash")
    run.add_argument("--code-revision")
    return p


def _write_lines(path: str, rows: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical_json(row) + "\n")


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "import-tasks":
            actual = subprocess.check_output(["git", "-C", args.checkout, "rev-parse", "HEAD"], text=True).strip()
            if actual != args.revision:
                raise ContractError("checkout HEAD differs from requested official revision")
            # Source hashes identify edits, but release pin must also identify an unmodified source tree.
            dirty = subprocess.check_output(["git", "-C", args.checkout, "status", "--porcelain", "--", "evaluation_examples"], text=True)
            if dirty.strip():
                raise ContractError("evaluation_examples has local changes")
            lineage = load_config(args.lineage) if args.lineage else None
            rows = import_osworld(args.checkout, lineage, args.revision)
            _write_lines(args.output, rows)
            print(json.dumps(validate_splits(rows), sort_keys=True))
        elif args.command == "validate-splits":
            print(json.dumps(validate_splits(read_jsonl(args.tasks, "task")), sort_keys=True))
        elif args.command == "select":
            rows = select_stratified_tasks(read_jsonl(args.tasks, "task"), args.count, args.seed)
            _write_lines(args.output, rows)
            print(json.dumps({"status": "PROPOSED", "task_count": len(rows), "seed": args.seed}))
        elif args.command == "cost":
            result = choose_scope(load_config(args.profile), args.full_count, budget_usd=args.budget_usd)
            write_json(args.output, result)
            print(json.dumps(result, sort_keys=True))
            return 0 if result["status"] == "READY" else 2
        elif args.command == "freeze":
            result = freeze_protocol(load_config(args.protocol), args.tasks, load_config(args.runtime), load_config(args.profile))
            write_json(args.output, result)
            print(json.dumps({"status": result["status"], "scope": result["scope"], "task_count": len(result["final_task_ids"])}))
        elif args.command == "run":
            result = run_evaluation(tasks_path=args.tasks, runtime=load_config(args.runtime),
                                    protocol=load_config(args.protocol), output_root=args.output_root,
                                    run_id=args.run_id, split=args.split, role=args.role,
                                    candidate_hash=args.candidate_hash, code_revision=args.code_revision)
            print(json.dumps({"status": result["run"]["status"], "output_dir": result["output_dir"]}))
            return 0 if result["run"]["status"] == "PASS" else 2
    except (ContractError, OSError, subprocess.SubprocessError) as exc:
        print(f"Evaluation blocked: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
