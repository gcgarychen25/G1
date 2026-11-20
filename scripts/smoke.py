#!/usr/bin/env python3
"""Run a non-final official task through the pinned CUA-Lite/SGLang agent."""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import json
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1.contracts import ContractError, append_jsonl, hash_config, hash_file, load_config, read_jsonl, validate_record, write_json
from g1.evaluation import validate_splits
from g1.runtime import run_task
from g1.runtime.preflight import git_revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/runtime/g0.json")
    parser.add_argument("--tasks", default="data/manifests/tasks.jsonl")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--seed", type=int, default=20261025)
    args = parser.parse_args()
    root = None
    started = None
    try:
        config = load_config(args.config)
        manifest = read_jsonl(args.tasks)
        validate_splits(manifest)
        tasks = [r for r in manifest if r["task_id"] == args.task_id]
        if len(tasks) != 1:
            raise ContractError("task-id must have exactly one manifest row")
        task = tasks[0]
        if task["split"] == "final":
            raise ContractError("smoke cannot execute final tasks; use W2 frozen evaluation")
        validate_record("task", task)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id) or args.run_id in {".", ".."}:
            raise ContractError("invalid run-id")
        root = Path(args.output_root) / args.run_id
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / "config.json", config)
        started = datetime.now(timezone.utc).isoformat()
        attempt = run_task(task, config, root / "attempt-0", args.run_id, "attempt-0", args.seed)
        append_jsonl(root / "attempts.jsonl", attempt, kind="attempt")
        record = {"execution_mode": "real", "schema_version": 1, "run_id": args.run_id, "kind": "smoke",
                  "status": "PASS" if attempt["status"] == "completed" else "PARTIAL",
                  "code_revision": git_revision(Path(__file__).resolve().parents[1]),
                  "model_revision": config["model"]["revision"],
                  "checkpoint_uri": config["model"]["checkpoint_path"],
                  "checkpoint_hash": json.loads((root / "attempt-0/preflight.json").read_text())["checkpoint"]["checkpoint_hash"],
                  "data_manifest_hash": hash_file(args.tasks), "protocol_hash": None,
                  "config_hash": hash_config(config), "seed": args.seed,
                  "started_at": started, "ended_at": datetime.now(timezone.utc).isoformat(),
                  "artifact_uris": [str(root / "attempts.jsonl"), str(root / "attempt-0")]}
        validate_record("run", record)
        write_json(root / "run.json", record)
        print(json.dumps({"run_id": args.run_id, "execution_status": attempt["status"],
                          "task_success": attempt["success"], "reward": attempt["reward"]}))
        return 0 if attempt["status"] == "completed" else 1
    except (ContractError, OSError) as exc:
        if root is not None and started is not None and not (root / "run.json").exists():
            record = {"schema_version": 1, "run_id": args.run_id, "kind": "smoke",
                "status": "BLOCKED", "execution_mode": "not_executed",
                "code_revision": git_revision(Path(__file__).resolve().parents[1]),
                "model_revision": config["model"]["revision"],
                "checkpoint_uri": config["model"]["checkpoint_path"], "checkpoint_hash": None,
                "data_manifest_hash": hash_file(args.tasks), "protocol_hash": None,
                "config_hash": hash_config(config), "seed": args.seed, "started_at": started,
                "ended_at": datetime.now(timezone.utc).isoformat(), "artifact_uris": [str(root / "config.json")],
                "error_type": type(exc).__name__, "error": str(exc)}
            validate_record("run", record)
            write_json(root / "run.json", record)
        print(f"smoke: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
