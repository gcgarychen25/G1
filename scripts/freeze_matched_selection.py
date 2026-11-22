#!/usr/bin/env python3
"""Freeze the intersection of reasoning and action-only native selections."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1.contracts import ContractError, hash_file, load_config, write_json


def _selection(path):
    data = load_config(path)
    rows = data.get("selected")
    if not isinstance(rows, list) or not rows:
        raise ContractError("Selection manifest has no selected trajectories")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("trajectory_id"), str) or not row["trajectory_id"]:
            raise ContractError("Selection row is missing a trajectory_id")
        if row["trajectory_id"] in by_id:
            raise ContractError("Selection manifest has duplicate trajectory IDs")
        by_id[row["trajectory_id"]] = row
    return data, by_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reasoning-selection", required=True)
    parser.add_argument("--action-selection", required=True)
    parser.add_argument("--trajectories", type=int, default=5000)
    parser.add_argument("--allow-shortfall", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.trajectories < 1:
        parser.error("--trajectories must be positive")
    try:
        reasoning_path = Path(args.reasoning_selection)
        action_path = Path(args.action_selection)
        reasoning, reasoning_rows = _selection(reasoning_path)
        action, action_rows = _selection(action_path)
        for key in ("dataset_id", "source_revision"):
            if reasoning.get(key) != action.get(key):
                raise ContractError(f"Selections differ in {key}")
        selected, dropped = [], []
        for trajectory_id, row in reasoning_rows.items():
            other = action_rows.get(trajectory_id)
            if other is None:
                dropped.append({"trajectory_id": trajectory_id, "reason": "missing_from_action_only"})
                continue
            if row.get("source_trace_hash") != other.get("source_trace_hash"):
                dropped.append({"trajectory_id": trajectory_id, "reason": "source_trace_hash_mismatch"})
                continue
            selected.append({"trajectory_id": trajectory_id, "shard": row["shard"], "row": row["row"],
                             "task_id": row["task_id"], "parent_id": row.get("parent_id")})
            if len(selected) == args.trajectories:
                break
        dropped.extend({"trajectory_id": trajectory_id, "reason": "missing_from_reasoning"}
                       for trajectory_id in action_rows if trajectory_id not in reasoning_rows)
        shortfall = max(0, args.trajectories - len(selected))
        if shortfall and not args.allow_shortfall:
            raise ContractError(f"Matched selection has only {len(selected)} of {args.trajectories} trajectories")
        result = {"schema_version": 1, "dataset_id": reasoning["dataset_id"],
                  "source_revision": reasoning["source_revision"], "trajectories": len(selected),
                  "selected": selected, "shortfall": shortfall,
                  "selection_algorithm": "intersection_of_reasoning_and_action_only_exports",
                  "source_selections": [{"path": str(reasoning_path), "hash": hash_file(reasoning_path)},
                                        {"path": str(action_path), "hash": hash_file(action_path)}],
                  "dropped": dropped}
        write_json(args.output, result)
        print(json.dumps({"status": "PASS" if not shortfall else "PARTIAL",
                          "trajectories": len(selected), "shortfall": shortfall,
                          "dropped": len(dropped)}, sort_keys=True))
        return 0 if not shortfall else 2
    except (ContractError, OSError, ValueError) as exc:
        print(f"freeze_matched_selection: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
