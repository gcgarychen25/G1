#!/usr/bin/env python3
"""Check concrete G0 evidence; default missing artifacts produce BLOCKED."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1.contracts import write_json
from g1.milestone import check_g0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-run")
    parser.add_argument("--training-run")
    parser.add_argument("--profile")
    parser.add_argument("--profile-run", action="append", default=[])
    parser.add_argument("--protocol", default="configs/eval/protocol.draft.json")
    parser.add_argument("--tasks", default="data/manifests/tasks.jsonl")
    parser.add_argument("--ledger", default="budget/ledger.jsonl")
    parser.add_argument("--budget-policy", default="budget/policy.json")
    parser.add_argument("--output", help="New acceptance artifact path; existing files are not overwritten")
    args = parser.parse_args(argv)
    result = check_g0(smoke_run=args.smoke_run, training_run=args.training_run,
                      profile_path=args.profile, profile_runs=args.profile_run,
                      protocol_path=args.protocol, tasks_path=args.tasks,
                      ledger_path=args.ledger, budget_policy_path=args.budget_policy)
    if args.output:
        write_json(args.output, result)
    print(json.dumps({"accepted": result["accepted"], "status": result["status"],
                      "blockers": result["blockers"]}, sort_keys=True))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
