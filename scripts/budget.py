#!/usr/bin/env python3
"""Inspect or update the coordinator's budget ledger; never launches jobs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1.contracts import BudgetLedger, ContractError, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", default="budget/ledger.jsonl")
    parser.add_argument("--policy", default="budget/policy.json")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("summary")
    reserve = actions.add_parser("reserve")
    reserve.add_argument("--job-id", required=True)
    reserve.add_argument("--owner", required=True)
    reserve.add_argument("--provider", required=True)
    reserve.add_argument("--authorization-ref", required=True)
    reserve.add_argument("--reserved-usd", required=True)
    settle = actions.add_parser("settle")
    settle.add_argument("--job-id", required=True)
    settle.add_argument("--actual-usd", required=True)
    settle.add_argument("--receipt-uri")
    cancel = actions.add_parser("cancel")
    cancel.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    try:
        policy = load_config(args.policy)
        ledger = BudgetLedger(args.ledger, policy["cap_usd"], policy["protected_evaluation_usd"])
        if args.action == "reserve":
            ledger.reserve(args.job_id, args.owner, args.provider, args.authorization_ref, args.reserved_usd)
        elif args.action == "settle":
            ledger.settle(args.job_id, args.actual_usd, args.receipt_uri)
        elif args.action == "cancel":
            ledger.cancel(args.job_id)
        summary = ledger.summary()
        print(json.dumps(summary, sort_keys=True, indent=2))
        return 0 if summary["within_cap"] else 2
    except (ContractError, OSError, KeyError) as exc:
        parser.exit(2, f"budget: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
