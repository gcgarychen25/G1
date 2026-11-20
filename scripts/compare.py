#!/usr/bin/env python3
"""Regenerate a paired comparison from two immutable evaluation run directories."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1.contracts import ContractError, hash_config, hash_file, load_config, read_jsonl, write_json
from g1.evaluation import compare_runs
from g1.evaluation.protocol import inference_hash


def compare_directories(baseline_path: str | Path, candidate_path: str | Path) -> dict:
    baseline_path, candidate_path = Path(baseline_path), Path(candidate_path)
    br, cr = [load_config(p / "run.json") for p in (baseline_path, candidate_path)]
    bp, cp = [load_config(p / "protocol.json") for p in (baseline_path, candidate_path)]
    bs, cs = [load_config(p / "schedule.json") for p in (baseline_path, candidate_path)]
    bc, cc = [load_config(p / "runtime.json") for p in (baseline_path, candidate_path)]
    if br["run_id"] == cr["run_id"]:
        raise ContractError("baseline and candidate must have different run IDs")
    if hash_config(bp) != hash_config(cp) or inference_hash(bc) != inference_hash(cc):
        raise ContractError("comparison protocol or inference controls differ")
    for run, proto, config in ((br, bp, bc), (cr, cp, cc)):
        if run["protocol_hash"] != hash_config(proto) or run["config_hash"] != hash_config(config):
            raise ContractError("run metadata hash does not match retained configuration")
    if br["data_manifest_hash"] != cr["data_manifest_hash"]:
        raise ContractError("comparison task manifests differ")
    for key in ("task_ids", "repeat_count", "split"):
        if bs[key] != cs[key]:
            raise ContractError("comparison schedules differ")
    if bs["split"] == "final":
        if bp.get("status") != "FROZEN" or bs.get("role") != "baseline" or cs.get("role") != "candidate":
            raise ContractError("final comparison requires frozen baseline/candidate roles")
        if not bs.get("candidate_hash") or bs["candidate_hash"] != cs.get("candidate_hash"):
            raise ContractError("final runs did not share a frozen release candidate")
        if cr["checkpoint_hash"] != bs["candidate_hash"]:
            raise ContractError("candidate run differs from release candidate")
    attempts = []
    for path, run in ((baseline_path, br), (candidate_path, cr)):
        rows = read_jsonl(path / "attempts.jsonl", "attempt") if (path / "attempts.jsonl").exists() else []
        if any(row["run_id"] != run["run_id"] for row in rows):
            raise ContractError("attempt run_id does not match run manifest")
        attempts.append(rows)
    report = compare_runs(bs["task_ids"], *attempts, repeat_count=bs["repeat_count"],
                          bootstrap_seed=bp["bootstrap_seed"], resamples=bp["bootstrap_resamples"],
                          confidence=bp.get("confidence", 0.95))
    report["provenance"] = {"baseline_run_id": br["run_id"], "candidate_run_id": cr["run_id"],
                            "baseline_run_hash": hash_file(baseline_path / "run.json"),
                            "candidate_run_hash": hash_file(candidate_path / "run.json"),
                            "protocol_hash": hash_config(bp), "benchmark": bp["benchmark"],
                            "benchmark_revision": bp["benchmark_revision"],
                            "scope": bp.get("scope"), "split": bs["split"]}
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, help="Baseline run directory")
    p.add_argument("--candidate", required=True, help="Candidate run directory")
    p.add_argument("--output", required=True, help="New JSON report; never overwritten")
    args = p.parse_args(argv)
    try:
        result = compare_directories(args.baseline, args.candidate)
        write_json(args.output, result)
        print(json.dumps({"status": result["status"], "baseline_rate": result["baseline"]["rate"],
                          "candidate_rate": result["candidate"]["rate"], "difference_pp": result["difference_pp"],
                          "interval_pp": result["paired_bootstrap"]["interval_pp"]}, sort_keys=True))
        return 0
    except (ContractError, OSError, KeyError) as exc:
        print(f"Comparison blocked: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
