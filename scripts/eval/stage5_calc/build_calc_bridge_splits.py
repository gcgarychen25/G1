#!/usr/bin/env python3
"""Build Stage 5 Calc Bridge harvest parquet (96 tasks) + balanced 12-wave Calc RL parquets.

Outputs under `output/stage5-calc-luffy/calc_bridge/`:
  1. `calc_bridge_harvest_96.parquet` (and two 48-task halves for fast resumable Flash-Next harvest)
     compatible with `scripts/eval/stage4_multiapp/run_rollout_stage4.py` via:
     `G1_EXTRA_TASKS_JSONL=output/stage5-calc-luffy/calc_bridge/g1_calc_bridge_96.jsonl`
  2. `bridged_calc_waves/calc_bridged_wave_01..12.parquet` (16 tasks/wave = 192 unique tasks):
     - All 96 verified Calc Bridge tasks (8/wave across all 8 skill buckets)
     - 96 curated zero-overlap `synth814` Calc tasks (prioritizing under-represented skills
       and Stage 3B known_dead0 tasks while capping repetitive `derived` rows).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import pandas as pd


def _make_rollout_records(task_ids: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "problem": f"Complete the task: {tid}",
            "metadata": {"env_key": f"lite.osworld@{tid}", "split": "train"},
        }
        for tid in task_ids
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Calc Bridge harvest & RL wave parquets")
    parser.add_argument(
        "--bridge-jsonl",
        type=Path,
        default=Path("output/stage5-calc-luffy/calc_bridge/g1_calc_bridge_96.jsonl"),
    )
    parser.add_argument(
        "--stage5-splits-json",
        type=Path,
        default=Path("configs/eval/osworld-stage5-calc-splits.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/stage5-calc-luffy/calc_bridge"),
    )
    parser.add_argument(
        "--teacher-task-ids-json",
        type=Path,
        default=None,
        help="Optional JSON list/object containing kept_task_ids from cleaned teacher bank to maximize dead0 rescue coverage",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    bridge_rows = [
        json.loads(line)
        for line in args.bridge_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(bridge_rows) == 96, f"Expected 96 bridge rows, got {len(bridge_rows)}"

    # 1. Harvest parquets (all 96 + two stratified 48-task halves: 6 per bucket in each half!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bridge_ids = [r["task_id"] for r in bridge_rows]
    by_b_harvest: dict[str, list[str]] = defaultdict(list)
    for r in bridge_rows:
        by_b_harvest[r["metadata"]["others"]["bridge_bucket"]].append(r["task_id"])
    part1_ids: list[str] = []
    part2_ids: list[str] = []
    for b in sorted(by_b_harvest.keys()):
        part1_ids.extend(by_b_harvest[b][:6])
        part2_ids.extend(by_b_harvest[b][6:12])
    assert len(part1_ids) == 48 and len(part2_ids) == 48 and set(part1_ids).isdisjoint(set(part2_ids))

    pd.DataFrame(_make_rollout_records(bridge_ids)).to_parquet(
        args.out_dir / "calc_bridge_harvest_96.parquet", index=False
    )
    pd.DataFrame(_make_rollout_records(part1_ids)).to_parquet(
        args.out_dir / "calc_bridge_harvest_part1_48.parquet", index=False
    )
    pd.DataFrame(_make_rollout_records(part2_ids)).to_parquet(
        args.out_dir / "calc_bridge_harvest_part2_48.parquet", index=False
    )

    # 2. Balanced 12-wave Calc RL suite (96 bridge + 96 rebalanced synth814 Calc = 192 unique tasks)
    s5 = json.loads(args.stage5_splits_json.read_text(encoding="utf-8"))
    synth_ids: list[str] = []
    for sh in s5["harvest_shards"]:
        for tid in sh["task_ids"]:
            if tid not in synth_ids:
                synth_ids.append(tid)

    # Prioritize teacher-covered rare synth skills + known_dead0 so 0/8 groups always have a rescue trace!
    teacher_covered: set[str] = set()
    if args.teacher_task_ids_json is not None and args.teacher_task_ids_json.is_file():
        raw_tc = json.loads(args.teacher_task_ids_json.read_text(encoding="utf-8"))
        if isinstance(raw_tc, list):
            teacher_covered = {str(x) for x in raw_tc}
        elif isinstance(raw_tc, dict):
            teacher_covered = {str(x) for x in raw_tc.get("kept_task_ids", [])}

    dead0_set = set(s5["harvest_shards"][0]["task_ids"][:32])
    rare_cov: list[str] = []
    std_cov: list[str] = []
    derived_cov: list[str] = []
    rare_uncov: list[str] = []
    std_uncov: list[str] = []
    derived_uncov: list[str] = []
    for tid in synth_ids:
        is_cov = (not teacher_covered) or (tid in teacher_covered)
        if "__derived_" in tid:
            (derived_cov if is_cov else derived_uncov).append(tid)
        elif any(
            k in tid
            for k in (
                "numfmt",
                "freeze",
                "dv_",
                "hide_",
                "transpose",
                "csv_export",
                "pdf_fit",
                "chart",
                "vlookup",
                "merge",
                "pad_zeros",
                "text_decimals",
                "weekend",
                "age_from",
                "date_duration",
                "sheet_rename",
            )
        ) or tid in dead0_set:
            (rare_cov if is_cov else rare_uncov).append(tid)
        else:
            (std_cov if is_cov else std_uncov).append(tid)

    for lst in (rare_cov, std_cov, derived_cov, rare_uncov, std_uncov, derived_uncov):
        rng.shuffle(lst)
    selected_synth = (
        rare_cov + std_cov + derived_cov[:32] + rare_uncov + derived_uncov[:8] + std_uncov
    )[:96]
    assert len(selected_synth) == 96

    # Stratify bridge tasks across 12 waves: 1 task from EACH of the 8 buckets per wave!
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bridge_rows:
        by_bucket[r["metadata"]["others"]["bridge_bucket"]].append(r)
    for b_list in by_bucket.values():
        # Sort L1 first so Waves 1-6 get slightly gentler L1 curriculum!
        b_list.sort(key=lambda x: (0 if x["metadata"]["others"]["bridge_tier"] == "L1" else 1, x["task_id"]))

    waves_dir = args.out_dir / "bridged_calc_waves"
    waves_dir.mkdir(parents=True, exist_ok=True)
    wave_manifests: list[dict[str, Any]] = []
    buckets_sorted = sorted(by_bucket.keys())

    for w in range(12):
        w_bridge = [by_bucket[b][w % 12] if w < len(by_bucket[b]) else by_bucket[b][0] for b in buckets_sorted]
        w_synth = selected_synth[w * 8 : (w + 1) * 8]
        w_ids = [r["task_id"] for r in w_bridge] + w_synth
        rng.shuffle(w_ids)
        assert len(w_ids) == 16 and len(set(w_ids)) == 16
        w_file = waves_dir / f"calc_bridged_wave_{w + 1:02d}.parquet"
        pd.DataFrame(_make_rollout_records(w_ids)).to_parquet(w_file, index=False)
        wave_manifests.append(
            {
                "wave_idx": w + 1,
                "file": str(w_file.relative_to(args.out_dir)),
                "n_tasks": 16,
                "n_bridge": 8,
                "n_synth": 8,
                "n_teacher_covered": sum(1 for tid in w_ids if tid in teacher_covered) if teacher_covered else None,
                "bridge_tiers": dict(Counter(r["metadata"]["others"]["bridge_tier"] for r in w_bridge)),
                "task_ids": w_ids,
            }
        )

    all_wave_ids = [tid for wm in wave_manifests for tid in wm["task_ids"]]
    assert len(all_wave_ids) == 192 and len(set(all_wave_ids)) == 192
    total_cov = sum(1 for tid in all_wave_ids if tid in teacher_covered) if teacher_covered else None

    manifest = {
        "schema_version": "g1.stage5.calc_bridged_splits.v2",
        "bridge_jsonl": str(args.bridge_jsonl),
        "bridge_jsonl_sha256": hashlib.sha256(args.bridge_jsonl.read_bytes()).hexdigest(),
        "harvest_files": {
            "all_96": "calc_bridge_harvest_96.parquet",
            "part1_48": "calc_bridge_harvest_part1_48.parquet",
            "part2_48": "calc_bridge_harvest_part2_48.parquet",
        },
        "rl_waves_total_unique_tasks": 192,
        "rl_waves_composition": {"calc_bridge_verified": 96, "synth814_rebalanced": 96},
        "rl_waves_teacher_covered_tasks": total_cov,
        "rl_waves_teacher_coverage_pct": round(100.0 * total_cov / 192.0, 2) if total_cov is not None else None,
        "waves": wave_manifests,
    }
    (args.out_dir / "calc_bridged_waves_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "waves"}, indent=2))


if __name__ == "__main__":
    main()
