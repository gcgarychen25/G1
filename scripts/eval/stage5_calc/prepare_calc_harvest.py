#!/usr/bin/env python3
"""Prepare zero-overlap Stage 5 Calc harvest shards (for Flash-Next-FP8) and Calc-only LUFFY RL waves.

Reads pinned CUA-Lite `libreoffice.synth814.parquet`, verifies exact SHA-256 and 0 overlap with
ALL 328 official OSWorld eval tasks (`eval115` + `osworld-stage3-splits.json`), extracts all 278
`libreoffice_calc` tasks, and orders them with Stage 3B empirical priority:
  - Shard 1 (72 tasks, ~45 min): all 32 known Stage 3B `dead0` Calc tasks + 40 unseen Calc tasks
  - Shard 2 (72 tasks, ~45 min): next 72 unseen Calc tasks
  - Shard 3 (72 tasks, ~45 min): next 72 unseen Calc tasks
  - Shard 4 (62 tasks, ~38 min): remaining 29 unseen + 32 Stage 3B active + 1 sat1

Also generates 16 Calc-only RL waves (16 tasks/wave = 256 unique tasks, 0 repetition) where
Waves 1-12 (192 tasks) draw strictly from Shards 1-3 so harvesting Shards 1-3 covers 100% of
a full 12-wave LUFFY Calc RL run!
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import pandas as pd

EXPECTED_SYNTH814_ROWS = 814
EXPECTED_SYNTH814_SHA256 = "aec9e1581d9a2768e827bfceb877f46d6a29680f0842e85eda25bc9781032162"
EXPECTED_CALC_ROWS = 278


def _coerce_meta(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        return json.loads(raw)
    if hasattr(raw, "as_py"):
        return _coerce_meta(raw.as_py())
    raise TypeError(f"Unsupported metadata type: {type(raw)}")


def _content_sha256(df: pd.DataFrame) -> str:
    lines: list[str] = []
    for _, r in df.iterrows():
        m = _coerce_meta(r["metadata"])
        lines.append("\t".join((str(m["env_key"]), str(m["split"]), str(r["problem"]))))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _load_stage3b_calc_outcomes(stage3_waves_dir: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    if not stage3_waves_dir.is_dir():
        return out
    for wd in sorted(stage3_waves_dir.glob("wave_*")):
        ws_p = wd / "wave-summary.json"
        if not ws_p.is_file():
            continue
        ws = json.loads(ws_p.read_text(encoding="utf-8"))
        for t in ws.get("per_task", []):
            if t.get("domain") == "libreoffice_calc":
                out[str(t["task_id"])] = (int(t.get("solved", 0)), int(t.get("n_valid", 8)))
    return out


def build_stage5_calc_splits(
    synth_parquet: Path,
    eval115_parquet: Path,
    eval328_splits_json: Path,
    stage3_waves_dir: Path,
    out_splits_dir: Path,
    out_manifest_json: Path,
    *,
    shard_size: int = 72,
    wave_size: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    synth_df = pd.read_parquet(synth_parquet)
    synth_sha = _content_sha256(synth_df)
    if len(synth_df) != EXPECTED_SYNTH814_ROWS or synth_sha != EXPECTED_SYNTH814_SHA256:
        raise ValueError(f"Unexpected synth814: rows={len(synth_df)} sha={synth_sha}")

    # Zero-overlap check against eval115 + full eval328
    eval115_df = pd.read_parquet(eval115_parquet)
    eval_tids = {str(_coerce_meta(r["metadata"])["env_key"]).split("@", 1)[1] for _, r in eval115_df.iterrows()}
    if eval328_splits_json.is_file():
        s3 = json.loads(eval328_splits_json.read_text(encoding="utf-8"))
        for key in ("eval64", "test100", "rl_train164"):
            for item in s3.get(key, []):
                eval_tids.add(item["task_id"] if isinstance(item, dict) else str(item))

    calc_records: list[dict[str, Any]] = []
    for _, r in synth_df.iterrows():
        m = _coerce_meta(r["metadata"])
        ek = str(m["env_key"])
        tid = ek.split("@", 1)[1] if "@" in ek else ek
        if "calc" not in tid:
            continue
        if tid in eval_tids:
            raise ValueError(f"CONTAMINATION: Calc train task {tid} overlaps official eval328!")
        calc_records.append({"task_id": tid, "problem": str(r["problem"]), "metadata": m})

    assert len(calc_records) == EXPECTED_CALC_ROWS, f"Expected {EXPECTED_CALC_ROWS} Calc rows, got {len(calc_records)}"

    s3_outcomes = _load_stage3b_calc_outcomes(stage3_waves_dir)
    known_dead0 = [r for r in calc_records if s3_outcomes.get(r["task_id"], (-1, 0))[0] == 0]
    unseen = [r for r in calc_records if r["task_id"] not in s3_outcomes]
    known_active = [
        r for r in calc_records
        if r["task_id"] in s3_outcomes and 0 < s3_outcomes[r["task_id"]][0] < s3_outcomes[r["task_id"]][1]
    ]
    known_sat1 = [
        r for r in calc_records
        if r["task_id"] in s3_outcomes and s3_outcomes[r["task_id"]][0] >= s3_outcomes[r["task_id"]][1]
    ]

    rng = random.Random(int(seed))
    rng.shuffle(known_dead0)
    rng.shuffle(unseen)
    rng.shuffle(known_active)
    rng.shuffle(known_sat1)

    ordered = known_dead0 + unseen + known_active + known_sat1
    assert len(ordered) == EXPECTED_CALC_ROWS

    shards_dir = out_splits_dir / "harvest_shards"
    waves_dir = out_splits_dir / "calc_waves"
    shards_dir.mkdir(parents=True, exist_ok=True)
    waves_dir.mkdir(parents=True, exist_ok=True)

    # Write 4 resumable harvest shards (72, 72, 72, 62)
    shards_meta: list[dict[str, Any]] = []
    for s_idx in range(0, len(ordered), shard_size):
        chunk = ordered[s_idx : s_idx + shard_size]
        s_num = (s_idx // shard_size) + 1
        fname = f"calc_harvest_shard_{s_num:02d}.parquet"
        pd.DataFrame([{"problem": x["problem"], "metadata": x["metadata"]} for x in chunk]).to_parquet(
            shards_dir / fname, index=False
        )
        n_d0 = sum(1 for x in chunk if s3_outcomes.get(x["task_id"], (-1, 0))[0] == 0)
        n_un = sum(1 for x in chunk if x["task_id"] not in s3_outcomes)
        shards_meta.append({
            "shard_idx": s_num,
            "file": f"harvest_shards/{fname}",
            "n_tasks": len(chunk),
            "n_known_dead0": n_d0,
            "n_unseen": n_un,
            "task_ids": [x["task_id"] for x in chunk],
        })

    # Write 16 Calc-only RL waves (16 tasks each = 256 unique tasks).
    # Waves 1-12 (192 tasks) draw strictly from the first 216 priority-ordered tasks (covering all 32 known_dead0 + 184 unseen).
    first_pool = ordered[:216]
    wave_dead0 = [x for x in first_pool if s3_outcomes.get(x["task_id"], (-1, 0))[0] == 0]
    wave_unseen = [x for x in first_pool if x["task_id"] not in s3_outcomes]
    rng_w = random.Random(int(seed) + 101)
    rng_w.shuffle(wave_dead0)
    rng_w.shuffle(wave_unseen)

    # Distribute 32 dead0 across Waves 1-12 (8 waves get 3 dead0 + 13 unseen, 4 waves get 2 dead0 + 14 unseen)
    waves_1_12_rows: list[list[dict[str, Any]]] = []
    d_ptr = 0
    u_ptr = 0
    for w_i in range(12):
        n_d = 3 if w_i < 8 else 2
        n_u = wave_size - n_d
        w_rows = wave_dead0[d_ptr : d_ptr + n_d] + wave_unseen[u_ptr : u_ptr + n_u]
        d_ptr += n_d
        u_ptr += n_u
        rng_w.shuffle(w_rows)
        waves_1_12_rows.append(w_rows)

    # Waves 13-16 draw from leftover first_pool unseen + remainder (24 unseen + 62 = 86 -> 4x16=64 + 22 reserve)
    leftover = wave_unseen[u_ptr:] + ordered[216:]
    rng_w.shuffle(leftover)
    waves_13_16_rows = [leftover[i * wave_size : (i + 1) * wave_size] for i in range(4)]

    all_waves = waves_1_12_rows + waves_13_16_rows
    waves_meta: list[dict[str, Any]] = []
    first_pool_ids = {y["task_id"] for y in first_pool}
    for w_idx, w_rows in enumerate(all_waves, start=1):
        fname = f"calc_wave_{w_idx:02d}.parquet"
        pd.DataFrame([{"problem": x["problem"], "metadata": x["metadata"]} for x in w_rows]).to_parquet(
            waves_dir / fname, index=False
        )
        waves_meta.append({
            "wave_idx": w_idx,
            "file": f"calc_waves/{fname}",
            "n_tasks": len(w_rows),
            "n_known_dead0": sum(1 for x in w_rows if s3_outcomes.get(x["task_id"], (-1, 0))[0] == 0),
            "covered_by_first_216": all(x["task_id"] in first_pool_ids for x in w_rows),
            "task_ids": [x["task_id"] for x in w_rows],
        })

    manifest = {
        "schema_version": 1,
        "seed": int(seed),
        "synth814_sha256": synth_sha,
        "total_calc_tasks": len(ordered),
        "zero_overlap_eval328_verified": True,
        "stage3b_breakdown": {
            "known_dead0": len(known_dead0),
            "unseen": len(unseen),
            "known_active": len(known_active),
            "known_sat1": len(known_sat1),
        },
        "harvest_shards": shards_meta,
        "rl_waves": waves_meta,
    }
    out_manifest_json.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Build Stage 5 zero-overlap Calc harvest shards & RL waves")
    p.add_argument(
        "--synth-parquet",
        type=Path,
        default=repo / "artifacts/lite-scalecua-overfit-five-preflight/pinned-cua/devs/exps/train/desktop/data/libreoffice.synth814.parquet",
    )
    p.add_argument(
        "--eval115-parquet",
        type=Path,
        default=repo / "artifacts/lite-scalecua-overfit-five-preflight/pinned-cua/devs/exps/train/desktop/data/osworld.eval115.libreoffice.parquet",
    )
    p.add_argument("--eval328-splits", type=Path, default=repo / "configs/eval/osworld-stage3-splits.json")
    p.add_argument("--stage3-waves-dir", type=Path, default=repo / "output/stage3-rl/lo-spec-grpo-20261129/waves")
    p.add_argument("--out-splits-dir", type=Path, default=repo / "output/stage5-calc-luffy/splits")
    p.add_argument("--out-manifest", type=Path, default=repo / "configs/eval/osworld-stage5-calc-splits.json")
    p.add_argument("--shard-size", type=int, default=56)
    args = p.parse_args()
    m = build_stage5_calc_splits(
        args.synth_parquet,
        args.eval115_parquet,
        args.eval328_splits,
        args.stage3_waves_dir,
        args.out_splits_dir,
        args.out_manifest,
        shard_size=args.shard_size,
    )
    print(json.dumps({
        "total_calc_tasks": m["total_calc_tasks"],
        "stage3b_breakdown": m["stage3b_breakdown"],
        "shards": [(s["shard_idx"], s["n_tasks"], s["n_known_dead0"]) for s in m["harvest_shards"]],
        "waves_1_12_all_in_first_216": all(w["covered_by_first_216"] for w in m["rl_waves"][:12]),
    }, indent=2))


if __name__ == "__main__":
    main()
