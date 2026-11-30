#!/usr/bin/env python3
"""Build zero-overlap, 10-domain balanced waves for Stage 5 Task 2 Same-Base MOPD.

Produces 8 waves x 48 unique tasks (= 384 live OSWorld tasks, 0 overlap with all 328 official
OSWorld eval tasks, 0 `_eval_` mimicry rows, 0 `rl`/`train.perturb` rows) with exact 1:1:1
teacher balance per wave:
  - 16 Impress/Writer tasks -> `teacher_iw` (`lo_rl_step_12`): 10 Impress + 6 Writer
  - 16 Calc tasks           -> `teacher_calc` (`specialist_calc_rl`)
  - 16 General/Multi-App    -> `teacher_anchor` (frozen `ep2`, covering all 7 non-Office domains!)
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


def _coerce_meta(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        return json.loads(raw)
    if hasattr(raw, "as_py"):
        return _coerce_meta(raw.as_py())
    raise TypeError(f"Unsupported metadata type: {type(raw)}")


def _infer_domain(tid: str) -> str:
    t = tid.lower()
    if t.startswith("synth_impress"):
        return "libreoffice_impress"
    if t.startswith("synth_writer"):
        return "libreoffice_writer"
    if t.startswith("synth_calc"):
        return "libreoffice_calc"
    if t.startswith("synth_apps"):
        return "multi_apps"
    if t.startswith("synth_chrome"):
        return "chrome"
    if t.startswith("synth_code"):
        return "vs_code"
    if t.startswith("synth_gimp"):
        return "gimp"
    if t.startswith("synth_os"):
        return "os"
    if t.startswith("synth_thunderbird"):
        return "thunderbird"
    if t.startswith("synth_vlc"):
        return "vlc"
    raise ValueError(f"Cannot infer domain from synth task_id={tid!r}")


def build_mopd_waves(
    synth814_parquet: Path,
    combined3_parquet: Path,
    eval328_splits_json: Path,
    out_waves_dir: Path,
    out_manifest_json: Path,
    *,
    num_waves: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    s3 = json.loads(eval328_splits_json.read_text(encoding="utf-8"))
    eval328_tids: set[str] = set()
    for k in ("eval64", "test100", "rl_train164"):
        for item in s3.get(k, []):
            eval328_tids.add(item["task_id"] if isinstance(item, dict) else str(item))

    # 1. Load Office pools from verified zero-overlap libreoffice.synth814.parquet
    df_lo = pd.read_parquet(synth814_parquet)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_tids: set[str] = set()
    for _, r in df_lo.iterrows():
        m = _coerce_meta(r["metadata"])
        tid = str(m["env_key"]).split("@", 1)[1]
        if tid in eval328_tids or "_eval_" in tid:
            raise ValueError(f"Contamination in synth814: {tid}")
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        dom = _infer_domain(tid)
        by_dom[dom].append({"task_id": tid, "domain": dom, "problem": str(r["problem"]), "metadata": m})

    # 2. Load 7 non-Office general + multi_apps domains strictly from split=="train.synth" (no _eval_ mimicry!)
    df_comb = pd.read_parquet(combined3_parquet)
    dropped_mimic = 0
    for _, r in df_comb.iterrows():
        m = _coerce_meta(r["metadata"])
        if m.get("split") != "train.synth":
            continue
        tid = str(m["env_key"]).split("@", 1)[1]
        if tid in eval328_tids:
            raise ValueError(f"Contamination in combined3 train.synth: {tid}")
        if "_eval_" in tid:
            dropped_mimic += 1
            continue
        dom = _infer_domain(tid)
        if dom.startswith("libreoffice_"):
            continue  # Office comes strictly from synth814
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        by_dom[dom].append({"task_id": tid, "domain": dom, "problem": str(r["problem"]), "metadata": m})

    rng = random.Random(int(seed))
    for dom in by_dom:
        rng.shuffle(by_dom[dom])

    # Build anchor pool cycling smoothly across all 7 non-Office domains (round-robin stratified).
    anchor_doms = ("multi_apps", "os", "chrome", "gimp", "vs_code", "thunderbird", "vlc")
    anchor_ptrs = {d: 0 for d in anchor_doms}

    def _take(dom: str, k: int) -> list[dict[str, Any]]:
        pool = by_dom[dom]
        out: list[dict[str, Any]] = []
        for _ in range(k):
            idx = anchor_ptrs.get(dom, 0)
            out.append(pool[idx % len(pool)])
            anchor_ptrs[dom] = idx + 1
        return out

    # Target per-wave composition (48 tasks = 16 IW + 16 Calc + 16 Anchor):
    #   IW (16):     10 impress + 6 writer
    #   Calc (16):   16 calc
    #   Anchor (16): 4 multi_apps + 4 os + 3 chrome + 2 gimp + 1 vs_code + 1 thunderbird + 1 vlc
    wave_quota = {
        "libreoffice_impress": 10,
        "libreoffice_writer": 6,
        "libreoffice_calc": 16,
        "multi_apps": 4,
        "os": 4,
        "chrome": 3,
        "gimp": 2,
        "vs_code": 1,
        "thunderbird": 1,
        "vlc": 1,
    }
    assert sum(wave_quota.values()) == 48

    out_waves_dir.mkdir(parents=True, exist_ok=True)
    waves_meta: list[dict[str, Any]] = []
    all_wave_tids: list[str] = []

    for w_idx in range(1, num_waves + 1):
        rows: list[dict[str, Any]] = []
        for dom, q in wave_quota.items():
            rows.extend(_take(dom, q))
        rng.shuffle(rows)
        fname = f"mopd_wave_{w_idx:02d}.parquet"
        pd.DataFrame([{"problem": x["problem"], "metadata": x["metadata"]} for x in rows]).to_parquet(
            out_waves_dir / fname, index=False
        )
        dc = dict(sorted(Counter(x["domain"] for x in rows).items()))
        tids = [x["task_id"] for x in rows]
        all_wave_tids.extend(tids)
        waves_meta.append({
            "wave_idx": w_idx,
            "file": fname,
            "n_tasks": len(rows),
            "domain_counts": dc,
            "teacher_counts": {
                "teacher_iw": dc.get("libreoffice_impress", 0) + dc.get("libreoffice_writer", 0),
                "teacher_calc": dc.get("libreoffice_calc", 0),
                "teacher_anchor": sum(v for k, v in dc.items() if not k.startswith("libreoffice_")),
            },
            "task_ids": tids,
        })

    # Verify strict 0 overlap against all 328 official eval tasks
    assert not (set(all_wave_tids) & eval328_tids)
    manifest = {
        "schema_version": 1,
        "seed": int(seed),
        "num_waves": num_waves,
        "wave_size": 48,
        "total_task_slots": len(all_wave_tids),
        "unique_tasks_used": len(set(all_wave_tids)),
        "dropped_eval_mimicry": dropped_mimic,
        "zero_overlap_eval328_verified": True,
        "pool_counts": {d: len(v) for d, v in sorted(by_dom.items())},
        "waves": waves_meta,
    }
    out_manifest_json.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Build Stage 5 Task 2 10-domain balanced MOPD waves")
    p.add_argument(
        "--synth814",
        type=Path,
        default=repo / "artifacts/lite-scalecua-overfit-five-preflight/pinned-cua/devs/exps/train/desktop/data/libreoffice.synth814.parquet",
    )
    p.add_argument(
        "--combined3",
        type=Path,
        default=repo / "artifacts/lite-scalecua-overfit-five-preflight/pinned-cua/devs/exps/train/desktop/data/desktop.combined3.calibrated.g4.sample2110.seed42.parquet",
    )
    p.add_argument("--eval328-splits", type=Path, default=repo / "configs/eval/osworld-stage3-splits.json")
    p.add_argument("--out-waves-dir", type=Path, default=repo / "output/stage5-mopd/splits/mopd_waves")
    p.add_argument("--out-manifest", type=Path, default=repo / "configs/eval/osworld-stage5-mopd-waves.json")
    p.add_argument("--num-waves", type=int, default=8)
    args = p.parse_args()
    m = build_mopd_waves(
        args.synth814,
        args.combined3,
        args.eval328_splits,
        args.out_waves_dir,
        args.out_manifest,
        num_waves=args.num_waves,
    )
    print(json.dumps({
        "num_waves": m["num_waves"],
        "wave_size": m["wave_size"],
        "unique_tasks_used": m["unique_tasks_used"],
        "dropped_eval_mimicry": m["dropped_eval_mimicry"],
        "pool_counts": m["pool_counts"],
        "wave_1_teachers": m["waves"][0]["teacher_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
