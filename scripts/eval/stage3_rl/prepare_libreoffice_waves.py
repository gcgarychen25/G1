#!/usr/bin/env python3
"""Build zero-overlap, domain-balanced LibreOffice specialist RL waves from CUA-Lite's libreoffice.synth814.

CUA-Lite's official `libreoffice.synth814.parquet` (287 Impress + 278 Calc + 249 Writer) is
concatenated sequentially (impress -> calc -> writer). This script:
  1. Verifies exact 814-row content SHA-256 against the pinned CUA-Lite manifest,
  2. Verifies 0 task-ID overlap with all 328 official Lite.OSWorld eval tasks (and 115 LibreOffice eval tasks),
  3. Deterministically stratifies & shuffles into 50 x 16-task domain-balanced waves (~6 impress, ~5 calc, ~5 writer)
     plus a 14-task reserve, ensuring every single RL wave trains all three LibreOffice apps together.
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

EXPECTED_SYNTH814_ROWS = 814
EXPECTED_SYNTH814_SHA256 = "aec9e1581d9a2768e827bfceb877f46d6a29680f0842e85eda25bc9781032162"
EXPECTED_EVAL115_ROWS = 115
EXPECTED_EVAL115_SHA256 = "08bd93883004b4e747fbf04eeda73d47708b572bbde4c5c1c26144069ddfc66a"


def _coerce_meta(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        return json.loads(raw)
    if hasattr(raw, "as_py"):
        return _coerce_meta(raw.as_py())
    raise TypeError(f"Unsupported metadata type: {type(raw)}")


def _domain_from_env_key(env_key: str) -> str:
    tid = env_key.split("@", 1)[1] if "@" in env_key else env_key
    if "impress" in tid:
        return "libreoffice_impress"
    if "calc" in tid:
        return "libreoffice_calc"
    if "writer" in tid:
        return "libreoffice_writer"
    raise ValueError(f"Cannot infer LibreOffice domain from env_key={env_key!r}")


def _content_sha256(df: pd.DataFrame) -> str:
    lines: list[str] = []
    for _, r in df.iterrows():
        m = _coerce_meta(r["metadata"])
        lines.append("\t".join((str(m["env_key"]), str(m["split"]), str(r["problem"]))))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _env_key_sha256(df: pd.DataFrame) -> str:
    keys = [str(_coerce_meta(r["metadata"])["env_key"]) for _, r in df.iterrows()]
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def build_libreoffice_waves(
    synth_parquet: Path,
    eval115_parquet: Path,
    out_dir: Path,
    *,
    wave_size: int = 16,
    seed: int = 42,
    verify_eval_splits: Path | None = None,
) -> dict[str, Any]:
    synth_df = pd.read_parquet(synth_parquet)
    eval_df = pd.read_parquet(eval115_parquet)

    synth_sha = _content_sha256(synth_df)
    eval_sha = _env_key_sha256(eval_df)
    if len(synth_df) != EXPECTED_SYNTH814_ROWS or synth_sha != EXPECTED_SYNTH814_SHA256:
        raise ValueError(
            f"Unexpected libreoffice.synth814 parquet: rows={len(synth_df)} sha={synth_sha} "
            f"(expected {EXPECTED_SYNTH814_ROWS}, {EXPECTED_SYNTH814_SHA256})"
        )
    if len(eval_df) != EXPECTED_EVAL115_ROWS or eval_sha != EXPECTED_EVAL115_SHA256:
        raise ValueError(
            f"Unexpected osworld.eval115.libreoffice parquet: rows={len(eval_df)} sha={eval_sha} "
            f"(expected {EXPECTED_EVAL115_ROWS}, {EXPECTED_EVAL115_SHA256})"
        )

    # Zero-overlap verification against eval115 (and optional full 328 eval manifest).
    synth_tids = {str(_coerce_meta(r["metadata"])["env_key"]).split("@", 1)[1] for _, r in synth_df.iterrows()}
    eval_tids = {str(_coerce_meta(r["metadata"])["env_key"]).split("@", 1)[1] for _, r in eval_df.iterrows()}
    if synth_tids & eval_tids:
        raise ValueError(f"Leakage detected between synth814 and eval115: {sorted(synth_tids & eval_tids)[:5]}")

    all_eval328_checked = False
    if verify_eval_splits is not None and verify_eval_splits.is_file():
        s3 = json.loads(verify_eval_splits.read_text(encoding="utf-8"))
        eval328_tids: set[str] = set()
        for key in ("eval64", "test100", "rl_train164"):
            for item in s3.get(key, []):
                eval328_tids.add(item["task_id"] if isinstance(item, dict) else str(item))
        if synth_tids & eval328_tids:
            raise ValueError(f"Leakage detected vs eval328: {sorted(synth_tids & eval328_tids)[:5]}")
        all_eval328_checked = True

    # Group rows by LibreOffice app, shuffle within each app deterministically, and round-robin
    # proportionally so every wave has a balanced mix (~6 impress, ~5 calc, ~5 writer).
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, r in synth_df.iterrows():
        m = _coerce_meta(r["metadata"])
        dom = _domain_from_env_key(str(m["env_key"]))
        by_dom[dom].append({"problem": str(r["problem"]), "metadata": m})

    rng = random.Random(int(seed))
    dom_order = ("libreoffice_impress", "libreoffice_calc", "libreoffice_writer")
    for dom in dom_order:
        rng.shuffle(by_dom[dom])

    # Interleave proportionally by remaining share (Hamilton / largest-remainder per wave).
    num_full_waves = len(synth_df) // wave_size
    out_dir.mkdir(parents=True, exist_ok=True)
    waves_dir = out_dir / "libreoffice_waves"
    waves_dir.mkdir(parents=True, exist_ok=True)

    # Copy canonical eval115 parquet cleanly alongside the waves.
    eval_out = out_dir / "osworld.eval115.libreoffice.parquet"
    eval_df.to_parquet(eval_out, index=False)

    # Proportional deterministic interleaving across all 814 rows.
    cursors = {dom: 0 for dom in dom_order}
    total_counts = {dom: len(by_dom[dom]) for dom in dom_order}
    ordered_rows: list[dict[str, Any]] = []
    for step in range(len(synth_df)):
        # Pick domain whose realized fraction lags its target fraction most (Bresenham / smooth round-robin).
        best_dom = max(
            (d for d in dom_order if cursors[d] < total_counts[d]),
            key=lambda d: (total_counts[d] / float(len(synth_df))) - (cursors[d] / float(step + 1)),
        )
        ordered_rows.append(by_dom[best_dom][cursors[best_dom]])
        cursors[best_dom] += 1

    wave_meta: list[dict[str, Any]] = []
    for w_idx in range(1, num_full_waves + 1):
        chunk = ordered_rows[(w_idx - 1) * wave_size : w_idx * wave_size]
        # Deterministic intra-wave shuffle so minibatch pairs mix domains cleanly!
        rng.shuffle(chunk)
        w_df = pd.DataFrame(chunk)
        w_path = waves_dir / f"wave_{w_idx:02d}.parquet"
        w_df.to_parquet(w_path, index=False)
        dom_cnt = Counter(_domain_from_env_key(str(r["metadata"]["env_key"])) for r in chunk)
        wave_meta.append({
            "wave_idx": w_idx,
            "file": f"libreoffice_waves/wave_{w_idx:02d}.parquet",
            "n_tasks": len(chunk),
            "domain_counts": dict(sorted(dom_cnt.items())),
        })

    reserve = ordered_rows[num_full_waves * wave_size :]
    if reserve:
        pd.DataFrame(reserve).to_parquet(waves_dir / "reserve.parquet", index=False)

    manifest = {
        "schema_version": 1,
        "seed": int(seed),
        "wave_size": int(wave_size),
        "synth814_rows": len(synth_df),
        "synth814_content_sha256": synth_sha,
        "eval115_rows": len(eval_df),
        "eval115_env_key_sha256": eval_sha,
        "zero_overlap_eval115": True,
        "zero_overlap_eval328_checked": all_eval328_checked,
        "domain_totals": total_counts,
        "num_full_waves": num_full_waves,
        "reserve_rows": len(reserve),
        "waves": wave_meta,
    }
    (out_dir / "libreoffice-waves-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare balanced LibreOffice synth814 RL wave parquets")
    parser.add_argument("--synth-parquet", required=True)
    parser.add_argument("--eval115-parquet", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--wave-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-eval-splits", default="")
    args = parser.parse_args()
    m = build_libreoffice_waves(
        Path(args.synth_parquet),
        Path(args.eval115_parquet),
        Path(args.out_dir),
        wave_size=args.wave_size,
        seed=args.seed,
        verify_eval_splits=Path(args.verify_eval_splits) if args.verify_eval_splits else None,
    )
    print(
        f"LIBREOFFICE_WAVES_OK total={m['synth814_rows']} waves={m['num_full_waves']}x{m['wave_size']} "
        f"reserve={m['reserve_rows']} wave01={m['waves'][0]['domain_counts']}"
    )


if __name__ == "__main__":
    main()
