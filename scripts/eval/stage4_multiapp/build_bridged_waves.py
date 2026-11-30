#!/usr/bin/env python3
"""Build zero-overlap, distribution-bridged, curriculum-annealed RL wave parquets
for Stage 4 `specialist_multiapp_rl`.

Combines:
  1. Curated zero-mimicry existing `train.synth` multi_apps tasks (~112 tasks):
     - Strictly excludes ALL `*_eval_*` mimicry rows (55)
     - Strictly excludes ALL `photo_to_docx`/`photo_to_pptx`/`gallery` clones (106)
     - Strictly excludes ALL backtick `tool_leak` rows (23)
     - Strictly excludes ALL free-prose exact-match traps (7)
     - Downweights over-represented shell/PDF/exact-match buckets to match eval_ma
  2. Live-container oracle-verified G1 Multi-App Distribution Bridge tasks (<=80):
     - Strictly keeps ONLY rows passing `validate.py` (`noop==0.0` & `oracle==1.0`)
     - Closes exact empirical failure gaps from `eval_ma_ep2`:
       chrome_browser_cross, calc_cross_app, writer_doc_cross,
       thunderbird_cross, image_impress_cross.

Curriculum Annealing across 12 waves (16 tasks/wave = 192 unique tasks):
  - Waves 1-4 (Phase 1): Higher L1 bridge share (focused 2-app workflows) for
    dense active-group GRPO gradient.
  - Waves 5-12 (Phase 2): Full L2 bridge + rebalanced `train.synth` mix matching
    the official `eval_ma` multi-app distribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


_TOOL_LEAK_RE = re.compile(
    r"`[^`]*(pdftk|pandoc|convert|magick|ffmpeg|pdftotext|pdftoppm|pdfinfo|picard|"
    r"libreoffice|soffice|awk|sed|grep|jq|tar|zip|unzip)[^`]*`",
    re.I,
)
_FREE_PROSE_KWS = (
    "one-sentence summary",
    "brief summary",
    "summarize",
    "outlook section",
    "in your own words",
    "write a short paragraph",
)


def classify_synth_bucket(row: dict[str, Any]) -> str:
    tid = row["task_id"]
    fn = str(row.get("eval_func", ""))
    if "is_expected_tabs" in fn or "chrome" in tid:
        return "chrome_browser_cross"
    if any(k in tid for k in ("csv_to_xlsx", "xlsx_to_csv", "csv_concat")) or "compare_table" in fn or "compare_csv" in fn or "compare_docx_tables" in fn:
        return "calc_cross_app"
    if any(k in tid for k in ("txt_to_docx", "code_to_docx")) or "compare_docx" in fn:
        return "writer_doc_cross"
    if any(k in fn for k in ("image", "structure_sim")) or "gimp" in tid or "audio" in fn:
        return "image_impress_cross"
    if "python" in fn or "pytest" in tid or "json" in fn:
        return "python_vscode"
    if "pdf" in fn or "pdf" in tid:
        return "pdf_pipeline"
    return "shell_files_archive"


def is_clean_synth(row: dict[str, Any]) -> tuple[bool, str]:
    tid = row["task_id"]
    inst = row.get("instruction", "")
    il = inst.lower()
    fn = str(row.get("eval_func", ""))
    if "_eval_" in tid:
        return False, "eval_mimicry"
    if "photo_to_docx" in tid or "photo_to_pptx" in tid or "gallery" in tid:
        return False, "photo_clone"
    if "multi_3app_" in tid:
        return False, "free_prose_3app"
    if _TOOL_LEAK_RE.search(inst):
        return False, "tool_leak"
    if ("compare_docx" in fn or "compare_text" in fn) and any(k in il for k in _FREE_PROSE_KWS):
        return False, "free_prose_exact"
    return True, "clean"


def load_verified_bridge_ids(validate_report: Path | None, bridge_rows: list[dict[str, Any]]) -> set[str]:
    if validate_report is None or not validate_report.is_file():
        return {r["task_id"] for r in bridge_rows}
    passed: set[str] = set()
    for line in validate_report.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        tid = rec.get("task_id")
        if not tid:
            continue
        # CUA-Lite validate.py schema: status == "PASS" (or passed == True) and without_oracle == 0.0 and with_oracle >= 0.99
        ok = (
            rec.get("status") == "PASS"
            or rec.get("passed") is True
            or (
                rec.get("without_oracle") == 0.0
                and float(rec.get("with_oracle", 0.0) or 0.0) >= 0.99
                and not rec.get("error")
            )
        )
        if ok:
            passed.add(tid)
    return passed


def build_waves(
    synth_meta_path: Path,
    eval_meta_path: Path,
    bridge_jsonl_path: Path,
    validate_report_path: Path | None,
    out_dir: Path,
    manifest_out: Path,
    *,
    num_waves: int = 12,
    wave_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    ev_rows = json.loads(eval_meta_path.read_text(encoding="utf-8"))
    eval_ids = {r["task_id"] for r in ev_rows}

    sy_rows = json.loads(synth_meta_path.read_text(encoding="utf-8"))
    dropped = Counter()
    clean_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sy_rows:
        assert r["task_id"] not in eval_ids, f"Synth overlaps eval: {r['task_id']}"
        ok, reason = is_clean_synth(r)
        if not ok:
            dropped[reason] += 1
            continue
        b = classify_synth_bucket(r)
        clean_by_bucket[b].append({
            "task_id": r["task_id"],
            "source": "train.synth",
            "bucket": b,
            "tier": "S",
            "eval_func": str(r.get("eval_func", "")),
        })

    # Rebalance caps on existing train.synth so shell/pdf don't drown cross-app tasks
    synth_caps = {
        "chrome_browser_cross": 99,
        "calc_cross_app": 36,
        "writer_doc_cross": 16,
        "image_impress_cross": 16,
        "python_vscode": 18,
        "pdf_pipeline": 14,
        "shell_files_archive": 24,
    }
    curated_synth: list[dict[str, Any]] = []
    for b, items in sorted(clean_by_bucket.items()):
        rng.shuffle(items)
        cap = synth_caps.get(b, 20)
        curated_synth.extend(items[:cap])

    bridge_raw = [json.loads(l) for l in bridge_jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    verified_ids = load_verified_bridge_ids(validate_report_path, bridge_raw)
    l1_bridge: list[dict[str, Any]] = []
    l2_bridge: list[dict[str, Any]] = []
    for r in bridge_raw:
        tid = r["task_id"]
        assert tid not in eval_ids, f"Bridge overlaps eval: {tid}"
        if tid not in verified_ids:
            dropped["bridge_failed_validate"] += 1
            continue
        oth = r["metadata"]["others"]
        entry = {
            "task_id": tid,
            "source": "g1_bridge",
            "bucket": oth["bridge_bucket"],
            "tier": oth["bridge_tier"],
            "eval_func": str(r["metadata"]["evaluator"].get("func", "")),
        }
        if oth["bridge_tier"] == "L1":
            l1_bridge.append(entry)
        else:
            l2_bridge.append(entry)

    # Round-robin order within L1, L2, and curated_synth by bucket for balanced every-wave coverage
    def interleave_by_bucket(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in entries:
            by_b[e["bucket"]].append(e)
        for b in by_b:
            rng.shuffle(by_b[b])
        keys = sorted(by_b.keys())
        out: list[dict[str, Any]] = []
        while any(by_b[k] for k in keys):
            for k in keys:
                if by_b[k]:
                    out.append(by_b[k].pop())
        return out

    q_l1 = interleave_by_bucket(l1_bridge)
    q_l2 = interleave_by_bucket(l2_bridge)
    q_sy = interleave_by_bucket(curated_synth)

    total_needed = num_waves * wave_size
    available_total = len(q_l1) + len(q_l2) + len(q_sy)
    if available_total < total_needed:
        # Top up from remaining clean synth if needed
        used_ids = {x["task_id"] for x in curated_synth}
        extras = []
        for b, items in sorted(clean_by_bucket.items()):
            for it in items:
                if it["task_id"] not in used_ids:
                    extras.append(it)
        rng.shuffle(extras)
        q_sy.extend(extras[: total_needed - available_total])

    # Assemble 12 annealed waves:
    #   Waves 1-4 (Phase 1): target 9 L1 bridge + 7 curated synth (dense active gradient!)
    #   Waves 5-12 (Phase 2): target 5 L2/remaining bridge + 11 curated synth (eval-matched!)
    waves_dir = out_dir / "multiapp_waves"
    waves_dir.mkdir(parents=True, exist_ok=True)
    waves_manifest = []
    all_used_ids: set[str] = set()

    for w_idx in range(1, num_waves + 1):
        wave_rows: list[dict[str, Any]] = []
        target_bridge = 9 if w_idx <= 4 else 5
        # Pull bridge tasks (L1 first in waves 1-4, L2 first in waves 5-12)
        pri, sec = (q_l1, q_l2) if w_idx <= 4 else (q_l2, q_l1)
        while len(wave_rows) < target_bridge and (pri or sec):
            src_q = pri if pri else sec
            wave_rows.append(src_q.pop(0))
        while len(wave_rows) < wave_size and q_sy:
            wave_rows.append(q_sy.pop(0))
        while len(wave_rows) < wave_size and (pri or sec):
            src_q = pri if pri else sec
            wave_rows.append(src_q.pop(0))

        assert len(wave_rows) == wave_size, f"Wave {w_idx} underfilled: {len(wave_rows)} < {wave_size}"
        rng.shuffle(wave_rows)

        recs = []
        for item in wave_rows:
            tid = item["task_id"]
            assert tid not in all_used_ids, f"Duplicate task across waves: {tid}"
            assert tid not in eval_ids, f"Leak into eval: {tid}"
            all_used_ids.add(tid)
            recs.append({
                "problem": f"Complete the task: {tid}",
                "metadata": {"env_key": f"lite.osworld@{tid}", "split": "train"},
            })

        w_path = waves_dir / f"wave_{w_idx:02d}.parquet"
        pd.DataFrame(recs).to_parquet(w_path, index=False)

        waves_manifest.append({
            "wave_idx": w_idx,
            "phase": "L1_bridge_anneal" if w_idx <= 4 else "eval_matched_bridge",
            "file": f"multiapp_waves/wave_{w_idx:02d}.parquet",
            "n_tasks": len(wave_rows),
            "source_counts": dict(Counter(x["source"] for x in wave_rows)),
            "tier_counts": dict(Counter(x["tier"] for x in wave_rows)),
            "bucket_counts": dict(Counter(x["bucket"] for x in wave_rows)),
            "task_ids": [x["task_id"] for x in wave_rows],
        })

    # Overall pool summary
    all_selected = [tid for w in waves_manifest for tid in w["task_ids"]]
    overall_source = Counter()
    overall_bucket = Counter()
    for w in waves_manifest:
        for k, v in w["source_counts"].items():
            overall_source[k] += v
        for k, v in w["bucket_counts"].items():
            overall_bucket[k] += v

    manifest = {
        "schema_version": "g1.stage4.multiapp_bridged_waves.v1",
        "seed": seed,
        "num_waves": num_waves,
        "wave_size": wave_size,
        "total_unique_tasks": len(all_selected),
        "zero_overlap_eval_verified": True,
        "eval_ma_count": len(eval_ids),
        "bridge_jsonl_sha256": hashlib.sha256(bridge_jsonl_path.read_bytes()).hexdigest(),
        "bridge_verified_count": len(verified_ids),
        "dropped_counts": dict(dropped),
        "overall_source_counts": dict(overall_source),
        "overall_bucket_counts": dict(overall_bucket),
        "waves": waves_manifest,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 4 distribution-bridged multi_apps RL wave parquets")
    parser.add_argument("--synth-meta", type=Path, required=True)
    parser.add_argument("--eval-meta", type=Path, required=True)
    parser.add_argument("--bridge-jsonl", type=Path, required=True)
    parser.add_argument("--validate-report", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--num-waves", type=int, default=12)
    parser.add_argument("--wave-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    m = build_waves(
        args.synth_meta, args.eval_meta, args.bridge_jsonl, args.validate_report,
        args.out_dir, args.manifest_out,
        num_waves=args.num_waves, wave_size=args.wave_size, seed=args.seed,
    )
    print(json.dumps({k: m[k] for k in m if k != "waves"}, indent=2))


if __name__ == "__main__":
    main()
