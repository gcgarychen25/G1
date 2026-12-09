#!/usr/bin/env python3
"""Stage 7B R5 Drift Forensic Analyzer & Live Gate 7B.1 / 7B.2 Parity Runner.

Two operating modes:
  1. `--mode offline-audit` (0 GPU, runs locally):
     Audits Stage 7A `roofline-results.json` (and sibling `r5-vllm-prompt-logprobs.json`,
     plus optional `parity-fixture-16.json`) to diagnose `token_id_match_rate`, detect
     detokenizer-space tokenization-shift artifacts (`220 + </think>|<tool_call>|</tool_call>`),
     separate `R1` (MTP=off) vs `R2` (MTP=k3) turns when metadata exists, and clearly
     distinguish tokenization-shift artifacts from genuine numerical / MoE routing drift.

  2. `--mode live-parity-gate` (Perlmutter / live `serve_qwen4_vllm.py` endpoint):
     Executes Stage 7B Gate 7B.1 against a live `serve_qwen4_vllm.py` (`M1`) endpoint using
     exact `prompt_token_ids + output_token_ids` (ZERO string re-tokenization) to verify
     `token_id_match_rate == 1.0` and `mean |Δlogp| < 0.10` vs captured R1/R2 live decode.
     Optionally runs Gate 7B.1b (PyTorch `transformers >= 5.26` BF16 reference) and
     Gate 7B.2 (0s LoRA hot-swap parity check comparing `shared_backbone` vs `all_linear_moe`).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

# Support both direct script execution and package/module import
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from bench_qwen4_roofline import (  # noqa: E402
    compare_turn_logprob_maps,
    compute_logprob_parity_stats,
    extract_sglang_tail_logprobs,
    parse_semver_tuple,
)

DEFAULT_ROOFLINE_RESULTS = Path("output/qwen4-moe-eval64/r4-r5-20261206/roofline-results.json")
SPACE_TOKEN_ID = 220
QWEN4_SPECIAL_XML_TOKENS: dict[int, str] = {
    248058: "<tool_call>",
    248059: "</tool_call>",
    248068: "<think>",
    248069: "</think>",
}


# ---------------------------------------------------------------------------
# Pure-Python Offline Forensic Analyzer
# ---------------------------------------------------------------------------

def classify_arm_group(arm_or_name: str | None) -> str:
    """Normalize arm/served_name metadata into canonical evaluation groups (`R1`, `R2`, `R3`, ...)."""
    s = (arm_or_name or "").strip().lower()
    if not s:
        return "unknown"
    if s.startswith("r1") or ("half_a" in s and "fp8" not in s and "mtp" not in s):
        return "R1"
    if s.startswith("r2") or "mtp" in s or "half_b" in s:
        return "R2"
    if s.startswith("r3") or "fp8" in s:
        return "R3"
    return arm_or_name.strip() if arm_or_name else "unknown"


def detect_spurious_space_before_special_tokens(
    config_turns: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Detect spurious space token (`220`) injected immediately before Qwen4 XML/think special tokens.

    When `response_text` is decoded with `spaces_between_special_tokens=True` and later re-tokenized
    as `prompt_text + response_text + eos_suffix`, BPE inserts a literal space token (`220`) right
    before `</think>` (248069), `<tool_call>` (248058), and `</tool_call>` (248059). Those OOD
    spaces carry extreme negative logprobs (`-10` to `-56`) and shift all preceding tokens by 1-3.
    """
    total_turns = 0
    turns_affected = 0
    spurious_lps: list[float] = []
    by_special_tag: dict[str, int] = defaultdict(int)
    boundary_positions_by_turn: dict[str, set[int]] = {}
    extreme_neg_total = 0
    extreme_neg_near_boundary = 0
    examples: list[dict[str, Any]] = []

    for turn_id in sorted(config_turns.keys()):
        rec = config_turns[turn_id]
        tids = [int(x) for x in (rec.get("token_ids") or [])]
        lps = [float(x) for x in (rec.get("logprobs") or [])]
        n = min(len(tids), len(lps))
        if n == 0:
            continue
        total_turns += 1
        spurious_idxs: list[int] = []
        boundary_set: set[int] = set()
        for i in range(n - 1):
            if tids[i] == SPACE_TOKEN_ID and tids[i + 1] in QWEN4_SPECIAL_XML_TOKENS:
                spurious_idxs.append(i)
                spurious_lps.append(lps[i])
                tag = QWEN4_SPECIAL_XML_TOKENS[tids[i + 1]]
                by_special_tag[tag] += 1
                boundary_set.update({i, i + 1})
                if len(examples) < 8:
                    examples.append({
                        "turn_id": turn_id,
                        "pos": i,
                        "prev_token_id": tids[i - 1] if i > 0 else None,
                        "token_id": tids[i],
                        "next_token_id": tids[i + 1],
                        "next_special_tag": tag,
                        "logprob": round(lps[i], 4),
                    })
        if spurious_idxs:
            turns_affected += 1
        boundary_positions_by_turn[turn_id] = boundary_set

        near_set: set[int] = set()
        for idx in spurious_idxs:
            near_set.update({idx - 1, idx, idx + 1, idx + 2})
        for i in range(n):
            if lps[i] < -10.0:
                extreme_neg_total += 1
                if i in near_set:
                    extreme_neg_near_boundary += 1

    return {
        "total_turns": total_turns,
        "turns_affected": turns_affected,
        "total_spurious_positions": len(spurious_lps),
        "by_special_tag": dict(sorted(by_special_tag.items())),
        "mean_logprob_at_spurious_space": round(sum(spurious_lps) / len(spurious_lps), 4) if spurious_lps else None,
        "min_logprob_at_spurious_space": round(min(spurious_lps), 4) if spurious_lps else None,
        "extreme_neg_lp_lt_minus10_total": extreme_neg_total,
        "extreme_neg_lp_near_spurious_space": extreme_neg_near_boundary,
        "fraction_extreme_neg_lp_explained": (
            round(extreme_neg_near_boundary / extreme_neg_total, 4) if extreme_neg_total > 0 else None
        ),
        "sample_occurrences": examples,
        "_boundary_positions_by_turn": boundary_positions_by_turn,
    }


def _filter_turn_logprobs(
    config_turns: dict[str, dict[str, Any]],
    exclude_positions_by_turn: dict[str, set[int]],
) -> dict[str, dict[str, Any]]:
    filtered: dict[str, dict[str, Any]] = {}
    for turn_id, rec in config_turns.items():
        excl = exclude_positions_by_turn.get(turn_id) or set()
        tids = rec.get("token_ids") or []
        lps = rec.get("logprobs") or []
        n = min(len(tids), len(lps))
        kept_ids = [tids[i] for i in range(n) if i not in excl]
        kept_lps = [lps[i] for i in range(n) if i not in excl]
        filtered[turn_id] = {"token_ids": kept_ids, "logprobs": kept_lps}
    return filtered


def stratify_per_turn_by_arm(
    per_turn: list[dict[str, Any]],
    turn_metadata: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stratify R5 per-turn parity statistics by capture arm (`R1` MTP=off vs `R2` MTP=k3)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    meta_map = turn_metadata or {}

    for row in per_turn:
        tid = str(row.get("turn_id") or "")
        meta = meta_map.get(tid) or {}
        raw_arm = row.get("arm") or row.get("served_name") or meta.get("arm") or meta.get("served_name")
        if raw_arm:
            grp = classify_arm_group(str(raw_arm))
            grouped[grp].append(row)

    if not grouped:
        return {
            "available": False,
            "reason": (
                "No per-turn arm/served_name metadata found in roofline-results.json "
                "(pass --parity-fixture with turn arm metadata to stratify R1 vs R2)."
            ),
            "groups": {},
        }

    summary_groups: dict[str, dict[str, Any]] = {}
    for grp in sorted(grouped.keys()):
        rows = grouped[grp]
        total_tok = sum(int(r.get("num_tokens") or 0) for r in rows)
        weighted_mad = (
            sum(float(r.get("mean_abs_diff") or 0.0) * int(r.get("num_tokens") or 0) for r in rows) / total_tok
            if total_tok > 0
            else None
        )
        match_rates = [float(r["token_id_match_rate"]) for r in rows if r.get("token_id_match_rate") is not None]
        weighted_match = (
            sum(float(r["token_id_match_rate"]) * int(r.get("num_tokens") or 0) for r in rows if r.get("token_id_match_rate") is not None)
            / sum(int(r.get("num_tokens") or 0) for r in rows if r.get("token_id_match_rate") is not None)
            if match_rates and any(int(r.get("num_tokens") or 0) > 0 for r in rows if r.get("token_id_match_rate") is not None)
            else None
        )
        max_diffs = [float(r["max_abs_diff"]) for r in rows if r.get("max_abs_diff") is not None]
        clip_fracs = [
            float(r["tis_clipped_high_frac"]) * int(r.get("num_tokens") or 0)
            for r in rows
            if r.get("tis_clipped_high_frac") is not None
        ]
        summary_groups[grp] = {
            "turns": len(rows),
            "turn_ids": [str(r.get("turn_id")) for r in rows],
            "num_tokens": total_tok,
            "weighted_token_id_match_rate": round(weighted_match, 6) if weighted_match is not None else None,
            "weighted_mean_abs_diff": round(weighted_mad, 6) if weighted_mad is not None else None,
            "max_abs_diff": round(max(max_diffs), 6) if max_diffs else None,
            "weighted_tis_clipped_high_frac": round(sum(clip_fracs) / total_tok, 6) if (clip_fracs and total_tok > 0) else None,
        }
    return {"available": True, "reason": None, "groups": summary_groups}


def analyze_r5_results(
    roofline_results_path: Path | str,
    r5_logprobs_path: Path | str | None = None,
    *,
    parity_fixture_path: Path | str | None = None,
) -> dict[str, Any]:
    """Forensically analyze Stage 7A/7B R5 parity results and classify root cause.

    Clearly distinguishes:
      - `TOKENIZATION_SHIFT_ARTIFACT`: `token_id_match_rate < 0.95` on prefill-vs-live-decode
        (typically caused by re-tokenizing `prompt_text + resp_text + eos_suffix` instead of
        passing exact `prompt_token_ids + output_token_ids`).
      - `GENUINE_NUMERICAL_OR_ROUTING_DRIFT`: `token_id_match_rate >= 0.99` yet `mean |Δlogp| >= 0.15`
        or `tis_clipped_high_frac >= 0.05`.
      - `PASS_TIGHT_OR_TIS_READY`: `token_id_match_rate >= 0.99` and `mean |Δlogp| < 0.15` and
        `tis_clipped_high_frac < 0.05`.
    """
    results_path = Path(roofline_results_path)
    data = json.loads(results_path.read_text(encoding="utf-8"))
    r5 = data.get("r5") or {}

    # Auto-discover sibling r5-vllm-prompt-logprobs.json if not explicitly supplied
    resolved_lp_path: Path | None = None
    if r5_logprobs_path is not None:
        cand = Path(r5_logprobs_path)
        if cand.is_file():
            resolved_lp_path = cand
    else:
        sibling = results_path.parent / "r5-vllm-prompt-logprobs.json"
        if sibling.is_file():
            resolved_lp_path = sibling

    # Optional parity fixture metadata for R1 vs R2 arm stratification
    turn_meta: dict[str, dict[str, Any]] = {}
    if parity_fixture_path is not None:
        pf = Path(parity_fixture_path)
        if pf.is_file():
            pf_data = json.loads(pf.read_text(encoding="utf-8"))
            for t in pf_data.get("turns") or []:
                tid = str(t.get("id") or t.get("request_id") or "")
                if tid:
                    turn_meta[tid] = t

    bf16_cfg = str(r5.get("bf16_parity_config") or "BF16")
    fp8_cfg = str(r5.get("fp8_parity_config") or "FP8")
    live_block = r5.get("vllm_bf16_prefill_vs_live_decode") or {}
    live_agg = live_block.get("aggregate") or {}
    live_per_turn = list(live_block.get("per_turn") or [])
    live_match_rate = live_block.get("token_id_match_rate")

    per_turn_rates = [float(t["token_id_match_rate"]) for t in live_per_turn if t.get("token_id_match_rate") is not None]
    live_diag: dict[str, Any] = {
        "bf16_config": bf16_cfg,
        "turns_compared": int(live_block.get("turns_compared") or len(live_per_turn)),
        "num_tokens": int(live_agg.get("num_tokens") or 0),
        "token_id_match_rate": float(live_match_rate) if live_match_rate is not None else None,
        "per_turn_match_rate_min": round(min(per_turn_rates), 6) if per_turn_rates else None,
        "per_turn_match_rate_max": round(max(per_turn_rates), 6) if per_turn_rates else None,
        "per_turn_match_rate_mean": round(sum(per_turn_rates) / len(per_turn_rates), 6) if per_turn_rates else None,
        "turns_below_95pct_match": sum(1 for r in per_turn_rates if r < 0.95),
        "turns_exact_100pct_match": sum(1 for r in per_turn_rates if r >= 0.999999),
        "mean_abs_diff": live_agg.get("mean_abs_diff"),
        "median_abs_diff": live_agg.get("median_abs_diff"),
        "p95_abs_diff": live_agg.get("p95_abs_diff"),
        "p99_abs_diff": live_agg.get("p99_abs_diff"),
        "max_abs_diff": live_agg.get("max_abs_diff"),
        "mean_signed_diff": live_agg.get("mean_signed_diff"),
        "tis_clipped_high_frac": live_agg.get("tis_clipped_high_frac"),
        "tis_outside_band_frac": live_agg.get("tis_outside_band_frac"),
        "verdict": live_agg.get("verdict"),
    }

    bf16_vs_fp8 = r5.get("vllm_bf16_vs_fp8") or {}
    bf16_vs_fp8_agg = bf16_vs_fp8.get("aggregate") or {}
    cross_config: dict[str, Any] = {
        "bf16_vs_fp8": {
            "pair": f"{bf16_cfg}_vs_{fp8_cfg}",
            "turns_compared": bf16_vs_fp8.get("turns_compared"),
            "token_id_match_rate": bf16_vs_fp8.get("token_id_match_rate"),
            "num_tokens": bf16_vs_fp8_agg.get("num_tokens"),
            "mean_abs_diff": bf16_vs_fp8_agg.get("mean_abs_diff"),
            "median_abs_diff": bf16_vs_fp8_agg.get("median_abs_diff"),
            "p95_abs_diff": bf16_vs_fp8_agg.get("p95_abs_diff"),
            "max_abs_diff": bf16_vs_fp8_agg.get("max_abs_diff"),
            "tis_clipped_high_frac": bf16_vs_fp8_agg.get("tis_clipped_high_frac"),
            "verdict": bf16_vs_fp8_agg.get("verdict"),
        },
        "within_precision_topology": {
            k: {
                "num_tokens": v.get("num_tokens"),
                "mean_abs_diff": v.get("mean_abs_diff"),
                "median_abs_diff": v.get("median_abs_diff"),
                "p95_abs_diff": v.get("p95_abs_diff"),
                "max_abs_diff": v.get("max_abs_diff"),
                "tis_clipped_high_frac": v.get("tis_clipped_high_frac"),
                "verdict": v.get("verdict"),
            }
            for k, v in (r5.get("within_precision_topology_parity") or {}).items()
            if isinstance(v, dict)
        },
    }

    # Detailed token-level forensics from r5-vllm-prompt-logprobs.json (if available)
    lp_forensics: dict[str, Any] = {"available": False}
    if resolved_lp_path is not None:
        lp_raw = json.loads(resolved_lp_path.read_text(encoding="utf-8"))
        cfgs = sorted(lp_raw.keys())
        if cfgs:
            ref_key = bf16_cfg if bf16_cfg in lp_raw else cfgs[0]
            ref_turns = lp_raw[ref_key]
            cross_identical = True
            for other in cfgs:
                if other == ref_key:
                    continue
                other_turns = lp_raw[other]
                if set(other_turns.keys()) != set(ref_turns.keys()):
                    cross_identical = False
                    break
                if not all(
                    (other_turns[t].get("token_ids") or []) == (ref_turns[t].get("token_ids") or [])
                    for t in ref_turns
                ):
                    cross_identical = False
                    break

            spurious = detect_spurious_space_before_special_tokens(ref_turns)
            boundary_by_turn = spurious.pop("_boundary_positions_by_turn", {})

            # Recompute cross-config parity excluding OOD `220 + special` positions
            clean_cross: dict[str, Any] = {}
            tis_cap = float(bf16_vs_fp8_agg.get("tis_cap") or 2.0)
            candidate_pairs = [
                (f"{bf16_cfg}_vs_{fp8_cfg}", bf16_cfg, fp8_cfg),
                ("bf16_C2_vs_C3", "C2", "C3"),
                ("bf16_C1_vs_C3", "C1", "C3"),
                ("fp8_C4_vs_C5", "C4", "C5"),
            ]
            for label, ca, cb in candidate_pairs:
                if ca in lp_raw and cb in lp_raw:
                    fa = _filter_turn_logprobs(lp_raw[ca], boundary_by_turn)
                    fb = _filter_turn_logprobs(lp_raw[cb], boundary_by_turn)
                    cmp_clean = compare_turn_logprob_maps(fa, fb, tis_cap=tis_cap)
                    clean_cross[label] = {
                        "num_tokens": cmp_clean["aggregate"]["num_tokens"],
                        "mean_abs_diff": cmp_clean["aggregate"]["mean_abs_diff"],
                        "median_abs_diff": cmp_clean["aggregate"]["median_abs_diff"],
                        "p95_abs_diff": cmp_clean["aggregate"]["p95_abs_diff"],
                        "max_abs_diff": cmp_clean["aggregate"]["max_abs_diff"],
                        "tis_weight_max": cmp_clean["aggregate"]["tis_weight_max"],
                        "tis_clipped_high_frac": cmp_clean["aggregate"]["tis_clipped_high_frac"],
                        "verdict": cmp_clean["aggregate"]["verdict"],
                    }

            lp_forensics = {
                "available": True,
                "path": str(resolved_lp_path),
                "configs_present": cfgs,
                "reference_config_scanned": ref_key,
                "cross_config_token_id_identical": cross_identical,
                "spurious_space_before_special_tokens": spurious,
                "clean_cross_config_parity_excluding_spurious_spaces": clean_cross,
            }

    by_arm = stratify_per_turn_by_arm(live_per_turn, turn_meta)

    # Root-cause classification
    mean_abs = live_diag["mean_abs_diff"]
    clip_high = live_diag["tis_clipped_high_frac"]
    if live_diag["num_tokens"] <= 0 or live_match_rate is None or mean_abs is None:
        classification = "INSUFFICIENT_DATA"
        is_tok_artifact = False
        is_genuine_drift = False
        headline = "Insufficient prefill-vs-live-decode data to classify R5 drift."
        recommended_fix = "Collect R5 parity logprobs with exact prompt_token_ids + output_token_ids."
    elif float(live_match_rate) < 0.95:
        classification = "TOKENIZATION_SHIFT_ARTIFACT"
        is_tok_artifact = True
        is_genuine_drift = False
        sp_info = lp_forensics.get("spurious_space_before_special_tokens") or {}
        sp_turns = sp_info.get("turns_affected")
        sp_total = sp_info.get("total_spurious_positions")
        sp_note = (
            f" Additionally, {sp_total} spurious space tokens (`220`) before Qwen4 special tokens "
            f"were found across {sp_turns}/{sp_info.get('total_turns')} turns."
            if sp_total
            else ""
        )
        headline = (
            f"R5 `{bf16_cfg} prefill vs R1/R2 live decode` red flag (mean |Δlogp|={mean_abs:.4f}, "
            f"max={live_diag['max_abs_diff']:.2f}) is a TOKENIZATION-SHIFT ARTIFACT: "
            f"token_id_match_rate={float(live_match_rate):.4f} ({live_diag['turns_below_95pct_match']}/"
            f"{live_diag['turns_compared']} turns < 95% aligned), whereas cross-config vLLM parity "
            f"had token_id_match_rate={bf16_vs_fp8.get('token_id_match_rate')} and median |Δlogp|="
            f"{bf16_vs_fp8_agg.get('median_abs_diff')}.{sp_note}"
        )
        recommended_fix = (
            "Pass exact `prompt_token_ids + output_token_ids` directly to `/prompt_logprobs` "
            "(zero string re-tokenization) and run Stage 7B Gate 7B.1 (`--mode live-parity-gate`) "
            "to confirm token_id_match_rate == 1.0 and mean |Δlogp| < 0.10."
        )
    elif float(live_match_rate) < 0.99:
        classification = "PARTIAL_ALIGNMENT_DRIFT"
        is_tok_artifact = True
        is_genuine_drift = bool(float(mean_abs) >= 0.15)
        headline = (
            f"Partial token alignment (token_id_match_rate={float(live_match_rate):.4f}) with "
            f"mean |Δlogp|={mean_abs:.4f}; fix exact token-ID scoring before diagnosing numerical drift."
        )
        recommended_fix = "Eliminate remaining token-ID mismatches via exact `prompt_token_ids + output_token_ids`."
    elif float(mean_abs) >= 0.15 or (clip_high is not None and float(clip_high) >= 0.05):
        classification = "GENUINE_NUMERICAL_OR_ROUTING_DRIFT"
        is_tok_artifact = False
        is_genuine_drift = True
        headline = (
            f"Tokens are exact-aligned (token_id_match_rate={float(live_match_rate):.4f}), so "
            f"mean |Δlogp|={mean_abs:.4f} (tis_clipped_high={clip_high}) indicates GENUINE "
            f"numerical / MoE routing / MTP drift (NOT a tokenization shift)."
        )
        recommended_fix = (
            "Isolate R1 (MTP=off) vs R2 (MTP=k3) drift, capture R3 routed_experts (`--enable-return-routed-experts`), "
            "and compare against PyTorch `transformers >= 5.26` BF16 reference."
        )
    else:
        classification = "PASS_TIGHT_OR_TIS_READY"
        is_tok_artifact = False
        is_genuine_drift = False
        headline = (
            f"Exact token alignment (token_id_match_rate={float(live_match_rate):.4f}) with "
            f"low drift (mean |Δlogp|={mean_abs:.4f}, verdict={live_diag['verdict']})."
        )
        recommended_fix = "Ready for Stage 7B/7C post-training (enable TIS cap=2.0 for RL)."

    return {
        "schema_version": "stage7b_r5_audit_v1",
        "source_roofline_results": str(results_path),
        "source_r5_logprobs": str(resolved_lp_path) if resolved_lp_path else None,
        "summary": {
            "root_cause_classification": classification,
            "is_tokenization_shift_artifact": is_tok_artifact,
            "is_genuine_numerical_drift": is_genuine_drift,
            "headline": headline,
            "recommended_fix": recommended_fix,
        },
        "live_prefill_vs_decode": live_diag,
        "cross_config_parity": cross_config,
        "r5_logprobs_forensics": lp_forensics,
        "by_arm_breakdown": by_arm,
        "pytorch_bf16_ref": r5.get("pytorch_bf16_ref"),
        "lora_smoke": r5.get("lora_smoke"),
    }


def render_offline_audit_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown forensic report from `analyze_r5_results()` output."""
    s = report["summary"]
    live = report["live_prefill_vs_decode"]
    cross = report["cross_config_parity"]
    lpf = report.get("r5_logprobs_forensics") or {}
    by_arm = report.get("by_arm_breakdown") or {}

    lines: list[str] = [
        "# Stage 7A → 7B R5 Logprob Drift Forensic Audit",
        "",
        f"- **Classification:** **`{s['root_cause_classification']}`**",
        f"- **Tokenization-Shift Artifact:** `{s['is_tokenization_shift_artifact']}` | "
        f"**Genuine Numerical/Routing Drift:** `{s['is_genuine_numerical_drift']}`",
        f"- **Summary:** {s['headline']}",
        f"- **Next Step:** {s['recommended_fix']}",
        "",
        "## 1. Prefill vs. Live Decode Alignment Check",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| BF16 Config | `{live.get('bf16_config')}` |",
        f"| Turns Compared / Tokens | `{live.get('turns_compared')}` turns / `{live.get('num_tokens')}` tokens |",
        f"| Aggregate `token_id_match_rate` | **`{live.get('token_id_match_rate')}`** |",
        f"| Per-Turn Match Rate (min / mean / max) | `{live.get('per_turn_match_rate_min')}` / "
        f"`{live.get('per_turn_match_rate_mean')}` / `{live.get('per_turn_match_rate_max')}` |",
        f"| Turns `< 95%` Aligned / `100%` Aligned | `{live.get('turns_below_95pct_match')}` / `{live.get('turns_exact_100pct_match')}` |",
        f"| Mean / Median / P95 / Max `|Δlogp|` | `{live.get('mean_abs_diff')}` / `{live.get('median_abs_diff')}` / "
        f"`{live.get('p95_abs_diff')}` / `{live.get('max_abs_diff')}` |",
        f"| TIS `> 2.0` / Verdict | `{live.get('tis_clipped_high_frac')}` / **`{live.get('verdict')}`** |",
        "",
    ]

    if lpf.get("available"):
        sp = lpf.get("spurious_space_before_special_tokens") or {}
        lines.extend([
            "## 2. Token-Stream Forensics (`r5-vllm-prompt-logprobs.json`)",
            "",
            f"- **Configs Scanned:** `{lpf.get('configs_present')}` "
            f"(100% identical re-tokenized `token_ids` across all configs: `{lpf.get('cross_config_token_id_identical')}`)",
            f"- **Spurious Space (`220`) Before Special Tokens:** `{sp.get('total_spurious_positions')}` occurrences "
            f"across `{sp.get('turns_affected')}/{sp.get('total_turns')}` turns "
            f"(`{sp.get('by_special_tag')}`)",
            f"- **Logprob at Spurious Space (`220`):** mean=`{sp.get('mean_logprob_at_spurious_space')}`, "
            f"min=`{sp.get('min_logprob_at_spurious_space')}`",
            f"- **Extreme Negative Logprobs (`lp < -10`) Near Spurious Space:** "
            f"`{sp.get('extreme_neg_lp_near_spurious_space')}/{sp.get('extreme_neg_lp_lt_minus10_total')}` "
            f"(`{sp.get('fraction_extreme_neg_lp_explained')}`)",
            "",
        ])
        clean = lpf.get("clean_cross_config_parity_excluding_spurious_spaces") or {}
        if clean:
            lines.extend([
                "### Cross-Config Parity: Raw vs. Excluding Spurious `220 + special` Boundaries",
                "",
                "| Pair | Raw Mean `|Δlogp|` (Max) | Clean Mean `|Δlogp|` (Max) | Clean Median | Clean TIS `> 2.0` | Clean Verdict |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            raw_lookup: dict[str, dict[str, Any]] = {}
            bf_fp = cross.get("bf16_vs_fp8") or {}
            if bf_fp.get("pair"):
                raw_lookup[bf_fp["pair"]] = bf_fp
            for k, v in (cross.get("within_precision_topology") or {}).items():
                raw_lookup[k] = v
            for pair, c_st in clean.items():
                r_st = raw_lookup.get(pair) or {}
                lines.append(
                    f"| `{pair}` | {r_st.get('mean_abs_diff')} ({r_st.get('max_abs_diff')}) | "
                    f"**{c_st.get('mean_abs_diff')}** ({c_st.get('max_abs_diff')}) | "
                    f"{c_st.get('median_abs_diff')} | {c_st.get('tis_clipped_high_frac')} | "
                    f"**{c_st.get('verdict')}** |"
                )
            lines.append("")

    lines.append("## 3. R1 (MTP=off) vs. R2 (MTP=k3) Stratification")
    lines.append("")
    if by_arm.get("available"):
        lines.append("| Arm | Turns | Tokens | `token_id_match_rate` | Mean `|Δlogp|` | Max `|Δlogp|` | TIS `> 2.0` |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for grp, g in (by_arm.get("groups") or {}).items():
            lines.append(
                f"| **{grp}** | {g['turns']} | {g['num_tokens']} | "
                f"{g['weighted_token_id_match_rate']} | {g['weighted_mean_abs_diff']} | "
                f"{g['max_abs_diff']} | {g['weighted_tis_clipped_high_frac']} |"
            )
    else:
        lines.append(f"- _{by_arm.get('reason')}_")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage 7B Live Parity Gate (Gate 7B.1 + Optional PyTorch BF16 + Gate 7B.2 LoRA)
# ---------------------------------------------------------------------------

def parse_lora_adapter_specs(specs: list[str] | None) -> list[tuple[str, str, str]]:
    """Parse `--lora-adapter` CLI args into `(label, lora_name, path)` tuples.

    Accepts:
      - `shared_backbone=/abs/path/to/adapter` -> `("shared_backbone", "shared_backbone", "/abs/path/to/adapter")`
      - `shared_backbone:sft_sb=/abs/path/to/adapter` -> `("shared_backbone", "sft_sb", "/abs/path/to/adapter")`
    """
    parsed: list[tuple[str, str, str]] = []
    for raw in specs or []:
        if "=" not in raw:
            raise ValueError(f"Expected --lora-adapter label=/path/to/adapter, got {raw!r}")
        lhs, path_str = raw.split("=", 1)
        lhs = lhs.strip()
        path_str = path_str.strip()
        if not lhs or not path_str:
            raise ValueError(f"Invalid --lora-adapter spec: {raw!r}")
        if ":" in lhs:
            label, lora_name = [p.strip() for p in lhs.split(":", 1)]
        else:
            label, lora_name = lhs, lhs
        if not label or not lora_name:
            raise ValueError(f"Invalid --lora-adapter label/name in: {raw!r}")
        parsed.append((label, lora_name, path_str))
    return parsed


def hydrate_prompt_token_ids_from_sources(turns: list[dict[str, Any]]) -> int:
    """Hydrate missing `prompt_token_ids` from `source_file`/`source_line` captured `turns-*.jsonl` if on disk.

    Stage 7A `parity-fixture-16.json` records `source_file` and `source_line` pointing to the original
    `serve_qwen4_vllm.py` capture JSONL (which always saved exact `prompt_token_ids`). Hydrating in-place
    lets `--mode live-parity-gate` score exact token IDs directly against existing Stage 7A fixtures.
    """
    needed_by_file: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for t in turns:
        if t.get("prompt_token_ids"):
            continue
        sf = t.get("source_file")
        if sf and Path(str(sf)).is_file():
            needed_by_file[Path(str(sf))].append(t)

    hydrated = 0
    for src_path, group in needed_by_file.items():
        by_line: dict[int, list[dict[str, Any]]] = defaultdict(list)
        by_req: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in group:
            sl = t.get("source_line")
            if isinstance(sl, int) and sl > 0:
                by_line[sl].append(t)
            rid = str(t.get("request_id") or "")
            if rid:
                by_req[rid].append(t)

        with src_path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                if line_no not in by_line and not by_req:
                    continue
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                raw_pids = rec.get("prompt_token_ids")
                if not isinstance(raw_pids, list) or not raw_pids:
                    continue
                pids = [int(x) for x in raw_pids]
                matched_turns: list[dict[str, Any]] = []
                if line_no in by_line:
                    matched_turns.extend(by_line.pop(line_no))
                rid = str(rec.get("request_id") or "")
                if rid and rid in by_req:
                    matched_turns.extend(by_req.pop(rid))
                for t in matched_turns:
                    if not t.get("prompt_token_ids"):
                        t["prompt_token_ids"] = list(pids)
                        hydrated += 1
    return hydrated


def load_parity_turns(path: Path | str, max_turns: int = 16) -> list[dict[str, Any]]:
    """Load parity turns from `parity-fixture-16.json`, a `turns-*.jsonl` file, or a capture dir."""
    p = Path(path)
    if p.is_dir():
        turns: list[dict[str, Any]] = []
        for jf in sorted(p.rglob("turns-*.jsonl")):
            remaining = (max_turns - len(turns)) if max_turns > 0 else 0
            if max_turns > 0 and remaining <= 0:
                break
            turns.extend(load_parity_turns(jf, max_turns=remaining))
        return turns

    if p.suffix == ".jsonl":
        turns = []
        with p.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if not rec.get("output_token_ids") or not rec.get("output_logprobs"):
                    continue
                rec.setdefault("id", str(rec.get("request_id") or f"turn-{idx:03d}"))
                if not rec.get("image_paths") and rec.get("image_sha256s"):
                    img_dir = p.parent / "images"
                    rec["image_paths"] = [str(img_dir / f"{sha}.png") for sha in rec["image_sha256s"]]
                turns.append(rec)
                if max_turns > 0 and len(turns) >= max_turns:
                    break
        return turns

    raw = json.loads(p.read_text(encoding="utf-8"))
    turns = list(raw.get("turns") or [])
    if max_turns > 0:
        turns = turns[:max_turns]
    hydrate_prompt_token_ids_from_sources(turns)
    return turns


def load_image_data_urls_for_turns(turns: list[dict[str, Any]]) -> dict[str, str]:
    """Read unique PNG files referenced by `turns` and base64-encode them as data URLs."""
    cache: dict[str, str] = {}
    for t in turns:
        for p_str in t.get("image_paths") or []:
            if p_str in cache:
                continue
            p = Path(p_str)
            if p.is_file():
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                cache[p_str] = f"data:image/png;base64,{b64}"
    return cache


def evaluate_live_parity_gate(
    comparison: dict[str, Any],
    *,
    max_mean_abs_diff: float = 0.10,
    max_tis_clipped_high_frac: float = 0.05,
    min_token_id_match_rate: float = 1.0,
) -> dict[str, Any]:
    """Evaluate Stage 7B Gate 7B.1 pass criteria on a `compare_turn_logprob_maps` result."""
    agg = comparison.get("aggregate") or {}
    turns_compared = int(comparison.get("turns_compared") or 0)
    num_tokens = int(agg.get("num_tokens") or 0)
    match_rate = comparison.get("token_id_match_rate")
    mean_abs = agg.get("mean_abs_diff")
    clip_high = agg.get("tis_clipped_high_frac")

    turns_ok = turns_compared > 0 and num_tokens > 0
    match_ok = match_rate is not None and float(match_rate) >= (min_token_id_match_rate - 1e-6)
    mad_ok = mean_abs is not None and float(mean_abs) < max_mean_abs_diff
    tis_ok = clip_high is not None and float(clip_high) < max_tis_clipped_high_frac

    reasons: list[str] = []
    if not turns_ok:
        reasons.append(f"No aligned tokens scored (turns_compared={turns_compared}, num_tokens={num_tokens})")
    if not match_ok:
        reasons.append(
            f"token_id_match_rate={match_rate} < required {min_token_id_match_rate} "
            "(exact prompt_token_ids alignment failed)"
        )
    if not mad_ok:
        reasons.append(f"mean_abs_diff={mean_abs} >= threshold {max_mean_abs_diff}")
    if not tis_ok:
        reasons.append(f"tis_clipped_high_frac={clip_high} >= threshold {max_tis_clipped_high_frac}")

    passed = bool(turns_ok and match_ok and mad_ok and tis_ok)
    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "thresholds": {
            "min_token_id_match_rate": min_token_id_match_rate,
            "max_mean_abs_diff": max_mean_abs_diff,
            "max_tis_clipped_high_frac": max_tis_clipped_high_frac,
        },
        "checks": {
            "turns_compared_ok": turns_ok,
            "token_id_match_rate_ok": match_ok,
            "mean_abs_diff_ok": mad_ok,
            "tis_clipped_high_frac_ok": tis_ok,
        },
        "reasons": reasons,
        "metrics": {
            "turns_compared": turns_compared,
            "num_tokens": num_tokens,
            "token_id_match_rate": match_rate,
            "mean_abs_diff": mean_abs,
            "median_abs_diff": agg.get("median_abs_diff"),
            "p95_abs_diff": agg.get("p95_abs_diff"),
            "max_abs_diff": agg.get("max_abs_diff"),
            "tis_clipped_high_frac": clip_high,
            "verdict": agg.get("verdict"),
        },
    }


async def score_turns_on_vllm_endpoint(
    client: Any,
    endpoint_url: str,
    turns: list[dict[str, Any]],
    image_url_cache: dict[str, str],
    *,
    token: str = "",
    adapter: str | None = None,
    require_exact_token_ids: bool = True,
    timeout_s: float = 240.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Score `turns` via `/prompt_logprobs` on a live `serve_qwen4_vllm.py` endpoint using exact token IDs."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    base = endpoint_url.rstrip("/")
    results: dict[str, dict[str, Any]] = {}
    used_exact_count = 0
    fallback_text_count = 0
    routed_experts_count = 0
    errors: list[str] = []

    for turn in turns:
        tid = str(turn.get("id") or turn.get("request_id"))
        prompt_ids = [int(x) for x in (turn.get("prompt_token_ids") or [])]
        out_ids = [int(x) for x in (turn.get("output_token_ids") or [])]
        img_urls = [image_url_cache[p] for p in (turn.get("image_paths") or []) if p in image_url_cache]

        if not out_ids:
            err = f"turn={tid}: missing output_token_ids"
            errors.append(err)
            results[tid] = {"error": err, "token_ids": [], "logprobs": []}
            continue

        tail_n = max(len(out_ids) + 16, 256)
        payload: dict[str, Any] = {
            "image_data": img_urls,
            "normalize": False,
            "prompt_logprobs": 1,
            "tail_tokens": tail_n,
        }
        if adapter is not None:
            payload["adapter"] = adapter

        if prompt_ids:
            payload["prompt_token_ids"] = list(prompt_ids) + list(out_ids)
            scoring_mode = "exact_prompt_token_ids"
            used_exact_count += 1
        elif not require_exact_token_ids:
            prompt_text = str(turn.get("prompt_text") or "")
            resp_text = str(turn.get("response_text") or "")
            eos_suffix = "<|im_end|>" if out_ids[-1] == 248046 else ""
            payload["text"] = prompt_text + resp_text + eos_suffix
            scoring_mode = "text_retokenized_fallback"
            fallback_text_count += 1
        else:
            err = f"turn={tid}: missing prompt_token_ids (required for exact Gate 7B.1 scoring)"
            errors.append(err)
            results[tid] = {"error": err, "token_ids": [], "logprobs": []}
            continue

        resp = await client.post(f"{base}/prompt_logprobs", json=payload, headers=headers, timeout=timeout_s)
        if resp.status_code != 200:
            err = f"turn={tid}: HTTP {resp.status_code}: {resp.text[:300]}"
            errors.append(err)
            results[tid] = {"error": err, "token_ids": [], "logprobs": []}
            continue
        body = resp.json()
        if not body.get("ok"):
            err = f"turn={tid}: ok=false body={str(body)[:200]}"
            errors.append(err)
            results[tid] = {"error": err, "token_ids": [], "logprobs": []}
            continue

        tok_ids, lps, align_diag = extract_sglang_tail_logprobs(
            body.get("tail_token_ids") or [],
            body.get("tail_logprobs") or [],
            output_token_ids=out_ids,
            fallback_resp_len=len(out_ids),
            return_diagnostics=True,
        )
        re_info = body.get("routed_experts")
        if re_info is not None:
            routed_experts_count += 1
        results[tid] = {
            "prompt_len": int(body.get("prompt_tokens") or 0),
            "prefix_len": int(body.get("prompt_tokens") or 0) - len(tok_ids),
            "scoring_mode": scoring_mode,
            "server_used_prompt_token_ids": body.get("used_prompt_token_ids"),
            "adapter": body.get("adapter"),
            "adapter_int_id": body.get("adapter_int_id"),
            "alignment_mode": align_diag.get("alignment_mode"),
            "token_id_match_rate": align_diag.get("token_id_match_rate"),
            "routed_experts": re_info,
            "token_ids": tok_ids,
            "logprobs": lps,
        }

    meta = {
        "turns_requested": len(turns),
        "turns_scored": sum(1 for v in results.values() if v.get("logprobs")),
        "used_exact_token_ids": used_exact_count,
        "fallback_text_count": fallback_text_count,
        "routed_experts_captured_turns": routed_experts_count,
        "errors": errors,
    }
    return results, meta


def run_pytorch_bf16_exact_token_reference(
    model_path: str,
    turns: list[dict[str, Any]],
    *,
    max_turns: int = 8,
    lora_adapters: list[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    """Score exact `prompt_token_ids + output_token_ids` under PyTorch BF16 (`transformers >= 5.26`).

    Also supports optional LoRA parity scoring via `peft.PeftModel` for each adapter in
    `lora_adapters` (e.g., `shared_backbone` vs `all_linear_moe`).
    """
    out: dict[str, Any] = {
        "status": "skipped",
        "transformers_version": None,
        "reason": None,
        "base_turns": {},
        "lora_turns": {},
    }
    try:
        import transformers

        tv = str(getattr(transformers, "__version__", "0.0.0"))
        out["transformers_version"] = tv
        if parse_semver_tuple(tv) < (5, 26, 0):
            out["reason"] = f"transformers {tv} < 5.26.0 required for Qwen4-35B-A3B HF BF16 reference"
            return out

        import inspect
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "local_files_only": True,
            "trust_remote_code": True,
        }
        try:
            fp_sig = inspect.signature(AutoModelForImageTextToText.from_pretrained)
            if "use_kernels" in fp_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in fp_sig.parameters.values()
            ):
                load_kwargs["use_kernels"] = False
        except Exception:
            pass
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            max_mem: dict[int | str, str] = {
                i: "55GiB" for i in range(torch.cuda.device_count())
            }
            max_mem["cpu"] = "180GiB"
            load_kwargs["max_memory"] = max_mem
        model = AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)
        model.eval()
        try:
            first_device = model.get_input_embeddings().weight.device
        except Exception:
            first_device = next(model.parameters()).device

        img_tok_id = getattr(model.config, "image_token_id", None)
        if img_tok_id is None:
            img_tok_id = getattr(processor, "image_token_id", None)
        vid_tok_id = getattr(model.config, "video_token_id", None)

        selected_turns = turns[:max_turns] if max_turns > 0 else list(turns)

        def _score_model(active_model: Any) -> dict[str, dict[str, Any]]:
            scored: dict[str, dict[str, Any]] = {}
            for turn in selected_turns:
                tid = str(turn.get("id") or turn.get("request_id"))
                prompt_ids = [int(x) for x in (turn.get("prompt_token_ids") or [])]
                out_ids = [int(x) for x in (turn.get("output_token_ids") or [])]
                if not out_ids:
                    continue
                pil_images = [Image.open(p).convert("RGB") for p in (turn.get("image_paths") or []) if Path(p).is_file()]
                prompt_text = str(turn.get("prompt_text") or "")
                resp_text = str(turn.get("response_text") or "")

                batch: dict[str, Any] = {}
                if prompt_ids:
                    full_ids = list(prompt_ids) + list(out_ids)
                    full_ids_t = torch.tensor([full_ids], dtype=torch.long, device=first_device)
                    batch["input_ids"] = full_ids_t
                    batch["attention_mask"] = torch.ones_like(full_ids_t)
                    if pil_images:
                        vis_enc = processor.image_processor(images=pil_images, return_tensors="pt")
                        for k, v in vis_enc.items():
                            if k not in {"input_ids", "attention_mask"}:
                                batch[k] = v.to(first_device) if hasattr(v, "to") else v
                        if isinstance(img_tok_id, int) and img_tok_id >= 0:
                            mm_type = (full_ids_t == img_tok_id).to(dtype=torch.long)
                            if isinstance(vid_tok_id, int) and vid_tok_id >= 0:
                                mm_type = torch.where(
                                    full_ids_t == vid_tok_id,
                                    torch.full_like(mm_type, 2),
                                    mm_type,
                                )
                            batch["mm_token_type_ids"] = mm_type
                    target_ids = out_ids
                    prefix_len = len(prompt_ids)
                else:
                    proc_inputs = processor(
                        text=prompt_text + resp_text,
                        images=pil_images if pil_images else None,
                        return_tensors="pt",
                        padding=False,
                        truncation=False,
                    )
                    batch = {
                        k: (v.to(first_device) if hasattr(v, "to") else v)
                        for k, v in proc_inputs.items()
                    }
                    full_len = int(batch["input_ids"].shape[-1])
                    resp_len = min(len(out_ids), max(1, full_len - 1))
                    prefix_len = full_len - resp_len
                    target_ids = batch["input_ids"][0, prefix_len:].tolist()

                resp_len = len(target_ids)
                with torch.no_grad():
                    fwd = active_model(**batch, logits_to_keep=resp_len + 1, use_cache=False)
                    logits = fwd.logits[:, -resp_len - 1 : -1, :].float()
                    log_p = F.log_softmax(logits, dim=-1)
                    target = torch.tensor(target_ids, dtype=torch.long, device=log_p.device).view(1, -1, 1)
                    lps = log_p.gather(-1, target).squeeze(0).squeeze(-1).cpu().tolist()
                scored[tid] = {
                    "prompt_len": int(batch["input_ids"].shape[-1]),
                    "prefix_len": prefix_len,
                    "token_ids": [int(x) for x in target_ids],
                    "logprobs": [float(x) for x in lps],
                }
            return scored

        out["base_turns"] = _score_model(model)
        if lora_adapters:
            from peft import PeftModel

            for label, _lora_name, adapter_path in lora_adapters:
                peft_model = PeftModel.from_pretrained(model, adapter_path, adapter_name=label)
                peft_model.set_adapter(label)
                peft_model.eval()
                out["lora_turns"][label] = _score_model(peft_model)
                model = peft_model.unload()
                del peft_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        out["status"] = "ok" if out["base_turns"] else "error"
        if not out["base_turns"]:
            out["reason"] = "PyTorch BF16 reference scored 0 turns"
    except Exception as exc:
        out["status"] = "error"
        out["reason"] = f"{type(exc).__name__}: {exc}"
    return out


async def run_live_parity_gate(
    *,
    endpoint_url: str,
    parity_fixture_path: Path | str,
    token: str = "",
    max_turns: int = 16,
    tis_cap: float = 2.0,
    max_mean_abs_diff: float = 0.10,
    max_tis_clipped_high_frac: float = 0.05,
    pytorch_model_path: str = "",
    pytorch_max_turns: int = 8,
    lora_adapters: list[tuple[str, str, str]] | None = None,
    check_routed_experts: bool = False,
    save_vllm_logprobs_path: Path | None = None,
    http_client: Any | None = None,
) -> dict[str, Any]:
    """Run Stage 7B Gate 7B.1 (and optional PyTorch BF16 + Gate 7B.2 LoRA parity) against a live server."""
    import httpx

    turns = load_parity_turns(parity_fixture_path, max_turns=max_turns)
    image_url_cache = load_image_data_urls_for_turns(turns)
    turn_meta = {str(t.get("id") or t.get("request_id")): t for t in turns}

    live_decode_map = {
        str(t.get("id") or t.get("request_id")): {
            "token_ids": [int(x) for x in (t.get("output_token_ids") or [])],
            "logprobs": [float(x) for x in (t.get("output_logprobs") or [])],
        }
        for t in turns
        if t.get("output_token_ids") and t.get("output_logprobs")
    }

    owns_client = http_client is None
    if owns_client:
        http_client = httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=240.0, write=120.0, pool=240.0))

    try:
        # Probe /health
        health_info: dict[str, Any] = {}
        try:
            hr = await http_client.get(f"{endpoint_url.rstrip('/')}/health", timeout=15.0)
            if hr.status_code == 200:
                health_info = hr.json()
        except Exception as exc:
            health_info = {"error": str(exc)}

        # Gate 7B.1: vLLM base exact prompt_token_ids vs captured R1/R2 live decode
        vllm_base_turns, vllm_base_meta = await score_turns_on_vllm_endpoint(
            http_client,
            endpoint_url,
            turns,
            image_url_cache,
            token=token,
            adapter="base" if health_info.get("enable_lora") else None,
            require_exact_token_ids=True,
        )
        prefill_vs_live = compare_turn_logprob_maps(vllm_base_turns, live_decode_map, tis_cap=tis_cap)
        gate_7b1 = evaluate_live_parity_gate(
            prefill_vs_live,
            max_mean_abs_diff=max_mean_abs_diff,
            max_tis_clipped_high_frac=max_tis_clipped_high_frac,
            min_token_id_match_rate=1.0,
        )
        by_arm = stratify_per_turn_by_arm(prefill_vs_live.get("per_turn") or [], turn_meta)

        # Optional R3 routed-experts check
        routed_experts_check: dict[str, Any] | None = None
        if check_routed_experts:
            captured = vllm_base_meta["routed_experts_captured_turns"]
            scored = vllm_base_meta["turns_scored"]
            routed_experts_check = {
                "passed": bool(scored > 0 and captured == scored),
                "captured_turns": captured,
                "scored_turns": scored,
            }

        # Optional Gate 7B.2: 0s LoRA hot-swap scoring on live vLLM endpoint
        vllm_lora_results: dict[str, dict[str, Any]] = {}
        lora_gate_results: dict[str, dict[str, Any]] = {}
        for label, lora_name, adapter_path in lora_adapters or []:
            directive = f"{lora_name}={adapter_path}"
            ad_turns, ad_meta = await score_turns_on_vllm_endpoint(
                http_client,
                endpoint_url,
                turns,
                image_url_cache,
                token=token,
                adapter=directive,
                require_exact_token_ids=True,
            )
            vllm_lora_results[label] = ad_turns
            vs_base = compare_turn_logprob_maps(ad_turns, vllm_base_turns, tis_cap=tis_cap)
            lora_gate_results[label] = {
                "adapter_directive": directive,
                "scoring_meta": ad_meta,
                "vllm_adapter_vs_vllm_base": {
                    "turns_compared": vs_base["turns_compared"],
                    "token_id_match_rate": vs_base["token_id_match_rate"],
                    "aggregate": vs_base["aggregate"],
                },
            }

        # Optional PyTorch transformers >= 5.26 BF16 (+ LoRA) reference
        pytorch_ref_report: dict[str, Any] | None = None
        if pytorch_model_path:
            pt_raw = await asyncio.to_thread(
                run_pytorch_bf16_exact_token_reference,
                pytorch_model_path,
                turns,
                max_turns=pytorch_max_turns,
                lora_adapters=lora_adapters,
            )
            pytorch_ref_report = {
                "status": pt_raw["status"],
                "transformers_version": pt_raw["transformers_version"],
                "reason": pt_raw["reason"],
                "turns_scored": len(pt_raw.get("base_turns") or {}),
            }
            if pt_raw["status"] == "ok":
                pt_vs_vllm = compare_turn_logprob_maps(pt_raw["base_turns"], vllm_base_turns, tis_cap=tis_cap)
                pytorch_ref_report["pytorch_bf16_vs_vllm_base"] = pt_vs_vllm
                pytorch_ref_report["gate"] = evaluate_live_parity_gate(
                    pt_vs_vllm,
                    max_mean_abs_diff=max_mean_abs_diff,
                    max_tis_clipped_high_frac=max_tis_clipped_high_frac,
                    min_token_id_match_rate=1.0,
                )
                for label, pt_ad_turns in (pt_raw.get("lora_turns") or {}).items():
                    if label in vllm_lora_results:
                        pt_ad_vs_vllm = compare_turn_logprob_maps(
                            pt_ad_turns, vllm_lora_results[label], tis_cap=tis_cap
                        )
                        lora_gate_results[label]["pytorch_lora_vs_vllm_lora"] = pt_ad_vs_vllm
                        lora_gate_results[label]["gate"] = evaluate_live_parity_gate(
                            pt_ad_vs_vllm,
                            max_mean_abs_diff=max_mean_abs_diff,
                            max_tis_clipped_high_frac=max_tis_clipped_high_frac,
                            min_token_id_match_rate=1.0,
                        )

        # Direct comparison summary between `shared_backbone` and `all_linear_moe` if both provided
        lora_comparison: dict[str, Any] | None = None
        if "shared_backbone" in vllm_lora_results and "all_linear_moe" in vllm_lora_results:
            sb_vs_moe = compare_turn_logprob_maps(
                vllm_lora_results["shared_backbone"],
                vllm_lora_results["all_linear_moe"],
                tis_cap=tis_cap,
            )
            lora_comparison = {
                "pair": "shared_backbone_vs_all_linear_moe",
                "vllm_direct_diff": sb_vs_moe["aggregate"],
                "shared_backbone_gate": lora_gate_results["shared_backbone"].get("gate"),
                "all_linear_moe_gate": lora_gate_results["all_linear_moe"].get("gate"),
            }

        overall_pass = bool(gate_7b1["passed"])
        if routed_experts_check is not None:
            overall_pass = overall_pass and bool(routed_experts_check["passed"])
        if pytorch_ref_report is not None and pytorch_ref_report.get("gate") is not None:
            overall_pass = overall_pass and bool(pytorch_ref_report["gate"]["passed"])
        for lres in lora_gate_results.values():
            if lres.get("gate") is not None:
                overall_pass = overall_pass and bool(lres["gate"]["passed"])
            elif lres["scoring_meta"]["turns_scored"] == 0:
                overall_pass = False

        if save_vllm_logprobs_path is not None:
            save_vllm_logprobs_path.parent.mkdir(parents=True, exist_ok=True)
            save_vllm_logprobs_path.write_text(
                json.dumps(
                    {"base_turns": vllm_base_turns, "lora_turns": vllm_lora_results},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        return {
            "schema_version": "stage7b_live_parity_gate_v1",
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endpoint": endpoint_url,
            "parity_fixture": str(parity_fixture_path),
            "server_health": health_info,
            "overall_status": "PASS" if overall_pass else "FAIL",
            "gate_7b1_prefill_vs_live_decode": {
                "gate": gate_7b1,
                "scoring_meta": vllm_base_meta,
                "comparison": prefill_vs_live,
                "by_arm_breakdown": by_arm,
            },
            "routed_experts_r3_check": routed_experts_check,
            "pytorch_bf16_ref": pytorch_ref_report,
            "gate_7b2_lora_parity": {
                "adapters": lora_gate_results,
                "shared_backbone_vs_all_linear_moe": lora_comparison,
            },
        }
    finally:
        if owns_client:
            await http_client.aclose()


def render_live_parity_markdown(report: dict[str, Any]) -> str:
    """Render concise Markdown report for Stage 7B live Gate 7B.1 / 7B.2 parity verification."""
    g1 = report["gate_7b1_prefill_vs_live_decode"]["gate"]
    m1 = g1["metrics"]
    lines = [
        "# Stage 7B Live Parity Gate Report (Gate 7B.1 / 7B.2)",
        "",
        f"- **Generated (UTC):** `{report.get('created_at_utc')}`",
        f"- **Endpoint:** `{report.get('endpoint')}`",
        f"- **Overall Gate Status:** **`{report.get('overall_status')}`**",
        "",
        "## Gate 7B.1: Exact `prompt_token_ids` Prefill vs. Live R1/R2 Decode",
        "",
        f"- **Status:** **`{g1['status']}`**",
        f"- **Turns / Tokens:** `{m1['turns_compared']}` turns / `{m1['num_tokens']}` tokens",
        f"- **`token_id_match_rate`:** **`{m1['token_id_match_rate']}`** (required `== 1.0`)",
        f"- **Mean / Median / P95 / Max `|Δlogp|`:** **`{m1['mean_abs_diff']}`** / "
        f"`{m1['median_abs_diff']}` / `{m1['p95_abs_diff']}` / `{m1['max_abs_diff']}`",
        f"- **TIS `> 2.0`:** `{m1['tis_clipped_high_frac']}` | **Verdict:** `{m1['verdict']}`",
    ]
    if g1.get("reasons"):
        lines.append(f"- **Failures:** {'; '.join(g1['reasons'])}")
    lines.append("")

    by_arm = report["gate_7b1_prefill_vs_live_decode"].get("by_arm_breakdown") or {}
    if by_arm.get("available"):
        lines.extend([
            "### R1 (MTP=off) vs. R2 (MTP=k3) Breakdown",
            "",
            "| Arm | Turns | Tokens | `token_id_match_rate` | Mean `|Δlogp|` | Max `|Δlogp|` |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for grp, g in (by_arm.get("groups") or {}).items():
            lines.append(
                f"| **{grp}** | {g['turns']} | {g['num_tokens']} | "
                f"{g['weighted_token_id_match_rate']} | {g['weighted_mean_abs_diff']} | {g['max_abs_diff']} |"
            )
        lines.append("")

    pt = report.get("pytorch_bf16_ref")
    if pt:
        lines.append("## Gate 7B.1b: PyTorch `transformers >= 5.26` BF16 Reference")
        lines.append("")
        lines.append(
            f"- **Status:** `{pt.get('status')}` (transformers=`{pt.get('transformers_version')}`, "
            f"turns=`{pt.get('turns_scored')}`, detail=`{pt.get('reason') or 'ok'}`)"
        )
        if pt.get("gate"):
            pm = pt["gate"]["metrics"]
            lines.append(
                f"- **PyTorch BF16 vs vLLM Base:** **`{pt['gate']['status']}`** "
                f"(match_rate=`{pm['token_id_match_rate']}`, mean `|Δlogp|`=`{pm['mean_abs_diff']}`)"
            )
        lines.append("")

    g2 = (report.get("gate_7b2_lora_parity") or {}).get("adapters") or {}
    if g2:
        lines.extend([
            "## Gate 7B.2: 0s LoRA Hot-Swap & Adapter Parity",
            "",
            "| Adapter | Turns Scored | `vLLM(adapter)` vs `vLLM(base)` Mean `|Δlogp|` | PyTorch vs vLLM Mean `|Δlogp|` | Gate |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for label, info in g2.items():
            vb = (info.get("vllm_adapter_vs_vllm_base") or {}).get("aggregate") or {}
            pt_g = info.get("gate")
            pt_mad = pt_g["metrics"]["mean_abs_diff"] if pt_g else "—"
            status = pt_g["status"] if pt_g else ("OK_HOTSWAP" if info["scoring_meta"]["turns_scored"] > 0 else "FAIL")
            lines.append(
                f"| `{label}` | {info['scoring_meta']['turns_scored']} | "
                f"{vb.get('mean_abs_diff')} | {pt_mad} | **{status}** |"
            )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["offline-audit", "live-parity-gate", "pytorch-ref-parity"],
        required=True,
        help="Execution mode: local 0-GPU offline audit, live Perlmutter Gate 7B.1/7B.2 check, or post-teardown PyTorch BF16 ref parity.",
    )
    # Offline audit options
    parser.add_argument(
        "--roofline-results",
        default=str(DEFAULT_ROOFLINE_RESULTS),
        help="Path to Stage 7A/7B roofline-results.json for --mode offline-audit.",
    )
    parser.add_argument(
        "--r5-logprobs",
        default="",
        help="Optional path to r5-vllm-prompt-logprobs.json (auto-discovered next to roofline-results if omitted).",
    )
    parser.add_argument(
        "--parity-fixture",
        default="",
        help="Path to parity-fixture-16.json (optional in offline-audit for R1/R2 split; required in live-parity-gate).",
    )
    # Live parity gate options
    parser.add_argument("--endpoint", default="", help="Base URL of live serve_qwen4_vllm.py (e.g. http://127.0.0.1:18186).")
    parser.add_argument("--token-file", default="", help="Optional Bearer token file for live endpoint.")
    parser.add_argument("--token", default="", help="Optional literal Bearer token for live endpoint.")
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--max-mean-abs-diff", type=float, default=0.10)
    parser.add_argument("--max-tis-clipped-high-frac", type=float, default=0.05)
    parser.add_argument("--pytorch-model-path", default="", help="Optional BF16 HF model dir for transformers >= 5.26 reference.")
    parser.add_argument("--pytorch-max-turns", type=int, default=8)
    parser.add_argument(
        "--save-vllm-logprobs",
        default="",
        help="Optional path to save exact vLLM base/LoRA turn logprobs during live-parity-gate for post-teardown pytorch-ref-parity.",
    )
    parser.add_argument(
        "--vllm-logprobs-json",
        default="",
        help="Saved vLLM logprobs JSON from --save-vllm-logprobs (required for --mode pytorch-ref-parity).",
    )
    parser.add_argument(
        "--lora-adapter",
        action="append",
        default=[],
        help="Repeatable LoRA parity adapter spec as label=/abs/path (e.g. shared_backbone=/p1 all_linear_moe=/p2).",
    )
    parser.add_argument(
        "--check-routed-experts",
        action="store_true",
        help="Verify R3 routed_experts summaries are returned by /prompt_logprobs.",
    )
    # Outputs
    parser.add_argument("--output-json", default="", help="Optional path to write JSON report.")
    parser.add_argument("--output-md", default="", help="Optional path to write Markdown report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.mode == "offline-audit":
        report = analyze_r5_results(
            Path(args.roofline_results),
            Path(args.r5_logprobs) if args.r5_logprobs else None,
            parity_fixture_path=Path(args.parity_fixture) if args.parity_fixture else None,
        )
        md = render_offline_audit_markdown(report)
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.output_md:
            Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_md).write_text(md, encoding="utf-8")
        print(md)
        return 0

    if args.mode == "pytorch-ref-parity":
        if not args.parity_fixture:
            parser.error("--parity-fixture is required for --mode pytorch-ref-parity")
        if not args.vllm_logprobs_json:
            parser.error("--vllm-logprobs-json is required for --mode pytorch-ref-parity")
        if not args.pytorch_model_path:
            parser.error("--pytorch-model-path is required for --mode pytorch-ref-parity")
        turns = load_parity_turns(Path(args.parity_fixture), max_turns=args.max_turns)
        saved_vllm = json.loads(Path(args.vllm_logprobs_json).read_text(encoding="utf-8"))
        vllm_base_turns = saved_vllm.get("base_turns") or {}
        vllm_lora_turns = saved_vllm.get("lora_turns") or {}
        lora_specs = parse_lora_adapter_specs(args.lora_adapter)
        pt_raw = run_pytorch_bf16_exact_token_reference(
            args.pytorch_model_path,
            turns,
            max_turns=args.pytorch_max_turns,
            lora_adapters=lora_specs or None,
        )
        out_rep: dict[str, Any] = {
            "schema_version": "stage7b_pytorch_ref_parity_v1",
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pytorch_model_path": args.pytorch_model_path,
            "vllm_logprobs_json": args.vllm_logprobs_json,
            "status": pt_raw["status"],
            "transformers_version": pt_raw["transformers_version"],
            "reason": pt_raw["reason"],
            "turns_scored": len(pt_raw.get("base_turns") or {}),
            "lora_gates": {},
        }
        overall_ok = False
        if pt_raw["status"] == "ok":
            pt_vs_vllm = compare_turn_logprob_maps(pt_raw["base_turns"], vllm_base_turns, tis_cap=args.tis_cap)
            gate_base = evaluate_live_parity_gate(
                pt_vs_vllm,
                max_mean_abs_diff=args.max_mean_abs_diff,
                max_tis_clipped_high_frac=args.max_tis_clipped_high_frac,
                min_token_id_match_rate=1.0,
            )
            out_rep["pytorch_bf16_vs_vllm_base"] = pt_vs_vllm
            out_rep["gate"] = gate_base
            overall_ok = bool(gate_base["passed"])
            for label, pt_ad in (pt_raw.get("lora_turns") or {}).items():
                if label in vllm_lora_turns:
                    cmp_ad = compare_turn_logprob_maps(pt_ad, vllm_lora_turns[label], tis_cap=args.tis_cap)
                    g_ad = evaluate_live_parity_gate(
                        cmp_ad,
                        max_mean_abs_diff=args.max_mean_abs_diff,
                        max_tis_clipped_high_frac=args.max_tis_clipped_high_frac,
                        min_token_id_match_rate=1.0,
                    )
                    out_rep["lora_gates"][label] = {"comparison": cmp_ad, "gate": g_ad}
                    overall_ok = overall_ok and bool(g_ad["passed"])
        out_rep["overall_status"] = "PASS" if overall_ok else "FAIL"
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(out_rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out_rep, indent=2))
        return 0 if overall_ok else 2

    # live-parity-gate mode
    if not args.endpoint:
        parser.error("--endpoint is required for --mode live-parity-gate")
    if not args.parity_fixture:
        parser.error("--parity-fixture is required for --mode live-parity-gate")

    token = args.token.strip()
    if not token and args.token_file:
        token = Path(args.token_file).read_text(encoding="utf-8").strip()

    lora_specs = parse_lora_adapter_specs(args.lora_adapter)
    report = asyncio.run(
        run_live_parity_gate(
            endpoint_url=args.endpoint,
            parity_fixture_path=Path(args.parity_fixture),
            token=token,
            max_turns=args.max_turns,
            tis_cap=args.tis_cap,
            max_mean_abs_diff=args.max_mean_abs_diff,
            max_tis_clipped_high_frac=args.max_tis_clipped_high_frac,
            pytorch_model_path=args.pytorch_model_path,
            pytorch_max_turns=args.pytorch_max_turns,
            lora_adapters=lora_specs,
            check_routed_experts=args.check_routed_experts,
            save_vllm_logprobs_path=Path(args.save_vllm_logprobs) if args.save_vllm_logprobs else None,
        )
    )
    md = render_live_parity_markdown(report)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(md, encoding="utf-8")
    print(md)
    return 0 if report["overall_status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
