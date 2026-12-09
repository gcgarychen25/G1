#!/usr/bin/env python3
"""Compare Stage 8 4-Bit W4A16 arms vs BF16 Champion on held-out 1920x1080 OSWorld states.

Inputs:
  --reference-jsonl / --reference-audit   (BF16 Stage 7 Champion greedy rollouts)
  --candidate name=jsonl[:audit]          (repeatable: ptq_w4a16, static_qad_w4a16, onpolicy_qad_w4a16)
  --out-json                              (structured comparison JSON)

Computes per-arm and per-domain:
  - <think> repetition-loop collapse rate (%) and closed </think> rate (%)
  - Valid <tool_call><function=computer_use> parse rate (%)
  - Action-type agreement vs BF16 Champion (%)
  - Exact normalized tool-call agreement vs BF16 Champion (%)
  - Coordinate grounding L2 accuracy vs BF16 Champion (median px, within-25 / within-50 normalized units)
  - Mean <think> length and aggregate decode tok/s
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=computer_use>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)


def parse_computer_use_call(text: str) -> dict[str, Any] | None:
    """Parse the first <tool_call><function=computer_use>...</function></tool_call> block."""
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    body = m.group(1)
    params: dict[str, str] = {}
    for pm in _PARAM_RE.finditer(body):
        params[pm.group(1).strip()] = pm.group(2).strip()
    if "action" not in params:
        return None
    return params


def parse_coordinate(raw: str | None) -> tuple[float, float] | None:
    if not raw:
        return None
    try:
        val = json.loads(raw)
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return (float(val[0]), float(val[1]))
    except Exception:
        pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", raw)
    if len(nums) == 2:
        return (float(nums[0]), float(nums[1]))
    return None


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = str(row.get("turn_id") or "")
            if tid:
                rows[tid] = row
    return rows


def evaluate_model(
    name: str,
    rows: dict[str, dict[str, Any]],
    ref_rows: dict[str, dict[str, Any]],
    audit_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    common_ids = sorted(set(rows.keys()) & set(ref_rows.keys()))
    n = max(len(common_ids), 1)

    loop_cnt = 0
    closed_think_cnt = 0
    valid_tool_cnt = 0
    action_match_cnt = 0
    exact_call_match_cnt = 0
    ref_valid_cnt = 0
    coord_l2s: list[float] = []
    coord_within_25 = 0
    coord_within_50 = 0
    out_lens: list[int] = []

    dom_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "turns": 0,
            "loop_collapse": 0,
            "valid_tool": 0,
            "action_match": 0,
            "exact_match": 0,
        }
    )

    for tid in common_ids:
        row = rows[tid]
        ref = ref_rows[tid]
        dom = str(row.get("domain") or ref.get("domain") or "unknown")
        ds = dom_stats[dom]
        ds["turns"] += 1

        is_loop = bool(row.get("is_loop_collapse", False))
        has_close = bool(row.get("has_close_think", False))
        out_lens.append(len(row.get("output_token_ids") or []))

        cand_call = parse_computer_use_call(str(row.get("response_text") or ""))
        ref_call = parse_computer_use_call(str(ref.get("response_text") or ""))

        if is_loop:
            loop_cnt += 1
            ds["loop_collapse"] += 1
        if has_close:
            closed_think_cnt += 1
        if cand_call is not None:
            valid_tool_cnt += 1
            ds["valid_tool"] += 1
        if ref_call is not None:
            ref_valid_cnt += 1
            if cand_call is not None:
                if cand_call.get("action") == ref_call.get("action"):
                    action_match_cnt += 1
                    ds["action_match"] += 1
                if cand_call == ref_call:
                    exact_call_match_cnt += 1
                    ds["exact_match"] += 1
                c_xy = parse_coordinate(cand_call.get("coordinate"))
                r_xy = parse_coordinate(ref_call.get("coordinate"))
                if c_xy is not None and r_xy is not None and cand_call.get("action") == ref_call.get("action"):
                    dist = math.hypot(c_xy[0] - r_xy[0], c_xy[1] - r_xy[1])
                    coord_l2s.append(dist)
                    if dist <= 25.0:
                        coord_within_25 += 1
                    if dist <= 50.0:
                        coord_within_50 += 1

    ref_denom = max(ref_valid_cnt, 1)
    coord_denom = max(len(coord_l2s), 1)
    res: dict[str, Any] = {
        "name": name,
        "num_turns": len(common_ids),
        "loop_collapse_count": loop_cnt,
        "loop_collapse_rate_pct": round(100.0 * loop_cnt / n, 2),
        "closed_think_rate_pct": round(100.0 * closed_think_cnt / n, 2),
        "valid_tool_call_count": valid_tool_cnt,
        "valid_tool_call_rate_pct": round(100.0 * valid_tool_cnt / n, 2),
        "action_match_vs_bf16_count": action_match_cnt,
        "action_match_vs_bf16_pct": round(100.0 * action_match_cnt / ref_denom, 2),
        "exact_call_match_vs_bf16_count": exact_call_match_cnt,
        "exact_call_match_vs_bf16_pct": round(100.0 * exact_call_match_cnt / ref_denom, 2),
        "coord_pairs_evaluated": len(coord_l2s),
        "coord_median_l2": round(statistics.median(coord_l2s), 2) if coord_l2s else None,
        "coord_mean_l2": round(sum(coord_l2s) / len(coord_l2s), 2) if coord_l2s else None,
        "coord_within_25_pct": round(100.0 * coord_within_25 / coord_denom, 2) if coord_l2s else None,
        "coord_within_50_pct": round(100.0 * coord_within_50 / coord_denom, 2) if coord_l2s else None,
        "mean_output_tokens": round(sum(out_lens) / n, 2),
        "per_domain": {k: dict(v) for k, v in sorted(dom_stats.items())},
    }
    if audit_meta:
        res["aggregate_tok_per_s"] = audit_meta.get("aggregate_tok_per_s")
        res["mean_think_tokens"] = audit_meta.get("mean_think_tokens")
        res["boot_seconds"] = audit_meta.get("boot_seconds")
        res["gen_seconds"] = audit_meta.get("gen_seconds")
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare Stage 8 held-out 128-turn audits against BF16 Champion")
    p.add_argument("--reference-name", default="bf16_champion")
    p.add_argument("--reference-jsonl", required=True)
    p.add_argument("--reference-audit", default="")
    p.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="Spec: name=jsonl_path or name=jsonl_path:audit_json_path",
    )
    p.add_argument("--out-json", required=True)
    args = p.parse_args(argv)

    ref_rows = _load_jsonl(Path(args.reference_jsonl))
    ref_audit = json.loads(Path(args.reference_audit).read_text()) if args.reference_audit else None

    models: list[dict[str, Any]] = [
        evaluate_model(args.reference_name, ref_rows, ref_rows, ref_audit)
    ]
    for spec in args.candidate:
        name, rest = spec.split("=", 1)
        if ":" in rest:
            jpath_s, apath_s = rest.split(":", 1)
            ameta = json.loads(Path(apath_s).read_text()) if Path(apath_s).is_file() else None
        else:
            jpath_s = rest
            ameta = None
        crows = _load_jsonl(Path(jpath_s))
        models.append(evaluate_model(name, crows, ref_rows, ameta))

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "reference": args.reference_name, "models": models}
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        "| Model | Turns | Loop Collapse | Closed `</think>` | Valid `<tool_call>` | Action Match vs BF16 | Exact Match vs BF16 | Coord <=25u | Median L2 | tok/s |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        c25 = f"{m['coord_within_25_pct']:.1f}%" if m["coord_within_25_pct"] is not None else "n/a"
        med = f"{m['coord_median_l2']:.1f}" if m["coord_median_l2"] is not None else "n/a"
        tps = f"{m['aggregate_tok_per_s']:.1f}" if m.get("aggregate_tok_per_s") is not None else "n/a"
        print(
            f"| {m['name']} | {m['num_turns']} | {m['loop_collapse_count']} ({m['loop_collapse_rate_pct']:.2f}%) | "
            f"{m['closed_think_rate_pct']:.2f}% | {m['valid_tool_call_rate_pct']:.2f}% | "
            f"{m['action_match_vs_bf16_pct']:.2f}% | {m['exact_call_match_vs_bf16_pct']:.2f}% | "
            f"{c25} | {med} | {tps} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
