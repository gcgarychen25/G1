#!/usr/bin/env python3
"""Compare Stage 10 2-Bit OSWorld-328 results against fixed Stage 9A BF16 & 4-Bit baselines."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any


def _mcnemar_exact_p(n01: int, n10: int) -> float:
    """Two-sided exact binomial McNemar p-value."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    prob = 0.0
    for i in range(k + 1):
        prob += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def _load_run(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_task = {row["task_id"]: row for row in data.get("per_task", [])}
    return {"raw": data, "by_task": by_task}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bf16-run",
        default="output/qwen4-moe-eval328/stage9a-3arm-official/arms/bf16_champion/run_0/run-summary.json",
    )
    ap.add_argument(
        "--w4-run",
        default="output/qwen4-moe-eval328/stage9a-3arm-official/arms/onpolicy_qad_w4a16/run_0/run-summary.json",
    )
    ap.add_argument(
        "--w2-run",
        default="output/qwen4-moe-eval328/stage10-w2a16-official/arms/onpolicy_qad_w2a16/run_0/run-summary.json",
    )
    ap.add_argument(
        "--out-json",
        default="output/qwen4-moe-stage10-w2a16/stage10-osworld328-comparison.json",
    )
    args = ap.parse_args()

    runs = {
        "bf16_champion": _load_run(Path(args.bf16_run)),
        "onpolicy_qad_w4a16": _load_run(Path(args.w4_run)),
        "onpolicy_qad_w2a16": _load_run(Path(args.w2_run)),
    }

    bf16_solves = int(runs["bf16_champion"]["raw"]["solves"])
    bf16_n = int(runs["bf16_champion"]["raw"]["n_tasks"])
    bf16_rate = bf16_solves / max(bf16_n, 1)

    def _pair_stats(ref_key: str, cand_key: str) -> dict[str, Any]:
        r_map = runs[ref_key]["by_task"]
        c_map = runs[cand_key]["by_task"]
        common = sorted(set(r_map) & set(c_map))
        n11 = n10 = n01 = n00 = 0
        for tid in common:
            rs = int(r_map[tid].get("solved", 0))
            cs = int(c_map[tid].get("solved", 0))
            if rs and cs:
                n11 += 1
            elif rs and not cs:
                n10 += 1
            elif not rs and cs:
                n01 += 1
            else:
                n00 += 1
        return {
            "common_tasks": len(common),
            "both_solved": n11,
            "ref_only": n10,
            "cand_only": n01,
            "both_failed": n00,
            "mcnemar_exact_p": round(_mcnemar_exact_p(n01, n10), 4),
        }

    # Per-domain breakdown
    domains = sorted({row["domain"] for row in runs["bf16_champion"]["raw"]["per_task"]})
    per_domain: dict[str, dict[str, Any]] = {}
    for dom in domains:
        drow: dict[str, Any] = {}
        for k in ("bf16_champion", "onpolicy_qad_w4a16", "onpolicy_qad_w2a16"):
            rows = [r for r in runs[k]["raw"]["per_task"] if r["domain"] == dom]
            sol = sum(int(r.get("solved", 0)) for r in rows)
            drow[k] = {"solves": sol, "total": len(rows), "pct": round(100.0 * sol / max(len(rows), 1), 1)}
        per_domain[dom] = drow

    summary: dict[str, Any] = {
        "schema_version": 1,
        "arms": {},
        "paired": {
            "w4_vs_bf16": _pair_stats("bf16_champion", "onpolicy_qad_w4a16"),
            "w2_vs_bf16": _pair_stats("bf16_champion", "onpolicy_qad_w2a16"),
            "w2_vs_w4": _pair_stats("onpolicy_qad_w4a16", "onpolicy_qad_w2a16"),
        },
        "per_domain": per_domain,
    }
    for k in ("bf16_champion", "onpolicy_qad_w4a16", "onpolicy_qad_w2a16"):
        raw = runs[k]["raw"]
        sol = int(raw["solves"])
        nt = int(raw["n_tasks"])
        rate = sol / max(nt, 1)
        summary["arms"][k] = {
            "solves": sol,
            "n_tasks": nt,
            "pass_at_1_pct": round(100.0 * rate, 2),
            "retention_vs_bf16_pct": round(100.0 * rate / max(bf16_rate, 1e-8), 2),
            "delta_pp_vs_bf16": round(100.0 * (rate - bf16_rate), 2),
            "parse_valid_pct": raw.get("parse_valid_pct"),
            "premature_done_of_failures_pct": raw.get("premature_done_of_failures_pct"),
            "loop_metrics": raw.get("loop_metrics"),
            "wall_seconds": raw.get("wall_seconds"),
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
