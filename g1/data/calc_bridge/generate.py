#!/usr/bin/env python3
"""Generate 96 balanced, zero-overlap LibreOffice Calc bridge tasks for Stage 5.

8 equal skill buckets (12 tasks each = 96 total):
  1. lookup_and_conditional_agg          (12): Multi-sheet VLOOKUP + SUMIF/SUMIFS/COUNTIFS/AVERAGEIF
  2. crosstab_and_pivot_summary          (12): 2D cross-tabs with row/col margins + stacked 2-zone PnLs
  3. transpose_insert_reorder            (12): Block transpose + insert column in middle + dedup/multikey sort
  4. text_split_date_and_time            (12): Multi-col text split + DATEDIF/days + TEXT() + HH:MM * 24
  5. number_format_and_merge             (12): Scoped-range number_format (8 codes) + banner merge/bold
  6. validation_and_conditional_highlight(12): Data->Validity->List + weekend/threshold/2-color highlights
  7. freeze_hide_and_sheets              (12): Freeze panes (A2/A3/B2) + hide rows + multi-sheet ops
  8. charts_and_exports                  (12): Bar & Line charts + CSV export + Fit-to-1-Page PDF export
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from g1.data.calc_bridge.buckets_a import (
    build_bucket1_lookup_and_agg,
    build_bucket2_crosstab,
    build_bucket3_structural,
    build_bucket4_text_date_time,
)
from g1.data.calc_bridge.buckets_b import (
    build_bucket5_numfmt_merge,
    build_bucket6_dv_and_highlight,
    build_bucket7_freeze_hide_sheets,
    build_bucket8_charts_exports,
)

EXPECTED_BUCKETS = (
    "lookup_and_conditional_agg",
    "crosstab_and_pivot_summary",
    "transpose_insert_reorder",
    "text_split_date_and_time",
    "number_format_and_merge",
    "validation_and_conditional_highlight",
    "freeze_hide_and_sheets",
    "charts_and_exports",
)


def generate_all_with_hooks() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    builders = (
        build_bucket1_lookup_and_agg,
        build_bucket2_crosstab,
        build_bucket3_structural,
        build_bucket4_text_date_time,
        build_bucket5_numfmt_merge,
        build_bucket6_dv_and_highlight,
        build_bucket7_freeze_hide_sheets,
        build_bucket8_charts_exports,
    )
    all_tasks: list[dict[str, Any]] = []
    all_hooks: dict[str, dict[str, str]] = {}
    for fn in builders:
        t_list, h_map = fn()
        all_tasks.extend(t_list)
        all_hooks.update(h_map)

    assert len(all_tasks) == 96, f"Expected 96 tasks, got {len(all_tasks)}"
    ids = [t["task_id"] for t in all_tasks]
    assert len(ids) == len(set(ids)), "Duplicate task_id detected!"
    assert set(ids) == set(all_hooks.keys()), "Missing verification hooks!"

    by_b = Counter(t["metadata"]["others"]["bridge_bucket"] for t in all_tasks)
    for b in EXPECTED_BUCKETS:
        assert by_b[b] == 12, f"Bucket {b} has {by_b[b]} tasks instead of 12!"
    return all_tasks, all_hooks


def generate_all() -> list[dict[str, Any]]:
    tasks, _ = generate_all_with_hooks()
    return tasks


def summarize_suite(tasks: list[dict[str, Any]], jsonl_sha256: str | None = None) -> dict[str, Any]:
    by_bucket = Counter(t["metadata"]["others"]["bridge_bucket"] for t in tasks)
    by_subskill = Counter(t["metadata"]["others"]["bridge_subskill"] for t in tasks)
    by_tier = Counter(t["metadata"]["others"]["bridge_tier"] for t in tasks)
    by_layout = Counter(t["metadata"]["others"]["layout_kind"] for t in tasks)
    by_open = Counter(t["metadata"]["others"]["open_mode"] for t in tasks)
    by_func = Counter(str(t["metadata"]["evaluator"]["func"]) for t in tasks)
    rows = [int(t["metadata"]["others"]["row_count"]) for t in tasks]
    return {
        "n_tasks": len(tasks),
        "jsonl_sha256": jsonl_sha256,
        "by_bucket": dict(by_bucket),
        "by_subskill": dict(by_subskill),
        "by_tier": dict(by_tier),
        "by_layout_kind": dict(by_layout),
        "by_open_mode": dict(by_open),
        "by_eval_func": dict(by_func),
        "row_count_distribution": {
            "min": min(rows),
            "median": sorted(rows)[len(rows) // 2],
            "max": max(rows),
            "long_tables_ge_24_rows": sum(1 for r in rows if r >= 24),
            "non_a1_layouts": sum(1 for t in tasks if t["metadata"]["others"]["layout_kind"] != "A1"),
            "region_guard_instructions": sum(
                1
                for t in tasks
                if any(
                    kw in t["instruction"].lower()
                    for kw in ("untouched", "uncolored", "unformatted", "outside", "unchanged")
                )
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 96 balanced Calc bridge tasks")
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=Path("output/stage5-calc-luffy/calc_bridge/g1_calc_bridge_96.jsonl"),
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=Path("output/stage5-calc-luffy/calc_bridge/g1_calc_bridge_96_summary.json"),
    )
    args = parser.parse_args()

    tasks = generate_all()
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for row in tasks:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(args.out_jsonl.read_bytes()).hexdigest()
    summary = summarize_suite(tasks, jsonl_sha256=digest)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
