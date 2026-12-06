"""Unit tests for the 96-task Stage 5 LibreOffice Calc bridge generator."""
from __future__ import annotations

from collections import Counter
import json

from g1.data.calc_bridge.generate import EXPECTED_BUCKETS, generate_all, generate_all_with_hooks, summarize_suite


def test_calc_bridge_96_deterministic_and_balanced() -> None:
    tasks_a, hooks_a = generate_all_with_hooks()
    tasks_b = generate_all()

    assert len(tasks_a) == 96
    assert json.dumps(tasks_a, sort_keys=True) == json.dumps(tasks_b, sort_keys=True)
    assert len(hooks_a) == 96

    buckets = Counter(t["metadata"]["others"]["bridge_bucket"] for t in tasks_a)
    for bucket in EXPECTED_BUCKETS:
        assert buckets[bucket] == 12

    summary = summarize_suite(tasks_a)
    assert summary["row_count_distribution"]["non_a1_layouts"] >= 40
    assert summary["row_count_distribution"]["long_tables_ge_24_rows"] >= 50
    assert len(summary["by_subskill"]) >= 45
    assert len(summary["by_eval_func"]) == 6


def test_calc_bridge_osworld_contract_fields() -> None:
    tasks = generate_all()
    seen_ids: set[str] = set()
    for row in tasks:
        tid = row["task_id"]
        assert tid.startswith("g1_calc_bridge_")
        assert tid not in seen_ids
        seen_ids.add(tid)

        meta = row["metadata"]
        others = meta["others"]
        assert others["domain"] == "libreoffice_calc"
        assert others["oracle_after_postconfig"] is True
        assert len(others["oracle_actions"]) == 1
        assert "oracle_sim" not in others
        assert "formula_sim_py" not in json.dumps(row)

        ev = meta["evaluator"]
        assert "func" in ev
        assert "result" in ev
        assert "expected" in ev
        assert isinstance(ev.get("postconfig"), list) and len(ev["postconfig"]) > 0
