import json

import pytest

from g1.contracts import ContractError
from g1.evaluation import run_evaluation
from scripts.compare import compare_directories


def test_regenerated_report_and_control_mismatch(tmp_path, make_task, make_attempt):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(make_task("a", "dev")) + "\n")
    proto = {"benchmark": "fixture-only", "benchmark_revision": "a" * 40,
             "bootstrap_seed": 7, "bootstrap_resamples": 100}
    for run_id, outcome in (("baseline", False), ("candidate", True)):
        def runner(task, config, output_dir, rid, aid, seed):
            return make_attempt(task["task_id"], outcome, rid, attempt_id=aid, seed=seed)
        run_evaluation(tasks_path=tasks, runtime={"model": {}}, protocol=proto,
                       output_root=tmp_path, run_id=run_id, task_runner=runner)
    report = compare_directories(tmp_path / "baseline", tmp_path / "candidate")
    assert report["difference_pp"] == 100
    assert report["ratio"] is None
    assert report["provenance"]["benchmark"] == "fixture-only"
    (tmp_path / "candidate/runtime.json").write_text('{"model":{},"changed_control":true}')
    with pytest.raises(ContractError, match="controls differ"):
        compare_directories(tmp_path / "baseline", tmp_path / "candidate")
