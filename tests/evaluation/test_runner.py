import json

import pytest

from g1.contracts import read_jsonl
from g1.evaluation import run_evaluation


def test_runner_retries_only_operational_and_records_all(tmp_path, make_task, make_attempt):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(make_task("a", "dev")) + "\n" + json.dumps(make_task("b", "dev")) + "\n")
    calls = []
    def runtime(task, config, output_dir, run_id, attempt_id, seed):
        calls.append(attempt_id)
        retry = attempt_id.endswith("try1")
        status = "completed" if retry else "environment_error" if task["task_id"] == "a" else "model_failure"
        success = True if status == "completed" else None if status == "environment_error" else False
        return make_attempt(task["task_id"], success, run_id, status=status, attempt_id=attempt_id, seed=seed)
    result = run_evaluation(tasks_path=path, runtime={"model": {}}, protocol={"evaluation_seed": 7},
                            output_root=tmp_path / "results", run_id="fixture", task_runner=runtime)
    assert calls == ["a.r0.try0", "a.r0.try1", "b.r0.try0"]
    attempts = read_jsonl(tmp_path / "results/fixture/attempts.jsonl", "attempt")
    assert len(attempts) == 3
    assert result["summary"]["rate"] == 0.5
    assert result["run"]["status"] == "PASS"  # execution, not benchmark capability
    with pytest.raises(FileExistsError):
        run_evaluation(tasks_path=path, runtime={"model": {}}, protocol={}, output_root=tmp_path / "results",
                       run_id="fixture", task_runner=runtime)


def test_interrupted_run_persists_partial_summary_with_missing_denominator(tmp_path, make_task):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(make_task("a", "dev")) + "\n")
    def runtime(*args):
        raise RuntimeError("do not retain arbitrary upstream exception text")
    with pytest.raises(RuntimeError):
        run_evaluation(tasks_path=path, runtime={"model": {}}, protocol={}, output_root=tmp_path,
                       run_id="interrupted", task_runner=runtime)
    run = json.loads((tmp_path / "interrupted/run.json").read_text())
    summary = json.loads((tmp_path / "interrupted/summary.json").read_text())
    error = json.loads((tmp_path / "interrupted/runner_error.json").read_text())
    assert run["status"] == "PARTIAL"
    assert summary["scheduled_tasks"] == 1
    assert summary["rate"] == 0
    assert summary["status_counts"] == {"missing": 1}
    assert error == {"error_type": "RuntimeError"}
