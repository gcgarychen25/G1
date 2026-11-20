import pytest


@pytest.fixture
def make_task():
    def make(task_id="t1", split="final", application="app", **changes):
        return {"task_id": task_id, "source": "fixture", "source_revision": "a" * 40,
                "split": split, "application": application, "family_id": "family-" + task_id,
                "parent_ids": [], "task_hash": "b" * 64, "exclusion_reason": None, **changes}
    return make


@pytest.fixture
def make_attempt():
    def make(task_id="t1", success=True, run_id="baseline", repeat=0, retry=0, **changes):
        status = changes.pop("status", "completed")
        return {"run_id": run_id, "task_id": task_id,
                "attempt_id": f"{task_id}.r{repeat}.try{retry}", "seed": 7 + repeat,
                "status": status, "success": success,
                "reward": int(success) if success is not None else None,
                "steps": 2, "input_tokens": None, "output_tokens": None,
                "wall_seconds": 2.0, "trace_uri": "fixture://trace",
                "error_type": None if status == "completed" else "fixture_error",
                "repeat_index": repeat, "retry_index": retry, **changes}
    return make
