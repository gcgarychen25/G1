import pytest

from g1.contracts import ContractError
from g1.evaluation import compare_runs, index_attempts, summarize_run


def test_task_macro_repeats_missing_and_zero_baseline(make_attempt):
    baseline = [make_attempt("a", False, repeat=0), make_attempt("a", False, repeat=1),
                make_attempt("b", False, repeat=0), make_attempt("b", False, repeat=1)]
    candidate = [make_attempt("a", True, "candidate", repeat=0),
                 make_attempt("a", True, "candidate", repeat=1),
                 make_attempt("b", True, "candidate", repeat=0)]
    r = compare_runs(["a", "b"], baseline, candidate, repeat_count=2, resamples=100)
    assert r["baseline"]["rate"] == 0
    assert r["candidate"]["rate"] == 0.75
    assert r["ratio"] is None
    assert r["difference_pp"] == 75
    assert r["wins"] == 2
    assert r["status"] == "PARTIAL"
    assert r["paired_valid_coverage"] == 0.5
    assert r["candidate"]["status_counts"]["missing"] == 1


def test_successful_retry_resolves_failure_and_retains_cost_records(make_attempt):
    rows = [make_attempt(success=None, status="environment_error"), make_attempt(retry=1)]
    summary = summarize_run(["t1"], rows)
    assert summary["rate"] == 1
    assert summary["recorded_attempts_including_retries"] == 2
    assert summary["complete"]


def test_unresolved_errors_are_noncompletions_and_sensitivity_excludes(make_attempt):
    base = [make_attempt("a"), make_attempt("b", None, status="infrastructure_error")]
    cand = [make_attempt("a", False, "candidate", status="model_failure"), make_attempt("b", True, "candidate")]
    r = compare_runs(["a", "b"], base, cand, resamples=100)
    assert r["baseline"]["rate"] == r["candidate"]["rate"] == 0.5
    assert r["difference_pp"] == 0
    assert r["paired_valid_sensitivity"]["difference_pp"] == -100
    assert r["paired_valid_coverage"] == 0.5
    assert r["status"] == "PARTIAL"


def test_model_failure_is_valid_and_never_retried(make_attempt):
    failure = make_attempt(success=False, status="model_failure", reward=None)
    assert summarize_run(["t1"], [failure])["valid_task_coverage"] == 1
    with pytest.raises(ContractError, match="retry requires"):
        index_attempts([failure, make_attempt(retry=1)], ["t1"])


@pytest.mark.parametrize("variant", ["duplicate_id", "duplicate_primary", "missing_primary", "seed", "extra_retry", "unscheduled"])
def test_invalid_attempts_rejected(make_attempt, variant):
    primary = make_attempt(success=None, status="environment_error")
    retry = make_attempt(retry=1)
    if variant == "duplicate_id":
        retry["attempt_id"] = primary["attempt_id"]
    elif variant == "duplicate_primary":
        retry["retry_index"] = 0
    elif variant == "missing_primary":
        primary = make_attempt("other")
    elif variant == "seed":
        retry["seed"] += 1
    elif variant == "extra_retry":
        retry["retry_index"] = 2
    elif variant == "unscheduled":
        retry["task_id"] = "unknown"
    with pytest.raises(ContractError):
        index_attempts([primary, retry], ["t1", "other"])


def test_bootstrap_is_paired_deterministic_and_order_invariant(make_attempt):
    base = [make_attempt("a", False), make_attempt("b", True)]
    cand = [make_attempt("a", True, "candidate"), make_attempt("b", False, "candidate")]
    r1 = compare_runs(["a", "b"], base, cand, resamples=1000)
    r2 = compare_runs(["b", "a"], reversed(base), reversed(cand), resamples=1000)
    assert r1["paired_bootstrap"] == r2["paired_bootstrap"]
    assert r1["paired_bootstrap"]["interval_pp"] == [-100.0, 100.0]
    assert (r1["wins"], r1["losses"]) == (1, 1)


def test_empty_or_duplicate_schedule_rejected():
    for ids in ([], ["a", "a"]):
        with pytest.raises(ContractError):
            summarize_run(ids, [])
