import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from g1.contracts import BudgetLedger, ContractError


def reserve(ledger, job="job-1", amount=30):
    return ledger.reserve(job, "W7", "test-provider", "explicit-test-authorization", amount)


def test_settlement_replaces_reservation_without_double_counting(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    reserve(ledger)
    assert ledger.summary()["total_committed_usd"] == 130
    ledger.settle("job-1", 12.34, "receipt/test")
    summary = ledger.summary()
    assert summary["settled_actual_usd"] == 12.34
    assert summary["outstanding_reserved_usd"] == 0
    assert summary["total_committed_usd"] == 112.34
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 2


def test_cancelled_job_releases_reservation_and_cannot_be_reused(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    reserve(ledger)
    ledger.cancel("job-1")
    assert ledger.summary()["available_usd"] == 200
    with pytest.raises(ContractError):
        reserve(ledger)
    with pytest.raises(ContractError):
        ledger.settle("job-1", 10)
    with pytest.raises(ContractError):
        ledger.cancel("job-1")


@pytest.mark.parametrize("amount", [-1, float("nan"), float("inf"), True, "oops", 0, 200.000001])
def test_invalid_or_unfunded_reservation_rejected(tmp_path, amount):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError):
        reserve(ledger, amount=amount)
    assert ledger.summary()["settled_actual_usd"] == 0
    assert ledger.summary()["outstanding_reserved_usd"] == 0


def test_overrun_is_recorded_honestly_and_blocks_new_reservations(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    reserve(ledger, amount=200)
    ledger.settle("job-1", 210)
    assert ledger.summary()["within_cap"] is False
    assert ledger.summary()["available_usd"] == -10
    with pytest.raises(ContractError):
        reserve(ledger, job="job-2", amount=1)


def test_concurrent_reservations_cannot_oversubscribe(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    def run(i):
        try:
            reserve(ledger, f"job-{i}", 150)
            return True
        except ContractError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(run, range(2)))
    assert sorted(result) == [False, True]
    assert ledger.summary()["outstanding_reserved_usd"] == 150


def test_duplicate_settlement_and_modified_identity_in_disk_ledger_rejected(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger(path)
    event = reserve(ledger)
    corrupt = dict(event, event_id="bad", state="settled", actual_usd=5, owner="W4")
    with path.open("a") as output:
        output.write(json.dumps(corrupt) + "\n")
    with pytest.raises(ContractError, match="owner"):
        ledger.summary()


def test_decimal_totals_do_not_artificially_exceed_cap(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", cap_usd=0.3, protected_evaluation_usd=0)
    reserve(ledger, "one", 0.1)
    reserve(ledger, "two", 0.2)
    assert ledger.summary()["within_cap"]
    assert ledger.summary()["available_usd"] == 0
