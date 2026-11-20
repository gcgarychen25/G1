"""Append-only monetary reservations. Only the coordinator mutates this ledger."""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .core import ContractError, canonical_json, read_jsonl, validate_record


def _money(value) -> Decimal:
    if isinstance(value, bool):
        raise ContractError("Money must be a finite nonnegative amount")
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ContractError("Money must be a finite nonnegative amount") from None
    if not amount.is_finite() or amount < 0:
        raise ContractError("Money must be a finite nonnegative amount")
    try:
        quantized = amount.quantize(Decimal("0.000001"))
    except InvalidOperation:
        raise ContractError("Money is outside the supported numeric range") from None
    if amount != quantized:
        raise ContractError("Money supports at most six decimal places")
    return amount


class BudgetLedger:
    """Single-file, append-only lifecycle with serialized read/check/write.

    This records authorization references, not authorization itself. Reserving
    money never starts a job. Settled actual costs are recorded even if a job
    overran; the summary exposes the breach and rejects subsequent spending.
    Changing the protected reserve requires an explicit W7 decision and must
    use the same value in all calls. It is not auto-released for evaluation.
    """

    def __init__(self, path, cap_usd=300, protected_evaluation_usd=100):
        self.path = Path(path)
        self.cap = _money(cap_usd)
        self.protected = _money(protected_evaluation_usd)
        if self.protected > self.cap:
            raise ContractError("Protected evaluation reserve exceeds spending cap")

    @contextmanager
    def _locked(self):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as target:
            fcntl.flock(target.fileno(), fcntl.LOCK_EX)
            try:
                yield target
            finally:
                fcntl.flock(target.fileno(), fcntl.LOCK_UN)

    def _events(self):
        if not self.path.exists():
            return []
        events = read_jsonl(self.path, "budget")
        jobs = {}
        for event in events:
            job_id = event["job_id"]
            previous = jobs.get(job_id)
            if event["state"] == "reserved":
                if previous is not None:
                    raise ContractError("Job has duplicate reservation")
            elif previous is None or previous["state"] != "reserved":
                raise ContractError("Budget transition must follow one open reservation")
            else:
                for key in ("owner", "provider", "authorization_ref", "reserved_usd"):
                    if event[key] != previous[key]:
                        raise ContractError(f"Budget transition changed reservation {key}")
            jobs[job_id] = event
        return events

    def _summary(self, events):
        latest = {event["job_id"]: event for event in events}
        actual = sum((_money(e["actual_usd"]) for e in latest.values() if e["state"] == "settled"), Decimal(0))
        reserved = sum((_money(e["reserved_usd"]) for e in latest.values() if e["state"] == "reserved"), Decimal(0))
        committed = actual + reserved + self.protected
        return {
            "schema_version": 1,
            "cap_usd": float(self.cap),
            "settled_actual_usd": float(actual),
            "outstanding_reserved_usd": float(reserved),
            "protected_evaluation_usd": float(self.protected),
            "total_committed_usd": float(committed),
            "available_usd": float(self.cap - committed),
            "within_cap": committed <= self.cap,
            "jobs": {job_id: event["state"] for job_id, event in latest.items()},
        }

    def summary(self):
        # A shared lock is unnecessary for an absent ledger. Reading an existing
        # ledger under an exclusive lock avoids seeing a concurrent partial line.
        if not self.path.exists():
            return self._summary([])
        with self._locked():
            return self._summary(self._events())

    def _append(self, target, event):
        validate_record("budget", event)
        target.seek(0, os.SEEK_END)
        if target.tell():
            target.seek(target.tell() - 1)
            if target.read(1) != "\n":
                raise ContractError("Ledger lacks trailing newline; repair explicitly before append")
            target.seek(0, os.SEEK_END)
        target.write(canonical_json(event) + "\n")
        target.flush()
        os.fsync(target.fileno())

    def reserve(self, job_id, owner, provider, authorization_ref, reserved_usd, *, event_id=None, timestamp=None):
        amount = _money(reserved_usd)
        if amount == 0 and provider != "nersc":
            raise ContractError("Reservation must be positive for paid compute")
        event = {
            "event_id": event_id or str(uuid.uuid4()), "job_id": job_id,
            "owner": owner, "provider": provider, "authorization_ref": authorization_ref,
            "state": "reserved", "reserved_usd": float(amount), "actual_usd": None,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(), "receipt_uri": None,
        }
        validate_record("budget", event)
        with self._locked() as target:
            events = self._events()
            if any(e["job_id"] == job_id for e in events):
                raise ContractError("Job ID already exists; use a new ID")
            if any(e["event_id"] == event["event_id"] for e in events):
                raise ContractError("Event ID already exists")
            summary = self._summary(events)
            if amount > _money(max(summary["available_usd"], 0)) or not summary["within_cap"]:
                raise ContractError("Reservation exceeds available budget after protected evaluation reserve")
            self._append(target, event)
        return event

    def _close(self, job_id, state, actual_usd=None, receipt_uri=None, *, event_id=None, timestamp=None):
        actual = None if state == "cancelled" else float(_money(actual_usd))
        with self._locked() as target:
            events = self._events()
            previous = next((e for e in reversed(events) if e["job_id"] == job_id), None)
            if previous is None or previous["state"] != "reserved":
                raise ContractError("Job has no outstanding reservation")
            event = dict(previous, event_id=event_id or str(uuid.uuid4()), state=state,
                         actual_usd=actual, receipt_uri=receipt_uri,
                         timestamp=timestamp or datetime.now(timezone.utc).isoformat())
            if any(e["event_id"] == event["event_id"] for e in events):
                raise ContractError("Event ID already exists")
            self._append(target, event)
        return event

    def settle(self, job_id, actual_usd, receipt_uri=None, **kwargs):
        return self._close(job_id, "settled", actual_usd, receipt_uri, **kwargs)

    def cancel(self, job_id, **kwargs):
        return self._close(job_id, "cancelled", **kwargs)
