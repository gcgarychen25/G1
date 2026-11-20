"""Task inventories and conservative, transitive lineage separation."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from g1.contracts import ContractError, hash_file, validate_record

OSWORLD_REVISION = "044bc33901cb893808e3f91ebc9a17ed8e54b44c"
OSWORLD_SOURCE = "https://github.com/xlang-ai/OSWorld"


def validate_splits(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Reject duplicate IDs or connected lineage spanning splits; report quarantine.

    Parent IDs are task identifiers even when that parent is absent from this
    manifest. Family names live in a separate namespace. Unknown lineage is
    never interpreted as an independently authored task.
    """
    records = list(records)
    ids: set[str] = set()
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    quarantined = []
    for row in records:
        validate_record("task", row)
        tid = row["task_id"]
        if tid in ids:
            raise ContractError(f"duplicate task_id: {tid}")
        ids.add(tid)
        node = "task:" + tid
        find(node)
        if row.get("family_id") is not None:
            union(node, "family:" + row["family_id"])
        for ancestor in row.get("parent_ids") or []:
            union(node, "task:" + ancestor)
        if row.get("family_id") is None or row.get("parent_ids") is None:
            quarantined.append(tid)
            if not row.get("exclusion_reason"):
                raise ContractError(f"unknown lineage must have exclusion_reason: {tid}")
    components: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        components[find("task:" + row["task_id"])].append(row)
    for group in components.values():
        if len({row["split"] for row in group}) > 1:
            raise ContractError("cross-split lineage: " + ", ".join(sorted(row["task_id"] for row in group)))
    return {"task_count": len(records), "quarantined_ids": sorted(quarantined),
            "eligible_count": sum(not r.get("exclusion_reason") for r in records)}


def eligible_tasks(records: Iterable[dict[str, Any]], split: str | None = None) -> list[dict[str, Any]]:
    rows = list(records)
    validate_splits(rows)
    return sorted((r for r in rows if not r.get("exclusion_reason")
                   and (split is None or r["split"] == split)), key=lambda r: r["task_id"])


def select_stratified_tasks(records: Iterable[dict[str, Any]], count: int = 50,
                            seed: int = 20261025, split: str = "final") -> list[dict[str, Any]]:
    """Proportional largest-remainder allocation; hash ordering avoids RNG drift.

    Every application receives at least one task when count >= applications.
    Selection reads metadata only and is invariant to input ordering.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ContractError("count must be a positive integer")
    rows = eligible_tasks(records, split)
    if count > len(rows):
        raise ContractError(f"requested {count} tasks but only {len(rows)} eligible {split} tasks")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["application"]].append(row)
    apps = sorted(groups)
    if count < len(apps):
        raise ContractError("application-stratified selection needs at least one task per application")
    quotas = {a: 1 for a in apps}
    remaining = count - len(apps)
    capacity = {a: len(groups[a]) - 1 for a in apps}
    total = sum(capacity.values())
    if total:
        for a in apps:
            quotas[a] += remaining * capacity[a] // total
        left = count - sum(quotas.values())
        order = sorted(apps, key=lambda a: (-(remaining * capacity[a] % total), a))
        for a in order[:left]:
            quotas[a] += 1
    def rank(row: dict[str, Any]) -> str:
        return hashlib.sha256(f"g1-subset-v1\0{seed}\0{row['task_id']}".encode()).hexdigest()
    selected = [row for a in apps for row in sorted(groups[a], key=rank)[:quotas[a]]]
    return sorted(selected, key=lambda r: (r["application"], r["task_id"]))


def import_osworld(checkout: str | Path, lineage: dict[str, Any] | None = None,
                   revision: str = OSWORLD_REVISION) -> list[dict[str, Any]]:
    """Import exact task bytes from a locally pinned official checkout.

    The caller must verify checkout revision; raw task hashes subsequently guard
    against edits. A human-reviewed lineage mapping may specify split/family/
    parents. Absent mappings remain final-reserved and quarantined.
    """
    root = Path(checkout)
    index = json.loads((root / "evaluation_examples/test_all.json").read_text())
    lineage = lineage or {}
    rows = []
    for application, task_ids in sorted(index.items()):
        for task_id in sorted(task_ids):
            relative = f"evaluation_examples/examples/{application}/{task_id}.json"
            path = root / relative
            task = json.loads(path.read_text())
            if task.get("id") != task_id:
                raise ContractError(f"task id mismatch: {relative}")
            reviewed = lineage.get(task_id, {})
            known = (isinstance(reviewed.get("family_id"), str)
                     and isinstance(reviewed.get("parent_ids"), list)
                     and bool(reviewed.get("review_evidence")))
            rows.append({"task_id": task_id, "source": OSWORLD_SOURCE,
                         "source_revision": revision, "split": reviewed.get("split", "final"),
                         "application": application,
                         "family_id": reviewed.get("family_id") if known else None,
                         "parent_ids": reviewed.get("parent_ids") if known else None,
                         "task_hash": hash_file(path),
                         "exclusion_reason": reviewed.get("exclusion_reason") if known else "lineage_not_reviewed",
                         "task_path": relative, "instruction": task.get("instruction"),
                         "lineage_review_evidence": reviewed.get("review_evidence")})
    validate_splits(rows)
    return rows
