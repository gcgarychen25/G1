"""Version 1 contracts for manifests and run evidence.

Hashes are lowercase SHA256 hex. Config hashes cover canonical, secret-free
JSON values, not input whitespace. Artifact file hashes cover exact bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

SCHEMA_VERSION = 1


class ContractError(ValueError):
    """An input violates a shared experiment contract."""


_SECRET_KEYS = {
    "apikey", "accesstoken", "refreshtoken", "authtoken", "bearertoken",
    "password", "passwd", "secret", "clientsecret", "privatekey", "authorization",
    "awsaccesskeyid", "awssecretaccesskey", "aws session token".replace(" ", ""),
}


def _secret_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    if normalized.endswith(("env", "envvar", "ref", "reference")):
        return False
    return normalized in _SECRET_KEYS or normalized.endswith(("apikey", "password", "privatekey", "clientsecret"))


def ensure_secret_free(value, path: str = "$") -> None:
    """Reject literal credential fields without echoing their contents.

    This is a structural guard, not a general credential detector. The caller
    must also avoid storing credentials inside arbitrary model output/text.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"{path}: object keys must be strings")
            if _secret_key(key):
                raise ContractError(f"{path}: credential-valued key is forbidden; use an environment reference")
            ensure_secret_free(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            ensure_secret_free(item, f"{path}[{index}]")
    elif isinstance(value, str) and "://" in value:
        try:
            parsed = urlsplit(value)
            if parsed.username is not None or parsed.password is not None:
                raise ContractError(f"{path}: credential-bearing URI is forbidden")
            if any(_secret_key(k) or k.lower() in {"token", "key", "signature", "x-amz-signature", "x-amz-credential", "x-amz-security-token"} for k, _ in parse_qsl(parsed.query)):
                raise ContractError(f"{path}: credential-bearing URI query is forbidden")
        except ValueError as exc:
            if isinstance(exc, ContractError):
                raise
            raise ContractError(f"{path}: malformed URI") from None


def canonical_json(value) -> str:
    """Stable UTF-8 JSON representation; reject NaN and non-JSON values."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError("Value is not finite JSON data") from exc


def hash_config(config: Mapping) -> str:
    if not isinstance(config, Mapping):
        raise ContractError("Configuration must be an object")
    ensure_secret_free(config)
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("Duplicate JSON object key")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ContractError("Non-finite JSON number")


def parse_json(text: str):
    try:
        return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except json.JSONDecodeError as exc:
        raise ContractError(f"Invalid JSON at line {exc.lineno}, column {exc.colno}") from None


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if path.suffix.lower() == ".json":
        config = parse_json(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib
        try:
            with path.open("rb") as source:
                config = tomllib.load(source)
        except tomllib.TOMLDecodeError:
            raise ContractError("Invalid TOML configuration") from None
    else:
        raise ContractError("Configuration must be .json or .toml")
    hash_config(config)
    return config


_FIELDS = {
    "task": "task_id source source_revision split application family_id parent_ids task_hash exclusion_reason".split(),
    "train": "sample_id source_uri source_revision license teacher_id task_id family_id parent_ids trace_uri trace_hash image_uris verification_status reward exclusion_reason".split(),
    "run": "schema_version run_id kind status code_revision model_revision checkpoint_uri checkpoint_hash data_manifest_hash protocol_hash config_hash seed started_at ended_at artifact_uris".split(),
    "attempt": "run_id task_id attempt_id seed status reward success steps input_tokens output_tokens wall_seconds trace_uri error_type".split(),
    "training": "step loss learning_rate supervised_tokens elapsed_seconds peak_gpu_memory_bytes".split(),
    "budget": "event_id job_id owner provider authorization_ref state reserved_usd actual_usd timestamp receipt_uri".split(),
}
_ALIASES = {"tasks": "task", "sample": "train", "samples": "train", "attempts": "attempt", "ledger": "budget"}
_NULLABLE_TEXT = {
    "task": {"source_revision", "family_id", "task_hash", "exclusion_reason"},
    "train": {"source_revision", "license", "teacher_id", "task_id", "family_id", "trace_uri", "trace_hash", "exclusion_reason"},
    "run": {"code_revision", "model_revision", "checkpoint_uri", "checkpoint_hash", "data_manifest_hash", "protocol_hash", "config_hash", "started_at", "ended_at"},
    "attempt": {"trace_uri", "error_type"},
    "budget": {"receipt_uri"},
}
_LIST_FIELDS = {"parent_ids", "image_uris", "artifact_uris"}
_NUMBER_FIELDS = {"reward", "wall_seconds", "loss", "learning_rate", "elapsed_seconds", "reserved_usd", "actual_usd"}
_INTEGER_FIELDS = {"seed", "steps", "input_tokens", "output_tokens", "step", "supervised_tokens", "peak_gpu_memory_bytes", "schema_version"}
_HASH_FIELDS = {"task_hash", "trace_hash", "checkpoint_hash", "data_manifest_hash", "protocol_hash", "config_hash"}
_MEASUREMENTS = {"reward", "success", "steps", "input_tokens", "output_tokens", "wall_seconds", "loss", "learning_rate", "supervised_tokens", "elapsed_seconds", "peak_gpu_memory_bytes"}


def _numeric(value, field, integer=False, nullable=False):
    if value is None and nullable:
        return
    valid = type(value) is int if integer else type(value) in (int, float)
    if not valid or not math.isfinite(value):
        raise ContractError(f"{field}: expected {'integer' if integer else 'finite number'}" + (" or null" if nullable else ""))
    if field != "loss" and value < 0:
        raise ContractError(f"{field}: must be nonnegative")


def _timestamp(value, field):
    if value is None:
        return
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
    except (ValueError, TypeError):
        raise ContractError(f"{field}: expected ISO 8601 timestamp with timezone") from None


def validate_record(kind: str, record: Mapping) -> Mapping:
    """Validate required fields; unknown extension fields are retained.

    Unknown observations use explicit nulls. Unknown provenance is permitted
    here for quarantine; accepting it into training is W3's responsibility.
    """
    kind = _ALIASES.get(kind, kind)
    if kind not in _FIELDS:
        raise ContractError(f"Unknown record kind: {kind}")
    if not isinstance(record, Mapping):
        raise ContractError(f"{kind}: expected object")
    missing = set(_FIELDS[kind]) - set(record)
    if missing:
        raise ContractError(f"{kind}: missing fields: {', '.join(sorted(missing))}")
    ensure_secret_free(record)
    canonical_json(record)
    if "schema_version" in record and (type(record["schema_version"]) is not int or record["schema_version"] != SCHEMA_VERSION):
        raise ContractError("schema_version: unsupported version")
    for field in _FIELDS[kind]:
        value = record[field]
        if field in _LIST_FIELDS:
            if field == "parent_ids" and value is None:
                continue
            if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
                raise ContractError(f"{field}: expected list of nonempty strings")
            if field != "image_uris" and len(value) != len(set(value)):
                raise ContractError(f"{field}: duplicate entries")
        elif field == "success":
            if value is not None and type(value) is not bool:
                raise ContractError("success: expected boolean or null")
        elif field in _NUMBER_FIELDS or field in _INTEGER_FIELDS:
            nullable = field in _MEASUREMENTS or (field == "seed" and kind == "run") or (field == "actual_usd" and kind == "budget")
            _numeric(value, field, field in _INTEGER_FIELDS, nullable)
        elif value is None and field in _NULLABLE_TEXT.get(kind, set()):
            continue
        elif not isinstance(value, str) or not value.strip():
            raise ContractError(f"{field}: expected nonempty string" + (" or null" if field in _NULLABLE_TEXT.get(kind, set()) else ""))
        if field in _HASH_FIELDS and value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ContractError(f"{field}: expected lowercase SHA256 hex")
        if field in {"started_at", "ended_at", "timestamp"}:
            _timestamp(value, field)
    if kind == "task" and record["split"] not in {"train", "dev", "final"}:
        raise ContractError("split: expected train, dev, or final")
    if kind == "run" and record["status"] not in {"NOT_STARTED", "RUNNING", "PASS", "PARTIAL", "BLOCKED", "completed", "failed"}:
        raise ContractError("status: invalid run status")
    if kind == "attempt":
        status = record["status"]
        if status not in {"completed", "model_failure", "environment_error", "infrastructure_error"}:
            raise ContractError("status: invalid attempt terminal status")
        if status == "completed" and (record["success"] is None or record["reward"] is None):
            raise ContractError("completed attempts require measured reward and success")
        if status in {"environment_error", "infrastructure_error"} and (record["reward"] is not None or record["success"] is not None):
            raise ContractError("Execution errors must retain unknown reward/success as null")
        if status == "model_failure" and record["success"] not in (False, None):
            raise ContractError("model_failure cannot be successful")
        if status != "completed" and record["error_type"] is None:
            raise ContractError("Failure attempts require error_type")
    if kind == "budget":
        state = record["state"]
        if state not in {"reserved", "settled", "cancelled"}:
            raise ContractError("state: invalid budget state")
        if state == "settled" and record["actual_usd"] is None:
            raise ContractError("settled events require actual_usd")
        if state != "settled" and record["actual_usd"] is not None:
            raise ContractError("Unsettled events must use null actual_usd")
    return record


def record_key(kind: str, record: Mapping):
    kind = _ALIASES.get(kind, kind)
    fields = {"task": ("task_id",), "train": ("sample_id",), "run": ("run_id",), "attempt": ("run_id", "task_id", "attempt_id"), "training": ("step",), "budget": ("event_id",)}[kind]
    return tuple(record[field] for field in fields)


def read_jsonl(path: str | Path, kind: str | None = None) -> list[dict]:
    records = []
    seen = set()
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = parse_json(line)
                if not isinstance(record, dict):
                    raise ContractError("JSONL records must be objects")
                if kind is not None:
                    validate_record(kind, record)
                    key = record_key(kind, record)
                    if key in seen:
                        raise ContractError("Duplicate record key")
                    seen.add(key)
            except ContractError as exc:
                raise ContractError(f"JSONL line {number}: {exc}") from None
            records.append(record)
    return records


def write_json(path: str | Path, data, *, overwrite: bool = False) -> None:
    """Create a manifest exclusively by default; fsync before returning."""
    ensure_secret_free(data)
    payload = canonical_json(data) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x", encoding="utf-8") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def append_jsonl(path: str | Path, record: Mapping, *, kind: str | None = None) -> None:
    """Append under a POSIX lock; reject duplicate keys when kind is supplied."""
    import fcntl

    if kind is not None:
        validate_record(kind, record)
    ensure_secret_free(record)
    payload = canonical_json(record) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as target:
        fcntl.flock(target.fileno(), fcntl.LOCK_EX)
        try:
            if kind is not None and any(record_key(kind, prior) == record_key(kind, record) for prior in read_jsonl(path, kind)):
                raise ContractError("Duplicate record key")
            target.seek(0, os.SEEK_END)
            if target.tell():
                target.seek(target.tell() - 1)
                if target.read(1) != "\n":
                    raise ContractError("JSONL file lacks trailing newline; repair before appending")
                target.seek(0, os.SEEK_END)
            target.write(payload)
            target.flush()
            os.fsync(target.fileno())
        finally:
            fcntl.flock(target.fileno(), fcntl.LOCK_UN)
