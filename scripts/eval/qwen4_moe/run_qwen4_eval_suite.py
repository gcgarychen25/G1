#!/usr/bin/env python3
"""Unified Stage 7C / Stage 8 / Stage 9A Evaluation Suite for Qwen/Qwen4-35B-A3B (`Arc 2`).

Supports three end-to-end evaluation modes on Perlmutter `4x A100-80GB` + GCP `n2-standard-32`
(`your-gcp-project / us-central1-a / g1-harbor-cpu`) with strict zero-idle discipline
and guaranteed `try / finally` `$0/hr` teardown:

  1. `--mode entropy-audit-eval64` (Stage 7C):
     - Evaluates multiple SFT LoRA checkpoints (e.g. `ep0.25=/path`, `ep0.50=/path`,
       `ep1.00=/path`, `ep2.00=/path`, plus optional `base`) sequentially on ONE Perlmutter
       `M1` (`BF16 DP=2xTP=2 + MTP k=3 --enable-lora`) allocation via atomic `0s`
       `active-adapter.txt` hot-swap (zero vLLM engine restart!).
     - Runs greedy `eval64` + optional `--pass-at-k 4 --pass-at-k-temp 0.6 --pass-at-k-tasks 16`
       (or `64`) to measure unbiased `pass@k` exploration headroom alongside `premature_done`,
       parse-valid rate, `<think>` repetition-loop metrics, and optional SFT
       `entropy-audit.jsonl` entropy -> emits a deterministic peak-headroom non-collapsed
       checkpoint recommendation.

  2. `--mode eval64-arms` (Stage 7C / Stage 8):
     - Evaluates arbitrary `--arm` specs on the 64-task uncontaminated `eval64` split:
         * `base` / `lora:<name>=<path>` / `<name>:lora=<path>` on `M1` (`BF16 DP=2xTP=2 + MTP k=3`)
         * `m2_fp8:<model_path>` on `M2` (`FP8 DP=4xTP=1 + MTP k=3`)
         * `w4a16:<model_path>` on same-engine vLLM Marlin/W4A16 (`--kv-cache-dtype auto`,
           `--engram-cpu-offload`).
     - Computes paired McNemar exact p-values, per-app domain breakdown, parse-valid rate,
       `<think>` loop-collapse diagnostics, and Stage 8 `>= 95%` BF16 retention verdict.

  3. `--mode osworld-328` (Stage 9A Official Scoreboard):
     - Same-engine Perlmutter vLLM `OSWorld-328` (`eval64 + test100 + rl_train164 = 328` tasks)
       supporting multi-seed `3x328 avg@3 ± std` (e.g. `--arm bf16_champion:lora=/path:runs=3`,
       `--arm base:base:runs=1`, `--arm naive_ptq:w4a16=/path:runs=1`,
       `--arm qad_4bit:w4a16=/path:runs=1`), chunked domain-balanced slices with automatic
       resume (skip completed slices on disk), per-app breakdown, paired McNemar stats,
       `<think>` loop diagnostics, and `>= 95%` BF16 retention gate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[3]
QWEN4_DIR = Path(__file__).resolve().parent
STAGE1_DIR = REPO_ROOT / "scripts" / "eval" / "stage1_slora"
STAGE2_DIR = REPO_ROOT / "scripts" / "eval" / "stage2_slora"
STAGE3_DIR = REPO_ROOT / "scripts" / "eval" / "stage3_rl"
STAGE4_MA_DIR = REPO_ROOT / "scripts" / "eval" / "stage4_multiapp"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(QWEN4_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN4_DIR))

from g1.training.qad.qad_objective import compute_repetition_loop_metrics  # noqa: E402
from prepare_eval64_halves import (  # noqa: E402
    DEFAULT_SPLITS_JSON,
    DOMAIN_PRIORITY,
    build_eval64_halves,
    sha256_file,
    write_osworld_parquet,
)

ArmKind = Literal["base", "lora", "m2_fp8", "w4a16"]
VALID_MODES: tuple[str, ...] = ("entropy-audit-eval64", "eval64-arms", "osworld-328")
VALID_W4A16_TOPOLOGIES: tuple[str, ...] = ("dp4_tp1", "dp2_tp2", "tp4")

DEFAULT_GCP_PROJECT = os.environ.get("G1_GCP_PROJECT", "your-gcp-project")
DEFAULT_GCP_ZONE = os.environ.get("G1_GCP_ZONE", "us-central1-a")
DEFAULT_GCP_VM = os.environ.get("G1_GCP_VM", "g1-harbor-cpu")
DEFAULT_GCP_ROLLOUT_MACHINE = "n2-standard-32"
DEFAULT_GCP_IDLE_MACHINE = "n2-standard-4"

DEFAULT_SLURM_ACCOUNT = os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")
DEFAULT_SLURM_CONSTRAINT = "gpu&hbm80g"
DEFAULT_SCRATCH_ROOT = os.environ.get("G1_NERSC_SCRATCH", "/pscratch/sd/u/YOUR_NERSC_USER")
DEFAULT_VLLM_IMAGE = "docker.io/vllm/vllm-openai:qwen4"
DEFAULT_BF16_MODEL = f"{DEFAULT_SCRATCH_ROOT}/g1-qwen4/models/Qwen4-35B-A3B"
DEFAULT_FP8_MODEL = f"{DEFAULT_SCRATCH_ROOT}/g1-qwen4/models/Qwen4-35B-A3B-FP8"

DEFAULT_THINK_END_TOKEN_ID = 248069
_ARM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RUNS_SUFFIX_RE = re.compile(r":runs=([^:]+)$")

NSSH = [
    "ssh",
    "-q",
    "-o",
    "BatchMode=yes",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=6",
    "perlmutter",
]


# ---------------------------------------------------------------------------
# Basic Utilities
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def atomic_write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def resolve_remote_work_dir(nersc_work: str, scratch_root: str = DEFAULT_SCRATCH_ROOT) -> str:
    raw = str(nersc_work).strip()
    if raw.startswith("/"):
        return raw.rstrip("/")
    return f"{scratch_root.rstrip('/')}/{raw.strip('/')}"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test p-value from discordant pair counts (b, c)."""
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    timeout: int | None = None,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    return subprocess.run(
        cmd,
        check=check,
        timeout=timeout,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )


def nersc_exec(
    remote_cmd: str,
    *,
    check: bool = True,
    timeout: int = 120,
    retries: int = 3,
) -> str:
    last_exc: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            res = run_cmd(NSSH + [remote_cmd], check=check, timeout=timeout)
            return (res.stdout or b"").decode("utf-8", errors="replace")
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
            log(f"Transient Perlmutter SSH error ({attempt}/{retries}): {exc}; retrying in 5s...")
            time.sleep(5)
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Pure Unit-Testable Functions: Arm Parsing, pass@k, Entropy Audit, Retention
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    """Normalized evaluation arm specification."""

    name: str
    kind: ArmKind
    model_path: str
    adapter_path: str | None
    runs: int
    serving_kind: str
    serving_group: str

    def active_adapter_directive(self) -> str:
        """Directive string written atomically to `active-adapter.txt` for M1 hot-swap."""
        if self.kind == "lora":
            assert self.adapter_path is not None
            return f"{self.name}={self.adapter_path}"
        return "base"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "model_path": self.model_path,
            "adapter_path": self.adapter_path,
            "runs": self.runs,
            "serving_kind": self.serving_kind,
            "serving_group": self.serving_group,
            "active_adapter_directive": self.active_adapter_directive(),
        }


def _group_id_for(serving_kind: str, model_path: str) -> str:
    if serving_kind == "m1_bf16_lora":
        h = hashlib.sha1(model_path.encode("utf-8")).hexdigest()[:8]
        return f"m1_bf16_lora_{h}"
    h = hashlib.sha1(f"{serving_kind}:{model_path}".encode("utf-8")).hexdigest()[:8]
    return f"{serving_kind}_{h}"


def parse_arm_specs(
    specs: Sequence[str],
    *,
    default_runs: int = 1,
    default_bf16_model: str = DEFAULT_BF16_MODEL,
    default_fp8_model: str = DEFAULT_FP8_MODEL,
) -> list[ArmSpec]:
    """Parse and validate evaluation arm specs into normalized :class:`ArmSpec` entries.

    Supported formats (all optionally suffixed with ``:runs=<int>``):
      - ``base`` | ``<name>:base`` | ``<name>:base=<model_path>``
      - ``lora:<name>=<adapter_path>`` | ``<name>:lora=<adapter_path>`` | ``<name>=<adapter_path>``
      - ``m2_fp8:<model_path>`` | ``m2_fp8:<name>=<model_path>`` | ``<name>:m2_fp8=<model_path>``
      - ``w4a16:<model_path>`` | ``w4a16:<name>=<model_path>`` | ``<name>:w4a16=<model_path>``

    All ``base`` and ``lora`` arms sharing the same BF16 base model path receive the same
    ``serving_group`` so they execute on ONE Perlmutter ``M1`` allocation with ``0s``
    ``active-adapter.txt`` hot-swap.
    """
    if type(default_runs) is not int or default_runs < 1:
        raise ValueError(f"default_runs must be an integer >= 1, got {default_runs!r}")
    if not specs:
        raise ValueError("At least one arm specification is required")

    arms: list[ArmSpec] = []
    seen_names: set[str] = set()

    for raw in specs:
        s = str(raw or "").strip()
        if not s:
            raise ValueError("Empty arm specification is not allowed")

        runs = default_runs
        m_runs = _RUNS_SUFFIX_RE.search(s)
        if m_runs:
            runs_str = m_runs.group(1).strip()
            try:
                runs = int(runs_str)
            except ValueError as exc:
                raise ValueError(f"Invalid runs={runs_str!r} in arm spec {raw!r}") from exc
            if runs < 1:
                raise ValueError(f"runs must be >= 1 in arm spec {raw!r}, got {runs}")
            core = s[: m_runs.start()].strip()
        else:
            core = s

        if not core:
            raise ValueError(f"Missing arm definition before :runs in {raw!r}")

        name: str
        kind: ArmKind
        model_path: str
        adapter_path: str | None = None

        if core == "base":
            name = "base"
            kind = "base"
            model_path = default_bf16_model
        elif core.startswith("lora:"):
            rest = core[len("lora:") :].strip()
            if "=" not in rest:
                raise ValueError(f"lora arm spec must be 'lora:<name>=<path>', got {raw!r}")
            name, apath = (x.strip() for x in rest.split("=", 1))
            if not name or not apath:
                raise ValueError(f"Invalid lora arm spec {raw!r}: empty name or adapter path")
            if name == "base":
                raise ValueError(f"LoRA arm cannot be named 'base': {raw!r}")
            kind = "lora"
            model_path = default_bf16_model
            adapter_path = apath
        elif core.startswith("m2_fp8:"):
            rest = core[len("m2_fp8:") :].strip()
            if not rest:
                raise ValueError(f"m2_fp8 arm spec requires a model path, got {raw!r}")
            if "=" in rest:
                name, mpath = (x.strip() for x in rest.split("=", 1))
            else:
                name, mpath = "m2_fp8", rest
            if not name or not mpath:
                raise ValueError(f"Invalid m2_fp8 arm spec {raw!r}: empty name or model path")
            kind = "m2_fp8"
            model_path = mpath
        elif core.startswith("w4a16:"):
            rest = core[len("w4a16:") :].strip()
            if not rest:
                raise ValueError(f"w4a16 arm spec requires a model path, got {raw!r}")
            if "=" in rest:
                name, mpath = (x.strip() for x in rest.split("=", 1))
            else:
                name, mpath = "w4a16", rest
            if not name or not mpath:
                raise ValueError(f"Invalid w4a16 arm spec {raw!r}: empty name or model path")
            kind = "w4a16"
            model_path = mpath
        elif ":" in core:
            lhs, rhs = (x.strip() for x in core.split(":", 1))
            if not lhs or not rhs:
                raise ValueError(f"Malformed arm spec {raw!r}")
            name = lhs
            if rhs == "base":
                kind = "base"
                model_path = default_bf16_model
            elif rhs.startswith("base="):
                mpath = rhs[len("base=") :].strip()
                if not mpath:
                    raise ValueError(f"Empty base model path in arm spec {raw!r}")
                kind = "base"
                model_path = mpath
            elif rhs.startswith("lora="):
                apath = rhs[len("lora=") :].strip()
                if not apath:
                    raise ValueError(f"Empty LoRA adapter path in arm spec {raw!r}")
                kind = "lora"
                model_path = default_bf16_model
                adapter_path = apath
            elif rhs.startswith("m2_fp8="):
                mpath = rhs[len("m2_fp8=") :].strip()
                if not mpath:
                    raise ValueError(f"Empty m2_fp8 model path in arm spec {raw!r}")
                kind = "m2_fp8"
                model_path = mpath
            elif rhs.startswith("w4a16="):
                mpath = rhs[len("w4a16=") :].strip()
                if not mpath:
                    raise ValueError(f"Empty w4a16 model path in arm spec {raw!r}")
                kind = "w4a16"
                model_path = mpath
            else:
                raise ValueError(
                    f"Unsupported arm type in {raw!r}; expected one of base, lora=<path>, "
                    "m2_fp8=<path>, w4a16=<path>"
                )
        elif "=" in core:
            lhs, rhs = (x.strip() for x in core.split("=", 1))
            if not lhs or not rhs:
                raise ValueError(f"Malformed shorthand arm spec {raw!r}")
            if lhs == "m2_fp8":
                name, kind, model_path = "m2_fp8", "m2_fp8", rhs
            elif lhs == "w4a16":
                name, kind, model_path = "w4a16", "w4a16", rhs
            elif lhs == "base":
                name, kind, model_path = "base", "base", rhs
            else:
                name, kind, model_path, adapter_path = lhs, "lora", default_bf16_model, rhs
        elif core == "m2_fp8":
            name, kind, model_path = "m2_fp8", "m2_fp8", default_fp8_model
        else:
            raise ValueError(
                f"Unrecognized arm spec {raw!r}; expected 'base', 'lora:<name>=<path>', "
                "'<name>=<path>', '<name>:lora=<path>', 'm2_fp8:<path>', or 'w4a16:<path>'"
            )

        if not _ARM_NAME_RE.match(name):
            raise ValueError(
                f"Invalid arm name {name!r} in {raw!r}; must match {_ARM_NAME_RE.pattern}"
            )
        if name in seen_names:
            raise ValueError(f"Duplicate arm name {name!r} in arm specifications")
        seen_names.add(name)

        serving_kind = "m1_bf16_lora" if kind in {"base", "lora"} else kind
        serving_group = _group_id_for(serving_kind, model_path)
        arms.append(
            ArmSpec(
                name=name,
                kind=kind,
                model_path=model_path,
                adapter_path=adapter_path,
                runs=runs,
                serving_kind=serving_kind,
                serving_group=serving_group,
            )
        )

    return arms


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator: ``1 - C(n - c, k) / C(n, k)``."""
    for label, val in (("n", n), ("c", c), ("k", k)):
        if type(val) is not int:
            raise ValueError(f"{label} must be an int (not {type(val).__name__}), got {val!r}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")

    if n - c < k:
        return 1.0
    if c == 0:
        return 0.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_dataset_pass_at_k(
    per_task: Sequence[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    """Compute mean unbiased ``pass@k`` across a dataset of task records ``{valid/n, solved/c}``."""
    if type(k) is not int or k < 1:
        raise ValueError(f"k must be an int >= 1, got {k!r}")
    vals: list[float] = []
    skipped = 0
    for row in per_task:
        n = int(row.get("valid", row.get("n", 0)))
        c = int(row.get("solved", row.get("c", 0)))
        if n < k:
            skipped += 1
            continue
        c_clamped = max(0, min(c, n))
        vals.append(compute_pass_at_k(n, c_clamped, k))
    mean_val = (sum(vals) / len(vals)) if vals else 0.0
    return {
        "k": k,
        "evaluated_tasks": len(vals),
        "skipped_tasks": skipped,
        "pass_at_k": round(mean_val, 6),
        "pass_at_k_pct": round(mean_val * 100.0, 2),
    }


def _tokenize_response_fallback(text: str, *, think_end_token_id: int) -> list[int]:
    """Deterministic lightweight token proxy when only text traces (no token IDs) are present."""
    if not text:
        return []
    tokens: list[int] = []
    vocab: dict[str, int] = {}
    next_id = 1
    parts = text.split("</think>")
    for part_idx, chunk in enumerate(parts):
        for word in chunk.split():
            tid = vocab.get(word)
            if tid is None:
                if next_id == think_end_token_id:
                    next_id += 1
                tid = next_id
                vocab[word] = tid
                next_id += 1
            tokens.append(tid)
        if part_idx < len(parts) - 1:
            tokens.append(think_end_token_id)
    return tokens


def summarize_turns_loop_metrics(
    turns: Sequence[dict[str, Any]],
    *,
    think_end_token_id: int = DEFAULT_THINK_END_TOKEN_ID,
    ngram: int = 8,
    repeat_frac_threshold: float = 0.25,
    max_unclosed_think_tokens: int = 2048,
) -> dict[str, Any]:
    """Aggregate `<think>` repetition-loop metrics across assistant turns via ``compute_repetition_loop_metrics``."""
    per_turn: list[dict[str, Any]] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        tok_ids = turn.get("output_token_ids")
        if isinstance(tok_ids, list) and tok_ids:
            m = compute_repetition_loop_metrics(
                tok_ids,
                think_end_token_id=think_end_token_id,
                ngram=ngram,
                repeat_frac_threshold=repeat_frac_threshold,
                max_unclosed_think_tokens=max_unclosed_think_tokens,
            )
            per_turn.append(m)
        elif isinstance(turn.get("response_text"), str) and turn["response_text"].strip():
            proxy_ids = _tokenize_response_fallback(
                turn["response_text"],
                think_end_token_id=think_end_token_id,
            )
            m = compute_repetition_loop_metrics(
                proxy_ids,
                think_end_token_id=think_end_token_id,
                ngram=ngram,
                repeat_frac_threshold=repeat_frac_threshold,
                max_unclosed_think_tokens=max_unclosed_think_tokens,
            )
            per_turn.append(m)

    n = len(per_turn)
    if n == 0:
        return {
            "turns_evaluated": 0,
            "loop_collapse_turns": 0,
            "loop_collapse_rate_pct": 0.0,
            "unclosed_think_turns": 0,
            "unclosed_think_rate_pct": 0.0,
            "mean_think_tokens": 0.0,
            "mean_total_tokens": 0.0,
            "mean_repeated_ngram_frac": 0.0,
            "mean_unique_ngram_ratio": 1.0,
        }

    loop_turns = sum(1 for x in per_turn if x["is_loop_collapse"])
    unclosed_turns = sum(1 for x in per_turn if not x["has_closed_think"])
    return {
        "turns_evaluated": n,
        "loop_collapse_turns": loop_turns,
        "loop_collapse_rate_pct": round(100.0 * loop_turns / n, 2),
        "unclosed_think_turns": unclosed_turns,
        "unclosed_think_rate_pct": round(100.0 * unclosed_turns / n, 2),
        "mean_think_tokens": round(sum(x["think_tokens"] for x in per_turn) / n, 2),
        "mean_total_tokens": round(sum(x["total_tokens"] for x in per_turn) / n, 2),
        "mean_repeated_ngram_frac": round(sum(x["repeated_ngram_frac"] for x in per_turn) / n, 5),
        "mean_unique_ngram_ratio": round(sum(x["unique_ngram_ratio"] for x in per_turn) / n, 5),
    }


def load_entropy_audit_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load optional Stage 7C SFT `entropy-audit.jsonl` records."""
    if not path.is_file():
        raise FileNotFoundError(f"Entropy audit JSONL not found: {path}")
    records: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            records.append(obj)
    return records


def _match_entropy_record(
    arm_name: str,
    adapter_path: str | None,
    audit_records: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match an arm to its corresponding SFT `entropy-audit.jsonl` row by path or epoch tag."""
    if not audit_records:
        return None
    norm_path = str(Path(adapter_path)) if adapter_path else ""
    for rec in audit_records:
        ckpt_dir = str(rec.get("checkpoint_dir") or "")
        if norm_path and ckpt_dir and (norm_path == ckpt_dir or Path(norm_path).name == Path(ckpt_dir).name):
            return rec
    m_ep = re.search(r"ep(\d+(?:\.\d+)?)", arm_name.lower())
    if m_ep:
        ep_val = float(m_ep.group(1))
        for rec in audit_records:
            if rec.get("epoch_fraction") is not None and math.isclose(
                float(rec["epoch_fraction"]), ep_val, abs_tol=1e-3
            ):
                return rec
    return None


def select_entropy_audit_winner(
    candidates: Sequence[dict[str, Any]],
    *,
    entropy_collapse_threshold_nats: float = 0.25,
    max_premature_done_pct: float = 35.0,
    min_parse_valid_pct: float = 90.0,
    max_loop_collapse_pct: float = 15.0,
    headroom_weight: float = 0.6,
    greedy_weight: float = 0.4,
) -> dict[str, Any]:
    """Deterministically select the peak-headroom non-collapsed Stage 7C checkpoint for Online RL.

    Combines greedy ``eval64`` ``pass@1``, sampling ``pass@k`` headroom (e.g. ``pass@4``),
    behavioral canaries (``premature_done_pct``, ``parse_valid_pct``, ``loop_collapse_rate_pct``),
    and optional SFT ``entropy-audit.jsonl`` policy entropy.

    Any checkpoint flagged with entropy collapse (``collapse_warning=True`` or
    ``mean_entropy_nats < entropy_collapse_threshold_nats``) or behavioral guardrail violations
    is disqualified whenever a non-collapsed eligible checkpoint exists.
    """
    if not candidates:
        raise ValueError("candidates must be a non-empty sequence")
    if not math.isfinite(headroom_weight) or not math.isfinite(greedy_weight):
        raise ValueError("headroom_weight and greedy_weight must be finite")
    if headroom_weight < 0.0 or greedy_weight < 0.0 or (headroom_weight + greedy_weight) <= 0.0:
        raise ValueError("headroom_weight and greedy_weight must be non-negative with positive sum")

    w_sum = float(headroom_weight + greedy_weight)
    w_head = float(headroom_weight) / w_sum
    w_greedy = float(greedy_weight) / w_sum

    scored: list[dict[str, Any]] = []
    for raw in candidates:
        name = str(raw.get("name") or raw.get("checkpoint") or "").strip()
        if not name:
            raise ValueError(f"Candidate missing 'name': {raw!r}")
        greedy = float(raw.get("eval64_pass_at_1_pct", raw.get("pass_at_1_pct", 0.0)))
        pk_raw = raw.get("pass_at_k_pct", raw.get("pass_at_4_pct"))
        pass_k = float(pk_raw) if pk_raw is not None else greedy
        headroom_pp = round(max(0.0, pass_k - greedy), 2)

        ent_raw = raw.get("mean_entropy_nats")
        mean_entropy = float(ent_raw) if ent_raw is not None else None
        explicit_collapse = bool(raw.get("collapse_warning", False))
        threshold_collapse = (
            mean_entropy is not None and mean_entropy < float(entropy_collapse_threshold_nats)
        )
        entropy_collapsed = explicit_collapse or threshold_collapse

        prem_raw = raw.get("premature_done_pct", raw.get("premature_done_of_failures_pct"))
        premature_done = float(prem_raw) if prem_raw is not None else 0.0

        pv_raw = raw.get("parse_valid_pct")
        if pv_raw is None and raw.get("parse_error_rate_pct") is not None:
            pv_raw = 100.0 - float(raw["parse_error_rate_pct"])
        parse_valid = float(pv_raw) if pv_raw is not None else 100.0

        lc_raw = raw.get("loop_collapse_rate_pct")
        if lc_raw is None and isinstance(raw.get("loop_metrics"), dict):
            lc_raw = raw["loop_metrics"].get("loop_collapse_rate_pct")
        loop_collapse = float(lc_raw) if lc_raw is not None else 0.0

        reasons: list[str] = []
        if entropy_collapsed:
            ent_desc = f"{mean_entropy:.3f} nats" if mean_entropy is not None else "collapse_warning=True"
            reasons.append(f"entropy_collapsed ({ent_desc} < {entropy_collapse_threshold_nats:.2f})")
        if premature_done > float(max_premature_done_pct):
            reasons.append(f"premature_done={premature_done:.1f}% > {max_premature_done_pct:.1f}%")
        if parse_valid < float(min_parse_valid_pct):
            reasons.append(f"parse_valid={parse_valid:.1f}% < {min_parse_valid_pct:.1f}%")
        if loop_collapse > float(max_loop_collapse_pct):
            reasons.append(f"loop_collapse={loop_collapse:.1f}% > {max_loop_collapse_pct:.1f}%")

        rl_readiness_score = round(w_head * pass_k + w_greedy * greedy, 4)
        ep_raw = raw.get("epoch_fraction")
        epoch_fraction = float(ep_raw) if ep_raw is not None else None

        scored.append(
            {
                "name": name,
                "checkpoint_path": raw.get("checkpoint_path") or raw.get("adapter_path"),
                "epoch_fraction": epoch_fraction,
                "eval64_pass_at_1_pct": round(greedy, 2),
                "pass_at_k_pct": round(pass_k, 2),
                "headroom_pp": headroom_pp,
                "mean_entropy_nats": round(mean_entropy, 6) if mean_entropy is not None else None,
                "entropy_collapsed": entropy_collapsed,
                "premature_done_pct": round(premature_done, 2),
                "parse_valid_pct": round(parse_valid, 2),
                "loop_collapse_rate_pct": round(loop_collapse, 2),
                "rl_readiness_score": rl_readiness_score,
                "eligible": len(reasons) == 0,
                "disqualify_reasons": reasons,
            }
        )

    def _rank_key(item: dict[str, Any]) -> tuple[Any, ...]:
        ent = item["mean_entropy_nats"] if item["mean_entropy_nats"] is not None else -1.0
        ep = item["epoch_fraction"] if item["epoch_fraction"] is not None else 1e9
        return (
            1 if item["eligible"] else 0,
            0 if item["entropy_collapsed"] else 1,
            float(item["rl_readiness_score"]),
            float(item["pass_at_k_pct"]),
            float(item["headroom_pp"]),
            float(item["eval64_pass_at_1_pct"]),
            float(ent),
            -float(ep),
            item["name"],
        )

    ranked = sorted(scored, key=_rank_key, reverse=True)
    winner = ranked[0]
    if winner["eligible"]:
        status = "RECOMMENDED"
    elif not winner["entropy_collapsed"]:
        status = "FALLBACK_NON_COLLAPSED"
    else:
        status = "WARNING_ALL_COLLAPSED"

    collapsed_names = [x["name"] for x in ranked if x["entropy_collapsed"]]
    skipped_note = (
        f" Skipped entropy-collapsed checkpoint(s): {', '.join(collapsed_names)}."
        if collapsed_names and not winner["entropy_collapsed"]
        else ""
    )
    rationale = (
        f"Selected '{winner['name']}' (status={status}, eval64={winner['eval64_pass_at_1_pct']}%, "
        f"pass@k={winner['pass_at_k_pct']}%, headroom=+{winner['headroom_pp']}pp, "
        f"rl_score={winner['rl_readiness_score']}, entropy={winner['mean_entropy_nats']})."
        f"{skipped_note}"
    )

    return {
        "schema_version": 1,
        "status": status,
        "recommended_checkpoint": winner["name"],
        "recommended_path": winner["checkpoint_path"],
        "winner": winner,
        "ranked_candidates": ranked,
        "thresholds": {
            "entropy_collapse_threshold_nats": float(entropy_collapse_threshold_nats),
            "max_premature_done_pct": float(max_premature_done_pct),
            "min_parse_valid_pct": float(min_parse_valid_pct),
            "max_loop_collapse_pct": float(max_loop_collapse_pct),
            "headroom_weight": w_head,
            "greedy_weight": w_greedy,
        },
        "rationale": rationale,
    }


def _extract_task_binary_map(arm_summary: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in arm_summary.get("per_task") or []:
        tid = str(row.get("task_id") or "").strip()
        if not tid:
            continue
        if "pass_rate" in row:
            out[tid] = 1 if float(row["pass_rate"]) >= 0.5 else 0
        else:
            out[tid] = 1 if int(row.get("solved", 0)) >= 1 else 0
    return out


def compute_retention_report(
    reference_arm: dict[str, Any],
    candidate_arm: dict[str, Any],
    *,
    retention_threshold: float = 0.95,
) -> dict[str, Any]:
    """Evaluate Stage 8 / Stage 9A ``>= 95%`` BF16 retention gate + paired McNemar stats."""
    if (
        type(retention_threshold) not in (int, float)
        or not math.isfinite(retention_threshold)
        or not (0.0 < float(retention_threshold) <= 1.0)
    ):
        raise ValueError(f"retention_threshold must lie in (0, 1], got {retention_threshold!r}")

    ref_name = str(reference_arm.get("name") or reference_arm.get("arm_name") or "bf16_reference")
    cand_name = str(candidate_arm.get("name") or candidate_arm.get("arm_name") or "candidate")

    ref_score = float(reference_arm.get("mean_pass_at_1_pct", reference_arm.get("pass_at_1_pct", 0.0)))
    cand_score = float(candidate_arm.get("mean_pass_at_1_pct", candidate_arm.get("pass_at_1_pct", 0.0)))

    if ref_score > 0.0:
        retention_ratio = cand_score / ref_score
        passed = bool(retention_ratio >= float(retention_threshold) - 1e-12)
    else:
        retention_ratio = 0.0
        passed = False

    delta_pp = round(cand_score - ref_score, 2)

    # Paired McNemar exact test on shared task IDs (if per_task available on both arms).
    ref_map = _extract_task_binary_map(reference_arm)
    cand_map = _extract_task_binary_map(candidate_arm)
    shared = sorted(set(ref_map) & set(cand_map))
    paired: dict[str, Any] | None = None
    if shared:
        ref_solves = sum(ref_map[t] for t in shared)
        cand_solves = sum(cand_map[t] for t in shared)
        cand_wins = sum(1 for t in shared if cand_map[t] == 1 and ref_map[t] == 0)
        ref_wins = sum(1 for t in shared if ref_map[t] == 1 and cand_map[t] == 0)
        both_solved = sum(1 for t in shared if ref_map[t] == 1 and cand_map[t] == 1)
        both_failed = sum(1 for t in shared if ref_map[t] == 0 and cand_map[t] == 0)
        paired = {
            "shared_tasks": len(shared),
            "reference_solves": ref_solves,
            "candidate_solves": cand_solves,
            "candidate_wins": cand_wins,
            "reference_wins": ref_wins,
            "both_solved": both_solved,
            "both_failed": both_failed,
            "delta_pp_paired": round(100.0 * (cand_solves - ref_solves) / len(shared), 2),
            "mcnemar_p": round(mcnemar_exact(cand_wins, ref_wins), 4),
        }

    # Per-domain deltas when per_domain exists on both arms.
    ref_dom = reference_arm.get("per_domain") or {}
    cand_dom = candidate_arm.get("per_domain") or {}
    per_domain_delta: dict[str, float] = {}
    for dom in sorted(set(ref_dom) & set(cand_dom)):
        r_val = float(ref_dom[dom].get("mean_pass_at_1_pct", ref_dom[dom].get("pass_at_1_pct", 0.0)))
        c_val = float(cand_dom[dom].get("mean_pass_at_1_pct", cand_dom[dom].get("pass_at_1_pct", 0.0)))
        per_domain_delta[dom] = round(c_val - r_val, 2)

    ref_loop = (reference_arm.get("loop_metrics") or {}).get("loop_collapse_rate_pct")
    cand_loop = (candidate_arm.get("loop_metrics") or {}).get("loop_collapse_rate_pct")
    loop_delta = (
        round(float(cand_loop) - float(ref_loop), 2)
        if (ref_loop is not None and cand_loop is not None)
        else None
    )

    return {
        "reference_arm": ref_name,
        "candidate_arm": cand_name,
        "reference_pass_at_1_pct": round(ref_score, 2),
        "candidate_pass_at_1_pct": round(cand_score, 2),
        "delta_pp": delta_pp,
        "retention_ratio": round(retention_ratio, 6),
        "retention_pct": round(retention_ratio * 100.0, 2),
        "threshold_ratio": float(retention_threshold),
        "threshold_pct": round(float(retention_threshold) * 100.0, 2),
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "paired_mcnemar": paired,
        "per_domain_delta_pp": per_domain_delta,
        "loop_collapse_delta_pp": loop_delta,
    }


def _extract_run_loop_metrics(run: dict[str, Any]) -> dict[str, Any]:
    """Obtain turn-level `<think>` repetition-loop metrics from a run summary."""
    if isinstance(run.get("loop_metrics"), dict) and "turns_evaluated" in run["loop_metrics"]:
        return dict(run["loop_metrics"])
    turns: list[dict[str, Any]] = []
    if isinstance(run.get("turns"), list):
        turns.extend(run["turns"])
    for task in run.get("per_task") or []:
        if isinstance(task.get("turns"), list):
            turns.extend(task["turns"])
    return summarize_turns_loop_metrics(turns)


def _merge_loop_metrics_list(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tot_turns = sum(int(x.get("turns_evaluated", 0)) for x in items)
    if tot_turns == 0:
        return summarize_turns_loop_metrics([])
    loop_turns = sum(int(x.get("loop_collapse_turns", 0)) for x in items)
    unclosed_turns = sum(int(x.get("unclosed_think_turns", 0)) for x in items)
    w_think = sum(float(x.get("mean_think_tokens", 0.0)) * int(x.get("turns_evaluated", 0)) for x in items)
    w_total = sum(float(x.get("mean_total_tokens", 0.0)) * int(x.get("turns_evaluated", 0)) for x in items)
    w_rep = sum(
        float(x.get("mean_repeated_ngram_frac", 0.0)) * int(x.get("turns_evaluated", 0)) for x in items
    )
    return {
        "turns_evaluated": tot_turns,
        "loop_collapse_turns": loop_turns,
        "loop_collapse_rate_pct": round(100.0 * loop_turns / tot_turns, 2),
        "unclosed_think_turns": unclosed_turns,
        "unclosed_think_rate_pct": round(100.0 * unclosed_turns / tot_turns, 2),
        "mean_think_tokens": round(w_think / tot_turns, 2),
        "mean_total_tokens": round(w_total / tot_turns, 2),
        "mean_repeated_ngram_frac": round(w_rep / tot_turns, 5),
        "mean_unique_ngram_ratio": round(1.0 - (w_rep / tot_turns), 5),
    }


def _normalize_single_run(run: dict[str, Any], run_idx: int) -> dict[str, Any]:
    per_task = list(run.get("per_task") or [])
    n_tasks = int(run.get("n_tasks", len(per_task)))
    solves = sum(1 for x in per_task if int(x.get("solved", 0)) >= 1)
    valid_tasks = sum(1 for x in per_task if int(x.get("valid", 1)) >= 1)

    if run.get("pass_at_1_pct") is not None:
        pass_at_1_pct = float(run["pass_at_1_pct"])
    elif n_tasks > 0:
        pass_at_1_pct = round(100.0 * solves / n_tasks, 2)
    else:
        pass_at_1_pct = 0.0

    valid_rate_pct = (
        float(run["valid_rate_pct"])
        if run.get("valid_rate_pct") is not None
        else (round(100.0 * valid_tasks / n_tasks, 2) if n_tasks > 0 else 0.0)
    )

    bc = dict(run.get("behavioral_canaries") or {})
    if "parse_valid_pct" in run and run["parse_valid_pct"] is not None:
        parse_valid_pct = float(run["parse_valid_pct"])
    elif "parse_error_rate_pct" in bc and bc["parse_error_rate_pct"] is not None:
        parse_valid_pct = round(100.0 - float(bc["parse_error_rate_pct"]), 2)
    else:
        parse_valid_pct = 100.0

    prem_done = float(
        run.get(
            "premature_done_of_failures_pct",
            bc.get("premature_done_of_failures_pct", 0.0),
        )
        or 0.0
    )

    by_dom: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
    for row in per_task:
        dom = str(row.get("domain", "unknown"))
        by_dom[dom]["total"] += 1
        if int(row.get("solved", 0)) >= 1:
            by_dom[dom]["solved"] += 1

    per_domain = {
        dom: {
            "solved": d["solved"],
            "total": d["total"],
            "pass_at_1_pct": round(100.0 * d["solved"] / max(1, d["total"]), 2),
        }
        for dom, d in sorted(by_dom.items())
    }

    return {
        "run_idx": int(run.get("run_idx", run_idx)),
        "seed": run.get("seed"),
        "n_tasks": n_tasks,
        "valid_tasks": valid_tasks,
        "solves": solves,
        "pass_at_1_pct": round(pass_at_1_pct, 2),
        "valid_rate_pct": round(valid_rate_pct, 2),
        "parse_valid_pct": round(parse_valid_pct, 2),
        "premature_done_of_failures_pct": round(prem_done, 2),
        "wall_seconds": run.get("wall_seconds"),
        "per_domain": per_domain,
        "loop_metrics": _extract_run_loop_metrics(run),
        "per_task": per_task,
    }


def aggregate_multi_run_scoreboard(
    arm_runs: dict[str, Sequence[dict[str, Any]]],
    *,
    reference_arm_name: str | None = None,
    retention_threshold: float = 0.95,
) -> dict[str, Any]:
    """Aggregate single- or multi-seed (`3x328 avg@3 ± std`) arms into a unified scoreboard.

    Computes per-arm mean/std pass@1, per-app domain breakdown, parse-valid rate,
    `premature_done` rate, `<think>` repetition-loop metrics, paired McNemar p-values vs
    `reference_arm_name`, and Stage 8/9A `>= 95%` retention gate verdicts.
    """
    if not arm_runs:
        raise ValueError("arm_runs must be non-empty")

    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name, raw_runs in arm_runs.items():
        if not raw_runs:
            raise ValueError(f"Arm {arm_name!r} has zero run summaries")
        norm_runs = [_normalize_single_run(r, idx) for idx, r in enumerate(raw_runs)]
        scores = [r["pass_at_1_pct"] for r in norm_runs]
        mean_score = round(statistics.mean(scores), 2)
        std_score = round(statistics.stdev(scores), 2) if len(scores) > 1 else 0.0
        mean_valid = round(statistics.mean(r["valid_rate_pct"] for r in norm_runs), 2)
        mean_parse_valid = round(statistics.mean(r["parse_valid_pct"] for r in norm_runs), 2)
        mean_prem_done = round(
            statistics.mean(r["premature_done_of_failures_pct"] for r in norm_runs), 2
        )
        mean_solves = round(statistics.mean(r["solves"] for r in norm_runs), 2)
        tasks_per_run = int(norm_runs[0]["n_tasks"])
        merged_loop = _merge_loop_metrics_list([r["loop_metrics"] for r in norm_runs])

        # Per-domain mean & std across runs.
        dom_run_scores: dict[str, list[float]] = defaultdict(list)
        dom_solves_tot: Counter[str] = Counter()
        dom_tasks_tot: Counter[str] = Counter()
        for r in norm_runs:
            for dom, stats in r["per_domain"].items():
                dom_run_scores[dom].append(float(stats["pass_at_1_pct"]))
                dom_solves_tot[dom] += int(stats["solved"])
                dom_tasks_tot[dom] += int(stats["total"])
        per_domain_agg = {
            dom: {
                "mean_pass_at_1_pct": round(statistics.mean(vals), 2),
                "std_pass_at_1_pct": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
                "solves_total": int(dom_solves_tot[dom]),
                "tasks_total": int(dom_tasks_tot[dom]),
            }
            for dom, vals in sorted(dom_run_scores.items())
        }

        # Aggregate per-task across runs for paired McNemar comparisons.
        task_acc: dict[str, dict[str, Any]] = {}
        for r in norm_runs:
            for row in r["per_task"]:
                tid = str(row.get("task_id") or "").strip()
                if not tid:
                    continue
                slot = task_acc.setdefault(
                    tid,
                    {
                        "task_id": tid,
                        "domain": str(row.get("domain", "unknown")),
                        "runs_total": 0,
                        "runs_valid": 0,
                        "runs_solved": 0,
                    },
                )
                slot["runs_total"] += 1
                if int(row.get("valid", 1)) >= 1:
                    slot["runs_valid"] += 1
                if int(row.get("solved", 0)) >= 1:
                    slot["runs_solved"] += 1
        per_task_agg: list[dict[str, Any]] = []
        for tid in sorted(task_acc):
            slot = task_acc[tid]
            denom = max(1, slot["runs_total"])
            pr = slot["runs_solved"] / denom
            slot["pass_rate"] = round(pr, 4)
            slot["solved"] = 1 if pr >= 0.5 else 0
            per_task_agg.append(slot)

        wall_vals = [float(r["wall_seconds"]) for r in norm_runs if r["wall_seconds"] is not None]
        arms_out[arm_name] = {
            "name": arm_name,
            "num_runs": len(norm_runs),
            "n_tasks_per_run": tasks_per_run,
            "mean_solves": mean_solves,
            "pass_at_1_pct": mean_score,
            "mean_pass_at_1_pct": mean_score,
            "std_pass_at_1_pct": std_score,
            "run_pass_at_1_pcts": scores,
            "valid_rate_pct": mean_valid,
            "parse_valid_pct": mean_parse_valid,
            "premature_done_of_failures_pct": mean_prem_done,
            "mean_wall_seconds": round(statistics.mean(wall_vals), 1) if wall_vals else None,
            "loop_metrics": merged_loop,
            "per_domain": per_domain_agg,
            "per_task": per_task_agg,
            "runs": [
                {
                    "run_idx": r["run_idx"],
                    "seed": r["seed"],
                    "n_tasks": r["n_tasks"],
                    "solves": r["solves"],
                    "pass_at_1_pct": r["pass_at_1_pct"],
                    "valid_rate_pct": r["valid_rate_pct"],
                    "parse_valid_pct": r["parse_valid_pct"],
                    "wall_seconds": r["wall_seconds"],
                }
                for r in norm_runs
            ],
        }

    # Resolve reference arm (explicit, else bf16_champion / bf16* / first arm).
    if reference_arm_name is not None:
        if reference_arm_name not in arms_out:
            raise ValueError(
                f"reference_arm_name={reference_arm_name!r} not in arms {sorted(arms_out)}"
            )
        ref_name = reference_arm_name
    else:
        if "bf16_champion" in arms_out:
            ref_name = "bf16_champion"
        else:
            bf16_cands = [k for k in arms_out if "bf16" in k.lower() or "champion" in k.lower()]
            ref_name = bf16_cands[0] if bf16_cands else next(iter(arms_out))

    ref_arm = arms_out[ref_name]
    retention_reports: dict[str, dict[str, Any]] = {}
    paired_comparisons: dict[str, dict[str, Any]] = {}
    for arm_name, arm_obj in arms_out.items():
        if arm_name == ref_name:
            continue
        rep = compute_retention_report(
            ref_arm,
            arm_obj,
            retention_threshold=retention_threshold,
        )
        retention_reports[arm_name] = rep
        if rep["paired_mcnemar"] is not None:
            paired_comparisons[arm_name] = rep["paired_mcnemar"]

    return {
        "schema_version": 1,
        "timestamp_utc": utc_now(),
        "reference_arm": ref_name,
        "retention_threshold": float(retention_threshold),
        "arms": arms_out,
        "retention_reports": retention_reports,
        "paired_comparisons": paired_comparisons,
    }


def render_eval_suite_markdown(
    report: dict[str, Any],
    *,
    title: str | None = None,
) -> str:
    """Render a publication-grade Markdown scoreboard & entropy-audit summary."""
    mode = str(report.get("mode") or "eval-suite")
    hdr = title or f"Qwen4-35B-A3B Evaluation Suite Report (`{mode}`)"
    lines: list[str] = [
        f"# {hdr}",
        "",
        f"- **Timestamp (UTC):** `{report.get('timestamp_utc', utc_now())}`",
    ]
    if report.get("reference_arm"):
        lines.append(f"- **Reference Arm:** `{report['reference_arm']}`")
    if report.get("retention_threshold") is not None:
        lines.append(
            f"- **BF16 Retention Gate:** `>= {float(report['retention_threshold']) * 100.0:.1f}%`"
        )
    lines.append("")

    # Optional Stage 7C Entropy Audit section.
    ent_rec = report.get("entropy_audit_recommendation")
    if isinstance(ent_rec, dict) and ent_rec.get("ranked_candidates"):
        lines.extend(
            [
                "## Stage 7C Entropy Audit Recommendation",
                "",
                f"> **{ent_rec.get('status')}:** {ent_rec.get('rationale')}",
                "",
                "| Checkpoint | Epoch | Eval64 pass@1 | pass@k | Headroom | Entropy (nats) | Parse Valid | Prem. Done | Loop Collapse | Eligible | RL Score |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for c in ent_rec["ranked_candidates"]:
            ep_str = f"{c['epoch_fraction']:.2f}" if c.get("epoch_fraction") is not None else "—"
            ent_str = f"{c['mean_entropy_nats']:.3f}" if c.get("mean_entropy_nats") is not None else "—"
            elig_str = "YES" if c.get("eligible") else f"NO ({'; '.join(c.get('disqualify_reasons', []))})"
            lines.append(
                f"| `{c['name']}` | {ep_str} | {c['eval64_pass_at_1_pct']:.2f}% | "
                f"{c['pass_at_k_pct']:.2f}% | +{c['headroom_pp']:.2f}pp | {ent_str} | "
                f"{c['parse_valid_pct']:.1f}% | {c['premature_done_pct']:.1f}% | "
                f"{c['loop_collapse_rate_pct']:.1f}% | {elig_str} | {c['rl_readiness_score']:.2f} |"
            )
        lines.append("")

    # Main scoreboard table (works for eval64-arms & osworld-328).
    arms = report.get("arms") or {}
    ret_reports = report.get("retention_reports") or {}
    ref_name = report.get("reference_arm")
    if arms:
        lines.extend(
            [
                "## Scoreboard",
                "",
                "| Arm | Runs | Tasks | pass@1 (avg ± std) | Retention vs Ref | McNemar p | Parse Valid | Prem. Done | `<think>` Loop Collapse | Verdict |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for arm_name, a in arms.items():
            n_runs = int(a.get("num_runs", 1))
            n_tasks = int(a.get("n_tasks_per_run", a.get("n_tasks", 0)))
            mean_p = float(a.get("mean_pass_at_1_pct", a.get("pass_at_1_pct", 0.0)))
            std_p = float(a.get("std_pass_at_1_pct", 0.0))
            score_str = f"{mean_p:.2f}% ± {std_p:.2f}%" if n_runs > 1 else f"{mean_p:.2f}%"
            parse_v = float(a.get("parse_valid_pct", 100.0))
            prem_d = float(a.get("premature_done_of_failures_pct", 0.0))
            loop_c = float((a.get("loop_metrics") or {}).get("loop_collapse_rate_pct", 0.0))
            if arm_name == ref_name:
                ret_str = "100.00% (ref)"
                p_str = "—"
                verdict = "REF"
            elif arm_name in ret_reports:
                rr = ret_reports[arm_name]
                ret_str = f"{rr['retention_pct']:.2f}% ({rr['delta_pp']:+.2f}pp)"
                pm = rr.get("paired_mcnemar")
                p_str = f"{pm['mcnemar_p']:.4f}" if isinstance(pm, dict) else "—"
                verdict = rr["verdict"]
            else:
                ret_str = "—"
                p_str = "—"
                verdict = "—"
            lines.append(
                f"| `{arm_name}` | {n_runs} | {n_tasks} | **{score_str}** | {ret_str} | "
                f"{p_str} | {parse_v:.1f}% | {prem_d:.1f}% | {loop_c:.1f}% | `{verdict}` |"
            )
        lines.append("")

        # Per-App domain breakdown matrix.
        all_domains = sorted({d for a in arms.values() for d in (a.get("per_domain") or {}).keys()})
        if all_domains:
            arm_names = list(arms.keys())
            header = "| Domain | " + " | ".join(f"`{k}`" for k in arm_names) + " |"
            sep = "| :--- | " + " | ".join(":---:" for _ in arm_names) + " |"
            lines.extend(["## Per-App Domain Breakdown", "", header, sep])
            for dom in all_domains:
                cells: list[str] = []
                for an in arm_names:
                    dstats = (arms[an].get("per_domain") or {}).get(dom)
                    if not dstats:
                        cells.append("—")
                    else:
                        mp = float(dstats.get("mean_pass_at_1_pct", dstats.get("pass_at_1_pct", 0.0)))
                        sp = float(dstats.get("std_pass_at_1_pct", 0.0))
                        cells.append(f"{mp:.1f}% ± {sp:.1f}%" if int(arms[an].get("num_runs", 1)) > 1 else f"{mp:.1f}%")
                lines.append(f"| `{dom}` | " + " | ".join(cells) + " |")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Split Builders (eval64 pass@k subset + OSWorld-328 Domain-Balanced Slices)
# ---------------------------------------------------------------------------


def build_eval64_pass_at_k_subset(
    splits_json: Path,
    out_dir: Path,
    *,
    num_tasks: int = 16,
) -> dict[str, Any]:
    """Build a deterministic domain-stratified subset of ``eval64`` for ``pass@k`` headroom."""
    if num_tasks < 1 or num_tasks > 64:
        raise ValueError(f"pass@k subset num_tasks must be in [1, 64], got {num_tasks}")
    data = json.loads(splits_json.read_text(encoding="utf-8"))
    eval64 = list(data["eval64"])
    if len(eval64) != 64:
        raise ValueError(f"Expected 64 eval64 tasks, got {len(eval64)}")

    if num_tasks == 64:
        chosen = sorted(eval64, key=lambda r: (DOMAIN_PRIORITY.get(str(r["domain"]), 99), str(r["task_id"])))
    else:
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in sorted(eval64, key=lambda r: (str(r["domain"]), str(r["task_id"]))):
            by_dom[str(row["domain"])].append(row)
        dom_order = sorted(by_dom.keys(), key=lambda d: (DOMAIN_PRIORITY.get(d, 99), d))
        chosen = []
        round_idx = 0
        while len(chosen) < num_tasks:
            added = False
            for dom in dom_order:
                bucket = by_dom[dom]
                if round_idx < len(bucket):
                    chosen.append(bucket[round_idx])
                    added = True
                    if len(chosen) >= num_tasks:
                        break
            if not added:
                break
            round_idx += 1
        chosen.sort(key=lambda r: (DOMAIN_PRIORITY.get(str(r["domain"]), 99), str(r["task_id"])))

    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = write_osworld_parquet(chosen, out_dir / f"eval64_passk_{num_tasks}.parquet")
    manifest = {
        "schema_version": 1,
        "source_splits_json": str(splits_json),
        "count": len(chosen),
        "parquet": str(pq_path),
        "parquet_name": pq_path.name,
        "sha256": sha256_file(pq_path),
        "domain_counts": dict(sorted(Counter(r["domain"] for r in chosen).items())),
        "task_ids": [r["task_id"] for r in chosen],
    }
    atomic_write(out_dir / f"eval64_passk_{num_tasks}_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_osworld328_slices(
    splits_json: Path,
    out_dir: Path,
    *,
    n_slices: int = 6,
) -> dict[str, Any]:
    """Partition all 328 official uncontaminated OSWorld tasks into domain-balanced slices."""
    if n_slices < 1 or n_slices > 328:
        raise ValueError(f"n_slices must lie in [1, 328], got {n_slices}")
    data = json.loads(splits_json.read_text(encoding="utf-8"))
    seen: set[str] = set()
    all_rows: list[dict[str, Any]] = []
    for key in ("eval64", "test100", "rl_train164"):
        for item in data[key]:
            tid = str(item["task_id"])
            if not tid.startswith("osworld_"):
                raise ValueError(f"Expected canonical osworld_* task_id, got {tid!r}")
            if tid in seen:
                continue
            seen.add(tid)
            all_rows.append(dict(item))
    if len(all_rows) != 328:
        raise ValueError(f"Expected 328 official OSWorld tasks, got {len(all_rows)}")

    ordered = sorted(all_rows, key=lambda r: (str(r["domain"]), str(r["task_id"])))
    slices: list[list[dict[str, Any]]] = [[] for _ in range(n_slices)]
    for idx, row in enumerate(ordered):
        slices[idx % n_slices].append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    slice_entries: list[dict[str, Any]] = []
    for s_idx, s_rows in enumerate(slices):
        s_rows.sort(key=lambda r: (DOMAIN_PRIORITY.get(str(r["domain"]), 99), str(r["task_id"])))
        pq_path = write_osworld_parquet(s_rows, out_dir / f"eval328_slice_{s_idx}.parquet")
        slice_entries.append(
            {
                "slice_idx": s_idx,
                "count": len(s_rows),
                "parquet": str(pq_path),
                "parquet_name": pq_path.name,
                "sha256": sha256_file(pq_path),
                "domain_counts": dict(sorted(Counter(r["domain"] for r in s_rows).items())),
                "task_ids": [r["task_id"] for r in s_rows],
            }
        )

    manifest = {
        "schema_version": 1,
        "source_splits_json": str(splits_json),
        "total_tasks": len(all_rows),
        "n_slices": n_slices,
        "slice_counts": [s["count"] for s in slice_entries],
        "slices": slice_entries,
    }
    atomic_write(out_dir / "osworld328_slices_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Perlmutter Slurm Serving Script Generator (`build_perlmutter_serve_sbatch`)
# ---------------------------------------------------------------------------


def build_perlmutter_serve_sbatch(
    *,
    group_id: str,
    serving_kind: str,
    model_path: str,
    nersc_work_dir: str,
    vllm_image: str = DEFAULT_VLLM_IMAGE,
    account: str = DEFAULT_SLURM_ACCOUNT,
    constraint: str = DEFAULT_SLURM_CONSTRAINT,
    qos: str = "regular",
    wall: str = "04:00:00",
    kv_cache_dtype: str = "auto",
    mtp_tokens: int = 3,
    reasoning_effort: str = "high",
    max_model_len: int = 32768,
    max_num_seqs: int = 48,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
    max_loras: int = 1,
    w4a16_topology: str = "dp4_tp1",
    router_port: int = 18186,
    replica_port_base: int = 18500,
    enforce_eager: bool = False,
) -> str:
    """Build a Perlmutter ``4x A100-80GB`` Slurm batch script for M1 BF16+LoRA, M2 FP8, or W4A16.

    Enforces ALL Perlmutter sm_80 & Qwen4 invariants:
      - ``#SBATCH -A YOUR_NERSC_GPU_ACCOUNT`` & ``#SBATCH -C "gpu&hbm80g"``
      - ``podman-hpc run ... --entrypoint ""`` (image ENTRYPOINT is ``["vllm"]``)
      - ``--kv-cache-dtype auto`` (fail-closed reject ``nvfp4``)
      - ``--engram-cpu-offload`` (Layer-2 PLE table stays in 256 GB host RAM)
      - Isolated ``/tmp`` JIT caches per replica
      - ``--enable-lora --active-adapter-file "$WORK/active-adapter.txt"`` on ``m1_bf16_lora``
        for zero-restart ``0s`` LoRA hot-swap
      - Multimodal 1920x1080 smoke verification BEFORE writing ``ready-<group_id>``
    """
    if serving_kind not in {"m1_bf16_lora", "m2_fp8", "w4a16"}:
        raise ValueError(
            f"Unsupported serving_kind={serving_kind!r}; expected one of 'm1_bf16_lora', 'm2_fp8', 'w4a16'"
        )
    kv = str(kv_cache_dtype or "auto").strip()
    if kv.lower() == "nvfp4":
        raise ValueError("FAIL-CLOSED: kv_cache_dtype='nvfp4' is Blackwell-only and forbidden on A100 sm_80")
    if w4a16_topology not in VALID_W4A16_TOPOLOGIES:
        raise ValueError(
            f"Unsupported w4a16_topology={w4a16_topology!r}; expected one of {VALID_W4A16_TOPOLOGIES}"
        )
    if mtp_tokens < 0:
        raise ValueError(f"mtp_tokens must be >= 0, got {mtp_tokens}")

    if serving_kind == "m1_bf16_lora":
        dp, tp, dtype, enable_ep, enable_lora = 2, 2, "bfloat16", False, True
        eff_mtp = int(mtp_tokens)
        topo_desc = f"M1 BF16 DP=2xTP=2 + MTP k={eff_mtp} + LoRA 0s hot-swap"
    elif serving_kind == "m2_fp8":
        dp, tp, dtype, enable_ep, enable_lora = 4, 1, "auto", False, False
        eff_mtp = int(mtp_tokens)
        topo_desc = f"M2 FP8 DP=4xTP=1 + MTP k={eff_mtp}"
    else:
        if w4a16_topology == "dp4_tp1":
            dp, tp, enable_ep = 4, 1, False
        elif w4a16_topology == "dp2_tp2":
            dp, tp, enable_ep = 2, 2, False
        else:
            dp, tp, enable_ep = 1, 4, True
        dtype, enable_lora = "auto", False
        eff_mtp = int(mtp_tokens)
        topo_desc = f"W4A16 Marlin {w4a16_topology} (DP={dp}xTP={tp}) + MTP k={eff_mtp}"

    extra_flags: list[str] = []
    if enable_ep:
        extra_flags.append("--enable-expert-parallel")
    if tp > 1:
        extra_flags.append("--disable-custom-all-reduce")
    if eff_mtp > 0:
        extra_flags.extend(["--mtp-tokens", str(eff_mtp)])
    if enable_lora:
        extra_flags.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(int(max_lora_rank)),
                "--max-loras",
                str(int(max_loras)),
                "--active-adapter-file",
                "$WORK/active-adapter.txt",
            ]
        )
    if enforce_eager:
        extra_flags.append("--enforce-eager")
    # Preserve $WORK expansion inside the generated bash script for --active-adapter-file.
    extra_flags_parts: list[str] = []
    for tok in extra_flags:
        if tok.startswith("$WORK/"):
            extra_flags_parts.append(f'"{tok}"')
        else:
            extra_flags_parts.append(shlex.quote(tok))
    extra_flags_shell = " ".join(extra_flags_parts)

    use_router = dp > 1
    replica_host = "127.0.0.1" if use_router else "0.0.0.0"
    replica_port_expr = "$((BASE_PORT + rep))" if use_router else "$ROUTER_PORT"
    router_active_flag = '--active-adapter-file "$WORK/active-adapter.txt"' if enable_lora else ""

    if use_router:
        router_block = f"""BACKENDS_CSV="$(IFS=,; echo "${{BACKENDS[*]}}")"
rcache_router="/tmp/vllm-qwen4-eval-router-${{JOB_TAG}}-${{GROUP_ID}}"
mkdir -p "$rcache_router/tmp"
CACHE_DIRS+=("$rcache_router")
podman-hpc run --rm --net=host --entrypoint "" \\
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \\
    -v "$rcache_router:$rcache_router" \\
    -w "$WORK" \\
    -e HOME="$rcache_router" \\
    -e TMPDIR="$rcache_router/tmp" \\
    -e PYTHONUNBUFFERED=1 \\
    "$IMAGE" \\
    python3 "$WORK/dp_router.py" \\
        --host 0.0.0.0 \\
        --port "$ROUTER_PORT" \\
        --backends "$BACKENDS_CSV" \\
        --token-file "$WORK/endpoint-token" \\
        {router_active_flag} \\
        --stats-log "$WORK/router-${{GROUP_ID}}-${{JOB_TAG}}.tsv" \\
    > "$WORK/router-${{GROUP_ID}}-${{JOB_TAG}}.log" 2>&1 &
ROUTER_PID=$!
PIDS+=("$ROUTER_PID")

until curl -fsS --max-time 3 "http://127.0.0.1:${{ROUTER_PORT}}/health" >/dev/null 2>&1; do
    if ! kill -0 "$ROUTER_PID" 2>/dev/null; then
        echo "ERROR: DP router failed to start!" >&2
        tail -n 40 "$WORK/router-${{GROUP_ID}}-${{JOB_TAG}}.log" >&2 || true
        exit 1
    fi
    sleep 1
done
MAIN_PID="$ROUTER_PID"
"""
    else:
        router_block = """MAIN_PID="${PIDS[0]}"
"""

    return f"""#!/usr/bin/env bash
#SBATCH --job-name=g1-q4-{group_id[:16]}
#SBATCH -A {account}
#SBATCH -C "{constraint}"
#SBATCH -q {qos}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time={wall}
#SBATCH --no-requeue
#SBATCH --output={nersc_work_dir}/slurm-serve-{group_id}-%j.log
#
# Auto-generated Qwen4-35B-A3B Perlmutter Evaluation Server ({group_id})
# Topology: {topo_desc}
set -euo pipefail

WORK={shlex.quote(nersc_work_dir)}
GROUP_ID={shlex.quote(group_id)}
SERVING_KIND={shlex.quote(serving_kind)}
IMAGE={shlex.quote(vllm_image)}
MODEL_PATH={shlex.quote(model_path)}
ROUTER_PORT={int(router_port)}
BASE_PORT={int(replica_port_base)}
DP={int(dp)}
TP={int(tp)}
REASONING_EFFORT={shlex.quote(reasoning_effort)}
CAPTURE_DIR="$WORK/capture/$GROUP_ID"

mkdir -p "$WORK" "$CAPTURE_DIR"
cd "$WORK"

IFS= read -r TOKEN < "$WORK/endpoint-token"
if [[ ! -f "$WORK/active-adapter.txt" ]]; then
    printf 'base\\n' > "$WORK/active-adapter.txt"
fi

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${{#GPU_INDICES[@]}}"
if (( NGPU < 4 )); then
    echo "ERROR: Qwen4 eval server requires 4 GPUs, found $NGPU" >&2
    exit 1
fi

JOB_TAG="${{SLURM_JOB_ID:-local}}"
echo "[$(date -u +%H:%M:%SZ)] Qwen4 Eval Server group=${{GROUP_ID}} kind=${{SERVING_KIND}} dp=${{DP}} tp=${{TP}} node=$(hostname -s) job=${{JOB_TAG}}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv > "$WORK/gpu-device-${{GROUP_ID}}-${{JOB_TAG}}.csv"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw \\
    --format=csv,nounits -l 1 > "$WORK/gpu-telemetry-${{GROUP_ID}}-${{JOB_TAG}}.csv" &
SMI_PID=$!

(
    echo "timestamp_utc,mem_total_mib,mem_used_mib,mem_available_mib"
    while true; do
        ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        read -r tot used avail < <(free -m | awk '/^Mem:/ {{print $2, $3, $7}}')
        echo "${{ts}},${{tot}},${{used}},${{avail}}"
        sleep 5
    done
) > "$WORK/host-ram-${{GROUP_ID}}-${{JOB_TAG}}.csv" &
RAM_PID=$!

PIDS=()
CACHE_DIRS=()
cleanup() {{
    set +e
    for p in "${{PIDS[@]+${{PIDS[@]}}}}"; do
        pkill -TERM -P "$p" 2>/dev/null || true
        kill -TERM "$p" 2>/dev/null || true
    done
    sleep 4
    for p in "${{PIDS[@]+${{PIDS[@]}}}}"; do
        pkill -KILL -P "$p" 2>/dev/null || true
        kill -KILL "$p" 2>/dev/null || true
        wait "$p" 2>/dev/null || true
    done
    pkill -KILL -f "serve_qwen4_vllm.py|dp_router.py|VLLM::EngineCore|VLLM::Worker_" 2>/dev/null || true
    kill "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    wait "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    rm -f "$WORK/ready-${{GROUP_ID}}"
    for d in "${{CACHE_DIRS[@]+${{CACHE_DIRS[@]}}}}"; do
        [[ -n "$d" && "$d" == /tmp/* ]] && rm -rf "$d" 2>/dev/null || true
    done
}}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

QUANT_ARGS=()
if [[ "$SERVING_KIND" == "m2_fp8" ]] && [[ -f "$MODEL_PATH/config.json" ]] && ! grep -q '"quantization_config"' "$MODEL_PATH/config.json"; then
    QUANT_ARGS=(--quantization fp8)
fi

BACKENDS=()
for (( rep=0; rep<DP; rep++ )); do
    devs=()
    for (( j=0; j<TP; j++ )); do
        devs+=("${{GPU_INDICES[$((rep * TP + j))]}}")
    done
    CUDA_DEVS="$(IFS=,; echo "${{devs[*]}}")"
    rport={replica_port_expr}
    BACKENDS+=("http://127.0.0.1:${{rport}}")
    rcache="/tmp/vllm-qwen4-eval-${{JOB_TAG}}-${{GROUP_ID}}-rep${{rep}}"
    mkdir -p "$rcache/vllm" "$rcache/inductor" "$rcache/triton" "$rcache/flashinfer" "$rcache/xdg" "$rcache/tmp"
    CACHE_DIRS+=("$rcache")

    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \\
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \\
        -v "$rcache:$rcache" \\
        -w "$WORK" \\
        -e CUDA_VISIBLE_DEVICES="$CUDA_DEVS" \\
        -e PYTHONPATH="${{G1_REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/G1}}/scripts/eval/qwen4_moe/vllm_patch:${{G1_REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/G1}}" \\
        -e HOME="$rcache" \\
        -e XDG_CACHE_HOME="$rcache/xdg" \\
        -e VLLM_CACHE_ROOT="$rcache/vllm" \\
        -e TORCHINDUCTOR_CACHE_DIR="$rcache/inductor" \\
        -e TRITON_CACHE_DIR="$rcache/triton" \\
        -e FLASHINFER_WORKSPACE_BASE="$rcache/flashinfer" \\
        -e TMPDIR="$rcache/tmp" \\
        -e HF_HUB_OFFLINE=1 \\
        -e TRANSFORMERS_OFFLINE=1 \\
        -e USE_HUB_KERNELS=0 \\
        -e VLLM_NO_USAGE_STATS=1 \\
        -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \\
        -e VLLM_ENGINE_READY_TIMEOUT_S=900 \\
        -e OMP_NUM_THREADS=4 \\
        -e PYTHONUNBUFFERED=1 \\
        "$IMAGE" \\
        python3 "$WORK/serve_qwen4_vllm.py" \\
            --model "$MODEL_PATH" \\
            --served-name "qwen4-${{GROUP_ID}}-rep${{rep}}" \\
            --host {replica_host} \\
            --port "$rport" \\
            --tp "$TP" \\
            --dtype {shlex.quote(dtype)} \\
            "${{QUANT_ARGS[@]+${{QUANT_ARGS[@]}}}}" \\
            --kv-cache-dtype {shlex.quote(kv)} \\
            --engram-cpu-offload \\
            --enable-prefix-caching \\
            --max-model-len {int(max_model_len)} \\
            --max-num-seqs {int(max_num_seqs)} \\
            --limit-mm-image 1 \\
            --gpu-memory-utilization {float(gpu_memory_utilization):.2f} \\
            --reasoning-effort "$REASONING_EFFORT" \\
            --token-file "$WORK/endpoint-token" \\
            --capture-dir "$CAPTURE_DIR" \\
            --capture-logprobs \\
            {extra_flags_shell} \\
        > "$WORK/replica-${{GROUP_ID}}-rep${{rep}}-${{JOB_TAG}}.log" 2>&1 &
    PIDS+=("$!")
    (( rep == 0 && DP > 1 )) && sleep 4
done

deadline=$((SECONDS + 900))
for (( rep=0; rep<DP; rep++ )); do
    rport={replica_port_expr}
    pid="${{PIDS[$rep]}}"
    until curl -fsS --max-time 3 "http://127.0.0.1:${{rport}}/health" >/dev/null 2>&1; do
        if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "ERROR: replica ${{rep}} (port ${{rport}}) failed to boot!" >&2
            tail -n 80 "$WORK/replica-${{GROUP_ID}}-rep${{rep}}-${{JOB_TAG}}.log" >&2 || true
            exit 1
        fi
        sleep 4
    done
    echo "[$(date -u +%H:%M:%SZ)] Replica ${{rep}} healthy on 127.0.0.1:${{rport}}"
done

{router_block}
# Multimodal 1920x1080 smoke verification BEFORE signaling READY (zero-idle GCP guarantee)
podman-hpc run --rm --net=host --entrypoint "" \\
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \\
    "$IMAGE" \\
    python3 - "$ROUTER_PORT" "$TOKEN" "$GROUP_ID" "$WORK/smoke-${{GROUP_ID}}.json" << 'PY'
import base64, io, json, sys, time, urllib.request
from PIL import Image

port, token, group_id, out_path = sys.argv[1:]
img = Image.new("RGB", (1920, 1080), (242, 242, 245))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

prompt = (
    "<|im_start|>system\\n"
    "You are a desktop GUI agent controlling Ubuntu at 1920x1080.\\n"
    "Output a single <tool_call> block.\\n<|im_end|>\\n"
    "<|im_start|>user\\n<|vision_start|><|image_pad|><|vision_end|>"
    "Click the top-left icon at [100, 100].<|im_end|>\\n"
    "<|im_start|>assistant\\n<think>\\n"
)

req = urllib.request.Request(
    f"http://127.0.0.1:{{port}}/generate",
    data=json.dumps({{
        "text": prompt,
        "image_data": [b64],
        "sampling_params": {{"temperature": 0.0, "max_new_tokens": 256}},
    }}).encode("utf-8"),
    headers={{"Content-Type": "application/json", "Authorization": f"Bearer {{token}}"}},
)
t0 = time.monotonic()
with urllib.request.urlopen(req, timeout=240) as resp:
    gen = json.loads(resp.read().decode("utf-8"))
dt = round(time.monotonic() - t0, 3)
txt = str(gen.get("text") or "")
has_think_close = "</think>" in txt
has_tool_call = ("<tool_call>" in txt and "</tool_call>" in txt)
has_eos_leak = ("<|im_end|>" in txt or "<|endoftext|>" in txt)
res = {{
    "group_id": group_id,
    "gen_latency_s": dt,
    "has_think_close": has_think_close,
    "has_tool_call": has_tool_call,
    "has_eos_leak": has_eos_leak,
    "meta_info": gen.get("meta_info", {{}}),
    "text_preview": txt[:400],
}}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2)
if has_eos_leak:
    raise SystemExit("SMOKE FAILED: EOS token leaked into decoded text")
PY

printf 'READY %s %s %s %s\\n' "$GROUP_ID" "$(hostname -s)" "$ROUTER_PORT" "$NGPU" > "$WORK/ready-${{GROUP_ID}}"
echo "[$(date -u +%H:%M:%SZ)] Qwen4 Eval Server READY: group=${{GROUP_ID}} node=$(hostname -s):${{ROUTER_PORT}}"

while [[ ! -f "$WORK/STOP-${{GROUP_ID}}" && ! -f "$WORK/STOP" ]]; do
    if ! kill -0 "$MAIN_PID" 2>/dev/null; then
        echo "ERROR: Primary serving process exited unexpectedly!" >&2
        exit 1
    fi
    sleep 2
done
echo "[$(date -u +%H:%M:%SZ)] Received STOP signal for ${{GROUP_ID}}; exiting cleanly."
"""


# ---------------------------------------------------------------------------
# Slice / Trace Analysis Helpers
# ---------------------------------------------------------------------------


def _extract_turns_from_trace_tar(tar_path: Path) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    if not tar_path.is_file() or tar_path.stat().st_size <= 100:
        return turns
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if member.name.endswith("02_response.txt") or member.name.endswith("response.txt"):
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        turns.append({"response_text": fobj.read().decode("utf-8", errors="replace")})
    except Exception:
        pass
    return turns


def _is_completed_slice(summary_path: Path, expected_tasks: int | None = None) -> bool:
    if not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    per_task = data.get("per_task")
    if not isinstance(per_task, list) or not per_task:
        return False
    if expected_tasks is not None and len(per_task) < int(expected_tasks * 0.85):
        return False
    valid_rate = float(data.get("valid_rate_pct", 0.0))
    return valid_rate >= 85.0


def merge_slice_summaries(
    slice_summaries: Sequence[dict[str, Any]],
    *,
    run_idx: int,
    seed: int,
) -> dict[str, Any]:
    """Merge chunked slice `wave-summary.json` records into one full run summary."""
    by_task: dict[str, dict[str, Any]] = {}
    wall_total = 0.0
    loop_items: list[dict[str, Any]] = []
    parse_errs: list[float] = []
    prem_dones: list[float] = []
    for s in slice_summaries:
        for row in s.get("per_task") or []:
            tid = str(row.get("task_id") or "").strip()
            if tid:
                by_task[tid] = dict(row)
        if s.get("wall_seconds") is not None:
            wall_total += float(s["wall_seconds"])
        if isinstance(s.get("loop_metrics"), dict):
            loop_items.append(s["loop_metrics"])
        bc = s.get("behavioral_canaries") or {}
        if bc.get("parse_error_rate_pct") is not None:
            parse_errs.append(float(bc["parse_error_rate_pct"]))
        if bc.get("premature_done_of_failures_pct") is not None:
            prem_dones.append(float(bc["premature_done_of_failures_pct"]))

    per_task = [by_task[k] for k in sorted(by_task)]
    n_tasks = len(per_task)
    solves = sum(1 for x in per_task if int(x.get("solved", 0)) >= 1)
    valid_tasks = sum(1 for x in per_task if int(x.get("valid", 1)) >= 1)
    parse_err_mean = statistics.mean(parse_errs) if parse_errs else 0.0
    prem_done_mean = statistics.mean(prem_dones) if prem_dones else 0.0

    return {
        "run_idx": run_idx,
        "seed": seed,
        "n_tasks": n_tasks,
        "valid_tasks": valid_tasks,
        "solves": solves,
        "pass_at_1_pct": round(100.0 * solves / max(1, n_tasks), 2),
        "valid_rate_pct": round(100.0 * valid_tasks / max(1, n_tasks), 2),
        "parse_valid_pct": round(100.0 - parse_err_mean, 2),
        "premature_done_of_failures_pct": round(prem_done_mean, 2),
        "wall_seconds": round(wall_total, 1),
        "loop_metrics": _merge_loop_metrics_list(loop_items),
        "per_task": per_task,
    }


# ---------------------------------------------------------------------------
# Unified Orchestrator Session (Dry-Run + Live Zero-Idle Perlmutter/GCP)
# ---------------------------------------------------------------------------


class Qwen4EvalSuiteSession:
    """Unified Stage 7C / Stage 8 / Stage 9A orchestrator with zero-idle GCP & $0/hr teardown."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.mode: str = str(args.mode)
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode={self.mode!r}; expected one of {VALID_MODES}")

        raw_specs = list(args.arm or []) + list(args.checkpoint or [])
        if not raw_specs:
            raise ValueError("Provide at least one --arm (or --checkpoint) specification")
        self.arms: list[ArmSpec] = parse_arm_specs(
            raw_specs,
            default_runs=int(args.default_runs),
            default_bf16_model=str(args.bf16_model_path),
            default_fp8_model=str(args.fp8_model_path),
        )
        if self.mode == "entropy-audit-eval64":
            non_m1 = [a.name for a in self.arms if a.serving_kind != "m1_bf16_lora"]
            if non_m1:
                raise ValueError(
                    f"--mode entropy-audit-eval64 runs on ONE shared M1 BF16+LoRA server; "
                    f"got non-M1 arm(s): {non_m1}"
                )

        self.run_dir = Path(args.run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.splits_dir = self.run_dir / "splits"
        self.sbatch_dir = self.run_dir / "sbatch"
        self.sbatch_dir.mkdir(parents=True, exist_ok=True)

        self.nersc_work_dir = resolve_remote_work_dir(str(args.nersc_work))
        self.gcp_project = str(args.gcp_project)
        self.gcp_zone = str(args.gcp_zone)
        self.gcp_vm = str(args.gcp_vm)
        self.gcp_rollout_machine = str(
            getattr(args, "gcp_machine_type", DEFAULT_GCP_ROLLOUT_MACHINE) or DEFAULT_GCP_ROLLOUT_MACHINE
        )
        self.gcp_run = str(args.gcp_run)
        self.gssh = [
            "gcloud",
            "compute",
            "ssh",
            self.gcp_vm,
            f"--project={self.gcp_project}",
            f"--zone={self.gcp_zone}",
            "--quiet",
            "--tunnel-through-iap",
            "--strict-host-key-checking=yes",
            "--ssh-flag=-o ConnectTimeout=25",
            "--ssh-flag=-o ServerAliveInterval=30",
            "--ssh-flag=-o ServerAliveCountMax=6",
        ]

        self.token_path = self.run_dir / "endpoint-token"
        if not args.dry_run:
            if not self.token_path.exists():
                self.token_path.write_text(secrets.token_hex(24) + "\n", encoding="utf-8")
                os.chmod(self.token_path, 0o600)
            self.token = self.token_path.read_text(encoding="utf-8").strip()
        else:
            self.token = "<DRY_RUN_TOKEN>"

        self.owned_job_ids: set[str] = set()
        self.active_job_id: str | None = None
        self.active_group_id: str | None = None
        self.tunnel_proc: subprocess.Popen | None = None
        self.relay_proc: subprocess.Popen | None = None
        self.gcp_started = False
        self.gcp_ever_started = False
        self.gcp_boot_monotonic: float | None = None

    def _serving_groups(self) -> list[tuple[str, str, str, list[ArmSpec]]]:
        """Group arms by serving group so all M1 BF16+LoRA arms share ONE Perlmutter job."""
        grouped: dict[str, list[ArmSpec]] = {}
        meta: dict[str, tuple[str, str]] = {}
        for arm in self.arms:
            if arm.serving_group not in grouped:
                grouped[arm.serving_group] = []
                meta[arm.serving_group] = (arm.serving_kind, arm.model_path)
            grouped[arm.serving_group].append(arm)
        return [
            (gid, meta[gid][0], meta[gid][1], arms_list)
            for gid, arms_list in grouped.items()
        ]

    def _prepare_splits(self) -> dict[str, Any]:
        splits_json = Path(self.args.splits_json)
        if self.mode == "osworld-328":
            manifest = build_osworld328_slices(
                splits_json,
                self.splits_dir,
                n_slices=int(self.args.num_slices),
            )
            return {"split_type": "osworld_328", "osworld328": manifest}

        halves = build_eval64_halves(splits_json, self.splits_dir)
        out: dict[str, Any] = {"split_type": "eval64", "eval64": halves}
        if self.mode == "entropy-audit-eval64" and int(self.args.pass_at_k) > 1 and int(self.args.pass_at_k_tasks) > 0:
            passk_manifest = build_eval64_pass_at_k_subset(
                splits_json,
                self.splits_dir,
                num_tasks=int(self.args.pass_at_k_tasks),
            )
            out["pass_at_k_subset"] = passk_manifest
        return out

    def _slice_plan_for_mode(self, splits_info: dict[str, Any]) -> list[dict[str, Any]]:
        if self.mode == "osworld-328":
            return list(splits_info["osworld328"]["slices"])
        # For eval64 modes, run Half A + Half B (32 + 32 = 64) for clean 32-container saturation & resume.
        h = splits_info["eval64"]
        return [
            {
                "slice_idx": 0,
                "count": int(h["half_a"]["count"]),
                "parquet": h["half_a"]["parquet"],
                "parquet_name": "eval64_half_a.parquet",
                "task_ids": h["half_a"]["task_ids"],
            },
            {
                "slice_idx": 1,
                "count": int(h["half_b"]["count"]),
                "parquet": h["half_b"]["parquet"],
                "parquet_name": "eval64_half_b.parquet",
                "task_ids": h["half_b"]["task_ids"],
            },
        ]

    def _gcp_lifecycle_commands(self) -> dict[str, list[str]]:
        cloud = [f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet"]
        return {
            "resize_for_rollout": [
                "gcloud", "compute", "instances", "set-machine-type", self.gcp_vm,
                *cloud, f"--machine-type={self.gcp_rollout_machine}",
            ],
            "start_for_rollout": [
                "gcloud", "compute", "instances", "start", self.gcp_vm, *cloud,
            ],
            "stop_teardown": [
                "gcloud", "compute", "instances", "stop", self.gcp_vm, *cloud,
            ],
            "restore_idle_machine": [
                "gcloud", "compute", "instances", "set-machine-type", self.gcp_vm,
                *cloud, f"--machine-type={DEFAULT_GCP_IDLE_MACHINE}",
            ],
        }

    def run_dry_run(self) -> dict[str, Any]:
        """Generate complete execution plan, Slurm scripts, and split parquets with ZERO SSH/gcloud calls."""
        splits_info = self._prepare_splits()
        slices = self._slice_plan_for_mode(splits_info)
        groups = self._serving_groups()

        sbatch_records: list[dict[str, Any]] = []
        total_eval_rollouts = 0
        resumed_slices = 0

        arm_plans: list[dict[str, Any]] = []
        for gid, skind, mpath, g_arms in groups:
            if not self.args.no_resume:
                all_group_done = True
                for arm in g_arms:
                    for run_idx in range(arm.runs):
                        for sl in slices:
                            s_idx = int(sl["slice_idx"])
                            s_summary_path = self.run_dir / "arms" / arm.name / f"run_{run_idx}" / f"slice_{s_idx}" / "wave-summary.json"
                            if not _is_completed_slice(s_summary_path, expected_tasks=int(sl["count"])):
                                all_group_done = False
                                break
                        if not all_group_done:
                            break
                    if all_group_done and "pass_at_k_subset" in splits_info:
                        pk_info = splits_info["pass_at_k_subset"]
                        pk_summary_path = self.run_dir / "arms" / arm.name / f"pass_at_{int(self.args.pass_at_k)}" / "wave-summary.json"
                        if not _is_completed_slice(pk_summary_path, expected_tasks=int(pk_info["count"])):
                            all_group_done = False
                    if not all_group_done:
                        break
                if all_group_done:
                    log(f"[{gid}] All slices for {[a.name for a in g_arms]} already completed on disk — skipping Perlmutter boot!")
                    for arm in g_arms:
                        for run_idx in range(arm.runs):
                            seed = int(self.args.seed) + run_idx
                            slice_results = [
                                json.loads(
                                    (self.run_dir / "arms" / arm.name / f"run_{run_idx}" / f"slice_{int(sl['slice_idx'])}" / "wave-summary.json").read_text(encoding="utf-8")
                                )
                                for sl in slices
                            ]
                            merged_run = merge_slice_summaries(slice_results, run_idx=run_idx, seed=seed)
                            atomic_write(
                                self.run_dir / "arms" / arm.name / f"run_{run_idx}" / "run-summary.json",
                                json.dumps(merged_run, indent=2) + "\n",
                            )
                            arm_run_summaries[arm.name].append(merged_run)
                        if "pass_at_k_subset" in splits_info:
                            pk_summary_path = self.run_dir / "arms" / arm.name / f"pass_at_{int(self.args.pass_at_k)}" / "wave-summary.json"
                            pk_raw = json.loads(pk_summary_path.read_text(encoding="utf-8"))
                            passk_by_arm[arm.name] = compute_dataset_pass_at_k(
                                pk_raw.get("per_task") or [],
                                k=int(self.args.pass_at_k),
                            )
                    continue

            sbatch_text = build_perlmutter_serve_sbatch(
                group_id=gid,
                serving_kind=skind,
                model_path=mpath,
                nersc_work_dir=self.nersc_work_dir,
                vllm_image=str(self.args.vllm_image),
                account=str(self.args.slurm_account),
                constraint=str(self.args.slurm_constraint),
                qos=str(self.args.slurm_qos),
                wall=str(self.args.wall),
                kv_cache_dtype=str(self.args.kv_cache_dtype),
                mtp_tokens=int(self.args.mtp_tokens),
                reasoning_effort=str(self.args.reasoning_effort),
                max_model_len=int(self.args.max_model_len),
                max_num_seqs=int(self.args.max_num_seqs),
                gpu_memory_utilization=float(self.args.gpu_memory_utilization),
                max_lora_rank=int(self.args.max_lora_rank),
                max_loras=int(self.args.max_loras),
                w4a16_topology=str(self.args.w4a16_topology),
                enforce_eager=bool(self.args.enforce_eager),
            )
            sbatch_path = atomic_write(self.sbatch_dir / f"perlmutter-serve-{gid}.sbatch", sbatch_text)
            sbatch_records.append(
                {
                    "group_id": gid,
                    "serving_kind": skind,
                    "model_path": mpath,
                    "arms": [a.name for a in g_arms],
                    "zero_restart_hotswap": skind == "m1_bf16_lora" and len(g_arms) > 1,
                    "sbatch_path": str(sbatch_path),
                }
            )
            for arm in g_arms:
                runs_plan: list[dict[str, Any]] = []
                for run_idx in range(arm.runs):
                    seed = int(self.args.seed) + run_idx
                    slice_statuses: list[dict[str, Any]] = []
                    for sl in slices:
                        s_idx = int(sl["slice_idx"])
                        s_path = (
                            self.run_dir / "arms" / arm.name / f"run_{run_idx}" / f"slice_{s_idx}" / "wave-summary.json"
                        )
                        completed = (not self.args.no_resume) and _is_completed_slice(
                            s_path, expected_tasks=int(sl["count"])
                        )
                        if completed:
                            resumed_slices += 1
                        else:
                            total_eval_rollouts += int(sl["count"])
                        slice_statuses.append(
                            {
                                "slice_idx": s_idx,
                                "parquet_name": sl["parquet_name"],
                                "task_count": int(sl["count"]),
                                "already_completed_resume_skip": completed,
                            }
                        )
                    runs_plan.append({"run_idx": run_idx, "seed": seed, "slices": slice_statuses})

                passk_plan: dict[str, Any] | None = None
                if "pass_at_k_subset" in splits_info:
                    k_val = int(self.args.pass_at_k)
                    n_pk = int(splits_info["pass_at_k_subset"]["count"])
                    total_eval_rollouts += n_pk * k_val
                    passk_plan = {
                        "k": k_val,
                        "temperature": float(self.args.pass_at_k_temp),
                        "top_p": float(self.args.pass_at_k_top_p),
                        "num_tasks": n_pk,
                        "total_episodes": n_pk * k_val,
                        "parquet_name": splits_info["pass_at_k_subset"]["parquet_name"],
                    }

                arm_plans.append(
                    {
                        **arm.to_dict(),
                        "runs_plan": runs_plan,
                        "pass_at_k_plan": passk_plan,
                    }
                )

        entropy_audit_rows = 0
        if self.args.entropy_audit_jsonl and Path(self.args.entropy_audit_jsonl).is_file():
            entropy_audit_rows = len(load_entropy_audit_jsonl(Path(self.args.entropy_audit_jsonl)))

        plan: dict[str, Any] = {
            "schema_version": 1,
            "timestamp_utc": utc_now(),
            "dry_run": True,
            "mode": self.mode,
            "run_dir": str(self.run_dir),
            "nersc_work_dir": self.nersc_work_dir,
            "perlmutter": {
                "account": self.args.slurm_account,
                "constraint": self.args.slurm_constraint,
                "qos": self.args.slurm_qos,
                "wall": self.args.wall,
                "vllm_image": self.args.vllm_image,
                "kv_cache_dtype": self.args.kv_cache_dtype,
                "engram_cpu_offload": True,
                "serving_groups": sbatch_records,
            },
            "gcp": {
                "project": self.gcp_project,
                "zone": self.gcp_zone,
                "vm": self.gcp_vm,
                "rollout_machine_type": self.gcp_rollout_machine,
                "idle_machine_type": DEFAULT_GCP_IDLE_MACHINE,
                "zero_idle_boot_gate": "Perlmutter /health + 1920x1080 multimodal smoke PASS before GCP start",
                "guaranteed_teardown": "try/finally STOP GCP VM & restore n2-standard-4 + Perlmutter scancel",
                "commands": self._gcp_lifecycle_commands(),
            },
            "splits": {
                "split_type": splits_info["split_type"],
                "tasks_per_run": sum(int(s["count"]) for s in slices),
                "num_slices": len(slices),
                "slice_counts": [int(s["count"]) for s in slices],
                "pass_at_k_tasks": int(splits_info["pass_at_k_subset"]["count"])
                if "pass_at_k_subset" in splits_info
                else 0,
            },
            "arms": arm_plans,
            "totals": {
                "num_arms": len(self.arms),
                "num_serving_groups": len(groups),
                "total_scheduled_episodes": total_eval_rollouts,
                "resumed_skipped_slices": resumed_slices,
                "entropy_audit_jsonl_rows": entropy_audit_rows,
            },
            "retention_threshold": float(self.args.retention_threshold),
        }

        plan_path = atomic_write(
            self.run_dir / "eval-suite-dry-run-plan.json",
            json.dumps(plan, indent=2) + "\n",
        )
        log(
            f"[DRY-RUN] mode={self.mode} arms={len(self.arms)} groups={len(groups)} "
            f"tasks/run={plan['splits']['tasks_per_run']} episodes={total_eval_rollouts} -> {plan_path}"
        )
        return plan

    # ---- Live Perlmutter + GCP Execution Primitives ----

    def gcp_ssh(
        self,
        command: str,
        *,
        extra_flags: list[str] | None = None,
        check: bool = True,
        timeout: int = 300,
        retries: int = 3,
    ) -> subprocess.CompletedProcess:
        cmd = list(self.gssh)
        if extra_flags:
            cmd.extend(extra_flags)
        cmd.append(f"--command={command}")
        last = None
        for attempt in range(1, retries + 1):
            res = run_cmd(cmd, check=False, timeout=timeout)
            last = res
            if res.returncode == 0 or not check:
                return res
            log(f"gssh retry {attempt}/{retries} rc={res.returncode}")
            time.sleep(3 * attempt)
        assert last is not None
        raise subprocess.CalledProcessError(last.returncode, cmd, output=last.stdout)

    def stage_perlmutter_files(self) -> None:
        log(f"Staging serve_qwen4_vllm.py, dp_router.py, and token to {self.nersc_work_dir}...")
        nersc_exec(f'mkdir -p "{self.nersc_work_dir}" && rm -f "{self.nersc_work_dir}"/STOP* "{self.nersc_work_dir}"/ready-*')
        for local_p, remote_name in (
            (QWEN4_DIR / "serve_qwen4_vllm.py", "serve_qwen4_vllm.py"),
            (STAGE2_DIR / "dp_router.py", "dp_router.py"),
        ):
            subprocess.run(
                NSSH + [f'cat > "{self.nersc_work_dir}/{remote_name}" && chmod +x "{self.nersc_work_dir}/{remote_name}"'],
                input=local_p.read_bytes(),
                check=True,
                timeout=60,
            )
        subprocess.run(
            NSSH + [f'umask 077 && cat > "{self.nersc_work_dir}/endpoint-token"'],
            input=(self.token + "\n").encode("utf-8"),
            check=True,
            timeout=30,
        )

    def set_remote_active_adapter(self, directive: str) -> None:
        """Atomically update `active-adapter.txt` on Perlmutter for 0s LoRA hot-swap."""
        log(f"Atomic 0s hot-swap active-adapter.txt -> {directive}")
        nersc_exec(
            f'printf "%s\\n" {shlex.quote(directive)} > "{self.nersc_work_dir}/active-adapter.txt.tmp" '
            f'&& mv -f "{self.nersc_work_dir}/active-adapter.txt.tmp" "{self.nersc_work_dir}/active-adapter.txt"',
            timeout=30,
        )

    def start_serving_group(self, gid: str, sbatch_text: str) -> tuple[str, str, int]:
        remote_sbatch = f"{self.nersc_work_dir}/serve-{gid}.sbatch"
        subprocess.run(
            NSSH + [f'cat > "{remote_sbatch}" && chmod +x "{remote_sbatch}"'],
            input=sbatch_text.encode("utf-8"),
            check=True,
            timeout=60,
        )
        nersc_exec(f'rm -f "{self.nersc_work_dir}/STOP-{gid}" "{self.nersc_work_dir}/STOP" "{self.nersc_work_dir}/ready-{gid}"')
        if str(self.args.slurm_qos).strip().lower() == "interactive":
            jname = f"g1-q4-{gid[:16]}"
            salloc_log = f"{self.nersc_work_dir}/salloc-serve-{gid}-{int(time.time())}.log"
            log(f"[{gid}] Allocating 4x A100-80GB interactive node (qos=interactive, wall={self.args.wall})...")
            nersc_exec(
                f'(setsid nohup salloc -A {shlex.quote(str(self.args.slurm_account))} '
                f'-C {shlex.quote(str(self.args.slurm_constraint))} -q interactive '
                f'--nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 '
                f'--time={shlex.quote(str(self.args.wall))} -J {shlex.quote(jname)} '
                f'srun --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 bash {shlex.quote(remote_sbatch)} '
                f'> {shlex.quote(salloc_log)} 2>&1 < /dev/null &) >/dev/null 2>&1',
                timeout=60,
            )
            jid = ""
            jid_deadline = time.monotonic() + 240
            while time.monotonic() < jid_deadline:
                qout = nersc_exec(f'squeue -u $USER -n {shlex.quote(jname)} -h -o "%i %T %N"', check=False, timeout=45)
                for ln in qout.splitlines():
                    parts = ln.strip().split()
                    if len(parts) >= 2 and parts[0].isdigit():
                        jid = parts[0]
                        break
                if jid:
                    break
                time.sleep(3)
            if not jid:
                tail = nersc_exec(f"tail -n 40 {shlex.quote(salloc_log)} 2>/dev/null || true", check=False)
                raise RuntimeError(f"Interactive salloc for {gid} did not appear in squeue!\n{tail}")
        else:
            out = nersc_exec(f'sbatch --parsable "{remote_sbatch}"', timeout=60).strip()
            jid = out.splitlines()[-1].split(";", 1)[0].strip()
            if not jid.isdigit():
                raise RuntimeError(f"Unexpected sbatch output for {gid}: {out!r}")
        self.owned_job_ids.add(jid)
        self.active_job_id = jid
        self.active_group_id = gid
        log(f"[{gid}] Submitted Perlmutter job={jid} (qos={self.args.slurm_qos}); waiting for /health + 1920x1080 smoke...")

        deadline = time.monotonic() + int(self.args.serve_boot_timeout)
        while time.monotonic() < deadline:
            poll = nersc_exec(
                f'if [ -f "{self.nersc_work_dir}/ready-{gid}" ]; then cat "{self.nersc_work_dir}/ready-{gid}"; '
                f'else st=$(squeue -h -j {jid} -o "%T %M %R" 2>/dev/null | head -n 1); '
                f'if [ -n "$st" ]; then echo "STATE:$st"; else echo "STATE:GONE"; fi; fi',
                check=False,
                timeout=45,
            )
            lines = [ln.strip() for ln in poll.splitlines() if ln.strip()]
            tail = lines[-1] if lines else ""
            if tail.startswith(f"READY {gid} "):
                parts = tail.split()
                node, port = parts[2], int(parts[3])
                log(f"[{gid}] Perlmutter READY on {node}:{port} (smoke verified!)")
                smoke_txt = nersc_exec(f'cat "{self.nersc_work_dir}/smoke-{gid}.json" 2>/dev/null || true', check=False)
                if "{" in smoke_txt:
                    atomic_write(self.run_dir / f"smoke-{gid}.json", smoke_txt[smoke_txt.index("{") :])
                return jid, node, port
            if "STATE:GONE" in tail:
                err_tail = nersc_exec(
                    f'tail -n 80 "{self.nersc_work_dir}/slurm-serve-{gid}-{jid}.log" 2>/dev/null || true',
                    check=False,
                )
                raise RuntimeError(f"Perlmutter job {jid} ({gid}) exited before READY!\n{err_tail}")
            time.sleep(8)
        raise TimeoutError(f"Timed out waiting for Perlmutter READY for {gid} (job={jid})")

    def stop_serving_group(self, gid: str | None, jid: str | None) -> None:
        self.stop_tunnel_and_relay()
        if gid:
            nersc_exec(f'touch "{self.nersc_work_dir}/STOP-{gid}"', check=False, timeout=30)
        if jid:
            nersc_exec(f"scancel {jid} 2>/dev/null || true", check=False, timeout=30)
            self.owned_job_ids.discard(jid)
        if self.active_job_id == jid:
            self.active_job_id = None
            self.active_group_id = None

    def start_tunnel_and_relay(self, node: str, remote_port: int) -> None:
        self.stop_tunnel_and_relay()
        tport = int(self.args.tunnel_port)
        rport = int(self.args.relay_port)
        self.tunnel_proc = subprocess.Popen(
            [
                "ssh",
                "-N",
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=6",
                "-L",
                f"127.0.0.1:{tport}:{node}:{remote_port}",
                "perlmutter",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        arm_file = self.run_dir / "current-arm.log"
        if not arm_file.exists():
            atomic_write(arm_file, "init\n")
        relay_log = (self.run_dir / "relay.log").open("ab")
        self.relay_proc = subprocess.Popen(
            [
                sys.executable,
                str(STAGE1_DIR / "relay.py"),
                str(self.token_path),
                str(self.run_dir / "model-requests.jsonl"),
                str(arm_file),
                str(tport),
                str(rport),
            ],
            stdout=relay_log,
            stderr=relay_log,
        )
        for _ in range(30):
            res = run_cmd(["curl", "-fsS", "--max-time", "3", f"http://127.0.0.1:{rport}/health"], check=False)
            if res.returncode == 0:
                log(f"Tunnel + relay healthy on 127.0.0.1:{rport} -> {node}:{remote_port}")
                return
            time.sleep(1)
        raise RuntimeError("Tunnel/relay failed health check")

    def stop_tunnel_and_relay(self) -> None:
        for proc in (self.relay_proc, self.tunnel_proc):
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self.relay_proc = None
        self.tunnel_proc = None

    def ensure_gcp_ready_and_stage_splits(self) -> None:
        if self.gcp_started:
            return
        log(f"Zero-idle boot: starting GCP {self.gcp_project}/{self.gcp_vm} ({self.gcp_rollout_machine})...")
        cloud = [f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet"]
        st = run_cmd(
            ["gcloud", "compute", "instances", "describe", self.gcp_vm, *cloud, "--format=value(status,machineType.basename())"],
            timeout=60,
        ).stdout.decode().strip().split()
        status, mtype = (st[0], st[1]) if len(st) >= 2 else ("UNKNOWN", "")
        if status == "TERMINATED" and mtype != self.gcp_rollout_machine:
            self.gcp_ever_started = True
            run_cmd(
                ["gcloud", "compute", "instances", "set-machine-type", self.gcp_vm, *cloud, f"--machine-type={self.gcp_rollout_machine}"],
                timeout=180,
            )
        if status != "RUNNING":
            self.gcp_ever_started = True
            run_cmd(["gcloud", "compute", "instances", "start", self.gcp_vm, *cloud], timeout=240)
        self.gcp_started = True
        self.gcp_ever_started = True
        self.gcp_boot_monotonic = time.monotonic()
        time.sleep(8)
        for _ in range(25):
            r = self.gcp_ssh("sudo -n docker info >/dev/null && echo GCP_OK", check=False, timeout=45, retries=1)
            if r.returncode == 0:
                break
            time.sleep(4)
        else:
            raise RuntimeError("GCP VM SSH/Docker readiness check timed out")

        self.gcp_ssh('mkdir -p "$HOME/g1-stage3-rl/splits/eval_suite"', timeout=60)
        for local_p, remote_dst in (
            (QWEN4_DIR / "desktop.use.highr.i1.reasoning.qwen4.yaml", "$HOME/g1-stage3-rl/desktop.use.highr.i1.reasoning.qwen4.yaml"),
            (STAGE4_MA_DIR / "run_rollout_stage4.py", "$HOME/g1-stage3-rl/run_rollout_stage4.py"),
        ):
            subprocess.run(
                self.gssh + [f'--command=cat > "{remote_dst}" && chmod +x "{remote_dst}"'],
                input=local_p.read_bytes(),
                check=True,
                timeout=90,
            )
        splits_tar = subprocess.check_output(["tar", "-czf", "-", "-C", str(self.splits_dir), "."])
        run_cmd(
            self.gssh + ['--command=tar -xzf - -C "$HOME/g1-stage3-rl/splits/eval_suite"'],
            input_bytes=splits_tar,
            timeout=90,
        )
        log("Staged Qwen4 YAML, rollout runner, and split parquets onto GCP VM.")

    def prune_gcp_docker(self) -> None:
        self.gcp_ssh(
            'orphans=$(sudo -n docker ps -aq --filter name=lite-env); '
            'if [ -n "$orphans" ]; then sudo -n docker rm -f -v $orphans >/dev/null; fi; '
            'sudo -n docker system prune -f --volumes >/dev/null 2>&1 || true',
            check=False,
            timeout=90,
            retries=2,
        )

    def recycle_gcp_if_near_autostop(self, max_uptime_s: float = 4800.0) -> None:
        """Proactively reboot GCP VM before its 7200s auto-stop cap (resets uptime to 0s)."""
        if not self.gcp_started or self.gcp_boot_monotonic is None:
            return
        uptime_s = time.monotonic() - self.gcp_boot_monotonic
        if uptime_s < max_uptime_s:
            return
        log(
            f"GCP VM uptime={uptime_s:.0f}s >= {max_uptime_s:.0f}s (7200s auto-stop guard); "
            f"recycling {self.gcp_vm} cleanly before next slice..."
        )
        cloud = [f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet"]
        run_cmd(["gcloud", "compute", "instances", "stop", self.gcp_vm, *cloud], timeout=240)
        run_cmd(["gcloud", "compute", "instances", "start", self.gcp_vm, *cloud], timeout=240)
        self.gcp_boot_monotonic = time.monotonic()
        time.sleep(8)
        for _ in range(25):
            r = self.gcp_ssh("sudo -n docker info >/dev/null && echo GCP_OK", check=False, timeout=45, retries=1)
            if r.returncode == 0:
                log("GCP VM recycle complete (fresh 0s uptime, Docker healthy).")
                return
            time.sleep(4)
        raise RuntimeError("GCP VM SSH/Docker readiness check timed out after 7200s-guard recycle")

    def run_gcp_slice(
        self,
        *,
        arm_name: str,
        tag: str,
        parquet_name: str,
        out_dir: Path,
        seed: int,
        group_size: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write(self.run_dir / "current-arm.log", f"{arm_name}:{tag}\n")
        self.recycle_gcp_if_near_autostop()
        self.prune_gcp_docker()
        rport = int(self.args.relay_port)
        sampling_json = json.dumps(
            {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_new_tokens": int(self.args.max_new_tokens),
            },
            separators=(",", ":"),
        )
        remote_cmd = f"""
set -euo pipefail
stage="$HOME/g1-stage3-rl"
suite="$HOME/g1-public-five-20261126/cua"
proc="$HOME/g1-public-five-20261126/processor"
out="$stage/{self.gcp_run}/{arm_name}/{tag}"
mkdir -p "$out"
curl -fsS --max-time 6 http://127.0.0.1:30012/health >/dev/null
cd "$suite"
sudo -n env \\
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \\
    G1_BOOT_PARALLELISM={int(self.args.boot_parallelism)} G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \\
    timeout --signal=TERM --kill-after=30 {int(self.args.rollout_timeout)} \\
    "$suite/.venv/bin/python" "$stage/run_rollout_stage4.py" \\
    --model-id Qwen/Qwen3.5-4B --model-path "$proc" \\
    --env-id lite.osworld --sglang-server-url http://127.0.0.1:30012 \\
    --prompt-data "$stage/splits/eval_suite/{parquet_name}" \\
    --group-size {int(group_size)} --seed {int(seed)} --concurrency {int(self.args.concurrency)} \\
    --config-path "$stage/desktop.use.highr.i1.reasoning.qwen4.yaml" \\
    --sampling-kwargs {shlex.quote(sampling_json)} \\
    --log-root "$out/rollout" --save-video false \\
    --min-valid-frac 0.85 --max-attempts 3
"""
        t0 = time.monotonic()
        res = self.gcp_ssh(
            remote_cmd,
            extra_flags=[
                "--ssh-flag=-o ExitOnForwardFailure=yes",
                f"--ssh-flag=-R 127.0.0.1:30012:127.0.0.1:{rport}",
            ],
            check=False,
            timeout=int(self.args.rollout_timeout) + 300,
            retries=1,
        )
        dt = round(time.monotonic() - t0, 1)
        (out_dir / "rollout-stdout.log").write_bytes(res.stdout or b"")

        tar_path = out_dir / "traces-text.tar.gz"
        for tar_attempt in range(1, 4):
            tar_proc = subprocess.run(
                self.gssh
                + [
                    f'--command=cd "$HOME/g1-stage3-rl/{self.gcp_run}/{arm_name}/{tag}" '
                    f'&& sudo -n tar --exclude="*.png" --exclude="*.jpg" --exclude="*.mp4" -czf - --ignore-failed-read rollout'
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=240,
            )
            if tar_proc.stdout and len(tar_proc.stdout) > 100:
                tar_path.write_bytes(tar_proc.stdout)
                break
            log(f"[{arm_name}/{tag}] tar download attempt {tar_attempt}/3 returned rc={tar_proc.returncode}, bytes={len(tar_proc.stdout or b'')}; retrying...")
            time.sleep(5 * tar_attempt)
        if tar_path.is_file() and tar_path.stat().st_size > 100:
            self.gcp_ssh(
                f'sudo -n rm -rf "$HOME/g1-stage3-rl/{self.gcp_run}/{arm_name}/{tag}"',
                check=False,
                timeout=60,
                retries=1,
            )

        summary_path = out_dir / "wave-summary.json"
        if tar_path.is_file() and tar_path.stat().st_size > 100:
            run_cmd(
                [
                    sys.executable,
                    str(STAGE3_DIR / "analyze_wave.py"),
                    "--traces",
                    str(tar_path),
                    "--out-summary",
                    str(summary_path),
                ],
                check=False,
                timeout=120,
            )
        if not summary_path.is_file():
            raise RuntimeError(f"[{arm_name}/{tag}] Missing wave-summary.json (rc={res.returncode})")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["wall_seconds"] = dt
        summary["rc"] = res.returncode
        summary["loop_metrics"] = summarize_turns_loop_metrics(_extract_turns_from_trace_tar(tar_path))
        atomic_write(summary_path, json.dumps(summary, indent=2) + "\n")
        return summary

    def teardown(self) -> None:
        if self.args.dry_run:
            return
        log("=== GUARANTEED $0/hr TEARDOWN STARTING ===")
        self.stop_tunnel_and_relay()
        if not self.args.keep_slurm_alive:
            for jid in list(self.owned_job_ids):
                try:
                    nersc_exec(
                        f'touch "{self.nersc_work_dir}/STOP"; scancel {jid} 2>/dev/null || true',
                        check=False,
                        timeout=30,
                    )
                except Exception as exc:
                    log(f"Warning canceling Perlmutter job {jid}: {exc}")
            self.owned_job_ids.clear()
        if self.gcp_ever_started and not self.args.keep_gcp_alive:
            cloud = [f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet"]
            try:
                run_cmd(["gcloud", "compute", "instances", "stop", self.gcp_vm, *cloud], check=False, timeout=240)
                run_cmd(
                    ["gcloud", "compute", "instances", "set-machine-type", self.gcp_vm, *cloud, f"--machine-type={DEFAULT_GCP_IDLE_MACHINE}"],
                    check=False,
                    timeout=120,
                )
                st = run_cmd(
                    ["gcloud", "compute", "instances", "describe", self.gcp_vm, *cloud, "--format=value(status,machineType.basename())"],
                    check=False,
                    timeout=60,
                ).stdout.decode().strip()
                log(f"GCP final status ({self.gcp_project}/{self.gcp_vm}): {st}")
            except Exception as exc:
                log(f"Warning tearing down GCP VM: {exc}")
        log("=== TEARDOWN COMPLETE ===")

    def run(self) -> dict[str, Any]:
        if self.args.dry_run:
            return self.run_dry_run()

        splits_info = self._prepare_splits()
        slices = self._slice_plan_for_mode(splits_info)
        groups = self._serving_groups()
        self.stage_perlmutter_files()

        arm_run_summaries: dict[str, list[dict[str, Any]]] = defaultdict(list)
        passk_by_arm: dict[str, dict[str, Any]] = {}

        for gid, skind, mpath, g_arms in groups:
            if not self.args.no_resume:
                all_group_done = True
                for arm in g_arms:
                    for run_idx in range(arm.runs):
                        for sl in slices:
                            s_idx = int(sl["slice_idx"])
                            s_summary_path = self.run_dir / "arms" / arm.name / f"run_{run_idx}" / f"slice_{s_idx}" / "wave-summary.json"
                            if not _is_completed_slice(s_summary_path, expected_tasks=int(sl["count"])):
                                all_group_done = False
                                break
                        if not all_group_done:
                            break
                    if all_group_done and "pass_at_k_subset" in splits_info:
                        pk_info = splits_info["pass_at_k_subset"]
                        pk_summary_path = self.run_dir / "arms" / arm.name / f"pass_at_{int(self.args.pass_at_k)}" / "wave-summary.json"
                        if not _is_completed_slice(pk_summary_path, expected_tasks=int(pk_info["count"])):
                            all_group_done = False
                    if not all_group_done:
                        break
                if all_group_done:
                    log(f"[{gid}] All slices for {[a.name for a in g_arms]} already completed on disk — skipping Perlmutter boot!")
                    for arm in g_arms:
                        for run_idx in range(arm.runs):
                            seed = int(self.args.seed) + run_idx
                            slice_results = [
                                json.loads(
                                    (self.run_dir / "arms" / arm.name / f"run_{run_idx}" / f"slice_{int(sl['slice_idx'])}" / "wave-summary.json").read_text(encoding="utf-8")
                                )
                                for sl in slices
                            ]
                            merged_run = merge_slice_summaries(slice_results, run_idx=run_idx, seed=seed)
                            atomic_write(
                                self.run_dir / "arms" / arm.name / f"run_{run_idx}" / "run-summary.json",
                                json.dumps(merged_run, indent=2) + "\n",
                            )
                            arm_run_summaries[arm.name].append(merged_run)
                        if "pass_at_k_subset" in splits_info:
                            pk_summary_path = self.run_dir / "arms" / arm.name / f"pass_at_{int(self.args.pass_at_k)}" / "wave-summary.json"
                            pk_raw = json.loads(pk_summary_path.read_text(encoding="utf-8"))
                            passk_by_arm[arm.name] = compute_dataset_pass_at_k(
                                pk_raw.get("per_task") or [],
                                k=int(self.args.pass_at_k),
                            )
                    continue

            sbatch_text = build_perlmutter_serve_sbatch(
                group_id=gid,
                serving_kind=skind,
                model_path=mpath,
                nersc_work_dir=self.nersc_work_dir,
                vllm_image=str(self.args.vllm_image),
                account=str(self.args.slurm_account),
                constraint=str(self.args.slurm_constraint),
                qos=str(self.args.slurm_qos),
                wall=str(self.args.wall),
                kv_cache_dtype=str(self.args.kv_cache_dtype),
                mtp_tokens=int(self.args.mtp_tokens),
                reasoning_effort=str(self.args.reasoning_effort),
                max_model_len=int(self.args.max_model_len),
                max_num_seqs=int(self.args.max_num_seqs),
                gpu_memory_utilization=float(self.args.gpu_memory_utilization),
                max_lora_rank=int(self.args.max_lora_rank),
                max_loras=int(self.args.max_loras),
                w4a16_topology=str(self.args.w4a16_topology),
                enforce_eager=bool(self.args.enforce_eager),
            )
            atomic_write(self.sbatch_dir / f"perlmutter-serve-{gid}.sbatch", sbatch_text)

            jid, node, rport = self.start_serving_group(gid, sbatch_text)
            try:
                self.start_tunnel_and_relay(node, rport)
                self.ensure_gcp_ready_and_stage_splits()

                for arm in g_arms:
                    if skind == "m1_bf16_lora":
                        self.set_remote_active_adapter(arm.active_adapter_directive())
                    for run_idx in range(arm.runs):
                        seed = int(self.args.seed) + run_idx
                        slice_results: list[dict[str, Any]] = []
                        for sl in slices:
                            s_idx = int(sl["slice_idx"])
                            s_dir = self.run_dir / "arms" / arm.name / f"run_{run_idx}" / f"slice_{s_idx}"
                            s_summary_path = s_dir / "wave-summary.json"
                            if (not self.args.no_resume) and _is_completed_slice(
                                s_summary_path, expected_tasks=int(sl["count"])
                            ):
                                log(f"[{arm.name}] Resuming completed run={run_idx} slice={s_idx} from disk")
                                slice_results.append(json.loads(s_summary_path.read_text(encoding="utf-8")))
                                continue
                            res = self.run_gcp_slice(
                                arm_name=arm.name,
                                tag=f"run_{run_idx}_slice_{s_idx}",
                                parquet_name=str(sl["parquet_name"]),
                                out_dir=s_dir,
                                seed=seed,
                                group_size=1,
                                temperature=0.0,
                                top_p=1.0,
                            )
                            slice_results.append(res)
                        merged_run = merge_slice_summaries(slice_results, run_idx=run_idx, seed=seed)
                        atomic_write(
                            self.run_dir / "arms" / arm.name / f"run_{run_idx}" / "run-summary.json",
                            json.dumps(merged_run, indent=2) + "\n",
                        )
                        arm_run_summaries[arm.name].append(merged_run)

                    if "pass_at_k_subset" in splits_info:
                        pk_info = splits_info["pass_at_k_subset"]
                        pk_dir = self.run_dir / "arms" / arm.name / f"pass_at_{int(self.args.pass_at_k)}"
                        pk_summary_path = pk_dir / "wave-summary.json"
                        if (not self.args.no_resume) and _is_completed_slice(
                            pk_summary_path, expected_tasks=int(pk_info["count"])
                        ):
                            pk_raw = json.loads(pk_summary_path.read_text(encoding="utf-8"))
                        else:
                            pk_raw = self.run_gcp_slice(
                                arm_name=arm.name,
                                tag=f"pass_at_{int(self.args.pass_at_k)}",
                                parquet_name=str(pk_info["parquet_name"]),
                                out_dir=pk_dir,
                                seed=int(self.args.seed),
                                group_size=int(self.args.pass_at_k),
                                temperature=float(self.args.pass_at_k_temp),
                                top_p=float(self.args.pass_at_k_top_p),
                            )
                        passk_by_arm[arm.name] = compute_dataset_pass_at_k(
                            pk_raw.get("per_task") or [],
                            k=int(self.args.pass_at_k),
                        )
            finally:
                self.stop_serving_group(gid, jid)

        scoreboard = aggregate_multi_run_scoreboard(
            arm_run_summaries,
            reference_arm_name=self.args.reference_arm or None,
            retention_threshold=float(self.args.retention_threshold),
        )
        scoreboard["mode"] = self.mode
        scoreboard["pass_at_k_by_arm"] = passk_by_arm

        if self.mode == "entropy-audit-eval64":
            audit_rows = (
                load_entropy_audit_jsonl(Path(self.args.entropy_audit_jsonl))
                if self.args.entropy_audit_jsonl
                else []
            )
            candidates: list[dict[str, Any]] = []
            for arm in self.arms:
                arm_agg = scoreboard["arms"][arm.name]
                matched = _match_entropy_record(arm.name, arm.adapter_path, audit_rows) or {}
                pk_obj = passk_by_arm.get(arm.name)
                candidates.append(
                    {
                        "name": arm.name,
                        "checkpoint_path": arm.adapter_path,
                        "epoch_fraction": matched.get("epoch_fraction"),
                        "eval64_pass_at_1_pct": arm_agg["mean_pass_at_1_pct"],
                        "pass_at_k_pct": pk_obj["pass_at_k_pct"] if pk_obj else arm_agg["mean_pass_at_1_pct"],
                        "mean_entropy_nats": matched.get("mean_entropy_nats"),
                        "collapse_warning": matched.get("collapse_warning", False),
                        "premature_done_pct": arm_agg["premature_done_of_failures_pct"],
                        "parse_valid_pct": arm_agg["parse_valid_pct"],
                        "loop_metrics": arm_agg["loop_metrics"],
                    }
                )
            scoreboard["entropy_audit_recommendation"] = select_entropy_audit_winner(
                candidates,
                entropy_collapse_threshold_nats=float(self.args.entropy_collapse_threshold),
            )

        summary_path = atomic_write(
            self.run_dir / "eval-suite-summary.json",
            json.dumps(scoreboard, indent=2) + "\n",
        )
        md_path = atomic_write(
            self.run_dir / "eval-suite-report.md",
            render_eval_suite_markdown(scoreboard),
        )
        log(f"Wrote evaluation suite summary -> {summary_path} and markdown -> {md_path}")
        return scoreboard


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=VALID_MODES, required=True)
    p.add_argument(
        "--arm",
        action="append",
        default=[],
        help=(
            "Evaluation arm spec (repeatable), e.g. 'base', 'ep0.25=/path', "
            "'lora:sft=/path', 'm2_fp8:/path', 'w4a16:/path', "
            "'bf16_champion:lora=/path:runs=3', 'qad_4bit:w4a16=/path:runs=1'"
        ),
    )
    p.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Alias for --arm in --mode entropy-audit-eval64 (e.g. ep0.25=/path)",
    )
    p.add_argument("--default-runs", type=int, default=1)
    p.add_argument("--reference-arm", default="")
    p.add_argument("--retention-threshold", type=float, default=0.95)
    p.add_argument("--entropy-audit-jsonl", default="")
    p.add_argument("--entropy-collapse-threshold", type=float, default=0.25)

    # pass@k headroom sampling options (used in --mode entropy-audit-eval64)
    p.add_argument("--pass-at-k", type=int, default=4)
    p.add_argument("--pass-at-k-temp", type=float, default=0.6)
    p.add_argument("--pass-at-k-top-p", type=float, default=0.95)
    p.add_argument("--pass-at-k-tasks", type=int, default=16)

    # Split & rollout options
    p.add_argument("--splits-json", default=str(DEFAULT_SPLITS_JSON))
    p.add_argument("--num-slices", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--boot-parallelism", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=3072)
    p.add_argument("--rollout-timeout", type=int, default=3600)
    p.add_argument("--no-resume", action="store_true")

    # Perlmutter serving options
    p.add_argument("--run-dir", default=str(REPO_ROOT / "output/qwen4-eval-suite/run"))
    p.add_argument("--nersc-work", default="g1-qwen4/eval-suite")
    p.add_argument("--slurm-account", default=DEFAULT_SLURM_ACCOUNT)
    p.add_argument("--slurm-constraint", default=DEFAULT_SLURM_CONSTRAINT)
    p.add_argument("--slurm-qos", default="regular")
    p.add_argument("--wall", default="04:00:00")
    p.add_argument("--vllm-image", default=DEFAULT_VLLM_IMAGE)
    p.add_argument("--bf16-model-path", default=DEFAULT_BF16_MODEL)
    p.add_argument("--fp8-model-path", default=DEFAULT_FP8_MODEL)
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--mtp-tokens", type=int, default=3)
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-seqs", type=int, default=48)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-lora-rank", type=int, default=64)
    p.add_argument("--max-loras", type=int, default=1)
    p.add_argument("--w4a16-topology", choices=VALID_W4A16_TOPOLOGIES, default="dp4_tp1")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--serve-boot-timeout", type=int, default=1200)

    # GCP & tunnel options
    p.add_argument("--gcp-run", default="qwen4-eval-suite")
    p.add_argument("--gcp-project", default=DEFAULT_GCP_PROJECT)
    p.add_argument("--gcp-zone", default=DEFAULT_GCP_ZONE)
    p.add_argument("--gcp-vm", default=DEFAULT_GCP_VM)
    p.add_argument(
        "--gcp-machine-type",
        default=DEFAULT_GCP_ROLLOUT_MACHINE,
        help="GCP rollout machine type (default: n2-standard-32; e.g., n2-standard-64 for 2x OSWorld concurrency)",
    )
    p.add_argument("--tunnel-port", type=int, default=18337)
    p.add_argument("--relay-port", type=int, default=18338)
    p.add_argument("--keep-slurm-alive", action="store_true")
    p.add_argument("--keep-gcp-alive", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    session = Qwen4EvalSuiteSession(args)

    def _sig_handler(signum, _frame):
        log(f"Received signal {signum}; running guaranteed $0/hr teardown...")
        session.teardown()
        sys.exit(128 + signum)

    if not args.dry_run:
        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

    try:
        session.run()
        return 0
    finally:
        session.teardown()


__all__ = [
    "ArmSpec",
    "VALID_MODES",
    "VALID_W4A16_TOPOLOGIES",
    "mcnemar_exact",
    "parse_arm_specs",
    "compute_pass_at_k",
    "compute_dataset_pass_at_k",
    "summarize_turns_loop_metrics",
    "load_entropy_audit_jsonl",
    "select_entropy_audit_winner",
    "compute_retention_report",
    "aggregate_multi_run_scoreboard",
    "render_eval_suite_markdown",
    "build_eval64_pass_at_k_subset",
    "build_osworld328_slices",
    "build_perlmutter_serve_sbatch",
    "merge_slice_summaries",
    "Qwen4EvalSuiteSession",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
