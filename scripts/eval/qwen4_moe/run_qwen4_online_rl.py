#!/usr/bin/env python3
"""Stage 7B.3 & Stage 7C Online MoE RL Orchestrator for Qwen4-35B-A3B.

Coordinates Perlmutter `4x A100-80GB` (`M1` rollout serving + `FSDP2` + 41GB PLE offload
burst learner) and GCP `n2-standard-32` (`your-gcp-project / us-central1-a /
g1-harbor-cpu`) with strict zero-idle discipline:

  1. Unified Zero-Overlap RL Wave Pool & ScaleCUA Frontier Sampling:
     - Loads `libreoffice.synth814` + `80` Multi-App bridge + `96` Calc bridge task
       parquets/manifests/JSONLs while enforcing 0 overlap with held-out OSWorld eval sets.
     - Selects each wave's active frontier tasks via `select_frontier_tasks` and persists
       resumable rolling per-task pass rates in `task-history.json`.
  2. Exact Verbatim Rollout Capture Join (`join_qwen4_wave_rollouts`):
     - Joins GCP OSWorld `results.json` / episode traces with Perlmutter `turns-*.jsonl`
       captures from `serve_qwen4_vllm.py`.
     - Preserves verbatim `prompt_token_ids`, `output_token_ids`, `output_logprobs`,
       `response_text`, `image_sha256s`, and `routed_experts_summary` (for R3 arm).
     - Computes deterministic `format_reward` via `compute_qwen4_format_reward`, enforces
       `all_turns_matched` (masking incomplete episodes), and logs exact match rate,
       `pass@1`, `pass@G`, active task count (`0 < solves < G`), `premature_done` rate,
       and `parse_failure` rate.
  3. Zero-Idle GCP + Perlmutter Burst Coordination:
     - Supports TWO rollout serving modes:
         * `m1_mtp`: BF16 DP=2xTP=2 + MTP k=3 + `--enable-lora` (0s hot-swap via
           `active-adapter.txt`, `GSPO` / `CISPO` + `Score Centering`)
         * `m1_r3`:  BF16 DP=2xTP=2 + MTP=0   + `--enable-lora --enable-return-routed-experts`
           (Gate 7B.3 `R3` routing replay ablation arm)
     - Strict zero-idle ordering every wave:
         M1 READY -> Tunnel+Relay -> GCP START (`n2-standard-32`) -> OSWorld Rollout ->
         Tunnel+Relay STOP -> GCP STOP & resize (`TERMINATED n2-standard-4`, `$0/hr`) ->
         M1 TEARDOWN (`0` host-RAM overlap with `FSDP2`) -> Capture Join ->
         `sbatch run_qwen4_rl_wave.sbatch` (`4x A100-80GB FSDP2` learner).
     - Supports `Direct Zero-RL` (`init_adapter=""`, `format_reward_weight > 0`) AND
       `SFT -> RL` (`init_adapter="/path/to/sft"`, `ref_adapter="/path/to/sft"`).
     - Supports periodic `eval64` checkpoints (`--eval-every`), persistent `optimizer.pt`
       handoff across waves, full `try / finally` guaranteed `$0/hr` teardown, and
       `--dry-run` planning mode.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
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
from typing import Any, Protocol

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

from g1.training.online_rl.moe_objective import (  # noqa: E402
    compute_qwen4_format_reward,
    select_frontier_tasks,
)
from prepare_eval64_halves import DEFAULT_SPLITS_JSON, build_eval64_halves  # noqa: E402
from serve_qwen4_vllm import normalize_qwen4_prompt  # noqa: E402

DEFAULT_GCP_PROJECT = os.environ.get("G1_GCP_PROJECT", "your-gcp-project")
DEFAULT_GCP_ZONE = "us-central1-a"
DEFAULT_GCP_VM = os.environ.get("G1_GCP_VM", "g1-harbor-cpu")
DEFAULT_GCP_ROLLOUT_MACHINE = "n2-standard-32"
DEFAULT_GCP_IDLE_MACHINE = "n2-standard-4"

DEFAULT_SCRATCH_ROOT = os.environ.get("G1_NERSC_SCRATCH", "/pscratch/sd/u/YOUR_NERSC_USER")
DEFAULT_WORK_ROOT = f"{DEFAULT_SCRATCH_ROOT}/g1-qwen4"


def resolve_remote_work_dir(nersc_work: str, scratch_root: str = DEFAULT_SCRATCH_ROOT) -> str:
    raw = str(nersc_work).strip()
    if raw.startswith("/"):
        return raw.rstrip("/")
    return f"{scratch_root.rstrip('/')}/{raw.strip('/')}"
DEFAULT_REMOTE_REPO = f"{DEFAULT_WORK_ROOT}/G1"
DEFAULT_MODEL_PATH = f"{DEFAULT_WORK_ROOT}/models/Qwen4-35B-A3B"
DEFAULT_TRAIN_IMAGE = "docker.io/vllm/vllm-openai:qwen4"
DEFAULT_TRAIN_VENV = f"{DEFAULT_WORK_ROOT}/train-venv"
DEFAULT_REMOTE_SBATCH = "scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch"

DEFAULT_SYNTH814_PARQUET = (
    REPO_ROOT
    / "artifacts"
    / "lite-scalecua-overfit-five-preflight"
    / "pinned-cua"
    / "devs"
    / "exps"
    / "train"
    / "desktop"
    / "data"
    / "libreoffice.synth814.parquet"
)
DEFAULT_EVAL115_PARQUET = (
    REPO_ROOT
    / "artifacts"
    / "lite-scalecua-overfit-five-preflight"
    / "pinned-cua"
    / "devs"
    / "exps"
    / "train"
    / "desktop"
    / "data"
    / "osworld.eval115.libreoffice.parquet"
)
DEFAULT_MULTIAPP_BRIDGE_JSONL = (
    REPO_ROOT
    / "output"
    / "stage4-multiapp"
    / "ma-spec-grpo-20261130"
    / "bridge"
    / "g1_multiapp_bridge.jsonl"
)
DEFAULT_MULTIAPP_BRIDGE_MANIFEST = (
    REPO_ROOT / "configs" / "eval" / "osworld-stage4-multiapp-bridged-waves.json"
)
DEFAULT_CALC_BRIDGE_PARQUET = (
    REPO_ROOT
    / "output"
    / "stage5-calc-luffy"
    / "calc_bridge"
    / "calc_bridge_harvest_96.parquet"
)
DEFAULT_CALC_BRIDGE_JSONL = (
    REPO_ROOT
    / "output"
    / "stage5-calc-luffy"
    / "calc_bridge"
    / "g1_calc_bridge_96.jsonl"
)

VALID_SERVE_MODES = ("m1_mtp", "m1_r3")
VALID_RL_ALGOS = ("gspo", "cispo", "r3")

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

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_SAMPLE_TRACE_RE = re.compile(
    r"(?:^|/)([^/]+)/(sample_(\d+))/(summary\.json|error\.txt|turn_(\d+)/(.+))$"
)


# ---------------------------------------------------------------------------
# Basic Utilities
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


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
# Configuration Validation (Serving Modes, RL Algos, Training Regimes)
# ---------------------------------------------------------------------------


def resolve_serve_mode(rl_algo: str, serve_mode: str | None = None) -> str:
    """Resolve and validate rollout serving mode (`m1_mtp` vs `m1_r3`) against `rl_algo`."""
    algo = (rl_algo or "").strip().lower()
    if algo not in VALID_RL_ALGOS:
        raise ValueError(f"Unsupported rl_algo={rl_algo!r}; expected one of {VALID_RL_ALGOS}")

    raw_mode = (serve_mode or "").strip().lower()
    if not raw_mode or raw_mode == "auto":
        return "m1_r3" if algo == "r3" else "m1_mtp"

    if raw_mode not in VALID_SERVE_MODES:
        raise ValueError(
            f"Unsupported serve_mode={serve_mode!r}; expected one of {VALID_SERVE_MODES}"
        )
    if algo == "r3" and raw_mode != "m1_r3":
        raise ValueError(
            "Incompatible config: rl_algo='r3' requires serve_mode='m1_r3' "
            "(BF16 DP=2xTP=2, MTP=0, --enable-return-routed-experts); got serve_mode='m1_mtp'."
        )
    return raw_mode


def resolve_training_regime(
    init_adapter: str = "",
    ref_adapter: str = "",
    format_reward_weight: float | None = None,
) -> dict[str, Any]:
    """Resolve `Direct Zero-RL` vs `SFT -> RL` invariants cleanly.

    - Direct Zero-RL (`init_adapter == ""`):
        * Starts from frozen base model with fresh LoRA init on Wave 1 (`ref_adapter == ""`).
        * Defaults `format_reward_weight` to `0.1` (`> 0`) if not explicitly set.
    - SFT -> RL (`init_adapter != ""`):
        * Starts from SFT LoRA adapter (`ref_adapter` defaults to `init_adapter` unless
          explicitly set to `"none"` / `""` via `ref_adapter="none"`).
        * Defaults `format_reward_weight` to `0.0` if not explicitly set.
    """
    init_clean = (init_adapter or "").strip()
    ref_raw = (ref_adapter or "").strip()

    if not init_clean:
        if ref_raw and ref_raw.lower() != "none":
            raise ValueError(
                f"Direct Zero-RL (empty init_adapter) cannot use non-empty ref_adapter={ref_raw!r}; "
                "leave ref_adapter empty so KL anchors to frozen base."
            )
        fmt_w = 0.1 if format_reward_weight is None else float(format_reward_weight)
        if not math.isfinite(fmt_w) or not (0.0 <= fmt_w <= 1.0):
            raise ValueError(f"format_reward_weight must lie in [0, 1], got {fmt_w}")
        return {
            "regime": "direct_zero_rl",
            "init_adapter": "",
            "ref_adapter": "",
            "format_reward_weight": fmt_w,
        }

    if ref_raw.lower() == "none":
        resolved_ref = ""
    elif ref_raw:
        resolved_ref = ref_raw
    else:
        resolved_ref = init_clean

    fmt_w = 0.0 if format_reward_weight is None else float(format_reward_weight)
    if not math.isfinite(fmt_w) or not (0.0 <= fmt_w <= 1.0):
        raise ValueError(f"format_reward_weight must lie in [0, 1], got {fmt_w}")

    return {
        "regime": "sft_to_rl",
        "init_adapter": init_clean,
        "ref_adapter": resolved_ref,
        "format_reward_weight": fmt_w,
    }


# ---------------------------------------------------------------------------
# Unified Zero-Overlap RL Task Catalog & Frontier Sampling
# ---------------------------------------------------------------------------


def infer_task_domain(task_id: str) -> str:
    tid = str(task_id)
    if tid.startswith("osworld_"):
        body = tid[len("osworld_") :]
        if "_" in body:
            return body.rsplit("_", 1)[0]
    if tid.startswith("synth_impress_"):
        return "libreoffice_impress"
    if tid.startswith("synth_calc_") or tid.startswith("g1_calc_bridge_"):
        return "libreoffice_calc"
    if tid.startswith("synth_writer_"):
        return "libreoffice_writer"
    if tid.startswith("g1_ma_bridge_") or tid.startswith("synth_apps_"):
        return "multi_apps"
    if tid.startswith("synth_chrome_"):
        return "chrome"
    if tid.startswith("synth_gimp_"):
        return "gimp"
    if tid.startswith("synth_os_"):
        return "os"
    if tid.startswith("synth_thunderbird_"):
        return "thunderbird"
    if tid.startswith("synth_vlc_"):
        return "vlc"
    if tid.startswith("synth_code_"):
        return "vs_code"
    return "unknown"


def _coerce_meta(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        return json.loads(raw)
    if hasattr(raw, "as_py"):
        return _coerce_meta(raw.as_py())
    return {}


def _task_id_from_env_key(env_key: str) -> str:
    s = str(env_key).strip()
    return s.split("@", 1)[1] if "@" in s else s


def load_eval_exclude_ids(
    splits_json: Path | None = None,
    extra_eval_parquets: Sequence[Path] = (),
) -> set[str]:
    """Load held-out OSWorld eval task IDs for strict zero-overlap verification."""
    excluded: set[str] = set()
    if splits_json is not None and splits_json.is_file():
        data = json.loads(splits_json.read_text(encoding="utf-8"))
        for key in ("eval64", "test100", "rl_train164"):
            for item in data.get(key) or []:
                if isinstance(item, dict) and item.get("task_id"):
                    excluded.add(str(item["task_id"]))
                elif isinstance(item, str) and item.strip():
                    excluded.add(item.strip())

    for pq_path in extra_eval_parquets:
        if not pq_path.is_file():
            continue
        import pyarrow.parquet as pq

        tbl = pq.read_table(pq_path)
        for row in tbl.to_pylist():
            meta = _coerce_meta(row.get("metadata"))
            if meta.get("env_key"):
                excluded.add(_task_id_from_env_key(meta["env_key"]))
            elif row.get("task_id"):
                excluded.add(str(row["task_id"]))

    return excluded


def load_task_source(path: Path) -> list[dict[str, Any]]:
    """Load RL tasks from a parquet, JSONL, or JSON wave/split manifest."""
    if not path.is_file():
        raise FileNotFoundError(f"Task catalog source not found: {path}")

    suffix = path.suffix.lower()
    source_tag = path.stem
    rows: list[dict[str, Any]] = []

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(path)
        for row in tbl.to_pylist():
            meta = _coerce_meta(row.get("metadata"))
            env_key = str(meta.get("env_key") or "").strip()
            tid = _task_id_from_env_key(env_key) if env_key else str(row.get("task_id") or "").strip()
            if not tid:
                continue
            if not env_key:
                env_key = f"lite.osworld@{tid}"
            problem = str(row.get("problem") or f"Complete the task: {tid}")
            rows.append(
                {
                    "task_id": tid,
                    "problem": problem,
                    "env_key": env_key,
                    "split": str(meta.get("split") or "train"),
                    "domain": infer_task_domain(tid),
                    "source": source_tag,
                }
            )
        return rows

    if suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = _coerce_meta(rec.get("metadata"))
            tid = str(rec.get("task_id") or "").strip()
            if not tid and meta.get("env_key"):
                tid = _task_id_from_env_key(meta["env_key"])
            if not tid:
                continue
            env_key = str(meta.get("env_key") or f"lite.osworld@{tid}")
            problem = str(rec.get("problem") or rec.get("instruction") or f"Complete the task: {tid}")
            rows.append(
                {
                    "task_id": tid,
                    "problem": problem,
                    "env_key": env_key,
                    "split": str(meta.get("split") or "train"),
                    "domain": infer_task_domain(tid),
                    "source": source_tag,
                }
            )
        return rows

    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        extracted_ids: list[str] = []

        def _append_tid(item: Any) -> None:
            if isinstance(item, str) and item.strip():
                extracted_ids.append(item.strip())
            elif isinstance(item, dict):
                if item.get("task_id"):
                    extracted_ids.append(str(item["task_id"]).strip())
                elif isinstance(item.get("metadata"), dict) and item["metadata"].get("env_key"):
                    extracted_ids.append(_task_id_from_env_key(item["metadata"]["env_key"]))

        if isinstance(obj, list):
            for it in obj:
                _append_tid(it)
        elif isinstance(obj, dict):
            if isinstance(obj.get("task_ids"), list):
                for it in obj["task_ids"]:
                    _append_tid(it)
            if isinstance(obj.get("tasks"), list):
                for it in obj["tasks"]:
                    _append_tid(it)
            for list_key in ("waves", "harvest_shards"):
                entries = obj.get(list_key)
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    tids = entry.get("task_ids")
                    if isinstance(tids, list) and tids:
                        for it in tids:
                            _append_tid(it)
                    elif entry.get("file"):
                        rel_p = path.parent / str(entry["file"])
                        if rel_p.is_file():
                            rows.extend(load_task_source(rel_p))

        for tid in extracted_ids:
            rows.append(
                {
                    "task_id": tid,
                    "problem": f"Complete the task: {tid}",
                    "env_key": f"lite.osworld@{tid}",
                    "split": "train",
                    "domain": infer_task_domain(tid),
                    "source": source_tag,
                }
            )
        return rows

    raise ValueError(f"Unsupported task source file extension: {path}")


def load_unified_task_catalog(
    sources: Sequence[Path],
    *,
    eval_exclude_ids: set[str] | None = None,
    fail_on_overlap: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load, deduplicate, and zero-overlap-verify unified RL task catalog across sources."""
    exclude = set(eval_exclude_ids or set())
    catalog: dict[str, dict[str, Any]] = {}
    overlaps: list[str] = []

    for src in sources:
        for entry in load_task_source(Path(src)):
            tid = str(entry["task_id"])
            if tid in exclude:
                overlaps.append(tid)
                continue
            if tid not in catalog:
                catalog[tid] = dict(entry)

    if overlaps and fail_on_overlap:
        uniq = sorted(set(overlaps))
        raise ValueError(
            f"Eval contamination detected! {len(uniq)} RL candidate tasks overlap held-out eval sets: "
            f"{uniq[:10]}"
        )
    return catalog


def write_wave_parquet(
    task_ids: Sequence[str],
    catalog: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Write a CUA-Lite compatible RL wave parquet (`problem`, `metadata.env_key`, `metadata.split`)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    metas: list[dict[str, str]] = []
    for tid in task_ids:
        entry = catalog.get(tid) or {}
        problems.append(str(entry.get("problem") or f"Complete the task: {tid}"))
        metas.append(
            {
                "env_key": str(entry.get("env_key") or f"lite.osworld@{tid}"),
                "split": str(entry.get("split") or "train"),
            }
        )
    tbl = pa.Table.from_pydict({"problem": problems, "metadata": metas})
    pq.write_table(tbl, out_path)
    return out_path


def load_task_history(path: Path) -> dict[str, list[float]]:
    """Load resumable per-task rolling pass-rate history from `task-history.json`."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    hist_obj = raw.get("history", raw) if isinstance(raw, dict) else {}
    out: dict[str, list[float]] = {}
    for tid, vals in hist_obj.items():
        if isinstance(vals, list):
            out[str(tid)] = [float(v) for v in vals]
    return out


def save_task_history(
    path: Path,
    task_history: dict[str, list[float]],
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically persist resumable per-task rolling pass-rate history to `task-history.json`."""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "updated_at_utc": utc_now(),
        "num_tracked_tasks": len(task_history),
        "history": {str(k): [round(float(v), 6) for v in vals] for k, vals in sorted(task_history.items())},
    }
    if metadata:
        payload["metadata"] = metadata
    atomic_write(path, json.dumps(payload, indent=2) + "\n")


def update_task_history(
    task_history: dict[str, list[float]],
    wave_report: dict[str, Any],
    *,
    rolling_window: int = 4,
) -> dict[str, list[float]]:
    """Update rolling per-task pass rates in-place from a wave summary report."""
    for row in wave_report.get("per_task") or []:
        tid = str(row.get("task_id") or "").strip()
        valid = int(row.get("valid", 0))
        if not tid or valid <= 0:
            continue
        solved = int(row.get("solved", 0))
        pass_rate = round(float(solved) / float(valid), 6)
        hist = task_history.setdefault(tid, [])
        hist.append(pass_rate)
        if rolling_window > 0 and len(hist) > rolling_window:
            del hist[:-rolling_window]
    return task_history


OSWORLD_DOMAIN_WEIGHTS: dict[str, float] = {
    "multi_apps": 18.0 / 64.0,
    "libreoffice_calc": 9.0 / 64.0,
    "libreoffice_impress": 9.0 / 64.0,
    "chrome": 8.0 / 64.0,
    "libreoffice_writer": 4.0 / 64.0,
    "os": 4.0 / 64.0,
    "gimp": 3.0 / 64.0,
    "thunderbird": 3.0 / 64.0,
    "vlc": 3.0 / 64.0,
    "vs_code": 3.0 / 64.0,
}


def compute_domain_wave_quotas(
    available_counts: dict[str, int],
    tasks_per_wave: int,
    *,
    domain_weights: dict[str, float] | None = None,
) -> dict[str, int]:
    """Allocate `tasks_per_wave` across present domains using eval-aligned largest-remainder quotas.

    Guarantees at least 1 slot for every non-empty domain whenever `tasks_per_wave >= len(present_domains)`,
    preventing LibreOffice-heavy task pools from starving `multi_apps` / `chrome` / `vs_code` / `os` / `gimp`.
    """
    budget = int(tasks_per_wave)
    present = {d: int(c) for d, c in available_counts.items() if int(c) > 0}
    if budget <= 0 or not present:
        return {}
    total_avail = sum(present.values())
    if total_avail <= budget:
        return dict(present)

    weights_map = domain_weights or OSWORLD_DOMAIN_WEIGHTS
    raw_w = {d: float(weights_map.get(d, 1.0 / max(len(present), 1))) for d in present}
    w_sum = sum(raw_w.values()) or 1.0
    norm_w = {d: raw_w[d] / w_sum for d in present}

    quotas: dict[str, int] = {d: 0 for d in present}
    # Guarantee minimum 1 slot per present domain when budget permits
    if budget >= len(present):
        for d in present:
            quotas[d] = 1
    rem_budget = budget - sum(quotas.values())

    if rem_budget > 0:
        # Target total counts proportional to eval64 weights, respecting per-domain caps and floors
        targets = {d: norm_w[d] * budget for d in present}
        # First assign integer floors above minimum 1
        for d in sorted(present, key=lambda k: (-targets[k], k)):
            extra = min(max(0, int(math.floor(targets[d])) - quotas[d]), present[d] - quotas[d], rem_budget)
            quotas[d] += extra
            rem_budget -= extra
        # Largest-remainder tie-breaking for remaining slots
        while rem_budget > 0:
            eligible = [d for d in present if quotas[d] < present[d]]
            if not eligible:
                break
            best = max(eligible, key=lambda d: (targets[d] - quotas[d], norm_w[d], d))
            quotas[best] += 1
            rem_budget -= 1
    elif budget < len(present):
        for d in sorted(present, key=lambda k: (-norm_w[k], k))[:budget]:
            quotas[d] = 1

    return {d: q for d, q in quotas.items() if q > 0}


def select_wave_frontier_tasks(
    task_history: dict[str, list[float]],
    candidate_task_ids: Sequence[str],
    *,
    tasks_per_wave: int,
    wave_idx: int,
    seed: int = 42,
    dead_patience: int = 3,
    domain_by_task: dict[str, str] | None = None,
) -> list[str]:
    """Select active frontier tasks for wave `wave_idx` via `select_frontier_tasks`.

    When `domain_by_task` is supplied, stratifies selection across all present OSWorld domains
    proportional to `OSWORLD_DOMAIN_WEIGHTS` while running Frontier Sampling within each domain.
    """
    budget = int(tasks_per_wave)
    cands = list(candidate_task_ids)
    if not domain_by_task or budget <= 0 or not cands:
        return select_frontier_tasks(
            task_history,
            cands,
            budget=budget,
            seed=int(seed) + int(wave_idx),
            dead_patience=int(dead_patience),
        )

    by_domain: dict[str, list[str]] = defaultdict(list)
    for tid in cands:
        dom = str(domain_by_task.get(tid) or infer_task_domain(tid))
        by_domain[dom].append(tid)

    quotas = compute_domain_wave_quotas({d: len(tids) for d, tids in by_domain.items()}, budget)
    selected: list[str] = []
    chosen_set: set[str] = set()
    for dom_idx, dom in enumerate(sorted(quotas)):
        q = quotas[dom]
        if q <= 0:
            continue
        picks = select_frontier_tasks(
            task_history,
            by_domain[dom],
            budget=q,
            seed=int(seed) + int(wave_idx) * 37 + dom_idx,
            dead_patience=int(dead_patience),
        )
        for tid in picks:
            if tid not in chosen_set:
                selected.append(tid)
                chosen_set.add(tid)

    if len(selected) < budget:
        leftover = [tid for tid in cands if tid not in chosen_set]
        if leftover:
            extra = select_frontier_tasks(
                task_history,
                leftover,
                budget=budget - len(selected),
                seed=int(seed) + int(wave_idx) * 97,
                dead_patience=int(dead_patience),
            )
            for tid in extra:
                if tid not in chosen_set:
                    selected.append(tid)
                    chosen_set.add(tid)

    return selected[:budget]


# ---------------------------------------------------------------------------
# Exact Qwen4 Rollout Capture Join (`join_qwen4_wave_rollouts`)
# ---------------------------------------------------------------------------


def _classify_qwen4_turn(
    response_text: str,
    actions_json: dict[str, Any] | None = None,
    *,
    require_think: bool = True,
) -> dict[str, Any]:
    """Classify a Qwen4 turn for thinking telemetry, done detection, parse failure, and format reward."""
    text = str(response_text or "")
    m = THINK_RE.search(text)
    if m:
        think_chars = len(m.group(1).strip())
        has_think = True
        post_think = text[m.end() :].strip()
    elif "</think>" in text:
        pre, post = text.split("</think>", 1)
        think_chars = len(pre.strip())
        has_think = True
        post_think = post.strip()
    else:
        think_chars = 0
        has_think = False
        post_think = text.strip()

    executed: list[Any] = []
    if isinstance(actions_json, dict):
        executed = actions_json.get("executed_actions") or []
    elif isinstance(actions_json, list):
        executed = actions_json

    tool_names: list[str] = []
    for act in executed:
        if isinstance(act, dict):
            name = act.get("name") or act.get("tool") or act.get("action_type") or ""
            if name:
                tool_names.append(str(name).lower())
        elif isinstance(act, str) and act.strip():
            tool_names.append(act.strip().lower())

    lower_post = post_think.lower()
    is_done_call = (
        any(t in {"response", "terminate", "done"} for t in tool_names)
        or ("<tool_call>" not in lower_post and ("done." in lower_post or lower_post == "done"))
        or '"name": "response"' in lower_post
        or "'name': 'response'" in lower_post
        or "<function=response>" in lower_post
        or "<function=terminate>" in lower_post
    )

    fmt_reward = float(compute_qwen4_format_reward(text, require_think=require_think))
    fmt_reward_no_think = float(compute_qwen4_format_reward(text, require_think=False))

    has_valid_tool_call = bool(tool_names) or (
        ("<tool_call>" in lower_post or "<function=" in lower_post) and fmt_reward_no_think > 0.0
    )
    parse_failure = (fmt_reward_no_think <= 0.0) or ((not has_valid_tool_call) and (not is_done_call))

    return {
        "think_chars": think_chars,
        "has_think": has_think,
        "is_done_call": is_done_call,
        "parse_failure": parse_failure,
        "parse_error": parse_failure,
        "format_reward": fmt_reward,
        "tool_names": tool_names,
    }


def _read_trace_files_from_dir(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for p in root.rglob("*"):
        if p.is_file():
            files[p.relative_to(root).as_posix()] = p.read_bytes()
    return files


def _read_trace_files_from_tar(tar_path: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = member.name.lstrip("./")
            fobj = tf.extractfile(member)
            if fobj is not None:
                files[rel] = fobj.read()
    return files


def _extract_episodes_from_results_json(
    raw_obj: Any,
    *,
    require_think: bool = True,
) -> list[dict[str, Any]]:
    """Normalize flat `results.json` episode records into canonical rollout episode dicts."""
    if isinstance(raw_obj, list):
        items = raw_obj
    elif isinstance(raw_obj, dict):
        items = (
            raw_obj.get("episodes")
            or raw_obj.get("results")
            or raw_obj.get("rollouts")
            or []
        )
    else:
        items = []

    rollouts: list[dict[str, Any]] = []
    for ep in items:
        if not isinstance(ep, dict):
            continue
        task_id = str(ep.get("task_id") or "").strip()
        if not task_id:
            continue
        sample_idx = int(ep.get("sample_idx", 0))
        domain = str(ep.get("domain") or infer_task_domain(task_id))
        error = ep.get("error")

        raw_ret = ep.get("episode_return")
        if raw_ret is None and "reward" in ep:
            raw_ret = ep.get("reward")
        if raw_ret is None and "score" in ep:
            raw_ret = ep.get("score")

        if "valid" in ep:
            valid = bool(ep["valid"]) and raw_ret is not None and not error
        else:
            valid = raw_ret is not None and not error
        episode_return = float(raw_ret) if (valid and raw_ret is not None) else None
        solved = bool(valid and episode_return is not None and episode_return >= 1.0 - 1e-6)
        terminated = bool(ep.get("terminated", False))
        truncated = bool(ep.get("truncated", False))

        turns_out: list[dict[str, Any]] = []
        parse_failures = 0
        think_chars_list: list[int] = []
        for idx, t in enumerate(ep.get("turns") or []):
            if not isinstance(t, dict):
                continue
            tidx = int(t.get("turn_idx", idx))
            prompt_txt = str(t.get("prompt_text", t.get("prompt", "")) or "")
            resp_txt = str(t.get("response_text", t.get("response", t.get("output_text", ""))) or "")
            prompt_sha = str(t.get("prompt_sha256") or (sha256_text(prompt_txt) if prompt_txt else ""))
            resp_sha = str(t.get("response_sha256") or (sha256_text(resp_txt) if resp_txt else ""))
            actions_obj = t.get("actions_json", t.get("actions"))
            cls = _classify_qwen4_turn(resp_txt, actions_obj, require_think=require_think)
            if cls["parse_failure"]:
                parse_failures += 1
            think_chars_list.append(cls["think_chars"])
            turns_out.append(
                {
                    "turn_idx": tidx,
                    "request_id": str(t.get("request_id") or ""),
                    "prompt_text": prompt_txt,
                    "response_text": resp_txt,
                    "prompt_sha256": prompt_sha,
                    "response_sha256": resp_sha,
                    "prompt_chars": len(prompt_txt),
                    "response_chars": len(resp_txt),
                    **cls,
                }
            )

        n_turns = int(ep.get("n_turns", len(turns_out)))
        last_is_done = bool(turns_out and turns_out[-1]["is_done_call"])
        premature_done = bool(valid and not solved and (last_is_done or (terminated and not truncated)))
        max_steps_loop = bool(valid and not solved and not premature_done and (truncated or n_turns >= 30))

        rollouts.append(
            {
                "task_id": task_id,
                "domain": domain,
                "sample_idx": sample_idx,
                "valid": valid,
                "episode_return": episode_return,
                "solved": solved,
                "n_turns": n_turns,
                "terminated": terminated,
                "truncated": truncated,
                "premature_done": premature_done,
                "max_steps_loop": max_steps_loop,
                "parse_failure_turns": parse_failures,
                "parse_error_turns": parse_failures,
                "mean_think_chars": round(statistics.mean(think_chars_list), 1) if think_chars_list else 0.0,
                "error": error,
                "turns": turns_out,
            }
        )
    return rollouts


def _extract_episodes_from_trace_files(
    files: dict[str, bytes],
    *,
    require_think: bool = True,
) -> list[dict[str, Any]]:
    """Parse CUA-Lite rollout trace files (and fallback `results.json`) into episode records."""
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    results_json_blobs: list[bytes] = []

    for rel, raw in files.items():
        if Path(rel).name == "results.json":
            results_json_blobs.append(raw)
        m = _SAMPLE_TRACE_RE.search(rel)
        if not m:
            continue
        task_id = m.group(1)
        sample_idx = int(m.group(3))
        tail = m.group(4)
        key = (task_id, sample_idx)
        rec = grouped.setdefault(
            key,
            {
                "task_id": task_id,
                "domain": infer_task_domain(task_id),
                "sample_idx": sample_idx,
                "summary": None,
                "error": None,
                "turns": defaultdict(dict),
            },
        )
        if tail == "summary.json":
            rec["summary"] = json.loads(raw.decode("utf-8"))
        elif tail == "error.txt":
            rec["error"] = raw.decode("utf-8", errors="replace")
        elif m.group(5) is not None:
            turn_idx = int(m.group(5))
            subfile = m.group(6)
            rec["turns"][turn_idx][subfile] = raw

    if not grouped and results_json_blobs:
        merged: list[dict[str, Any]] = []
        for blob in results_json_blobs:
            merged.extend(
                _extract_episodes_from_results_json(
                    json.loads(blob.decode("utf-8")),
                    require_think=require_think,
                )
            )
        return merged

    # Optional enrichment from results.json when summary.json is absent for some episodes
    results_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for blob in results_json_blobs:
        try:
            for ep in _extract_episodes_from_results_json(
                json.loads(blob.decode("utf-8")),
                require_think=require_think,
            ):
                results_by_key[(ep["task_id"], int(ep["sample_idx"]))] = ep
        except Exception:
            pass

    rollouts: list[dict[str, Any]] = []
    for task_id, sample_idx in sorted(grouped):
        rec = grouped[(task_id, sample_idx)]
        summary = rec["summary"]
        fallback = results_by_key.get((task_id, sample_idx))
        if summary is None and fallback is not None:
            summary = {
                "episode_return": fallback["episode_return"],
                "terminated": fallback["terminated"],
                "truncated": fallback["truncated"],
                "n_turns": fallback["n_turns"],
            }
            if rec["error"] is None:
                rec["error"] = fallback.get("error")

        valid = isinstance(summary, dict) and summary.get("episode_return") is not None and not rec["error"]
        episode_return = float(summary["episode_return"]) if valid else None
        solved = bool(valid and episode_return is not None and episode_return >= 1.0 - 1e-6)
        truncated = bool(summary.get("truncated", False)) if isinstance(summary, dict) else False
        terminated = bool(summary.get("terminated", False)) if isinstance(summary, dict) else False

        turns_out: list[dict[str, Any]] = []
        parse_failures = 0
        think_chars_list: list[int] = []
        for tidx in sorted(rec["turns"]):
            tfiles = rec["turns"][tidx]
            prompt_txt = tfiles.get("01_prompt.txt", b"").decode("utf-8", errors="replace")
            resp_txt = tfiles.get("02_response.txt", b"").decode("utf-8", errors="replace")
            actions_obj = None
            if "03_actions.json" in tfiles:
                try:
                    actions_obj = json.loads(tfiles["03_actions.json"].decode("utf-8"))
                except json.JSONDecodeError:
                    actions_obj = None
            cls = _classify_qwen4_turn(resp_txt, actions_obj, require_think=require_think)
            if cls["parse_failure"]:
                parse_failures += 1
            think_chars_list.append(cls["think_chars"])
            turns_out.append(
                {
                    "turn_idx": tidx,
                    "request_id": "",
                    "prompt_text": prompt_txt,
                    "response_text": resp_txt,
                    "prompt_sha256": sha256_text(prompt_txt) if prompt_txt else "",
                    "response_sha256": sha256_text(resp_txt) if resp_txt else "",
                    "prompt_chars": len(prompt_txt),
                    "response_chars": len(resp_txt),
                    **cls,
                }
            )

        n_turns = int(summary.get("n_turns", len(turns_out))) if isinstance(summary, dict) else len(turns_out)
        last_is_done = bool(turns_out and turns_out[-1]["is_done_call"])
        premature_done = bool(valid and not solved and (last_is_done or (terminated and not truncated)))
        max_steps_loop = bool(valid and not solved and not premature_done and (truncated or n_turns >= 30))

        rollouts.append(
            {
                "task_id": task_id,
                "domain": rec["domain"],
                "sample_idx": sample_idx,
                "valid": valid,
                "episode_return": episode_return,
                "solved": solved,
                "n_turns": n_turns,
                "terminated": terminated,
                "truncated": truncated,
                "premature_done": premature_done,
                "max_steps_loop": max_steps_loop,
                "parse_failure_turns": parse_failures,
                "parse_error_turns": parse_failures,
                "mean_think_chars": round(statistics.mean(think_chars_list), 1) if think_chars_list else 0.0,
                "error": rec["error"],
                "turns": turns_out,
            }
        )
    return rollouts


def load_gcp_episode_traces(
    traces_source: Path | str | Sequence[dict[str, Any]],
    *,
    require_think: bool = True,
) -> list[dict[str, Any]]:
    """Load GCP OSWorld rollouts from a tar.gz archive, directory, `results.json`, or in-memory list."""
    if isinstance(traces_source, (list, tuple)):
        return _extract_episodes_from_results_json(list(traces_source), require_think=require_think)

    p = Path(traces_source)
    if p.is_dir():
        return _extract_episodes_from_trace_files(_read_trace_files_from_dir(p), require_think=require_think)
    if not p.is_file():
        raise FileNotFoundError(f"GCP rollout traces source not found: {p}")

    if p.suffix.lower() == ".json":
        return _extract_episodes_from_results_json(
            json.loads(p.read_text(encoding="utf-8")),
            require_think=require_think,
        )
    if p.suffix.lower() == ".jsonl":
        items = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return _extract_episodes_from_results_json(items, require_think=require_think)

    return _extract_episodes_from_trace_files(_read_trace_files_from_tar(p), require_think=require_think)


def _load_capture_records(
    capture_sources: Path | str | Sequence[Path | str | dict[str, Any]],
    *,
    wave_tag: str = "",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(capture_sources, (Path, str)):
        p = Path(capture_sources)
        if p.is_dir():
            files = sorted(p.glob("turns-*.jsonl"))
        elif p.is_file():
            files = [p]
        else:
            files = []
        raw_items: list[Any] = list(files)
    else:
        raw_items = list(capture_sources)

    for item in raw_items:
        if isinstance(item, dict):
            rec = dict(item)
            if wave_tag and rec.get("wave_tag") and str(rec["wave_tag"]) != wave_tag:
                continue
            records.append(rec)
            continue
        p = Path(item)
        if p.is_dir():
            for sub in sorted(p.glob("turns-*.jsonl")):
                records.extend(_load_capture_records(sub, wave_tag=wave_tag))
            continue
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if wave_tag and rec.get("wave_tag") and str(rec["wave_tag"]) != wave_tag:
                continue
            records.append(rec)

    records.sort(key=lambda r: float(r.get("ts", 0.0)))
    return records


def join_qwen4_wave_rollouts(
    traces_source: Path | str | Sequence[dict[str, Any]],
    capture_sources: Path | str | Sequence[Path | str | dict[str, Any]],
    *,
    wave_tag: str = "",
    expected_adapter: str = "",
    reasoning_effort: str = "high",
    require_think_format: bool = True,
    require_routed_experts: bool = False,
    out_joined_jsonl: Path | None = None,
    out_summary_json: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join GCP OSWorld episode traces with Perlmutter `serve_qwen4_vllm.py` captures.

    Preserves verbatim `prompt_token_ids`, `output_token_ids`, `output_logprobs`,
    `response_text`, `image_sha256s`, and `routed_experts_summary`, computes deterministic
    `format_reward` via `compute_qwen4_format_reward`, and enforces `all_turns_matched`
    (masking incomplete episodes so partial traces never contaminate RL gradients).
    """
    rollouts = load_gcp_episode_traces(traces_source, require_think=require_think_format)
    raw_records = _load_capture_records(capture_sources, wave_tag=wave_tag)

    # Wrap each capture record with a shared consumed flag so records indexed under both
    # raw_prompt_sha256 and norm prompt_sha256 are never double-matched.
    entries: list[list[Any]] = [[rec, False] for rec in raw_records]
    by_req_id: dict[str, list[Any]] = {}
    by_raw_pair: dict[tuple[str, str], deque[list[Any]]] = defaultdict(deque)
    by_norm_pair: dict[tuple[str, str], deque[list[Any]]] = defaultdict(deque)

    for slot in entries:
        rec = slot[0]
        req_id = str(rec.get("request_id") or "").strip()
        if req_id:
            by_req_id[req_id] = slot
        resp_sha = str(rec.get("response_sha256") or "")
        if not resp_sha and isinstance(rec.get("response_text"), str):
            resp_sha = sha256_text(rec["response_text"])
        raw_p_sha = str(rec.get("raw_prompt_sha256") or "")
        norm_p_sha = str(rec.get("prompt_sha256") or "")
        if not norm_p_sha and isinstance(rec.get("prompt_text"), str):
            norm_p_sha = sha256_text(rec["prompt_text"])
        if raw_p_sha:
            by_raw_pair[(raw_p_sha, resp_sha)].append(slot)
        if norm_p_sha:
            by_norm_pair[(norm_p_sha, resp_sha)].append(slot)

    def _pop_unconsumed(q: deque[list[Any]] | None) -> dict[str, Any] | None:
        if not q:
            return None
        while q:
            slot = q.popleft()
            if not slot[1]:
                slot[1] = True
                return slot[0]
        return None

    def _match_capture(turn: dict[str, Any]) -> dict[str, Any] | None:
        req_id = str(turn.get("request_id") or "").strip()
        if req_id and req_id in by_req_id and not by_req_id[req_id][1]:
            by_req_id[req_id][1] = True
            return by_req_id[req_id][0]

        p_sha = str(turn.get("prompt_sha256") or "")
        r_sha = str(turn.get("response_sha256") or "")
        if p_sha and r_sha:
            hit = _pop_unconsumed(by_raw_pair.get((p_sha, r_sha)))
            if hit is not None:
                return hit
            hit = _pop_unconsumed(by_norm_pair.get((p_sha, r_sha)))
            if hit is not None:
                return hit

        p_txt = str(turn.get("prompt_text") or "")
        if p_txt and r_sha and reasoning_effort:
            try:
                norm_sha = sha256_text(normalize_qwen4_prompt(p_txt, reasoning_effort))
                hit = _pop_unconsumed(by_norm_pair.get((norm_sha, r_sha)))
                if hit is not None:
                    return hit
            except ValueError:
                pass
        return None

    matched_turns = 0
    missing_turns = 0
    corrupt_capture_turns = 0
    missing_routed_experts_turns = 0
    routed_experts_matched_turns = 0
    adapters_seen: set[str] = set()
    stale_adapter_turns = 0
    episodes_all_matched = 0
    episodes_masked_unmatched = 0

    joined_episodes: list[dict[str, Any]] = []
    all_turn_format_rewards: list[float] = []

    for ep in rollouts:
        ep_raw_turns = list(ep.get("turns") or [])
        joined_turns: list[dict[str, Any]] = []
        unmatched_indices: list[int] = []
        ep_fmt_scores: list[float] = []
        ep_parse_failures = 0
        ep_think_chars: list[int] = []

        for t in ep_raw_turns:
            cap = _match_capture(t)
            if cap is None:
                missing_turns += 1
                unmatched_indices.append(int(t["turn_idx"]))
                ep_fmt_scores.append(float(t["format_reward"]))
                all_turn_format_rewards.append(float(t["format_reward"]))
                if t["parse_failure"]:
                    ep_parse_failures += 1
                ep_think_chars.append(int(t["think_chars"]))
                continue

            prompt_ids = [int(x) for x in (cap.get("prompt_token_ids") or [])]
            output_ids = [int(x) for x in (cap.get("output_token_ids") or [])]
            output_lps = [float(x) for x in (cap.get("output_logprobs") or [])]
            if not prompt_ids or not output_ids or len(output_ids) != len(output_lps):
                missing_turns += 1
                corrupt_capture_turns += 1
                unmatched_indices.append(int(t["turn_idx"]))
                ep_fmt_scores.append(float(t["format_reward"]))
                all_turn_format_rewards.append(float(t["format_reward"]))
                if t["parse_failure"]:
                    ep_parse_failures += 1
                ep_think_chars.append(int(t["think_chars"]))
                continue

            re_summary = (
                cap.get("routed_experts_summary")
                if cap.get("routed_experts_summary") is not None
                else cap.get("routed_experts")
            )
            if require_routed_experts and re_summary is None:
                missing_turns += 1
                missing_routed_experts_turns += 1
                unmatched_indices.append(int(t["turn_idx"]))
                ep_fmt_scores.append(float(t["format_reward"]))
                all_turn_format_rewards.append(float(t["format_reward"]))
                if t["parse_failure"]:
                    ep_parse_failures += 1
                ep_think_chars.append(int(t["think_chars"]))
                continue

            if re_summary is not None:
                routed_experts_matched_turns += 1

            matched_turns += 1
            ad = str(cap.get("adapter") or "base")
            adapters_seen.add(ad)
            if expected_adapter and ad != expected_adapter:
                stale_adapter_turns += 1

            resp_text = str(cap.get("response_text", t.get("response_text", "")))
            cls = _classify_qwen4_turn(
                resp_text,
                {"executed_actions": t.get("tool_names") or []},
                require_think=require_think_format,
            )
            fmt_r = float(cls["format_reward"])
            ep_fmt_scores.append(fmt_r)
            all_turn_format_rewards.append(fmt_r)
            if cls["parse_failure"]:
                ep_parse_failures += 1
            ep_think_chars.append(int(cls["think_chars"]))

            joined_turns.append(
                {
                    "turn_idx": int(t["turn_idx"]),
                    "request_id": str(cap.get("request_id") or t.get("request_id") or ""),
                    "adapter": ad,
                    "adapter_path": cap.get("adapter_path"),
                    "adapter_int_id": cap.get("adapter_int_id"),
                    "image_sha256s": [str(h) for h in (cap.get("image_sha256s") or [])],
                    "prompt_text": str(cap.get("prompt_text", t.get("prompt_text", ""))),
                    "response_text": resp_text,
                    "prompt_token_ids": prompt_ids,
                    "output_token_ids": output_ids,
                    "output_logprobs": output_lps,
                    "routed_experts_summary": re_summary,
                    "format_reward": fmt_r,
                    "finish_reason": str(cap.get("finish_reason") or "stop"),
                    "is_done_call": bool(cls["is_done_call"]),
                    "parse_failure": bool(cls["parse_failure"]),
                    "parse_error": bool(cls["parse_failure"]),
                    "think_chars": int(cls["think_chars"]),
                }
            )

        all_matched = bool(ep_raw_turns) and (len(joined_turns) == len(ep_raw_turns))
        if all_matched:
            episodes_all_matched += 1
            mask_reason = ""
        else:
            episodes_masked_unmatched += 1
            mask_reason = "no_turns" if not ep_raw_turns else "unmatched_turns"

        ep_copy = {k: v for k, v in ep.items() if k != "turns"}
        if joined_turns:
            last_is_done = bool(joined_turns[-1]["is_done_call"])
            ep_copy["premature_done"] = bool(
                ep_copy["valid"]
                and not ep_copy["solved"]
                and (last_is_done or (ep_copy["terminated"] and not ep_copy["truncated"]))
            )
            ep_copy["max_steps_loop"] = bool(
                ep_copy["valid"]
                and not ep_copy["solved"]
                and not ep_copy["premature_done"]
                and (ep_copy["truncated"] or int(ep_copy["n_turns"]) >= 30)
            )
        ep_copy["parse_failure_turns"] = ep_parse_failures
        ep_copy["parse_error_turns"] = ep_parse_failures
        ep_copy["mean_think_chars"] = round(statistics.mean(ep_think_chars), 1) if ep_think_chars else 0.0
        ep_copy["mean_format_reward"] = round(statistics.mean(ep_fmt_scores), 4) if ep_fmt_scores else 0.0
        ep_copy["expected_turn_count"] = len(ep_raw_turns)
        ep_copy["matched_turn_count"] = len(joined_turns)
        ep_copy["unmatched_turn_indices"] = unmatched_indices
        ep_copy["all_turns_matched"] = all_matched
        ep_copy["masked_for_rl"] = not (bool(ep_copy["valid"]) and all_matched)
        ep_copy["mask_reason"] = mask_reason if not all_matched else ("" if ep_copy["valid"] else "invalid_env")
        # Fail-closed: mask unmatched episodes by emitting empty `turns` so no partial episode
        # can ever leak into RL gradients even if a downstream reader ignores `all_turns_matched`.
        ep_copy["turns"] = joined_turns if all_matched else []
        joined_episodes.append(ep_copy)

    # Wave telemetry aggregation (pass@1, pass@G, active 0 < solves < G, behavioral canaries)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in joined_episodes:
        by_task[str(ep["task_id"])].append(ep)

    valid_rollouts = [ep for ep in joined_episodes if ep["valid"]]
    solved_rollouts = [ep for ep in valid_rollouts if ep["solved"]]
    failed_rollouts = [ep for ep in valid_rollouts if not ep["solved"]]

    total_turns_valid = sum(int(ep["expected_turn_count"]) for ep in valid_rollouts)
    total_parse_fail_turns = sum(int(ep["parse_failure_turns"]) for ep in valid_rollouts)
    valid_think_means = [float(ep["mean_think_chars"]) for ep in valid_rollouts if ep["expected_turn_count"] > 0]
    valid_fmt_means = [float(ep["mean_format_reward"]) for ep in valid_rollouts if ep["expected_turn_count"] > 0]

    dead_zero_groups = 0
    active_groups = 0
    active_solves_between_0_and_g = 0
    saturated_all_solved_groups = 0
    insufficient_valid_groups = 0
    pass_at_g_tasks = 0

    domain_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "tasks": 0,
            "valid_rollouts": 0,
            "solved_rollouts": 0,
            "pass_at_g_tasks": 0,
            "active_groups": 0,
            "dead_zero_groups": 0,
        }
    )

    per_task_summary: list[dict[str, Any]] = []
    for task_id, items in sorted(by_task.items()):
        dom = str(items[0]["domain"])
        v_items = [x for x in items if x["valid"]]
        n_v = len(v_items)
        n_s = sum(1 for x in v_items if x["solved"])
        rewards = [float(x["episode_return"]) for x in v_items if x["episode_return"] is not None]
        fmt_vals = [float(x["mean_format_reward"]) for x in v_items if x["expected_turn_count"] > 0]
        has_variance = n_v >= 2 and bool(rewards) and (max(rewards) - min(rewards) > 1e-6)
        is_binary_active = n_v >= 2 and (0 < n_s < n_v)

        ds = domain_stats[dom]
        ds["tasks"] += 1
        ds["valid_rollouts"] += n_v
        ds["solved_rollouts"] += n_s
        if n_s >= 1:
            pass_at_g_tasks += 1
            ds["pass_at_g_tasks"] += 1
        if is_binary_active:
            active_solves_between_0_and_g += 1

        if n_v < 2:
            insufficient_valid_groups += 1
            status = "insufficient_valid"
        elif has_variance:
            active_groups += 1
            ds["active_groups"] += 1
            status = "active"
        elif n_s == 0:
            dead_zero_groups += 1
            ds["dead_zero_groups"] += 1
            status = "dead_0"
        else:
            saturated_all_solved_groups += 1
            status = "all_solved"

        per_task_summary.append(
            {
                "task_id": task_id,
                "domain": dom,
                "group_total": len(items),
                "valid": n_v,
                "solved": n_s,
                "pass_rate": round(float(n_s) / float(n_v), 6) if n_v > 0 else None,
                "mean_return": round(statistics.mean(rewards), 4) if rewards else None,
                "mean_format_reward": round(statistics.mean(fmt_vals), 4) if fmt_vals else None,
                "status": status,
            }
        )

    n_tasks = len(by_task)
    n_valid = len(valid_rollouts)
    n_failed = len(failed_rollouts)
    premature_done_n = sum(1 for r in failed_rollouts if r["premature_done"])
    max_steps_n = sum(1 for r in failed_rollouts if r["max_steps_loop"])

    total_expected_turns = matched_turns + missing_turns
    match_rate_pct = round(100.0 * matched_turns / total_expected_turns, 3) if total_expected_turns else 0.0
    premature_done_rate_pct = round(100.0 * premature_done_n / n_failed, 2) if n_failed else 0.0
    premature_done_of_valid_pct = round(100.0 * premature_done_n / n_valid, 2) if n_valid else 0.0
    parse_failure_rate_pct = (
        round(100.0 * total_parse_fail_turns / total_turns_valid, 3) if total_turns_valid else 0.0
    )
    mean_format_reward = (
        round(statistics.mean(all_turn_format_rewards), 4) if all_turn_format_rewards else 0.0
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "wave_tag": wave_tag,
        "n_tasks": n_tasks,
        "n_rollouts_total": len(joined_episodes),
        "n_rollouts_valid": n_valid,
        "valid_rate_pct": round(100.0 * n_valid / len(joined_episodes), 2) if joined_episodes else 0.0,
        "pass_at_1_pct": round(100.0 * len(solved_rollouts) / n_valid, 2) if n_valid else 0.0,
        "mer_pct": (
            round(100.0 * statistics.mean(float(r["episode_return"]) for r in valid_rollouts), 2)
            if n_valid
            else 0.0
        ),
        "pass_at_g_pct": round(100.0 * pass_at_g_tasks / n_tasks, 2) if n_tasks else 0.0,
        "headroom_pts": (
            round((100.0 * pass_at_g_tasks / n_tasks) - (100.0 * len(solved_rollouts) / n_valid), 2)
            if (n_tasks and n_valid)
            else 0.0
        ),
        "active_task_count": active_solves_between_0_and_g,
        "mean_format_reward": mean_format_reward,
        "rl_group_partition": {
            "active_nonzero_var": active_groups,
            "active_solves_between_0_and_g": active_solves_between_0_and_g,
            "active_pct": round(100.0 * active_groups / n_tasks, 2) if n_tasks else 0.0,
            "dead_zero_solves": dead_zero_groups,
            "dead_zero_pct": round(100.0 * dead_zero_groups / n_tasks, 2) if n_tasks else 0.0,
            "saturated_all_solved": saturated_all_solved_groups,
            "insufficient_valid": insufficient_valid_groups,
        },
        "behavioral_canaries": {
            "premature_done_count": premature_done_n,
            "premature_done_rate_pct": premature_done_rate_pct,
            "premature_done_of_failures_pct": premature_done_rate_pct,
            "premature_done_of_valid_pct": premature_done_of_valid_pct,
            "max_steps_loop_count": max_steps_n,
            "max_steps_of_failures_pct": round(100.0 * max_steps_n / n_failed, 2) if n_failed else 0.0,
            "total_turns": total_turns_valid,
            "parse_failure_turns": total_parse_fail_turns,
            "parse_error_turns": total_parse_fail_turns,
            "parse_failure_rate_pct": parse_failure_rate_pct,
            "parse_error_rate_pct": parse_failure_rate_pct,
            "mean_think_chars": round(statistics.mean(valid_think_means), 1) if valid_think_means else 0.0,
            "mean_format_reward": (
                round(statistics.mean(valid_fmt_means), 4) if valid_fmt_means else mean_format_reward
            ),
            "mean_turns_solved": (
                round(statistics.mean(r["n_turns"] for r in solved_rollouts), 2) if solved_rollouts else 0.0
            ),
            "mean_turns_failed": (
                round(statistics.mean(r["n_turns"] for r in failed_rollouts), 2) if failed_rollouts else 0.0
            ),
        },
        "capture_join": {
            "capture_records_loaded": len(raw_records),
            "matched_turns": matched_turns,
            "missing_turns": missing_turns,
            "corrupt_capture_turns": corrupt_capture_turns,
            "missing_routed_experts_turns": missing_routed_experts_turns,
            "routed_experts_matched_turns": routed_experts_matched_turns,
            "match_rate_pct": match_rate_pct,
            "episodes_total": len(joined_episodes),
            "episodes_all_turns_matched": episodes_all_matched,
            "episodes_masked_unmatched": episodes_masked_unmatched,
            "adapters_seen": sorted(adapters_seen),
            "stale_adapter_turns": stale_adapter_turns,
            "zero_stale_policy_mixing": (stale_adapter_turns == 0 and len(adapters_seen) <= 1),
        },
        "per_domain": dict(sorted(domain_stats.items())),
        "per_task": per_task_summary,
    }

    log(
        f"[{wave_tag or 'wave'}] JOIN & TELEMETRY: "
        f"match={match_rate_pct:.2f}% ({matched_turns}/{total_expected_turns}, masked_eps={episodes_masked_unmatched}), "
        f"pass@1={report['pass_at_1_pct']}%, pass@G={report['pass_at_g_pct']}%, "
        f"active={active_solves_between_0_and_g}/{n_tasks}, "
        f"premature_done={premature_done_rate_pct}%, "
        f"parse_failure={parse_failure_rate_pct}%, "
        f"fmt_reward={mean_format_reward:.4f}"
    )

    if out_joined_jsonl is not None:
        out_joined_jsonl.parent.mkdir(parents=True, exist_ok=True)
        lines = "".join(json.dumps(ep, ensure_ascii=False) + "\n" for ep in joined_episodes)
        atomic_write(out_joined_jsonl, lines)

    if out_summary_json is not None:
        atomic_write(out_summary_json, json.dumps(report, indent=2) + "\n")

    return joined_episodes, report


# ---------------------------------------------------------------------------
# Perlmutter M1 Rollout Launcher Script & `run_qwen4_rl_wave.sbatch` Builders
# ---------------------------------------------------------------------------


def build_m1_serve_node_script(
    *,
    serve_mode: str,
    model_path: str = DEFAULT_MODEL_PATH,
    vllm_image: str = DEFAULT_TRAIN_IMAGE,
    mtp_tokens: int = 3,
    reasoning_effort: str = "high",
    max_model_len: int = 32768,
    max_num_seqs: int = 48,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
    max_loras: int = 1,
    router_port: int = 18186,
    replica_port_base: int = 18500,
    enforce_eager: bool = False,
) -> str:
    """Build the Perlmutter 4x A100-80GB compute-node M1 (`BF16 DP=2xTP=2`) serving script.

    - `m1_mtp`: `BF16 DP=2xTP=2 + MTP k=3 + --enable-lora` (0s hot-swap via `active-adapter.txt`)
    - `m1_r3`:  `BF16 DP=2xTP=2 + MTP=0   + --enable-lora --enable-return-routed-experts`
    """
    if serve_mode not in VALID_SERVE_MODES:
        raise ValueError(f"Unsupported serve_mode={serve_mode!r}; expected one of {VALID_SERVE_MODES}")
    if serve_mode == "m1_r3":
        eff_mtp = 0
        enable_routed_experts = True
    else:
        eff_mtp = int(mtp_tokens)
        if eff_mtp < 0:
            raise ValueError(f"mtp_tokens must be >= 0, got {eff_mtp}")
        enable_routed_experts = False

    mode_flags: list[str] = []
    if eff_mtp > 0:
        mode_flags.extend(["--mtp-tokens", str(eff_mtp)])
    if enable_routed_experts:
        mode_flags.append("--enable-return-routed-experts")
    if enforce_eager:
        mode_flags.append("--enforce-eager")
    mode_flags_shell = " ".join(shlex.quote(x) for x in mode_flags)

    return f"""#!/usr/bin/env bash
# Auto-generated Qwen4-35B-A3B Perlmutter 4x A100-80GB M1 Rollout Server ({serve_mode})
# Topology: BF16 DP=2 x TP=2 | MTP={eff_mtp} | LoRA=ON (0s hot-swap) | R3_EXPERTS={1 if enable_routed_experts else 0}
set -euo pipefail

WORK="${{1:?work dir}}"
WAVE_TAG="${{2:?wave tag}}"
CAPTURE_DIR="${{3:-$WORK/capture/$WAVE_TAG}}"
cd "$WORK"

SERVE_MODE={shlex.quote(serve_mode)}
IMAGE={shlex.quote(vllm_image)}
MODEL_BF16={shlex.quote(model_path)}
ROUTER_PORT={int(router_port)}
BASE_PORT={int(replica_port_base)}
REASONING_EFFORT={shlex.quote(reasoning_effort)}

mkdir -p "$CAPTURE_DIR"
IFS= read -r TOKEN < "$WORK/endpoint-token"
if [[ ! -f "$WORK/active-adapter.txt" ]]; then
    printf 'base\\n' > "$WORK/active-adapter.txt"
fi

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${{#GPU_INDICES[@]}}"
if (( NGPU < 4 )); then
    echo "ERROR: M1 DP=2xTP=2 requires 4 GPUs, found $NGPU" >&2
    exit 1
fi

JOB_TAG="${{SLURM_JOB_ID:-local}}"
echo "[$(date -u +%H:%M:%SZ)] Qwen4 M1 Rollout Server mode=${{SERVE_MODE}} wave=${{WAVE_TAG}} node=$(hostname -s) job=${{JOB_TAG}}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv > "$WORK/gpu-device-${{JOB_TAG}}.csv"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw \\
    --format=csv,nounits -l 1 > "$WORK/gpu-telemetry-${{JOB_TAG}}.csv" &
SMI_PID=$!

(
    echo "timestamp_utc,mem_total_mib,mem_used_mib,mem_available_mib"
    while true; do
        ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        read -r tot used avail < <(free -m | awk '/^Mem:/ {{print $2, $3, $7}}')
        echo "${{ts}},${{tot}},${{used}},${{avail}}"
        sleep 5
    done
) > "$WORK/host-ram-${{JOB_TAG}}.csv" &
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
    for _ in $(seq 1 30); do
        max_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'BEGIN{{m=0}} {{if($1+0>m) m=$1+0}} END{{print m}}')
        if (( max_mib < 500 )); then
            break
        fi
        sleep 2
    done
    rm -f "$WORK/ready-${{WAVE_TAG}}"
    for d in "${{CACHE_DIRS[@]+${{CACHE_DIRS[@]}}}}"; do
        [[ -n "$d" && "$d" == /tmp/* ]] && rm -rf "$d" 2>/dev/null || true
    done
}}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

BACKENDS=()
for rep in 0 1; do
    g0="${{GPU_INDICES[$((rep * 2))]}}"
    g1="${{GPU_INDICES[$((rep * 2 + 1))]}}"
    rport=$((BASE_PORT + rep))
    BACKENDS+=("http://127.0.0.1:${{rport}}")
    rcache="/tmp/vllm-qwen4-rl-${{JOB_TAG}}-${{WAVE_TAG}}-rep${{rep}}"
    mkdir -p "$rcache/vllm" "$rcache/inductor" "$rcache/triton" "$rcache/flashinfer" "$rcache/xdg" "$rcache/tmp"
    CACHE_DIRS+=("$rcache")

    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \\
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \\
        -v "$rcache:$rcache" \\
        -w "$WORK" \\
        -e CUDA_VISIBLE_DEVICES="${{g0}},${{g1}}" \\
        -e HOME="$rcache" \\
        -e XDG_CACHE_HOME="$rcache/xdg" \\
        -e VLLM_CACHE_ROOT="$rcache/vllm" \\
        -e TORCHINDUCTOR_CACHE_DIR="$rcache/inductor" \\
        -e TRITON_CACHE_DIR="$rcache/triton" \\
        -e FLASHINFER_WORKSPACE_BASE="$rcache/flashinfer" \\
        -e TMPDIR="$rcache/tmp" \\
        -e HF_HUB_OFFLINE=1 \\
        -e TRANSFORMERS_OFFLINE=1 \\
        -e VLLM_NO_USAGE_STATS=1 \\
        -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \\
        -e VLLM_ENGINE_READY_TIMEOUT_S=900 \\
        -e OMP_NUM_THREADS=4 \\
        -e PYTHONUNBUFFERED=1 \\
        "$IMAGE" \\
        python3 "$WORK/serve_qwen4_vllm.py" \\
            --model "$MODEL_BF16" \\
            --served-name "qwen4-${{SERVE_MODE}}-rep${{rep}}" \\
            --host 127.0.0.1 \\
            --port "$rport" \\
            --tp 2 \\
            --dtype bfloat16 \\
            --kv-cache-dtype auto \\
            --engram-cpu-offload \\
            --disable-custom-all-reduce \\
            --enable-prefix-caching \\
            --max-model-len {int(max_model_len)} \\
            --max-num-seqs {int(max_num_seqs)} \\
            --limit-mm-image 1 \\
            --gpu-memory-utilization {float(gpu_memory_utilization):.2f} \\
            --enable-lora \\
            --max-lora-rank {int(max_lora_rank)} \\
            --max-loras {int(max_loras)} \\
            --active-adapter-file "$WORK/active-adapter.txt" \\
            --reasoning-effort "$REASONING_EFFORT" \\
            --token-file "$WORK/endpoint-token" \\
            --capture-dir "$CAPTURE_DIR" \\
            --capture-logprobs \\
            {mode_flags_shell} \\
        > "$WORK/replica-${{WAVE_TAG}}-rep${{rep}}-${{JOB_TAG}}.log" 2>&1 &
    PIDS+=($!)
    (( rep == 0 )) && sleep 4
done

deadline=$((SECONDS + 900))
for rep in 0 1; do
    rport=$((BASE_PORT + rep))
    pid="${{PIDS[$rep]}}"
    until curl -fsS --max-time 3 "http://127.0.0.1:${{rport}}/health" >/dev/null 2>&1; do
        if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "ERROR: M1 replica ${{rep}} (port ${{rport}}) failed to boot!" >&2
            tail -n 80 "$WORK/replica-${{WAVE_TAG}}-rep${{rep}}-${{JOB_TAG}}.log" >&2 || true
            exit 1
        fi
        sleep 4
    done
    echo "[$(date -u +%H:%M:%SZ)] M1 replica ${{rep}} healthy on 127.0.0.1:${{rport}}"
done

BACKENDS_CSV="$(IFS=,; echo "${{BACKENDS[*]}}")"
rcache_router="/tmp/vllm-qwen4-router-${{JOB_TAG}}-${{WAVE_TAG}}"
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
        --active-adapter-file "$WORK/active-adapter.txt" \\
        --stats-log "$WORK/router-${{WAVE_TAG}}-${{JOB_TAG}}.tsv" \\
    > "$WORK/router-${{WAVE_TAG}}-${{JOB_TAG}}.log" 2>&1 &
ROUTER_PID=$!
PIDS+=($ROUTER_PID)

until curl -fsS --max-time 3 "http://127.0.0.1:${{ROUTER_PORT}}/health" >/dev/null 2>&1; do
    if ! kill -0 "$ROUTER_PID" 2>/dev/null; then
        echo "ERROR: DP router failed to start!" >&2
        tail -n 40 "$WORK/router-${{WAVE_TAG}}-${{JOB_TAG}}.log" >&2 || true
        exit 1
    fi
    sleep 1
done

printf 'READY %s %s %s %s\\n' "$SERVE_MODE" "$(hostname -s)" "$ROUTER_PORT" "$NGPU" > "$WORK/ready-${{WAVE_TAG}}"
echo "[$(date -u +%H:%M:%SZ)] M1 ${{SERVE_MODE}} READY on $(hostname -s):${{ROUTER_PORT}} (capture=${{CAPTURE_DIR}})"

while [[ ! -f "$WORK/STOP" ]]; do
    if ! kill -0 "$ROUTER_PID" 2>/dev/null; then
        echo "ERROR: DP router exited unexpectedly!" >&2
        exit 1
    fi
    sleep 2
done
echo "[$(date -u +%H:%M:%SZ)] Received STOP signal; tearing down M1 cleanly."
"""


def build_rl_wave_sbatch_env(
    *,
    wave_tag: str,
    joined_jsonl: str,
    images_dir: str,
    out_adapter_dir: str,
    out_summary: str,
    rl_algo: str = "gspo",
    score_centering: bool = True,
    init_adapter: str = "",
    ref_adapter: str = "",
    init_optimizer: str = "",
    out_optimizer: str = "",
    active_adapter_file: str = "",
    format_reward_weight: float = 0.0,
    lora_profile: str = "all_linear_moe",
    lora_rank: int = 32,
    lora_alpha: int = 64,
    lr: float = 2e-5,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.98,
    weight_decay: float = 0.01,
    ppo_epochs: int = 1,
    tasks_per_step: int = 2,
    beta_kl: float = 0.002,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    tis_cap: float = 2.0,
    adv_mode: str = "grpo_std",
    loss_norm_mode: str = "trajectory_mean",
    max_grad_norm: float = 0.5,
    max_engine_logp_drift: float = 0.15,
    max_turns_per_episode: int = 30,
    seed: int = 42,
    work_root: str = DEFAULT_WORK_ROOT,
    repo_dir: str = DEFAULT_REMOTE_REPO,
    model_path: str = DEFAULT_MODEL_PATH,
    train_image: str = DEFAULT_TRAIN_IMAGE,
    train_venv: str = DEFAULT_TRAIN_VENV,
    ple_cpu_offload: bool = True,
    grad_ckpt: bool = True,
    host_ram_cap_gb: int = 220,
) -> dict[str, str]:
    """Construct the exact validated environment dict for `run_qwen4_rl_wave.sbatch`."""
    algo = (rl_algo or "").strip().lower()
    if algo not in VALID_RL_ALGOS:
        raise ValueError(f"Unsupported rl_algo={rl_algo!r}; expected one of {VALID_RL_ALGOS}")

    if algo == "r3":
        policy_loss_mode = "gspo"
        eff_score_centering = False
        enable_r3 = True
        tim_mode = "r3"
    else:
        policy_loss_mode = algo
        eff_score_centering = bool(score_centering)
        enable_r3 = False
        tim_mode = "score_centering" if eff_score_centering else "tis"

    return {
        "WORK_ROOT": str(work_root),
        "REPO_DIR": str(repo_dir),
        "TRAIN_IMAGE": str(train_image),
        "TRAIN_VENV": str(train_venv),
        "MODEL_PATH": str(model_path),
        "WAVE_TAG": str(wave_tag),
        "JOINED_JSONL": str(joined_jsonl),
        "IMAGES_DIR": str(images_dir),
        "INIT_ADAPTER": str(init_adapter),
        "REF_ADAPTER": str(ref_adapter),
        "OUT_ADAPTER_DIR": str(out_adapter_dir),
        "OUT_SUMMARY": str(out_summary),
        "INIT_OPTIM": str(init_optimizer),
        "OUT_OPTIM": str(out_optimizer),
        "ACTIVE_ADAPTER_FILE": str(active_adapter_file),
        "RL_ALGO": algo,
        "POLICY_LOSS_MODE": policy_loss_mode,
        "SCORE_CENTERING": "1" if eff_score_centering else "0",
        "ENABLE_R3_ROUTING_REPLAY": "1" if enable_r3 else "0",
        "TIM_CORRECTION_MODE": tim_mode,
        "USE_EXACT_PROMPT_TOKEN_IDS": "1",
        "FORMAT_REWARD_WEIGHT": f"{float(format_reward_weight):.6g}",
        "LORA_PROFILE": str(lora_profile),
        "LORA_RANK": str(int(lora_rank)),
        "LORA_ALPHA": str(int(lora_alpha)),
        "LR": str(lr),
        "ADAM_BETA1": str(adam_beta1),
        "ADAM_BETA2": str(adam_beta2),
        "WEIGHT_DECAY": str(weight_decay),
        "PPO_EPOCHS": str(int(ppo_epochs)),
        "TASKS_PER_STEP": str(int(tasks_per_step)),
        "BETA_KL": str(beta_kl),
        "EPS_LOW": str(eps_low),
        "EPS_HIGH": str(eps_high),
        "TIS_CAP": str(tis_cap),
        "ADV_MODE": str(adv_mode),
        "LOSS_NORM_MODE": str(loss_norm_mode),
        "MAX_GRAD_NORM": str(max_grad_norm),
        "MAX_ENGINE_LOGP_DRIFT": str(max_engine_logp_drift),
        "MAX_TURNS_PER_EPISODE": str(int(max_turns_per_episode)),
        "SEED": str(int(seed)),
        "PLE_CPU_OFFLOAD": "1" if ple_cpu_offload else "0",
        "GRAD_CKPT": "1" if grad_ckpt else "0",
        "HOST_RSS_CAP_GB": str(int(host_ram_cap_gb)),
    }


def build_rl_wave_sbatch_cmd(
    sbatch_script: str,
    env_vars: dict[str, str],
    *,
    qos: str = "regular",
    wall: str = "01:30:00",
    job_name: str | None = None,
) -> str:
    """Build a safe remote shell command submitting `run_qwen4_rl_wave.sbatch` with `--export=ALL`."""
    env_assignments = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env_vars.items())
    parts = [
        "env",
        env_assignments,
        "sbatch",
        "--parsable",
        f"--qos={shlex.quote(qos)}",
        f"--time={shlex.quote(wall)}",
        "--export=ALL",
    ]
    if job_name:
        parts.append(f"--job-name={shlex.quote(job_name)}")
    parts.append(shlex.quote(sbatch_script))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Cluster Backend Protocol & Live Perlmutter/GCP Implementation
# ---------------------------------------------------------------------------


class ClusterBackend(Protocol):
    def sync_perlmutter(self, serve_script_text: str) -> None: ...

    def start_m1_serving(
        self,
        *,
        wave_tag: str,
        serve_mode: str,
        active_adapter_spec: str,
        wall: str,
    ) -> tuple[str, str, int]: ...

    def stop_m1_serving(self, job_id: str | None) -> None: ...

    def start_tunnel_and_relay(self, *, compute_node: str, remote_port: int, wave_tag: str) -> None: ...

    def stop_tunnel_and_relay(self) -> None: ...

    def start_gcp_vm(self, *, machine_type: str, extra_catalog_paths: Sequence[Path]) -> None: ...

    def stop_gcp_vm_to_idle(self, *, idle_machine_type: str) -> None: ...

    def run_gcp_rollout(
        self,
        *,
        wave_tag: str,
        local_parquet: Path,
        expected_adapter_name: str,
        group_size: int,
        temp: float,
        top_p: float,
        concurrency: int,
        boot_par: int,
        max_new_tokens: int,
        seed: int,
        rollout_timeout: int,
    ) -> tuple[int, Path]: ...

    def join_wave_rollouts(
        self,
        *,
        wave_tag: str,
        traces_path: Path,
        expected_adapter_name: str,
        require_routed_experts: bool,
        reasoning_effort: str,
        require_think_format: bool,
    ) -> tuple[str, str, dict[str, Any]]: ...

    def submit_and_wait_learner(
        self,
        *,
        wave_tag: str,
        sbatch_env: dict[str, str],
        qos: str,
        wall: str,
    ) -> tuple[str, dict[str, Any]]: ...

    def cancel_slurm_jobs(self, job_ids: Sequence[str]) -> None: ...


class LiveClusterBackend:
    """Production Perlmutter SSH + GCP gcloud/IAP executor enforcing `$0/hr` discipline."""

    def __init__(
        self,
        *,
        run_dir: Path,
        nersc_work: str,
        gcp_run: str,
        token_path: Path,
        gcp_project: str = DEFAULT_GCP_PROJECT,
        gcp_zone: str = DEFAULT_GCP_ZONE,
        gcp_vm: str = DEFAULT_GCP_VM,
        remote_repo: str = DEFAULT_REMOTE_REPO,
        train_image: str = DEFAULT_TRAIN_IMAGE,
        train_venv: str = DEFAULT_TRAIN_VENV,
        tunnel_port: int = 18627,
        relay_port: int = 18628,
        sbatch_script: str = DEFAULT_REMOTE_SBATCH,
        sbatch_poll_s: int = 15,
        sbatch_timeout_s: int = 7200,
    ) -> None:
        self.run_dir = run_dir
        self.nersc_work = nersc_work
        self.remote_work_dir = resolve_remote_work_dir(nersc_work)
        self.gcp_run = gcp_run
        self.token_path = token_path
        self.token = token_path.read_text(encoding="utf-8").strip()
        self.gcp_project = gcp_project
        self.gcp_zone = gcp_zone
        self.gcp_vm = gcp_vm
        self.remote_repo = remote_repo
        self.train_image = train_image
        self.train_venv = train_venv
        self.tunnel_port = int(tunnel_port)
        self.relay_port = int(relay_port)
        self.sbatch_script = sbatch_script
        self.sbatch_poll_s = int(sbatch_poll_s)
        self.sbatch_timeout_s = int(sbatch_timeout_s)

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
        self.tunnel_proc: subprocess.Popen | None = None
        self.relay_proc: subprocess.Popen | None = None
        self._gcp_staged_extra: list[str] = []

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
        last: subprocess.CompletedProcess | None = None
        for attempt in range(1, max(1, retries) + 1):
            res = run_cmd(cmd, check=False, timeout=timeout)
            last = res
            if res.returncode == 0 or not check:
                return res
            log(f"gssh retry {attempt}/{retries} rc={res.returncode}")
            time.sleep(3 * attempt)
        assert last is not None
        raise subprocess.CalledProcessError(last.returncode, cmd, output=last.stdout)

    def sync_perlmutter(self, serve_script_text: str) -> None:
        log(f"Syncing Qwen4 MoE RL code & M1 scripts to Perlmutter $SCRATCH/{self.nersc_work}...")
        nersc_exec(
            f'mkdir -p "$SCRATCH/{self.nersc_work}/capture" "$SCRATCH/{self.nersc_work}/adapters" '
            f'"$SCRATCH/{self.nersc_work}/optim" "$SCRATCH/{self.nersc_work}/waves" '
            f'&& chmod 700 "$SCRATCH/{self.nersc_work}"'
        )

        # Sync training & orchestrator code to remote repo
        p1 = subprocess.Popen(
            [
                "tar",
                "-czf",
                "-",
                "-C",
                str(REPO_ROOT),
                "g1/training/online_rl",
                "g1/training/qwen4_moe",
                "scripts/eval/qwen4_moe",
            ],
            stdout=subprocess.PIPE,
        )
        p2 = subprocess.Popen(NSSH + [f'mkdir -p "{self.remote_repo}" && tar -xzf - -C "{self.remote_repo}"'], stdin=p1.stdout)
        assert p1.stdout is not None
        p1.stdout.close()
        rc2 = p2.wait()
        rc1 = p1.wait()
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"Failed syncing Qwen4 RL code to Perlmutter (rc1={rc1}, rc2={rc2})")

        # Stage serve_qwen4_vllm.py, dp_router.py, generated serve_node_qwen4_rl.sh, and token
        for local_p, remote_name in (
            (QWEN4_DIR / "serve_qwen4_vllm.py", "serve_qwen4_vllm.py"),
            (STAGE2_DIR / "dp_router.py", "dp_router.py"),
        ):
            subprocess.run(
                NSSH + [f'cat > "$SCRATCH/{self.nersc_work}/{remote_name}" && chmod +x "$SCRATCH/{self.nersc_work}/{remote_name}"'],
                input=local_p.read_bytes(),
                check=True,
                timeout=60,
            )
        subprocess.run(
            NSSH + [f'cat > "$SCRATCH/{self.nersc_work}/serve_node_qwen4_rl.sh" && chmod +x "$SCRATCH/{self.nersc_work}/serve_node_qwen4_rl.sh"'],
            input=serve_script_text.encode("utf-8"),
            check=True,
            timeout=60,
        )
        subprocess.run(
            NSSH + [f'umask 077 && cat > "$SCRATCH/{self.nersc_work}/endpoint-token"'],
            input=(self.token + "\n").encode("utf-8"),
            check=True,
            timeout=30,
        )

    def start_m1_serving(
        self,
        *,
        wave_tag: str,
        serve_mode: str,
        active_adapter_spec: str,
        wall: str,
    ) -> tuple[str, str, int]:
        jname = f"g1-q4-m1-{wave_tag[:14]}"
        max_interactive_attempts = 2
        for attempt in range(1, max_interactive_attempts + 2):
            use_regular_fallback = attempt > max_interactive_attempts
            salloc_log = f"$SCRATCH/{self.nersc_work}/salloc-m1-{wave_tag}-{int(time.time())}.log"
            qos_label = "regular-fallback" if use_regular_fallback else f"interactive {attempt}/{max_interactive_attempts}"
            log(
                f"[{wave_tag}] Allocating 4x A100-80GB M1 ({serve_mode}) "
                f"adapter={active_adapter_spec} wall={wall} ({qos_label})..."
            )
            nersc_exec(
                f'rm -f "$SCRATCH/{self.nersc_work}/STOP" "$SCRATCH/{self.nersc_work}/ready-{wave_tag}" '
                f'&& printf "%s\\n" {shlex.quote(active_adapter_spec)} > "$SCRATCH/{self.nersc_work}/active-adapter.txt"',
                timeout=60,
            )
            if use_regular_fallback:
                out = nersc_exec(
                    f'sbatch --parsable -A {os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")} -C "gpu&hbm80g" -q regular '
                    f'--nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --time={shlex.quote(wall)} '
                    f'-J {shlex.quote(jname)} -o {salloc_log} -e {salloc_log} '
                    f'--wrap="srun --ntasks=1 --gpus-per-task=4 bash \\$SCRATCH/{self.nersc_work}/serve_node_qwen4_rl.sh '
                    f'\\$SCRATCH/{self.nersc_work} {shlex.quote(wave_tag)}"',
                    timeout=90,
                ).strip()
                jid = out.splitlines()[-1].strip().split(";")[0].strip()
                if not jid.isdigit():
                    raise RuntimeError(f"M1 regular-fallback sbatch failed for {wave_tag}: {out!r}")
                log(f"[{wave_tag}] Submitted M1 regular-fallback Slurm job={jid} (GCP stays $0/hr until READY)")
            else:
                nersc_exec(
                    f'(setsid nohup salloc -A {os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")} -C "gpu&hbm80g" -q interactive '
                    f'--nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --time={shlex.quote(wall)} '
                    f'-J {shlex.quote(jname)} '
                    f'bash -lc "srun --ntasks=1 --gpus-per-task=4 bash \\$SCRATCH/{self.nersc_work}/serve_node_qwen4_rl.sh '
                    f'\\$SCRATCH/{self.nersc_work} {shlex.quote(wave_tag)}" '
                    f'> {salloc_log} 2>&1 < /dev/null &) >/dev/null 2>&1',
                    timeout=60,
                )
                jid = ""
                jid_deadline = time.monotonic() + 240
                while time.monotonic() < jid_deadline:
                    out = nersc_exec(f'squeue -u $USER -n {shlex.quote(jname)} -h -o "%i %T %N"', check=False, timeout=45)
                    for ln in out.splitlines():
                        parts = ln.strip().split()
                        if len(parts) >= 2 and parts[0].isdigit():
                            jid = parts[0]
                            break
                    if jid:
                        break
                    time.sleep(3)
                if not jid:
                    tail = nersc_exec(f"tail -n 40 {salloc_log} 2>/dev/null || true", check=False)
                    if "Connection timed out" in tail or "Unable to allocate" in tail or not tail.strip():
                        log(f"[{wave_tag}] M1 interactive salloc attempt {attempt}/{max_interactive_attempts} did not allocate; continuing...")
                        time.sleep(15)
                        continue
                    raise RuntimeError(f"M1 4x A100-80GB salloc did not appear in squeue for {wave_tag}!\n{tail}")

            # Wait for READY file (cancel Slurm job if interrupted or failed before READY)
            ready_deadline = time.monotonic() + (7200 if use_regular_fallback else 1200)
            retry_salloc = False
            try:
                while time.monotonic() < ready_deadline:
                    out = nersc_exec(
                        f'if [ -f "$SCRATCH/{self.nersc_work}/ready-{wave_tag}" ]; then '
                        f'cat "$SCRATCH/{self.nersc_work}/ready-{wave_tag}"; '
                        f'else st=$(squeue -h -j {jid} -o "%T %M %R" 2>/dev/null | head -n 1); '
                        f'if [ -n "$st" ]; then echo "STATE:$st"; else echo "STATE:GONE"; fi; fi',
                        check=False,
                        timeout=45,
                    )
                    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                    tail = lines[-1] if lines else ""
                    if tail.startswith("READY "):
                        parts = tail.split()
                        node = parts[2]
                        port = int(parts[3])
                        log(f"[{wave_tag}] M1 ({serve_mode}) READY: job={jid} node={node}:{port}")
                        return jid, node, port
                    if "STATE:GONE" in tail:
                        err_tail = nersc_exec(
                            f'tail -n 80 {salloc_log} "$SCRATCH/{self.nersc_work}/replica-{wave_tag}"*.log 2>/dev/null || true',
                            check=False,
                        )
                        if not use_regular_fallback and "Unable to allocate resources: Connection timed out" in err_tail:
                            log(f"[{wave_tag}] M1 salloc job {jid} hit Perlmutter 6m queue timeout ({qos_label}); retrying/falling back...")
                            retry_salloc = True
                            break
                        raise RuntimeError(f"M1 Slurm job {jid} exited before ready-{wave_tag}!\n{err_tail}")
                    time.sleep(10 if use_regular_fallback else 6)
                else:
                    raise TimeoutError(f"Timed out waiting for M1 ready-{wave_tag} (job={jid})")
            except BaseException:
                self.cancel_slurm_jobs([jid])
                raise
            if retry_salloc:
                time.sleep(15)
                continue
        raise RuntimeError(f"M1 4x A100-80GB allocation exhausted all attempts for {wave_tag}!")

    def stop_m1_serving(self, job_id: str | None) -> None:
        if not job_id:
            return
        log(f"Tearing down Perlmutter M1 serving job {job_id} (zero host-RAM overlap with FSDP2)...")
        nersc_exec(
            f'touch "$SCRATCH/{self.nersc_work}/STOP" && sleep 3 && scancel {shlex.quote(str(job_id))} 2>/dev/null || true',
            check=False,
            timeout=45,
        )
        # Wait until Slurm confirms the M1 job is completely gone before submitting FSDP2 learner
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            st = nersc_exec(f'squeue -h -j {shlex.quote(str(job_id))} -o "%T" 2>/dev/null || true', check=False, timeout=30)
            if not st.strip():
                return
            time.sleep(3)

    def start_tunnel_and_relay(self, *, compute_node: str, remote_port: int, wave_tag: str) -> None:
        self.stop_tunnel_and_relay()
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
                f"127.0.0.1:{self.tunnel_port}:{compute_node}:{int(remote_port)}",
                "perlmutter",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        arm_file = self.run_dir / "current-wave.txt"
        atomic_write(arm_file, f"{wave_tag}\n")
        relay_log = (self.run_dir / "relay.log").open("ab")
        self.relay_proc = subprocess.Popen(
            [
                sys.executable,
                str(STAGE1_DIR / "relay.py"),
                str(self.token_path),
                str(self.run_dir / "model-requests.jsonl"),
                str(arm_file),
                str(self.tunnel_port),
                str(self.relay_port),
            ],
            stdout=relay_log,
            stderr=relay_log,
        )
        for _ in range(30):
            res = run_cmd(
                ["curl", "-fsS", "--max-time", "3", f"http://127.0.0.1:{self.relay_port}/health"],
                check=False,
            )
            if res.returncode == 0:
                log(f"Tunnel + relay healthy on 127.0.0.1:{self.relay_port} -> {compute_node}:{remote_port}")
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

    def start_gcp_vm(self, *, machine_type: str, extra_catalog_paths: Sequence[Path]) -> None:
        log(f"Starting & staging GCP {self.gcp_project}/{self.gcp_vm} ({machine_type})...")
        st = (
            run_cmd(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "describe",
                    self.gcp_vm,
                    f"--project={self.gcp_project}",
                    f"--zone={self.gcp_zone}",
                    "--format=value(status,machineType.basename())",
                ]
            )
            .stdout.decode()
            .strip()
            .split()
        )
        status, mtype = (st[0], st[1]) if len(st) >= 2 else ("UNKNOWN", "")
        if status == "TERMINATED" and mtype != machine_type:
            run_cmd(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "set-machine-type",
                    self.gcp_vm,
                    f"--project={self.gcp_project}",
                    f"--zone={self.gcp_zone}",
                    "--quiet",
                    f"--machine-type={machine_type}",
                ]
            )
        if status != "RUNNING":
            for s_try in range(1, 4):
                r_st = run_cmd(
                    [
                        "gcloud",
                        "compute",
                        "instances",
                        "start",
                        self.gcp_vm,
                        f"--project={self.gcp_project}",
                        f"--zone={self.gcp_zone}",
                        "--quiet",
                    ],
                    check=False,
                    timeout=180,
                )
                if r_st.returncode == 0:
                    break
                log(f"Transient GCP start error ({s_try}/3 rc={r_st.returncode}); retrying...")
                time.sleep(8 * s_try)
            else:
                raise RuntimeError("Failed to start GCP VM after 3 retries")

        time.sleep(6)
        for attempt in range(1, 20):
            try:
                r = self.gcp_ssh("sudo -n docker info >/dev/null && echo GCP_READY", check=False, timeout=45, retries=1)
                if r.returncode == 0:
                    break
            except subprocess.TimeoutExpired:
                log(f"  GCP SSH cold-boot wait attempt {attempt}/19 timed out...")
            time.sleep(4)
        else:
            raise RuntimeError("GCP VM SSH+Docker never became ready")

        self.gcp_ssh('mkdir -p "$HOME/g1-stage3-rl/splits" "$HOME/g1-stage3-rl/extra_catalogs"', timeout=60)
        uploads: list[tuple[Path, str]] = [
            (
                QWEN4_DIR / "desktop.use.highr.i1.reasoning.qwen4.yaml",
                "$HOME/g1-stage3-rl/desktop.use.highr.i1.reasoning.qwen4.yaml",
            ),
            (
                STAGE4_MA_DIR / "run_rollout_stage4.py",
                "$HOME/g1-stage3-rl/run_rollout_stage4.py",
            ),
        ]
        self._gcp_staged_extra = []
        for extra_p in extra_catalog_paths:
            if extra_p.is_file() and extra_p.suffix.lower() == ".jsonl":
                dst = f"$HOME/g1-stage3-rl/extra_catalogs/{extra_p.name}"
                uploads.append((extra_p, dst))
                self._gcp_staged_extra.append(dst)

        for local_p, remote_dst in uploads:
            subprocess.run(
                self.gssh + [f'--command=cat > "{remote_dst}" && chmod +x "{remote_dst}"'],
                input=local_p.read_bytes(),
                check=True,
                timeout=90,
            )

    def stop_gcp_vm_to_idle(self, *, idle_machine_type: str = DEFAULT_GCP_IDLE_MACHINE) -> None:
        log(f"Stopping GCP VM -> TERMINATED {idle_machine_type} ($0/hr zero-idle discipline)...")
        run_cmd(
            [
                "gcloud",
                "compute",
                "instances",
                "stop",
                self.gcp_vm,
                f"--project={self.gcp_project}",
                f"--zone={self.gcp_zone}",
                "--quiet",
            ],
            check=False,
            timeout=240,
        )
        run_cmd(
            [
                "gcloud",
                "compute",
                "instances",
                "set-machine-type",
                self.gcp_vm,
                f"--project={self.gcp_project}",
                f"--zone={self.gcp_zone}",
                "--quiet",
                f"--machine-type={idle_machine_type}",
            ],
            check=False,
            timeout=120,
        )
        st = (
            run_cmd(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "describe",
                    self.gcp_vm,
                    f"--project={self.gcp_project}",
                    f"--zone={self.gcp_zone}",
                    "--format=value(status,machineType.basename())",
                ],
                check=False,
                timeout=45,
            )
            .stdout.decode()
            .strip()
        )
        log(f"GCP idle status ({self.gcp_project}/{self.gcp_vm}): {st}")

    def run_gcp_rollout(
        self,
        *,
        wave_tag: str,
        local_parquet: Path,
        expected_adapter_name: str,
        group_size: int,
        temp: float,
        top_p: float,
        concurrency: int,
        boot_par: int,
        max_new_tokens: int,
        seed: int,
        rollout_timeout: int,
    ) -> tuple[int, Path]:
        wave_dir = self.run_dir / "waves" / wave_tag
        wave_dir.mkdir(parents=True, exist_ok=True)
        remote_parquet = f"$HOME/g1-stage3-rl/splits/{wave_tag}.parquet"

        subprocess.run(
            self.gssh + [f'--command=cat > "{remote_parquet}"'],
            input=local_parquet.read_bytes(),
            check=True,
            timeout=90,
        )

        # Clean orphan Docker containers cleanly before rollout
        self.gcp_ssh(
            'orphans=$(sudo -n docker ps -aq --filter name=lite-env); '
            'if [ -n "$orphans" ]; then sudo -n docker rm -f -v $orphans >/dev/null; fi; '
            'sudo -n docker system prune -f --volumes >/dev/null 2>&1 || true',
            check=False,
            timeout=90,
            retries=2,
        )

        extra_env_val = ":".join(self._gcp_staged_extra)
        shared_seed_flag = "--group-shared-seed false" if int(group_size) > 1 else ""
        sampling_json = json.dumps(
            {
                "temperature": float(temp),
                "top_p": float(top_p),
                "max_new_tokens": int(max_new_tokens),
            },
            separators=(",", ":"),
        )
        remote_cmd = f"""
set -euo pipefail
stage="$HOME/g1-stage3-rl"
suite="$HOME/g1-public-five-20261126/cua"
proc="$HOME/g1-public-five-20261126/processor"
out="$stage/{self.gcp_run}/{wave_tag}"
mkdir -p "$out"
curl -fsS --max-time 6 http://127.0.0.1:30012/v1/models | grep -q {shlex.quote(expected_adapter_name)}
if [ -f "$stage/vm-sampler.py" ]; then
    sudo -n "$suite/.venv/bin/python" "$stage/vm-sampler.py" >> "$out/vm.jsonl" &
    sampler=$!
else
    sampler=""
fi
cleanup_remote() {{
    if [ -n "$sampler" ]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
    fi
}}
trap cleanup_remote EXIT
cd "$suite"
sudo -n env \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    G1_BOOT_PARALLELISM={int(boot_par)} G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \
    G1_EXTRA_TASKS_JSONL="{extra_env_val}" \
    timeout --signal=TERM --kill-after=30 {int(rollout_timeout)} \
    "$suite/.venv/bin/python" "$stage/run_rollout_stage4.py" \
    --model-id Qwen/Qwen3.5-4B --model-path "$proc" \
    --env-id lite.osworld --sglang-server-url http://127.0.0.1:30012 \
    --prompt-data "{remote_parquet}" \
    --group-size {int(group_size)} {shared_seed_flag} --seed {int(seed)} --concurrency {int(concurrency)} \
    --config-path "$stage/desktop.use.highr.i1.reasoning.qwen4.yaml" \
    --sampling-kwargs {shlex.quote(sampling_json)} \
    --log-root "$out/rollout" --save-video false \
    --min-valid-frac 0.85 --max-attempts 3
"""
        log(
            f"[{wave_tag}] Launching GCP OSWorld rollout "
            f"(adapter={expected_adapter_name}, G={group_size}, T={temp}, c={concurrency})..."
        )
        t0 = time.monotonic()
        res = self.gcp_ssh(
            remote_cmd,
            extra_flags=[
                "--ssh-flag=-o ExitOnForwardFailure=yes",
                f"--ssh-flag=-R 127.0.0.1:30012:127.0.0.1:{self.relay_port}",
            ],
            check=False,
            timeout=int(rollout_timeout) + 300,
            retries=1,
        )
        dt = round(time.monotonic() - t0, 1)
        (wave_dir / "rollout-stdout.log").write_bytes(res.stdout or b"")
        log(f"[{wave_tag}] Finished GCP rollout rc={res.returncode} wall={dt}s")

        traces_tar = wave_dir / "traces-text.tar.gz"
        tar_proc = subprocess.run(
            self.gssh
            + [
                f'--command=cd "$HOME/g1-stage3-rl/{self.gcp_run}/{wave_tag}" '
                f'&& sudo -n tar --exclude="*.png" --exclude="*.jpg" --exclude="*.mp4" '
                f'-czf - --ignore-failed-read vm.jsonl rollout'
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
        )
        if tar_proc.stdout:
            traces_tar.write_bytes(tar_proc.stdout)
        (wave_dir / "traces-copy.log").write_bytes(tar_proc.stderr or b"")
        if traces_tar.is_file() and traces_tar.stat().st_size > 100:
            self.gcp_ssh(
                f'sudo -n rm -rf "$HOME/g1-stage3-rl/{self.gcp_run}/{wave_tag}"',
                check=False,
                timeout=60,
                retries=1,
            )
        return res.returncode, traces_tar

    def join_wave_rollouts(
        self,
        *,
        wave_tag: str,
        traces_path: Path,
        expected_adapter_name: str,
        require_routed_experts: bool,
        reasoning_effort: str,
        require_think_format: bool,
    ) -> tuple[str, str, dict[str, Any]]:
        remote_wave_dir = f"{self.remote_work_dir}/waves/{wave_tag}"
        remote_tar = f"{remote_wave_dir}/traces-text.tar.gz"
        remote_capture_dir = f"{self.remote_work_dir}/capture/{wave_tag}"
        remote_images_dir = f"{remote_capture_dir}/images"
        remote_joined = f"{remote_wave_dir}/joined-episodes.jsonl"
        remote_summary = f"{remote_wave_dir}/join-summary.json"

        nersc_exec(f'mkdir -p "{remote_wave_dir}"')
        with traces_path.open("rb") as f:
            subprocess.run(NSSH + [f'cat > "{remote_tar}"'], stdin=f, check=True, timeout=90)

        r3_flag = "--join-require-routed-experts" if require_routed_experts else ""
        no_think_flag = "" if require_think_format else "--no-require-think-format"
        nersc_exec(
            f'podman-hpc run --rm --net=host --entrypoint "" '
            f'-v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER '
            f'-e PYTHONPATH="{self.remote_repo}" '
            f'{shlex.quote(self.train_image)} '
            f'python3 "{self.remote_repo}/scripts/eval/qwen4_moe/run_qwen4_online_rl.py" '
            f'--join-only '
            f'--join-traces "{remote_tar}" '
            f'--join-capture-dir "{remote_capture_dir}" '
            f'--join-wave-tag {shlex.quote(wave_tag)} '
            f'--join-expected-adapter {shlex.quote(expected_adapter_name)} '
            f'--reasoning-effort {shlex.quote(reasoning_effort)} '
            f'{r3_flag} {no_think_flag} '
            f'--join-out-jsonl "{remote_joined}" '
            f'--join-out-summary "{remote_summary}"',
            timeout=180,
        )
        raw_txt = nersc_exec(f'cat "{remote_summary}"', timeout=60)
        report = json.loads(raw_txt[raw_txt.index("{") :])
        atomic_write(self.run_dir / "waves" / wave_tag / "join-summary.json", json.dumps(report, indent=2) + "\n")
        return remote_joined, remote_images_dir, report

    def submit_and_wait_learner(
        self,
        *,
        wave_tag: str,
        sbatch_env: dict[str, str],
        qos: str,
        wall: str,
    ) -> tuple[str, dict[str, Any]]:
        script_path = (
            self.sbatch_script
            if self.sbatch_script.startswith("/")
            else f"{self.remote_repo}/{self.sbatch_script}"
        )
        jname = f"g1-q4-rl-{wave_tag[:14]}"
        log(
            f"[{wave_tag}] Submitting 4x A100-80GB FSDP2 learner burst "
            f"(algo={sbatch_env['RL_ALGO']}, tim={sbatch_env['TIM_CORRECTION_MODE']}, qos={qos})..."
        )
        is_interactive = str(qos).strip().lower() == "interactive"
        max_interactive_attempts = 2 if is_interactive else 0
        total_attempts = (max_interactive_attempts + 1) if is_interactive else 1
        jid = ""
        salloc_log = ""
        for attempt in range(1, total_attempts + 1):
            use_interactive_now = is_interactive and (attempt <= max_interactive_attempts)
            eff_qos = "interactive" if use_interactive_now else ("regular" if is_interactive else qos)
            if use_interactive_now:
                env_prefix = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in sorted(sbatch_env.items()))
                salloc_log = f"{self.remote_work_dir}/waves/{wave_tag}/salloc-learner-{int(time.time())}.log"
                nersc_exec(
                    f'mkdir -p "{self.remote_work_dir}/waves/{wave_tag}" && '
                    f'(setsid nohup env {env_prefix} salloc -A {os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")} -C "gpu&hbm80g" -q interactive '
                    f'--nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --time={shlex.quote(wall)} '
                    f'-J {shlex.quote(jname)} '
                    f'srun --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 bash {shlex.quote(script_path)} '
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
                    if "Connection timed out" in tail or "Unable to allocate" in tail or not tail.strip():
                        log(f"[{wave_tag}] Interactive learner salloc attempt {attempt}/{max_interactive_attempts} timed out; continuing...")
                        time.sleep(15)
                        continue
                    raise RuntimeError(f"Interactive learner salloc did not appear in squeue for {wave_tag}!\n{tail}")
            else:
                cmd = build_rl_wave_sbatch_cmd(
                    script_path,
                    sbatch_env,
                    qos=eff_qos,
                    wall=wall,
                    job_name=jname,
                )
                out = nersc_exec(cmd, timeout=90).strip()
                jid = out.splitlines()[-1].strip().split(";")[0].strip()
                if not jid.isdigit():
                    raise RuntimeError(f"Unexpected sbatch --parsable output for {wave_tag}: {out!r}")
            log(f"[{wave_tag}] Submitted learner Slurm job={jid} (qos={eff_qos}, attempt={attempt}/{total_attempts})")

            deadline = time.monotonic() + self.sbatch_timeout_s
            try:
                while time.monotonic() < deadline:
                    sq = nersc_exec(f'squeue -h -j {jid} -o "%T %M %R" 2>/dev/null || true', check=False, timeout=45).strip()
                    if not sq:
                        break
                    time.sleep(self.sbatch_poll_s)
                else:
                    raise TimeoutError(f"Learner Slurm job {jid} exceeded timeout ({self.sbatch_timeout_s}s)")
            except BaseException:
                self.cancel_slurm_jobs([jid])
                raise

            out_summary_path = sbatch_env["OUT_SUMMARY"]
            raw = nersc_exec(f'cat {shlex.quote(out_summary_path)}', check=False, timeout=60)
            if "{" in raw:
                summary = json.loads(raw[raw.index("{") :])
                atomic_write(
                    self.run_dir / "waves" / wave_tag / "learner-summary.json",
                    json.dumps(summary, indent=2) + "\n",
                )
                return jid, summary
            if use_interactive_now:
                salloc_tail = nersc_exec(f"tail -n 30 {shlex.quote(salloc_log)} 2>/dev/null || true", check=False)
                if "Unable to allocate resources: Connection timed out" in salloc_tail:
                    log(f"[{wave_tag}] Interactive learner job {jid} hit Perlmutter 6m queue timeout; retrying/falling back to regular...")
                    time.sleep(15)
                    continue
            sacct = nersc_exec(f'sacct -j {jid} --format=JobID,State,ExitCode,Elapsed -n 2>/dev/null || true', check=False)
            raise RuntimeError(
                f"Learner job {jid} finished without summary at {out_summary_path}!\n{sacct}"
            )
        raise RuntimeError(f"Learner allocation exhausted all attempts for {wave_tag}!")

    def cancel_slurm_jobs(self, job_ids: Sequence[str]) -> None:
        clean_ids = sorted({str(j).strip() for j in job_ids if str(j).strip()})
        if not clean_ids:
            return
        joined = " ".join(shlex.quote(j) for j in clean_ids)
        nersc_exec(f"scancel {joined} 2>/dev/null || true", check=False, timeout=30)


# ---------------------------------------------------------------------------
# Online MoE RL Session Orchestrator
# ---------------------------------------------------------------------------


class Qwen4OnlineRLSession:
    """Stage 7B.3 & Stage 7C Online MoE RL Orchestrator enforcing strict zero-idle discipline."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        backend: ClusterBackend | None = None,
    ) -> None:
        self.args = args
        self.run_dir = Path(args.run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.nersc_work = str(args.nersc_work)
        self.gcp_run = str(args.gcp_run)

        self.rl_algo = str(args.rl_algo).strip().lower()
        self.serve_mode = resolve_serve_mode(self.rl_algo, getattr(args, "serve_mode", None))
        regime_cfg = resolve_training_regime(
            init_adapter=str(getattr(args, "init_adapter", "") or ""),
            ref_adapter=str(getattr(args, "ref_adapter", "") or ""),
            format_reward_weight=getattr(args, "format_reward_weight", None),
        )
        self.regime = regime_cfg["regime"]
        self.init_adapter = regime_cfg["init_adapter"]
        self.ref_adapter = regime_cfg["ref_adapter"]
        self.format_reward_weight = float(regime_cfg["format_reward_weight"])

        self.token_path = self.run_dir / "endpoint-token"
        if not self.token_path.exists():
            self.token_path.write_text(secrets.token_hex(24) + "\n", encoding="utf-8")
            os.chmod(self.token_path, 0o600)

        self.task_history_path = self.run_dir / "task-history.json"
        self.task_history: dict[str, list[float]] = load_task_history(self.task_history_path)

        self.backend: ClusterBackend = backend or LiveClusterBackend(
            run_dir=self.run_dir,
            nersc_work=self.nersc_work,
            gcp_run=self.gcp_run,
            token_path=self.token_path,
            gcp_project=args.gcp_project,
            gcp_zone=args.gcp_zone,
            gcp_vm=args.gcp_vm,
            remote_repo=args.remote_repo,
            train_image=args.train_image,
            train_venv=args.train_venv,
            tunnel_port=args.tunnel_port,
            relay_port=args.relay_port,
            sbatch_script=args.sbatch_script,
        )

        self.active_m1_job_id: str | None = None
        self.gcp_running: bool = False
        self.gcp_ever_started: bool = False
        self.owned_job_ids: set[str] = set()
        self.started_mono = time.monotonic()
        self.wave_history: list[dict[str, Any]] = []
        self.eval_history: list[dict[str, Any]] = []
        self.halt_reason: str | None = None

    def _resolve_catalog_sources(self) -> tuple[list[Path], list[Path]]:
        if getattr(self.args, "task_sources", None):
            sources = [Path(p) for p in self.args.task_sources]
        else:
            sources = []
            for cand in (
                DEFAULT_SYNTH814_PARQUET,
                DEFAULT_MULTIAPP_BRIDGE_JSONL,
                DEFAULT_CALC_BRIDGE_PARQUET,
            ):
                if cand.is_file():
                    sources.append(cand)
            if not any(p.name == DEFAULT_MULTIAPP_BRIDGE_JSONL.name for p in sources) and DEFAULT_MULTIAPP_BRIDGE_MANIFEST.is_file():
                sources.append(DEFAULT_MULTIAPP_BRIDGE_MANIFEST)
        if not sources:
            raise FileNotFoundError(
                "No RL task catalog sources found! Pass --task-sources with synth814 / bridge parquets or manifests."
            )

        extra_jsonls: list[Path] = []
        for p in list(getattr(self.args, "extra_task_jsonls", []) or []):
            ep = Path(p)
            if ep.is_file():
                extra_jsonls.append(ep)
        for p in sources:
            if p.suffix.lower() == ".jsonl" and p.is_file() and p not in extra_jsonls:
                extra_jsonls.append(p)
        if not extra_jsonls:
            for default_j in (DEFAULT_MULTIAPP_BRIDGE_JSONL, DEFAULT_CALC_BRIDGE_JSONL):
                if default_j.is_file():
                    extra_jsonls.append(default_j)
        return sources, extra_jsonls

    def load_catalog(self) -> tuple[dict[str, dict[str, Any]], list[Path]]:
        sources, extra_jsonls = self._resolve_catalog_sources()
        splits_p = Path(self.args.splits_json) if getattr(self.args, "splits_json", "") else None
        extra_eval_pqs = [Path(p) for p in (getattr(self.args, "eval_exclude_parquets", []) or [])]
        if not extra_eval_pqs and DEFAULT_EVAL115_PARQUET.is_file():
            extra_eval_pqs.append(DEFAULT_EVAL115_PARQUET)
        exclude_ids = load_eval_exclude_ids(splits_p, extra_eval_pqs)
        catalog = load_unified_task_catalog(sources, eval_exclude_ids=exclude_ids, fail_on_overlap=True)
        return catalog, extra_jsonls

    def _remote_work_root(self) -> str:
        return resolve_remote_work_dir(self.nersc_work)

    def _build_wave_sbatch_env(
        self,
        *,
        wave_tag: str,
        step_num: int,
        wave_num: int,
        joined_jsonl: str,
        images_dir: str,
        current_adapter_path: str,
        current_optimizer_path: str,
    ) -> tuple[dict[str, str], str, str]:
        work_dir = self._remote_work_root()
        next_adapter_name = f"rl_step_{step_num}"
        next_adapter_dir = f"{work_dir}/adapters/{next_adapter_name}"
        next_optim_path = f"{work_dir}/optim/optimizer_step_{step_num}.pt"
        out_summary = f"{work_dir}/waves/{wave_tag}/learner-summary.json"
        active_adapter_file = f"{work_dir}/active-adapter.txt"

        env = build_rl_wave_sbatch_env(
            wave_tag=wave_tag,
            joined_jsonl=joined_jsonl,
            images_dir=images_dir,
            out_adapter_dir=next_adapter_dir,
            out_summary=out_summary,
            rl_algo=self.rl_algo,
            score_centering=not bool(getattr(self.args, "no_score_centering", False)),
            init_adapter=current_adapter_path,
            ref_adapter=self.ref_adapter,
            init_optimizer=current_optimizer_path,
            out_optimizer=next_optim_path,
            active_adapter_file=active_adapter_file,
            format_reward_weight=self.format_reward_weight,
            lora_profile=self.args.lora_profile,
            lora_rank=self.args.lora_rank,
            lora_alpha=self.args.lora_alpha,
            lr=self.args.lr,
            adam_beta1=self.args.adam_beta1,
            adam_beta2=self.args.adam_beta2,
            weight_decay=self.args.weight_decay,
            ppo_epochs=self.args.ppo_epochs,
            tasks_per_step=self.args.tasks_per_step,
            beta_kl=self.args.beta_kl,
            eps_low=self.args.eps_low,
            eps_high=self.args.eps_high,
            tis_cap=self.args.tis_cap,
            adv_mode=self.args.advantage_mode,
            loss_norm_mode=self.args.loss_norm_mode,
            max_grad_norm=self.args.max_grad_norm,
            max_engine_logp_drift=self.args.max_engine_logp_drift,
            max_turns_per_episode=self.args.max_turns_per_episode,
            seed=int(self.args.seed) + int(wave_num),
            work_root=self.args.work_root,
            repo_dir=self.args.remote_repo,
            model_path=self.args.model_path,
            train_image=self.args.train_image,
            train_venv=self.args.train_venv,
        )
        return env, next_adapter_dir, next_optim_path

    def _run_rollout_window_zero_idle(
        self,
        *,
        wave_tag: str,
        serve_mode: str,
        adapter_spec: str,
        expected_adapter_name: str,
        local_parquet: Path,
        extra_jsonls: Sequence[Path],
        group_size: int,
        temp: float,
        top_p: float,
        seed: int,
    ) -> tuple[int, Path]:
        """Run one strict zero-idle rollout window: M1 READY -> GCP START -> Rollout -> GCP STOP -> M1 STOP."""
        m1_job_id, compute_node, remote_port = self.backend.start_m1_serving(
            wave_tag=wave_tag,
            serve_mode=serve_mode,
            active_adapter_spec=adapter_spec,
            wall=self.args.serve_wall,
        )
        self.active_m1_job_id = m1_job_id
        self.owned_job_ids.add(m1_job_id)

        try:
            self.backend.start_tunnel_and_relay(
                compute_node=compute_node,
                remote_port=remote_port,
                wave_tag=wave_tag,
            )
            self.gcp_ever_started = True
            self.backend.start_gcp_vm(
                machine_type=self.args.gcp_machine,
                extra_catalog_paths=extra_jsonls,
            )
            self.gcp_running = True

            rc, traces_path = self.backend.run_gcp_rollout(
                wave_tag=wave_tag,
                local_parquet=local_parquet,
                expected_adapter_name=expected_adapter_name,
                group_size=group_size,
                temp=temp,
                top_p=top_p,
                concurrency=self.args.concurrency,
                boot_par=self.args.boot_par,
                max_new_tokens=self.args.max_new_tokens,
                seed=seed,
                rollout_timeout=self.args.rollout_timeout,
            )
        finally:
            # Strict zero-idle teardown BEFORE learner submission or exception unwind!
            self.backend.stop_tunnel_and_relay()
            if self.gcp_running:
                self.backend.stop_gcp_vm_to_idle(idle_machine_type=self.args.gcp_idle_machine)
                self.gcp_running = False
            if self.active_m1_job_id:
                jid_to_stop = self.active_m1_job_id
                self.active_m1_job_id = None
                self.backend.stop_m1_serving(jid_to_stop)

        return rc, traces_path

    def _run_eval64_checkpoint(
        self,
        *,
        eval_tag: str,
        adapter_name: str,
        adapter_path: str,
        extra_jsonls: Sequence[Path],
        cumulative_opt_steps: int,
    ) -> dict[str, Any]:
        eval_splits_dir = self.run_dir / "eval64_splits"
        manifest = build_eval64_halves(Path(self.args.splits_json), eval_splits_dir)
        eval_parquet = Path(manifest["all64_parquet"])
        adapter_spec = "base" if not adapter_path else f"{adapter_name}={adapter_path}"
        eval_serve_mode = self.serve_mode

        _, traces_path = self._run_rollout_window_zero_idle(
            wave_tag=eval_tag,
            serve_mode=eval_serve_mode,
            adapter_spec=adapter_spec,
            expected_adapter_name=adapter_name if adapter_path else "base",
            local_parquet=eval_parquet,
            extra_jsonls=extra_jsonls,
            group_size=int(self.args.eval_group_size),
            temp=float(self.args.eval_temp),
            top_p=1.0,
            seed=int(self.args.seed),
        )
        _, _, eval_report = self.backend.join_wave_rollouts(
            wave_tag=eval_tag,
            traces_path=traces_path,
            expected_adapter_name=adapter_name if adapter_path else "base",
            require_routed_experts=False,
            reasoning_effort=self.args.reasoning_effort,
            require_think_format=not bool(self.args.no_require_think_format),
        )
        solves = sum(int(x.get("solved", 0)) for x in eval_report.get("per_task") or [])
        n_valid = int(eval_report.get("n_rollouts_valid", 0))
        entry = {
            "eval_tag": eval_tag,
            "adapter": adapter_name if adapter_path else "base",
            "adapter_path": adapter_path,
            "cumulative_opt_steps": cumulative_opt_steps,
            "solves": solves,
            "valid": n_valid,
            "pass_at_1_pct": eval_report.get("pass_at_1_pct", 0.0),
            "premature_done_rate_pct": eval_report["behavioral_canaries"]["premature_done_rate_pct"],
            "parse_failure_rate_pct": eval_report["behavioral_canaries"]["parse_failure_rate_pct"],
            "mean_format_reward": eval_report.get("mean_format_reward", 0.0),
        }
        self.eval_history.append(entry)
        log(
            f"[{eval_tag}] EVAL64 CHECKPOINT: {solves}/{n_valid} ({entry['pass_at_1_pct']}%), "
            f"prem_done={entry['premature_done_rate_pct']}%, "
            f"parse_fail={entry['parse_failure_rate_pct']}%, "
            f"fmt_reward={entry['mean_format_reward']}"
        )
        return entry

    def run_dry_run(self) -> dict[str, Any]:
        """Plan all frontier waves, write parquets, and emit sbatch env receipts with 0 cluster calls."""
        catalog, extra_jsonls = self.load_catalog()
        candidate_ids = list(catalog.keys())
        sim_history = {k: list(v) for k, v in self.task_history.items()}

        planned_waves: list[dict[str, Any]] = []
        current_adapter_path = self.init_adapter
        current_optimizer_path = str(getattr(self.args, "init_optimizer", "") or "")
        start_step = int(self.args.start_step)
        current_adapter_name = "base" if not current_adapter_path else (
            "sft_init" if start_step == 0 else f"rl_step_{start_step}"
        )

        for offset, wave_num in enumerate(
            range(int(self.args.start_wave), int(self.args.start_wave) + int(self.args.num_waves)),
            start=1,
        ):
            step_num = start_step + offset
            wave_tag = f"wave_{wave_num:02d}_step{step_num - 1}"
            domain_map = (
                {tid: str(catalog[tid]["domain"]) for tid in candidate_ids}
                if not bool(getattr(self.args, "no_domain_balanced", False))
                else None
            )
            selected_ids = select_wave_frontier_tasks(
                sim_history,
                candidate_ids,
                tasks_per_wave=int(self.args.tasks_per_wave),
                wave_idx=wave_num,
                seed=int(self.args.seed),
                dead_patience=int(self.args.dead_patience),
                domain_by_task=domain_map,
            )
            wave_pq = self.run_dir / "waves" / wave_tag / f"{wave_tag}.parquet"
            write_wave_parquet(selected_ids, catalog, wave_pq)

            work_dir = self._remote_work_root()
            sbatch_env, next_adapter_dir, next_optim_path = self._build_wave_sbatch_env(
                wave_tag=wave_tag,
                step_num=step_num,
                wave_num=wave_num,
                joined_jsonl=f"{work_dir}/waves/{wave_tag}/joined-episodes.jsonl",
                images_dir=f"{work_dir}/capture/{wave_tag}/images",
                current_adapter_path=current_adapter_path,
                current_optimizer_path=current_optimizer_path,
            )
            is_final = offset == int(self.args.num_waves)
            will_eval = (int(self.args.eval_every) > 0 and step_num % int(self.args.eval_every) == 0) or (
                bool(self.args.eval_on_final) and is_final
            )
            planned_waves.append(
                {
                    "wave_num": wave_num,
                    "step_num": step_num,
                    "wave_tag": wave_tag,
                    "serve_mode": self.serve_mode,
                    "rollout_adapter": current_adapter_name,
                    "n_tasks": len(selected_ids),
                    "task_ids": selected_ids,
                    "domain_counts": dict(sorted(Counter(catalog[t]["domain"] for t in selected_ids).items())),
                    "wave_parquet": str(wave_pq),
                    "sbatch_env": sbatch_env,
                    "eval64_after_wave": will_eval,
                }
            )
            current_adapter_path = next_adapter_dir
            current_adapter_name = f"rl_step_{step_num}"
            current_optimizer_path = next_optim_path

        plan = {
            "schema_version": 1,
            "mode": "dry_run",
            "timestamp_utc": utc_now(),
            "regime": self.regime,
            "rl_algo": self.rl_algo,
            "serve_mode": self.serve_mode,
            "init_adapter": self.init_adapter,
            "ref_adapter": self.ref_adapter,
            "format_reward_weight": self.format_reward_weight,
            "catalog_size": len(catalog),
            "extra_task_jsonls": [str(p) for p in extra_jsonls],
            "zero_idle_lifecycle": [
                "start_m1_serving",
                "start_tunnel_and_relay",
                "start_gcp_vm(n2-standard-32)",
                "run_gcp_rollout",
                "stop_tunnel_and_relay",
                "stop_gcp_vm_to_idle(n2-standard-4)",
                "stop_m1_serving",
                "join_wave_rollouts",
                "submit_and_wait_learner(run_qwen4_rl_wave.sbatch)",
            ],
            "waves": planned_waves,
        }
        out_p = self.run_dir / "dry-run-plan.json"
        atomic_write(out_p, json.dumps(plan, indent=2) + "\n")
        log(
            f"[DRY-RUN] Planned {len(planned_waves)} waves "
            f"(regime={self.regime}, algo={self.rl_algo}, serve={self.serve_mode}, "
            f"catalog={len(catalog)}) -> {out_p}"
        )
        return plan

    def teardown(self) -> None:
        """Guaranteed `$0/hr` teardown of local tunnel/relay, tracked Slurm jobs, and GCP VM."""
        if bool(getattr(self.args, "dry_run", False)):
            return
        log("=== GUARANTEED $0/hr TEARDOWN STARTING ===")
        try:
            self.backend.stop_tunnel_and_relay()
        except Exception as exc:
            log(f"Warning stopping tunnel/relay: {exc}")

        if self.active_m1_job_id:
            try:
                self.backend.stop_m1_serving(self.active_m1_job_id)
            except Exception as exc:
                log(f"Warning stopping M1 job {self.active_m1_job_id}: {exc}")
            self.active_m1_job_id = None

        if self.owned_job_ids and not bool(getattr(self.args, "keep_slurm_alive", False)):
            try:
                self.backend.cancel_slurm_jobs(sorted(self.owned_job_ids))
            except Exception as exc:
                log(f"Warning cancelling Slurm jobs {sorted(self.owned_job_ids)}: {exc}")

        if (self.gcp_running or self.gcp_ever_started) and not bool(getattr(self.args, "keep_gcp_alive", False)):
            try:
                self.backend.stop_gcp_vm_to_idle(idle_machine_type=self.args.gcp_idle_machine)
                self.gcp_running = False
            except Exception as exc:
                log(f"Warning stopping GCP VM to {self.args.gcp_idle_machine}: {exc}")

        save_task_history(
            self.task_history_path,
            self.task_history,
            metadata={
                "rl_algo": self.rl_algo,
                "serve_mode": self.serve_mode,
                "regime": self.regime,
                "waves_completed": len(self.wave_history),
            },
        )
        summary = {
            "schema_version": 1,
            "timestamp_utc": utc_now(),
            "wall_hours": round((time.monotonic() - self.started_mono) / 3600.0, 3),
            "regime": self.regime,
            "rl_algo": self.rl_algo,
            "serve_mode": self.serve_mode,
            "init_adapter": self.init_adapter,
            "ref_adapter": self.ref_adapter,
            "format_reward_weight": self.format_reward_weight,
            "halt_reason": self.halt_reason,
            "owned_job_ids": sorted(self.owned_job_ids),
            "waves": self.wave_history,
            "evals": self.eval_history,
        }
        atomic_write(self.run_dir / "online-rl-summary.json", json.dumps(summary, indent=2) + "\n")
        log("=== TEARDOWN COMPLETE ===")

    def run(self) -> dict[str, Any]:
        if bool(getattr(self.args, "dry_run", False)):
            return self.run_dry_run()

        catalog, extra_jsonls = self.load_catalog()
        candidate_ids = list(catalog.keys())

        serve_script = build_m1_serve_node_script(
            serve_mode=self.serve_mode,
            model_path=self.args.model_path,
            vllm_image=self.args.train_image,
            mtp_tokens=0 if self.serve_mode == "m1_r3" else int(self.args.mtp_tokens),
            reasoning_effort=self.args.reasoning_effort,
            max_model_len=int(self.args.max_model_len),
            max_num_seqs=int(self.args.max_num_seqs),
            gpu_memory_utilization=float(self.args.gpu_memory_utilization),
            max_lora_rank=int(self.args.max_lora_rank),
            max_loras=int(self.args.max_loras),
            enforce_eager=bool(self.args.enforce_eager),
        )
        self.backend.sync_perlmutter(serve_script)

        current_adapter_path = self.init_adapter
        current_optimizer_path = str(getattr(self.args, "init_optimizer", "") or "")
        start_step = int(self.args.start_step)
        current_adapter_name = (
            "base" if not current_adapter_path else ("sft_init" if start_step == 0 else f"rl_step_{start_step}")
        )
        cumulative_opt_steps = 0

        if bool(getattr(self.args, "run_init_eval64", False)):
            self._run_eval64_checkpoint(
                eval_tag=f"eval64_{current_adapter_name}",
                adapter_name=current_adapter_name,
                adapter_path=current_adapter_path,
                extra_jsonls=extra_jsonls,
                cumulative_opt_steps=cumulative_opt_steps,
            )

        for offset, wave_num in enumerate(
            range(int(self.args.start_wave), int(self.args.start_wave) + int(self.args.num_waves)),
            start=1,
        ):
            step_num = start_step + offset
            elapsed_h = (time.monotonic() - self.started_mono) / 3600.0
            if elapsed_h >= float(self.args.max_wall_hours):
                self.halt_reason = f"Reached max_wall_hours={self.args.max_wall_hours} ({elapsed_h:.2f}h)"
                log(f"HALT: {self.halt_reason}")
                break

            wave_tag = f"wave_{wave_num:02d}_step{step_num - 1}"
            domain_map = (
                {tid: str(catalog[tid]["domain"]) for tid in candidate_ids}
                if not bool(getattr(self.args, "no_domain_balanced", False))
                else None
            )
            selected_ids = select_wave_frontier_tasks(
                self.task_history,
                candidate_ids,
                tasks_per_wave=int(self.args.tasks_per_wave),
                wave_idx=wave_num,
                seed=int(self.args.seed),
                dead_patience=int(self.args.dead_patience),
                domain_by_task=domain_map,
            )
            wave_pq = self.run_dir / "waves" / wave_tag / f"{wave_tag}.parquet"
            write_wave_parquet(selected_ids, catalog, wave_pq)
            log(
                f"[{wave_tag}] Frontier selected {len(selected_ids)} tasks "
                f"(domains={dict(sorted(Counter(catalog[t]['domain'] for t in selected_ids).items()))})"
            )

            adapter_spec = "base" if not current_adapter_path else f"{current_adapter_name}={current_adapter_path}"

            # 1. Strict zero-idle rollout window (M1 READY -> GCP START -> Rollout -> GCP STOP -> M1 STOP)
            _, traces_path = self._run_rollout_window_zero_idle(
                wave_tag=wave_tag,
                serve_mode=self.serve_mode,
                adapter_spec=adapter_spec,
                expected_adapter_name=current_adapter_name,
                local_parquet=wave_pq,
                extra_jsonls=extra_jsonls,
                group_size=int(self.args.group_size),
                temp=float(self.args.temp),
                top_p=float(self.args.top_p),
                seed=int(self.args.seed) + wave_num,
            )

            # 2. Exact rollout capture join + resumable frontier history update
            joined_jsonl, images_dir, wave_report = self.backend.join_wave_rollouts(
                wave_tag=wave_tag,
                traces_path=traces_path,
                expected_adapter_name=current_adapter_name,
                require_routed_experts=(self.serve_mode == "m1_r3"),
                reasoning_effort=self.args.reasoning_effort,
                require_think_format=not bool(self.args.no_require_think_format),
            )
            update_task_history(
                self.task_history,
                wave_report,
                rolling_window=int(self.args.rolling_window),
            )
            save_task_history(
                self.task_history_path,
                self.task_history,
                metadata={"last_wave": wave_tag, "rl_algo": self.rl_algo, "serve_mode": self.serve_mode},
            )

            # 3. Hard automated integrity & collapse canaries
            cj = wave_report["capture_join"]
            can = wave_report["behavioral_canaries"]
            if float(wave_report.get("valid_rate_pct", 0.0)) < float(self.args.min_valid_rate_pct):
                self.halt_reason = (
                    f"{wave_tag}: valid_rate_pct={wave_report['valid_rate_pct']} < {self.args.min_valid_rate_pct}"
                )
                log(f"CANARY HALT: {self.halt_reason}")
                break
            if float(cj.get("match_rate_pct", 0.0)) < float(self.args.min_match_rate_pct):
                self.halt_reason = (
                    f"{wave_tag}: capture match_rate_pct={cj['match_rate_pct']} < {self.args.min_match_rate_pct}"
                )
                log(f"CANARY HALT: {self.halt_reason}")
                break
            if not cj.get("zero_stale_policy_mixing", False):
                self.halt_reason = f"{wave_tag}: stale policy adapter mixing detected: {cj}"
                log(f"CANARY HALT: {self.halt_reason}")
                break
            if float(can.get("parse_failure_rate_pct", 0.0)) > float(self.args.max_parse_failure_pct):
                self.halt_reason = (
                    f"{wave_tag}: parse_failure_rate_pct={can['parse_failure_rate_pct']} "
                    f"> {self.args.max_parse_failure_pct}"
                )
                log(f"CANARY HALT: {self.halt_reason}")
                break

            # 4. 4x A100-80GB FSDP2 learner burst (only after GCP TERMINATED & M1 torn down!)
            active_tasks = int(wave_report.get("active_task_count", 0))
            upd_summary: dict[str, Any] | None = None
            learner_jid = ""
            if active_tasks < int(self.args.min_active_tasks):
                log(
                    f"[{wave_tag}] Only {active_tasks} active tasks (< {self.args.min_active_tasks}); "
                    "skipping learner step cleanly."
                )
            else:
                sbatch_env, next_adapter_dir, next_optim_path = self._build_wave_sbatch_env(
                    wave_tag=wave_tag,
                    step_num=step_num,
                    wave_num=wave_num,
                    joined_jsonl=joined_jsonl,
                    images_dir=images_dir,
                    current_adapter_path=current_adapter_path,
                    current_optimizer_path=current_optimizer_path,
                )
                learner_jid, upd_summary = self.backend.submit_and_wait_learner(
                    wave_tag=wave_tag,
                    sbatch_env=sbatch_env,
                    qos=self.args.learner_qos,
                    wall=self.args.learner_wall,
                )
                self.owned_job_ids.add(learner_jid)

                epochs = upd_summary.get("epochs") or []
                max_gn = max((float(e.get("max_grad_norm", e.get("grad_norm", 0.0))) for e in epochs), default=0.0)
                if upd_summary.get("status") != "PASS" or max_gn > float(self.args.max_learner_grad_norm):
                    self.halt_reason = (
                        f"{wave_tag}: learner status={upd_summary.get('status')} max_grad_norm={max_gn}"
                    )
                    log(f"CANARY HALT: {self.halt_reason}")
                    break

                current_adapter_path = next_adapter_dir
                current_adapter_name = f"rl_step_{step_num}"
                current_optimizer_path = next_optim_path
                cumulative_opt_steps += int(upd_summary.get("total_optimizer_steps", 0))

            self.wave_history.append(
                {
                    "wave_num": wave_num,
                    "step_num": step_num,
                    "wave_tag": wave_tag,
                    "serve_mode": self.serve_mode,
                    "rl_algo": self.rl_algo,
                    "n_tasks": len(selected_ids),
                    "pass_at_1_pct": wave_report["pass_at_1_pct"],
                    "pass_at_g_pct": wave_report["pass_at_g_pct"],
                    "active_task_count": active_tasks,
                    "premature_done_rate_pct": can["premature_done_rate_pct"],
                    "parse_failure_rate_pct": can["parse_failure_rate_pct"],
                    "mean_format_reward": wave_report["mean_format_reward"],
                    "capture_match_rate_pct": cj["match_rate_pct"],
                    "learner_job_id": learner_jid,
                    "new_adapter": current_adapter_name,
                    "new_adapter_path": current_adapter_path,
                    "optimizer_path": current_optimizer_path,
                    "optimizer_steps_wave": int(upd_summary.get("total_optimizer_steps", 0)) if upd_summary else 0,
                    "cumulative_opt_steps": cumulative_opt_steps,
                    "learner_wall_s": float(upd_summary.get("wall_seconds", 0.0)) if upd_summary else 0.0,
                }
            )

            # 5. Periodic eval64 checkpoints
            is_final = offset == int(self.args.num_waves)
            should_eval = (
                (int(self.args.eval_every) > 0 and step_num % int(self.args.eval_every) == 0)
                or (bool(self.args.eval_on_final) and is_final)
            )
            if should_eval and current_adapter_path:
                eval_entry = self._run_eval64_checkpoint(
                    eval_tag=f"eval64_{current_adapter_name}",
                    adapter_name=current_adapter_name,
                    adapter_path=current_adapter_path,
                    extra_jsonls=extra_jsonls,
                    cumulative_opt_steps=cumulative_opt_steps,
                )
                if (
                    not is_final
                    and float(self.args.min_mid_eval_pct) > 0.0
                    and float(eval_entry["pass_at_1_pct"]) < float(self.args.min_mid_eval_pct)
                ):
                    self.halt_reason = (
                        f"{eval_entry['eval_tag']}: pass_at_1_pct={eval_entry['pass_at_1_pct']}% "
                        f"< min_mid_eval_pct={self.args.min_mid_eval_pct}%"
                    )
                    log(f"EVAL GUARDRAIL HALT: {self.halt_reason}")
                    break

        return {
            "regime": self.regime,
            "rl_algo": self.rl_algo,
            "serve_mode": self.serve_mode,
            "halt_reason": self.halt_reason,
            "waves": self.wave_history,
            "evals": self.eval_history,
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint (Live Run, Dry Run, and Remote `--join-only` Helper)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    # Remote capture join helper mode (invoked on Perlmutter during learner prep)
    p.add_argument("--join-only", action="store_true", help="Run exact rollout capture join locally and exit")
    p.add_argument("--join-traces", default="", help="Path to GCP traces-text.tar.gz, dir, or results.json")
    p.add_argument("--join-capture-dir", default="", help="Path to Perlmutter turns-*.jsonl dir or file")
    p.add_argument("--join-wave-tag", default="")
    p.add_argument("--join-expected-adapter", default="")
    p.add_argument("--join-require-routed-experts", action="store_true")
    p.add_argument("--join-out-jsonl", default="")
    p.add_argument("--join-out-summary", default="")

    # Run paths & cluster config
    p.add_argument("--run-dir", default=str(REPO_ROOT / "output/qwen4-moe-rl/run-default"))
    p.add_argument("--nersc-work", default="g1-qwen4/online-rl")
    p.add_argument("--gcp-run", default="qwen4-online-rl")
    p.add_argument("--gcp-project", default=DEFAULT_GCP_PROJECT)
    p.add_argument("--gcp-zone", default=DEFAULT_GCP_ZONE)
    p.add_argument("--gcp-vm", default=DEFAULT_GCP_VM)
    p.add_argument("--gcp-machine", default=DEFAULT_GCP_ROLLOUT_MACHINE)
    p.add_argument("--gcp-idle-machine", default=DEFAULT_GCP_IDLE_MACHINE)
    p.add_argument("--work-root", default=DEFAULT_WORK_ROOT)
    p.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO)
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--train-image", default=DEFAULT_TRAIN_IMAGE)
    p.add_argument("--train-venv", default=DEFAULT_TRAIN_VENV)
    p.add_argument("--sbatch-script", default=DEFAULT_REMOTE_SBATCH)

    # Task catalog & frontier sampling
    p.add_argument("--task-sources", nargs="*", default=[], help="Parquets, JSONLs, or manifests for RL pool")
    p.add_argument("--extra-task-jsonls", nargs="*", default=[], help="Extra synthetic task JSONLs to stage on GCP")
    p.add_argument("--splits-json", default=str(DEFAULT_SPLITS_JSON))
    p.add_argument("--eval-exclude-parquets", nargs="*", default=[])
    p.add_argument("--tasks-per-wave", type=int, default=16)
    p.add_argument(
        "--no-domain-balanced",
        action="store_true",
        help="Disable eval-aligned 10-domain stratified Frontier Sampling",
    )
    p.add_argument("--dead-patience", type=int, default=3)
    p.add_argument("--rolling-window", type=int, default=4)

    # Serving mode & RL algorithm / regime
    p.add_argument("--rl-algo", default="gspo", choices=list(VALID_RL_ALGOS))
    p.add_argument("--serve-mode", default=None, choices=list(VALID_SERVE_MODES))
    p.add_argument("--no-score-centering", action="store_true")
    p.add_argument("--mtp-tokens", type=int, default=3)
    p.add_argument("--init-adapter", default="", help="Empty => Direct Zero-RL; path => SFT->RL")
    p.add_argument("--ref-adapter", default="", help="Frozen KL ref adapter (empty=base, or 'none')")
    p.add_argument("--init-optimizer", default="", help="Persisted optimizer.pt path for resume")
    p.add_argument("--format-reward-weight", type=float, default=None)
    p.add_argument("--no-require-think-format", action="store_true")

    # Wave loop & rollout hyperparams
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--start-wave", type=int, default=1)
    p.add_argument("--num-waves", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--boot-par", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=3072)
    p.add_argument("--rollout-timeout", type=int, default=3600)
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--seed", type=int, default=42)

    # M1 vLLM serving hyperparams
    p.add_argument("--serve-wall", default="02:00:00")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-seqs", type=int, default=48)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-lora-rank", type=int, default=64)
    p.add_argument("--max-loras", type=int, default=1)
    p.add_argument("--enforce-eager", action="store_true")

    # Learner sbatch hyperparams
    p.add_argument("--learner-qos", default="regular")
    p.add_argument("--learner-wall", default="01:30:00")
    p.add_argument("--lora-profile", default="all_linear_moe")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.98)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--tasks-per-step", type=int, default=2)
    p.add_argument("--beta-kl", type=float, default=0.002)
    p.add_argument("--eps-low", type=float, default=0.20)
    p.add_argument("--eps-high", type=float, default=0.28)
    p.add_argument("--tis-cap", type=float, default=2.0)
    p.add_argument("--advantage-mode", default="grpo_std")
    p.add_argument("--loss-norm-mode", default="trajectory_mean")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--max-engine-logp-drift", type=float, default=0.25)
    p.add_argument("--max-turns-per-episode", type=int, default=30)

    # Periodic eval64 checkpoints & safety canaries
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--eval-on-final", action="store_true")
    p.add_argument("--run-init-eval64", action="store_true")
    p.add_argument("--eval-group-size", type=int, default=1)
    p.add_argument("--eval-temp", type=float, default=0.0)
    p.add_argument("--min-mid-eval-pct", type=float, default=0.0)
    p.add_argument("--min-valid-rate-pct", type=float, default=80.0)
    p.add_argument("--min-match-rate-pct", type=float, default=98.0)
    p.add_argument("--max-parse-failure-pct", type=float, default=5.0)
    p.add_argument("--min-active-tasks", type=int, default=2)
    p.add_argument("--max-learner-grad-norm", type=float, default=5.0)
    p.add_argument("--max-wall-hours", type=float, default=10.0)

    # Networking & execution controls
    p.add_argument("--tunnel-port", type=int, default=18627)
    p.add_argument("--relay-port", type=int, default=18628)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--keep-slurm-alive", action="store_true")
    p.add_argument("--keep-gcp-alive", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.join_only:
        if not args.join_traces or not args.join_capture_dir:
            parser.error("--join-only requires --join-traces and --join-capture-dir")
        _, report = join_qwen4_wave_rollouts(
            Path(args.join_traces),
            Path(args.join_capture_dir),
            wave_tag=args.join_wave_tag,
            expected_adapter=args.join_expected_adapter,
            reasoning_effort=args.reasoning_effort,
            require_think_format=not bool(args.no_require_think_format),
            require_routed_experts=bool(args.join_require_routed_experts),
            out_joined_jsonl=Path(args.join_out_jsonl) if args.join_out_jsonl else None,
            out_summary_json=Path(args.join_out_summary) if args.join_out_summary else None,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "per_task"}, indent=2))
        return 0

    session = Qwen4OnlineRLSession(args)

    def _sig_handler(signum, _frame):
        session.halt_reason = f"Received signal {signum}"
        log(f"Received signal {signum}; running guaranteed $0/hr teardown...")
        raise KeyboardInterrupt(session.halt_reason)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    try:
        session.run()
        return 0
    except Exception as exc:
        if not session.halt_reason:
            session.halt_reason = f"Exception: {exc}"
        log(f"FATAL: {exc}")
        raise
    finally:
        session.teardown()


if __name__ == "__main__":
    raise SystemExit(main())
