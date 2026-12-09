"""Streaming, zero-CPU-OOM 2D + PEFT 0.22 3D (``ParamWrapper``) LoRA -> BF16 merger for Qwen4-35B-A3B.

Merges a LoRA adapter (``adapter_model.safetensors`` + ``adapter_config.json``) directly into
a sharded HuggingFace safetensors base checkpoint (such as ``Qwen/Qwen4-35B-A3B``, 33 shards /
114 GB including 41 GB of untouched PLE shards ``00001..00010``) with < 8 GB peak CPU RAM:

1. **Zero-copy untouched shards**: Any shard whose tensors are untouched by the adapter
   (including all PLE embedding shards, vision encoder shards, and unchanged embedding shards)
   is never read into RAM — it is atomically symlinked (default absolute symlink; optional
   relative symlink, hardlink, or copy) into ``output_dir``.
2. **Shard-by-shard streaming + lazy adapter reads**: Modified shards are loaded one at a time
   via ``safetensors.safe_open``, each LoRA ``(A, B)`` pair is read on demand right before
   merging, delta weights are accumulated in FP32 (``base.float() + delta.float()``) with
   expert-chunked batched GEMM for 3D MoE experts to keep temporary workspace tiny (~0.3-0.5 GB),
   cast back to the base tensor's original dtype (e.g. ``bfloat16``), and written atomically
   (``save_file`` + ``os.replace``).
3. **Nested PEFT 0.22 3D ``ParamWrapper`` resolution**: Resolves nested ``.base_layer`` LoRA
   keys (e.g. ``...mlp.experts.base_layer.lora_{A,B}.weight`` -> ``gate_up_proj`` and
   ``...mlp.experts.lora_{A,B}.weight`` -> ``down_proj``) by cross-checking BOTH
   ``adapter_config.json`` ``target_parameters`` nesting order AND base tensor shapes from
   safetensors headers. Supports both PEFT 0.22 ``(E, out_features, in_features)``
   (``is_transposed=False`` -> ``einsum("o r e, e r i -> e o i", ...)``) and legacy/transposed
   ``(E, in_features, out_features)`` (``einsum("o r e, e r i -> e i o", ...)``) layouts.
4. **Fail-closed safety invariants**:
   - Rejects any LoRA key or resolved base tensor targeting forbidden Qwen4-35B-A3B modules:
     MoE router gate, Vision Encoder, PLE / Engram, ``lm_head``, ``embed_tokens``, MTP head,
     or normalization layers.
   - Verifies EVERY LoRA ``(A, B)`` pair in ``adapter_model.safetensors`` is paired, matched
     1-to-1 to an existing base tensor with exact shape compatibility, finite after merge,
     and consumed during streaming.

CLI usage::

    python -m g1.training.qwen4_moe.merge_lora \\
        --base-model /path/to/Qwen4-35B-A3B \\
        --adapter-dir /path/to/adapter \\
        --output-dir /path/to/merged_bf16
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import resource
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from g1.training.qwen4_moe.lora_targets import (
    PARAM_CATEGORIES,
    assert_safe_qwen4_lora_targets,
    classify_qwen4_param,
)

INDEX_FILENAME = "model.safetensors.index.json"
SINGLE_WEIGHTS_FILENAME = "model.safetensors"
ADAPTER_WEIGHTS_FILENAME = "adapter_model.safetensors"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
RECEIPT_FILENAME = "merged-lora-receipt.json"

VALID_UNTOUCHED_SHARD_MODES: frozenset[str] = frozenset({"symlink", "hardlink", "copy"})
VALID_SYMLINK_MODES: frozenset[str] = frozenset({"absolute", "relative"})

# Matches both flat PEFT/vLLM keys (`...lora_A.weight`) and single-adapter keys (`...lora_A.policy.weight`).
_LORA_KEY_RE = re.compile(r"^(?P<prefix>.+)\.lora_(?P<ab>[AB])\.(?:(?P<adapter>[^.]+)\.)?weight$")

# Directories / files in base_model_dir that must never be copied as support files.
_SKIP_SUPPORT_NAMES: frozenset[str] = frozenset(
    {
        INDEX_FILENAME,
        SINGLE_WEIGHTS_FILENAME,
        RECEIPT_FILENAME,
        ".git",
        ".gitattributes",
        ".cache",
        "__pycache__",
        ".DS_Store",
    }
)


@dataclass(frozen=True)
class _RawLoRAPair:
    """One paired ``(lora_A, lora_B)`` entry parsed from ``adapter_model.safetensors``."""

    raw_prefix: str
    container_path: str
    base_layer_depth: int
    lora_a_key: str
    lora_b_key: str
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]


@dataclass(frozen=True)
class PlannedTensorMerge:
    """Verified 1-to-1 merge plan entry binding a LoRA ``(A, B)`` pair to a base tensor."""

    base_key: str
    shard_name: str
    kind: str  # "linear_2d" | "param_wrapper_2d" | "param_wrapper_3d"
    category: str
    lora_a_key: str
    lora_b_key: str
    base_shape: tuple[int, ...]
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    r: int
    lora_alpha: float
    scaling: float
    fan_in_fan_out: bool
    is_transposed_3d: bool  # Only used for param_wrapper_3d: False=(E,out,in) eoi, True=(E,in,out) eio
    shape_disambiguated: bool = False


def _get_peak_rss_bytes() -> int:
    """Return process peak resident set size in bytes (cross-platform Linux/macOS)."""
    ru_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss
    return ru_maxrss * 1024


def _sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a file without loading it into memory."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists() or tmp_path.is_symlink():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_symlink(target: str, dst: Path) -> None:
    tmp_link = dst.parent / f".{dst.name}.link.tmp.{os.getpid()}"
    try:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(target, tmp_link)
        os.replace(tmp_link, dst)
    except Exception:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink(missing_ok=True)
        raise


def _atomic_hardlink(src: Path, dst: Path) -> None:
    tmp_link = dst.parent / f".{dst.name}.hlink.tmp.{os.getpid()}"
    try:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.link(src, tmp_link)
        os.replace(tmp_link, dst)
    except Exception:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink(missing_ok=True)
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    tmp_copy = dst.parent / f".{dst.name}.copy.tmp.{os.getpid()}"
    try:
        shutil.copy2(src, tmp_copy)
        os.replace(tmp_copy, dst)
    except Exception:
        if tmp_copy.exists() or tmp_copy.is_symlink():
            tmp_copy.unlink(missing_ok=True)
        raise


def _strip_peft_prefix(key: str) -> str:
    if key.startswith("base_model.model."):
        return key[len("base_model.model.") :]
    return key


def _get_pattern_key(pattern_keys: Sequence[str], key_to_match: str) -> str:
    """Match PEFT's ``peft.utils.other.get_pattern_key`` semantics."""
    for pat in pattern_keys:
        if re.match(rf"(.*\.)?({pat})$", key_to_match):
            return pat
    return key_to_match


def _parse_peft_version(version_str: Any) -> tuple[int, int, int] | None:
    if not isinstance(version_str, str) or not version_str.strip():
        return None
    m = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", version_str)
    if not m:
        return None
    major = int(m.group(1))
    minor = int(m.group(2))
    patch = int(m.group(3)) if m.group(3) is not None else 0
    return (major, minor, patch)


def _default_is_transposed_3d_from_version(peft_version: Any) -> bool:
    """Return default 3D ``ParamWrapper`` ``is_transposed`` flag for square-tensor tie-breaking.

    PEFT ``>= 0.19.1`` (including PEFT 0.22 used on Qwen4-35B-A3B) treats 3D expert parameters
    as ``(num_experts, out_features, in_features)`` (``is_transposed=False`` -> ``e o i``).
    Legacy PEFT ``<= 0.19.0`` (e.g. 0.18.1) treated 3D parameters as
    ``(num_experts, in_features, out_features)`` (``is_transposed=True`` -> ``e i o``).
    """
    parsed = _parse_peft_version(peft_version)
    if parsed is None:
        return False
    return parsed < (0, 19, 1)


def _validate_adapter_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of ``adapter_config.json``."""
    peft_type = str(cfg.get("peft_type", "LORA")).upper()
    if peft_type != "LORA":
        raise RuntimeError(f"Unsupported peft_type={peft_type!r}; only 'LORA' is supported.")

    if cfg.get("use_dora"):
        raise RuntimeError("DoRA adapters (use_dora=True) are not supported by streaming LoRA merge.")
    if cfg.get("use_qalora"):
        raise RuntimeError("QA-LoRA adapters (use_qalora=True) are not supported by streaming LoRA merge.")
    if cfg.get("lora_bias"):
        raise RuntimeError("LoRA bias adapters (lora_bias=True) are not supported by streaming LoRA merge.")
    bias_mode = cfg.get("bias", "none")
    if bias_mode is not None and str(bias_mode).lower() != "none":
        raise RuntimeError(f"Unsupported LoRA bias={bias_mode!r}; only bias='none' is supported.")
    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save:
        raise RuntimeError(
            f"Adapter specifies modules_to_save={modules_to_save!r}, which is unsupported by fail-closed LoRA merger."
        )

    r_raw = cfg.get("r")
    if not isinstance(r_raw, int) or isinstance(r_raw, bool) or r_raw <= 0:
        raise RuntimeError(f"Invalid LoRA rank r={r_raw!r} in adapter_config.json.")

    alpha_raw = cfg.get("lora_alpha")
    if not isinstance(alpha_raw, (int, float)) or isinstance(alpha_raw, bool) or not math.isfinite(float(alpha_raw)):
        raise RuntimeError(f"Invalid lora_alpha={alpha_raw!r} in adapter_config.json.")

    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}
    if not isinstance(rank_pattern, dict) or not isinstance(alpha_pattern, dict):
        raise RuntimeError("rank_pattern and alpha_pattern in adapter_config.json must be JSON objects.")

    raw_tp = cfg.get("target_parameters")
    target_parameters: list[str] = []
    if raw_tp is not None:
        if isinstance(raw_tp, str):
            target_parameters = [raw_tp]
        elif isinstance(raw_tp, list):
            target_parameters = [str(x) for x in raw_tp]
        else:
            raise RuntimeError(f"Unsupported target_parameters type in adapter_config.json: {type(raw_tp).__name__}")

    return {
        "r": int(r_raw),
        "lora_alpha": float(alpha_raw),
        "use_rslora": bool(cfg.get("use_rslora", False)),
        "fan_in_fan_out": bool(cfg.get("fan_in_fan_out", False)),
        "rank_pattern": {str(k): int(v) for k, v in rank_pattern.items()},
        "alpha_pattern": {str(k): float(v) for k, v in alpha_pattern.items()},
        "target_modules": cfg.get("target_modules"),
        "target_parameters": target_parameters,
        "peft_version": cfg.get("peft_version"),
    }


def _resolve_r_alpha_scaling(
    adapter_cfg: dict[str, Any],
    match_keys: Sequence[str],
) -> tuple[int, float, float]:
    """Resolve effective ``(r, lora_alpha, scaling)`` honoring ``rank_pattern``/``alpha_pattern``/``use_rslora``."""
    rank_pattern: dict[str, int] = adapter_cfg["rank_pattern"]
    alpha_pattern: dict[str, float] = adapter_cfg["alpha_pattern"]

    r = int(adapter_cfg["r"])
    if rank_pattern:
        pkeys = list(rank_pattern.keys())
        for mk in match_keys:
            matched = _get_pattern_key(pkeys, mk)
            if matched in rank_pattern:
                r = int(rank_pattern[matched])
                break

    alpha = float(adapter_cfg["lora_alpha"])
    if alpha_pattern:
        pkeys = list(alpha_pattern.keys())
        for mk in match_keys:
            matched = _get_pattern_key(pkeys, mk)
            if matched in alpha_pattern:
                alpha = float(alpha_pattern[matched])
                break

    if r <= 0:
        raise RuntimeError(f"Resolved invalid LoRA rank r={r} for {match_keys!r}")

    scaling = (alpha / math.sqrt(r)) if adapter_cfg["use_rslora"] else (alpha / r)
    return r, alpha, float(scaling)


def _load_base_checkpoint_index(
    base_model_dir: Path,
) -> tuple[dict[str, str], list[str], dict[str, Any] | None, bool]:
    """Read base checkpoint shard index without loading any weight tensors.

    Returns ``(weight_map, sorted_shards, raw_index_json_or_None, is_sharded)``.
    """
    index_path = base_model_dir / INDEX_FILENAME
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"Invalid or empty weight_map in {index_path}")
        clean_map = {str(k): str(v) for k, v in weight_map.items()}
        shards = sorted(set(clean_map.values()))
        missing = [s for s in shards if not (base_model_dir / s).is_file()]
        if missing:
            raise RuntimeError(
                f"Base checkpoint index {index_path} references missing shard file(s): {missing[:5]}"
            )
        return clean_map, shards, index_data, True

    single_path = base_model_dir / SINGLE_WEIGHTS_FILENAME
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
        if not keys:
            raise RuntimeError(f"Single-file base checkpoint {single_path} contains no tensors.")
        clean_map = {k: SINGLE_WEIGHTS_FILENAME for k in keys}
        return clean_map, [SINGLE_WEIGHTS_FILENAME], None, False

    safetensor_files = sorted(p.name for p in base_model_dir.glob("*.safetensors"))
    if safetensor_files:
        raise RuntimeError(
            f"Base model directory {base_model_dir} contains safetensors shards {safetensor_files[:5]} "
            f"but is missing {INDEX_FILENAME}."
        )
    raise RuntimeError(
        f"Base model directory {base_model_dir} contains neither {INDEX_FILENAME} nor {SINGLE_WEIGHTS_FILENAME}."
    )


def _parse_adapter_pairs(adapter_weights_path: Path) -> tuple[list[_RawLoRAPair], set[str]]:
    """Inspect ``adapter_model.safetensors`` headers and group all keys into ``(lora_A, lora_B)`` pairs.

    Reads ONLY safetensors metadata headers (zero tensor memory allocation).
    Fails closed on any unrecognized key, mixed adapter names, or unpaired A/B tensor.
    """
    grouped: dict[str, dict[str, tuple[str, tuple[int, ...]]]] = {}
    all_keys: set[str] = set()
    adapter_names_seen: set[str | None] = set()

    with safe_open(str(adapter_weights_path), framework="pt", device="cpu") as sf:
        raw_keys = sorted(sf.keys())
        if not raw_keys:
            raise RuntimeError(f"Adapter weights file {adapter_weights_path} is empty.")
        for key in raw_keys:
            all_keys.add(key)
            m = _LORA_KEY_RE.match(key)
            if not m:
                raise RuntimeError(
                    f"Unsupported or unrecognized key in {adapter_weights_path.name}: {key!r}. "
                    "Only standard LoRA lora_A/lora_B weight tensors are supported."
                )
            prefix = m.group("prefix")
            ab = m.group("ab")
            adapter_name = m.group("adapter")
            adapter_names_seen.add(adapter_name)
            shape = tuple(int(dim) for dim in sf.get_slice(key).get_shape())
            bucket = grouped.setdefault(prefix, {})
            if ab in bucket:
                raise RuntimeError(f"Duplicate lora_{ab} entry for prefix {prefix!r}: {key!r}")
            bucket[ab] = (key, shape)

    if len(adapter_names_seen) > 1:
        raise RuntimeError(
            f"Adapter safetensors contains multiple mixed adapter names: {sorted(str(x) for x in adapter_names_seen)}"
        )

    pairs: list[_RawLoRAPair] = []
    for raw_prefix in sorted(grouped):
        bucket = grouped[raw_prefix]
        if "A" not in bucket or "B" not in bucket:
            missing_side = "B" if "A" in bucket else "A"
            present_key = bucket["A"][0] if "A" in bucket else bucket["B"][0]
            raise RuntimeError(
                f"Unpaired LoRA tensor in {adapter_weights_path.name}: found {present_key!r} "
                f"without matching lora_{missing_side}."
            )
        lora_a_key, a_shape = bucket["A"]
        lora_b_key, b_shape = bucket["B"]

        stripped = _strip_peft_prefix(raw_prefix)
        depth = 0
        cur = stripped
        while cur.endswith(".base_layer"):
            cur = cur[: -len(".base_layer")]
            depth += 1
        if not cur or ".base_layer." in cur or cur == "base_layer":
            raise RuntimeError(
                f"Malformed '.base_layer' nesting in LoRA key prefix {raw_prefix!r} (parsed container={cur!r})."
            )

        pairs.append(
            _RawLoRAPair(
                raw_prefix=raw_prefix,
                container_path=cur,
                base_layer_depth=depth,
                lora_a_key=lora_a_key,
                lora_b_key=lora_b_key,
                a_shape=a_shape,
                b_shape=b_shape,
            )
        )

    return pairs, all_keys


def _assert_fail_closed_targets(names: Sequence[str], *, context: str) -> None:
    """Validate targets via ``assert_safe_qwen4_lora_targets`` and fail closed with ``RuntimeError``."""
    try:
        assert_safe_qwen4_lora_targets(names)
    except ValueError as exc:
        raise RuntimeError(f"Fail-closed Qwen4 safety violation ({context}): {exc}") from exc


def _check_param_wrapper_shape(
    *,
    base_shape: tuple[int, ...],
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    r: int,
    fan_in_fan_out: bool,
    param_wrapper_transposed: bool | None,
    default_is_transposed_3d: bool,
) -> tuple[bool, str, bool, str]:
    """Validate ``(base_shape, a_shape, b_shape)`` for a 2D or 3D ``ParamWrapper``.

    Returns ``(ok, kind, is_transposed_3d, error_reason)``.
    """
    if len(a_shape) != 2 or len(b_shape) != 2:
        return (False, "", False, f"LoRA A/B must be 2D, got A={a_shape}, B={b_shape}")
    if fan_in_fan_out:
        return (False, "", False, "PEFT ParamWrapper does not support fan_in_fan_out=True")

    if len(base_shape) == 2:
        out_f, in_f = base_shape
        if a_shape == (r, in_f) and b_shape == (out_f, r):
            return (True, "param_wrapper_2d", False, "")
        return (
            False,
            "",
            False,
            f"2D ParamWrapper shape mismatch: base={base_shape}, expected A=({r}, {in_f}), B=({out_f}, {r}), "
            f"got A={a_shape}, B={b_shape}",
        )

    if len(base_shape) != 3:
        return (False, "", False, f"ParamWrapper only supports 2D/3D base tensors, got shape={base_shape}")

    num_experts, d1, d2 = base_shape
    expected_er = num_experts * r
    if a_shape[0] != expected_er or b_shape[1] != expected_er:
        return (
            False,
            "",
            False,
            f"3D ParamWrapper rank/expert mismatch: base={base_shape}, r={r} expects E*r={expected_er}, "
            f"got A={a_shape}, B={b_shape}",
        )

    a_in = a_shape[1]
    b_out = b_shape[0]
    matches_eoi = (b_out == d1) and (a_in == d2)  # PEFT 0.22 is_transposed=False: (E, out, in)
    matches_eio = (a_in == d1) and (b_out == d2)  # PEFT <=0.18 / is_transposed=True: (E, in, out)

    if not matches_eoi and not matches_eio:
        return (
            False,
            "",
            False,
            f"3D ParamWrapper feature mismatch: base={base_shape}, A={a_shape}, B={b_shape} "
            f"(neither (E,out={b_out},in={a_in}) nor (E,in={a_in},out={b_out}) matches ({num_experts},{d1},{d2}))",
        )

    if param_wrapper_transposed is not None:
        if param_wrapper_transposed:
            if not matches_eio:
                return (
                    False,
                    "",
                    True,
                    f"Forced param_wrapper_transposed=True requires base=(E, in={a_in}, out={b_out}), got {base_shape}",
                )
            return (True, "param_wrapper_3d", True, "")
        if not matches_eoi:
            return (
                False,
                "",
                False,
                f"Forced param_wrapper_transposed=False requires base=(E, out={b_out}, in={a_in}), got {base_shape}",
            )
        return (True, "param_wrapper_3d", False, "")

    if matches_eoi and not matches_eio:
        return (True, "param_wrapper_3d", False, "")
    if matches_eio and not matches_eoi:
        return (True, "param_wrapper_3d", True, "")
    # Square 3D expert matrix (d1 == d2): tie-break using adapter peft_version (default PEFT 0.22 eoi).
    return (True, "param_wrapper_3d", default_is_transposed_3d, "")


def _check_linear_2d_shape(
    *,
    base_shape: tuple[int, ...],
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    r: int,
    fan_in_fan_out: bool,
) -> tuple[bool, str]:
    if len(base_shape) != 2:
        return (False, f"2D Linear LoRA expects 2D base weight, got base={base_shape}")
    if len(a_shape) != 2 or len(b_shape) != 2:
        return (False, f"2D Linear LoRA expects 2D A/B, got A={a_shape}, B={b_shape}")
    if a_shape[0] != r or b_shape[1] != r:
        return (False, f"2D Linear LoRA rank mismatch: expected r={r}, got A={a_shape}, B={b_shape}")
    expected_base = (a_shape[1], b_shape[0]) if fan_in_fan_out else (b_shape[0], a_shape[1])
    if base_shape != expected_base:
        return (
            False,
            f"2D Linear LoRA shape mismatch: base={base_shape}, expected {expected_base} "
            f"from A={a_shape}, B={b_shape}, fan_in_fan_out={fan_in_fan_out}",
        )
    return (True, "")


class _LazyShardShapeReader:
    """Reads base tensor shapes from safetensors headers on demand (never loads tensor data)."""

    def __init__(self, base_model_dir: Path, weight_map: dict[str, str]) -> None:
        self._base_model_dir = base_model_dir
        self._weight_map = weight_map
        self._shard_shapes: dict[str, dict[str, tuple[int, ...]]] = {}

    def get_shape(self, base_key: str) -> tuple[int, ...]:
        shard_name = self._weight_map[base_key]
        cache = self._shard_shapes.get(shard_name)
        if cache is None:
            cache = {}
            shard_path = self._base_model_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    cache[k] = tuple(int(dim) for dim in sf.get_slice(k).get_shape())
            self._shard_shapes[shard_name] = cache
        if base_key not in cache:
            raise RuntimeError(
                f"Base checkpoint index maps {base_key!r} to shard {shard_name!r}, "
                "but that tensor is absent from the shard file."
            )
        return cache[base_key]


def _build_merge_plan(
    *,
    base_model_dir: Path,
    weight_map: dict[str, str],
    adapter_cfg: dict[str, Any],
    pairs: list[_RawLoRAPair],
    all_adapter_keys: set[str],
    param_wrapper_transposed: bool | None,
) -> dict[str, PlannedTensorMerge]:
    """Resolve and fail-closed verify every LoRA ``(A, B)`` pair against base checkpoint tensors."""
    # 1. Fail-closed safety check on ALL raw LoRA keys immediately.
    _assert_fail_closed_targets(sorted(all_adapter_keys), context="raw adapter keys")

    # 2. Index direct child parameters of each base module container from weight_map.
    container_to_direct_params: dict[str, list[str]] = {}
    for base_key in weight_map:
        if "." in base_key:
            parent, pname = base_key.rsplit(".", 1)
            container_to_direct_params.setdefault(parent, []).append(pname)
        else:
            container_to_direct_params.setdefault("", []).append(base_key)

    # 3. Group LoRA pairs by container_path -> {depth: pair}.
    by_container: dict[str, dict[int, _RawLoRAPair]] = {}
    for pair in pairs:
        depth_map = by_container.setdefault(pair.container_path, {})
        if pair.base_layer_depth in depth_map:
            raise RuntimeError(
                f"Duplicate LoRA pair at container={pair.container_path!r}, depth={pair.base_layer_depth}: "
                f"{depth_map[pair.base_layer_depth].lora_a_key!r} vs {pair.lora_a_key!r}"
            )
        depth_map[pair.base_layer_depth] = pair

    target_parameters: list[str] = adapter_cfg["target_parameters"]
    default_is_transposed_3d = _default_is_transposed_3d_from_version(adapter_cfg["peft_version"])
    shape_reader = _LazyShardShapeReader(base_model_dir, weight_map)

    merge_plan: dict[str, PlannedTensorMerge] = {}
    consumed_adapter_keys: set[str] = set()

    def _register(op: PlannedTensorMerge) -> None:
        if op.base_key in merge_plan:
            prev = merge_plan[op.base_key]
            raise RuntimeError(
                f"Multiple LoRA pairs mapped to the same base tensor {op.base_key!r}: "
                f"{prev.lora_a_key!r} and {op.lora_a_key!r}"
            )
        merge_plan[op.base_key] = op
        consumed_adapter_keys.add(op.lora_a_key)
        consumed_adapter_keys.add(op.lora_b_key)

    for container_path in sorted(by_container):
        depth_map = by_container[container_path]
        depths_sorted = sorted(depth_map.keys())
        num_pairs = len(depths_sorted)
        if depths_sorted != list(range(num_pairs)):
            raise RuntimeError(
                f"Non-contiguous '.base_layer' nesting depths for container {container_path!r}: "
                f"got {depths_sorted}, expected {list(range(num_pairs))}."
            )

        # Find direct base parameters under container_path matching adapter_config.target_parameters,
        # preserving target_parameters list order.
        direct_pnames = container_to_direct_params.get(container_path, [])
        matched_tp_base_keys: list[str] = []
        seen_tp_keys: set[str] = set()
        if target_parameters and direct_pnames:
            for tp in target_parameters:
                for pname in sorted(direct_pnames):
                    full_key = f"{container_path}.{pname}" if container_path else pname
                    if full_key in seen_tp_keys:
                        continue
                    if full_key == tp or full_key.endswith(f".{tp}"):
                        seen_tp_keys.add(full_key)
                        matched_tp_base_keys.append(full_key)

        if matched_tp_base_keys:
            # --- Branch A: PEFT ParamWrapper (2D or 3D, single or nested) ---
            if len(matched_tp_base_keys) != num_pairs:
                raise RuntimeError(
                    f"Nested ParamWrapper count mismatch at {container_path!r}: adapter has {num_pairs} "
                    f"LoRA pair(s) (depths={depths_sorted}), but base checkpoint has "
                    f"{len(matched_tp_base_keys)} parameter(s) matching target_parameters={target_parameters!r}: "
                    f"{matched_tp_base_keys}"
                )

            # Canonical PEFT wrapping order:
            # target_parameters[0] wrapped FIRST -> deepest nesting (depth = K - 1, i.e. .base_layer...)
            # target_parameters[-1] wrapped LAST -> outermost (depth = 0)
            canonical_ops: list[PlannedTensorMerge] = []
            canonical_errors: list[str] = []
            for j, base_key in enumerate(matched_tp_base_keys):
                expected_depth = num_pairs - 1 - j
                pair = depth_map[expected_depth]
                base_shape = shape_reader.get_shape(base_key)
                r, alpha, scaling = _resolve_r_alpha_scaling(
                    adapter_cfg, (base_key, container_path, pair.raw_prefix)
                )
                ok, kind, is_transposed_3d, err = _check_param_wrapper_shape(
                    base_shape=base_shape,
                    a_shape=pair.a_shape,
                    b_shape=pair.b_shape,
                    r=r,
                    fan_in_fan_out=adapter_cfg["fan_in_fan_out"],
                    param_wrapper_transposed=param_wrapper_transposed,
                    default_is_transposed_3d=default_is_transposed_3d,
                )
                if ok:
                    canonical_ops.append(
                        PlannedTensorMerge(
                            base_key=base_key,
                            shard_name=weight_map[base_key],
                            kind=kind,
                            category=classify_qwen4_param(base_key),
                            lora_a_key=pair.lora_a_key,
                            lora_b_key=pair.lora_b_key,
                            base_shape=base_shape,
                            a_shape=pair.a_shape,
                            b_shape=pair.b_shape,
                            r=r,
                            lora_alpha=alpha,
                            scaling=scaling,
                            fan_in_fan_out=False,
                            is_transposed_3d=is_transposed_3d,
                            shape_disambiguated=False,
                        )
                    )
                else:
                    canonical_errors.append(
                        f"depth={expected_depth} ({pair.lora_a_key}) -> {base_key}: {err}"
                    )

            if not canonical_errors and len(canonical_ops) == num_pairs:
                for op in canonical_ops:
                    _register(op)
                continue

            # If canonical target_parameters order did not match shapes (e.g. non-canonicalized
            # target_parameters list order vs module.__init__ attribute order), accept ONLY a
            # strictly unique 1-to-1 shape-verified bijection across the K candidates.
            disambig_ops: list[PlannedTensorMerge] = []
            used_base_keys: set[str] = set()
            disambig_failed = False
            for depth in depths_sorted:
                pair = depth_map[depth]
                valid_candidates: list[PlannedTensorMerge] = []
                for base_key in matched_tp_base_keys:
                    base_shape = shape_reader.get_shape(base_key)
                    r, alpha, scaling = _resolve_r_alpha_scaling(
                        adapter_cfg, (base_key, container_path, pair.raw_prefix)
                    )
                    ok, kind, is_transposed_3d, _ = _check_param_wrapper_shape(
                        base_shape=base_shape,
                        a_shape=pair.a_shape,
                        b_shape=pair.b_shape,
                        r=r,
                        fan_in_fan_out=adapter_cfg["fan_in_fan_out"],
                        param_wrapper_transposed=param_wrapper_transposed,
                        default_is_transposed_3d=default_is_transposed_3d,
                    )
                    if ok:
                        valid_candidates.append(
                            PlannedTensorMerge(
                                base_key=base_key,
                                shard_name=weight_map[base_key],
                                kind=kind,
                                category=classify_qwen4_param(base_key),
                                lora_a_key=pair.lora_a_key,
                                lora_b_key=pair.lora_b_key,
                                base_shape=base_shape,
                                a_shape=pair.a_shape,
                                b_shape=pair.b_shape,
                                r=r,
                                lora_alpha=alpha,
                                scaling=scaling,
                                fan_in_fan_out=False,
                                is_transposed_3d=is_transposed_3d,
                                shape_disambiguated=True,
                            )
                        )
                if len(valid_candidates) != 1 or valid_candidates[0].base_key in used_base_keys:
                    disambig_failed = True
                    break
                used_base_keys.add(valid_candidates[0].base_key)
                disambig_ops.append(valid_candidates[0])

            if not disambig_failed and len(disambig_ops) == num_pairs and len(used_base_keys) == num_pairs:
                for op in disambig_ops:
                    _register(op)
                continue

            raise RuntimeError(
                f"Failed to match nested ParamWrapper LoRA pairs at {container_path!r} "
                f"(candidates={matched_tp_base_keys}). Errors: {'; '.join(canonical_errors)}"
            )

        # --- Branch B: Standard 2D nn.Linear ---
        if num_pairs != 1 or 0 not in depth_map:
            raise RuntimeError(
                f"Found nested '.base_layer' LoRA keys at {container_path!r} (depths={depths_sorted}), "
                f"but no base parameters matched target_parameters={target_parameters!r}."
            )
        pair = depth_map[0]
        base_key = f"{container_path}.weight"
        if base_key not in weight_map:
            raise RuntimeError(
                f"Unmatched LoRA target {pair.lora_a_key!r}: expected base tensor {base_key!r} "
                "does not exist in base checkpoint."
            )
        base_shape = shape_reader.get_shape(base_key)
        r, alpha, scaling = _resolve_r_alpha_scaling(
            adapter_cfg, (container_path, base_key, pair.raw_prefix)
        )
        ok, err = _check_linear_2d_shape(
            base_shape=base_shape,
            a_shape=pair.a_shape,
            b_shape=pair.b_shape,
            r=r,
            fan_in_fan_out=adapter_cfg["fan_in_fan_out"],
        )
        if not ok:
            raise RuntimeError(
                f"Shape verification failed for LoRA pair {pair.lora_a_key!r} -> {base_key!r}: {err}"
            )
        _register(
            PlannedTensorMerge(
                base_key=base_key,
                shard_name=weight_map[base_key],
                kind="linear_2d",
                category=classify_qwen4_param(base_key),
                lora_a_key=pair.lora_a_key,
                lora_b_key=pair.lora_b_key,
                base_shape=base_shape,
                a_shape=pair.a_shape,
                b_shape=pair.b_shape,
                r=r,
                lora_alpha=alpha,
                scaling=scaling,
                fan_in_fan_out=adapter_cfg["fan_in_fan_out"],
                is_transposed_3d=False,
                shape_disambiguated=False,
            )
        )

    # 4. Fail-closed completeness check: every single adapter tensor MUST be consumed.
    unconsumed = sorted(all_adapter_keys - consumed_adapter_keys)
    if unconsumed:
        raise RuntimeError(f"Unconsumed LoRA adapter tensor(s) detected: {unconsumed[:10]}")

    # 5. Fail-closed safety check on ALL resolved base tensor keys.
    _assert_fail_closed_targets(sorted(merge_plan.keys()), context="resolved base tensor targets")

    return merge_plan


def _merge_single_tensor_inplace(
    base_tensor: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    op: PlannedTensorMerge,
    *,
    expert_chunk_size: int = 32,
) -> tuple[torch.Tensor, float]:
    """Apply FP32-accumulated LoRA delta into ``base_tensor`` and cast back to original dtype.

    Returns ``(merged_tensor, max_abs_delta_w)``.
    """
    orig_dtype = base_tensor.dtype
    if not orig_dtype.is_floating_point:
        raise RuntimeError(
            f"Cannot merge LoRA into non-floating base tensor {op.base_key!r} with dtype={orig_dtype}."
        )
    if tuple(base_tensor.shape) != op.base_shape:
        raise RuntimeError(
            f"Runtime shape mismatch for {op.base_key!r}: expected {op.base_shape}, got {tuple(base_tensor.shape)}"
        )
    if tuple(lora_a.shape) != op.a_shape or tuple(lora_b.shape) != op.b_shape:
        raise RuntimeError(
            f"Runtime LoRA shape mismatch for {op.base_key!r}: expected A={op.a_shape}, B={op.b_shape}, "
            f"got A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )

    a_f32 = lora_a.to(dtype=torch.float32)
    b_f32 = lora_b.to(dtype=torch.float32)
    if not torch.isfinite(a_f32).all() or not torch.isfinite(b_f32).all():
        raise RuntimeError(f"Non-finite values detected in LoRA weights for {op.base_key!r}.")

    if op.kind in ("linear_2d", "param_wrapper_2d"):
        delta = torch.matmul(b_f32, a_f32)
        if op.fan_in_fan_out:
            delta = delta.transpose(0, 1)
        delta.mul_(op.scaling)
        if not torch.isfinite(delta).all():
            raise RuntimeError(f"Non-finite delta_W detected while merging {op.base_key!r}.")
        max_abs_delta = float(delta.abs().max().item()) if delta.numel() > 0 else 0.0
        merged_f32 = base_tensor.to(dtype=torch.float32)
        merged_f32.add_(delta)
        del delta
        if not torch.isfinite(merged_f32).all():
            raise RuntimeError(f"Non-finite merged weight detected for {op.base_key!r}.")
        merged = merged_f32.to(dtype=orig_dtype).contiguous()
        del merged_f32, a_f32, b_f32
        return merged, max_abs_delta

    if op.kind == "param_wrapper_3d":
        num_experts = op.base_shape[0]
        r = op.r
        in_f = op.a_shape[1]
        out_f = op.b_shape[0]

        # Exact PEFT ParamWrapper reshape layout:
        #   weight_A: (E * r, in_features)  -> (E, r, in_features)
        #   weight_B: (out_features, E * r) -> (out_features, r, E)
        weight_a = a_f32.reshape(num_experts, r, in_f)
        weight_b = b_f32.reshape(out_f, r, num_experts)

        # Ensure owned, contiguous target buffer so chunked writes stay < ~0.5 GB peak workspace.
        out = base_tensor if base_tensor.is_contiguous() else base_tensor.contiguous()
        chunk = max(1, min(int(expert_chunk_size), num_experts))
        max_abs_delta = 0.0

        for e0 in range(0, num_experts, chunk):
            e1 = min(num_experts, e0 + chunk)
            # bmm((chunk, out_f, r), (chunk, r, in_f)) == einsum("o r e, e r i -> e o i", wB_c, wA_c)
            wb_c = weight_b[:, :, e0:e1].permute(2, 0, 1).contiguous()
            wa_c = weight_a[e0:e1].contiguous()
            delta_c = torch.bmm(wb_c, wa_c)
            delta_c.mul_(op.scaling)
            if op.is_transposed_3d:
                # Legacy PEFT <= 0.18 or is_transposed=True: einsum("o r e, e r i -> e i o", ...)
                delta_c = delta_c.transpose(1, 2)
            if not torch.isfinite(delta_c).all():
                raise RuntimeError(
                    f"Non-finite 3D delta_W detected for {op.base_key!r} experts [{e0}:{e1}]."
                )
            chunk_max = float(delta_c.abs().max().item()) if delta_c.numel() > 0 else 0.0
            if chunk_max > max_abs_delta:
                max_abs_delta = chunk_max

            merged_c = out[e0:e1].to(dtype=torch.float32)
            merged_c.add_(delta_c)
            del delta_c, wb_c, wa_c
            if not torch.isfinite(merged_c).all():
                raise RuntimeError(
                    f"Non-finite merged 3D weight detected for {op.base_key!r} experts [{e0}:{e1}]."
                )
            out[e0:e1] = merged_c.to(dtype=orig_dtype)
            del merged_c

        del weight_a, weight_b, a_f32, b_f32
        return out, max_abs_delta

    raise RuntimeError(f"Unsupported merge operation kind={op.kind!r} for {op.base_key!r}")


def _link_or_copy_untouched_shard(
    src_shard: Path,
    dst_shard: Path,
    *,
    untouched_shard_mode: str,
    symlink_mode: str,
) -> None:
    resolved_src = src_shard.resolve()
    if untouched_shard_mode == "symlink":
        if symlink_mode == "absolute":
            target = str(resolved_src)
        elif symlink_mode == "relative":
            target = os.path.relpath(resolved_src, start=dst_shard.parent.resolve())
        else:
            raise ValueError(f"Unsupported symlink_mode={symlink_mode!r}")
        _atomic_symlink(target, dst_shard)
    elif untouched_shard_mode == "hardlink":
        _atomic_hardlink(resolved_src, dst_shard)
    elif untouched_shard_mode == "copy":
        _atomic_copy_file(resolved_src, dst_shard)
    else:
        raise ValueError(f"Unsupported untouched_shard_mode={untouched_shard_mode!r}")


def _copy_support_files(base_model_dir: Path, output_dir: Path) -> list[str]:
    """Copy non-safetensor config/tokenizer/python support files into ``output_dir``."""
    copied: list[str] = []
    for entry in sorted(base_model_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name in _SKIP_SUPPORT_NAMES or name.startswith("."):
            continue
        if name.endswith(".safetensors") or name.endswith(".tmp"):
            continue
        if entry.is_dir():
            continue
        if entry.is_file():
            _atomic_copy_file(entry, output_dir / name)
            copied.append(name)
    return copied


def merge_qwen4_lora_streaming(
    base_model_dir: Path | str,
    adapter_dir: Path | str,
    output_dir: Path | str,
    *,
    untouched_shard_mode: str = "symlink",
    symlink_mode: str = "absolute",
    expert_chunk_size: int = 32,
    param_wrapper_transposed: bool | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream-merge a 2D + PEFT 0.22 3D ``ParamWrapper`` LoRA adapter into a sharded base model.

    Args:
        base_model_dir: Path to base HF safetensors directory (e.g. ``Qwen4-35B-A3B``).
        adapter_dir: Path to PEFT LoRA adapter directory containing ``adapter_config.json``
            and ``adapter_model.safetensors``.
        output_dir: Target directory for the merged BF16 checkpoint + receipt.
        untouched_shard_mode: How to place untouched weight shards (like 41 GB PLE shards):
            ``"symlink"`` (default, zero-copy), ``"hardlink"``, or ``"copy"``.
        symlink_mode: Symlink target style when ``untouched_shard_mode="symlink"``:
            ``"absolute"`` (default) or ``"relative"``.
        expert_chunk_size: Number of MoE experts processed per FP32 chunk during 3D
            ``ParamWrapper`` merge (controls peak temporary RAM; mathematically exact).
        param_wrapper_transposed: Optional override for 3D ``ParamWrapper`` layout.
            ``None`` (default) auto-detects from ``(base.shape, A.shape, B.shape)`` and
            falls back to PEFT version on square 3D weights (defaulting to PEFT 0.22
            ``is_transposed=False`` -> ``(E, out, in)``).
        overwrite: Allow writing into a non-empty existing ``output_dir``.
        dry_run: Perform full fail-closed validation, shape verification, and shard planning
            without writing any files to ``output_dir``.
        verbose: Print shard-level progress to stderr.

    Returns:
        Receipt dictionary (also written to ``output_dir / "merged-lora-receipt.json"`` when
        ``dry_run=False``).
    """
    t_start = time.perf_counter()

    if untouched_shard_mode not in VALID_UNTOUCHED_SHARD_MODES:
        raise ValueError(
            f"Unsupported untouched_shard_mode={untouched_shard_mode!r}; "
            f"expected one of {sorted(VALID_UNTOUCHED_SHARD_MODES)}"
        )
    if symlink_mode not in VALID_SYMLINK_MODES:
        raise ValueError(
            f"Unsupported symlink_mode={symlink_mode!r}; expected one of {sorted(VALID_SYMLINK_MODES)}"
        )
    if expert_chunk_size <= 0:
        raise ValueError(f"expert_chunk_size must be positive, got {expert_chunk_size}")

    base_path = Path(base_model_dir)
    adapter_path = Path(adapter_dir)
    out_path = Path(output_dir)

    if not base_path.is_dir():
        raise FileNotFoundError(f"Base model directory not found: {base_path}")
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
    if out_path.resolve() == base_path.resolve():
        raise ValueError("output_dir must not be the same directory as base_model_dir.")
    if out_path.resolve() == adapter_path.resolve():
        raise ValueError("output_dir must not be the same directory as adapter_dir.")

    adapter_cfg_path = adapter_path / ADAPTER_CONFIG_FILENAME
    adapter_weights_path = adapter_path / ADAPTER_WEIGHTS_FILENAME
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"Missing {ADAPTER_CONFIG_FILENAME} in {adapter_path}")
    if not adapter_weights_path.is_file():
        raise FileNotFoundError(f"Missing {ADAPTER_WEIGHTS_FILENAME} in {adapter_path}")

    if not dry_run and out_path.exists():
        if not out_path.is_dir():
            raise FileExistsError(f"output_dir exists and is not a directory: {out_path}")
        if any(out_path.iterdir()) and not overwrite:
            raise FileExistsError(
                f"output_dir already exists and is non-empty: {out_path}. Pass overwrite=True / --overwrite to replace."
            )

    # 1. Load & validate adapter config + stream sha256 digests.
    raw_adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    adapter_cfg = _validate_adapter_config(raw_adapter_cfg)
    adapter_sha256 = _sha256_file(adapter_weights_path)
    adapter_config_sha256 = _sha256_file(adapter_cfg_path)

    # 2. Load base checkpoint index + parse adapter headers + build fail-closed merge plan.
    weight_map, all_shards, raw_index_data, is_sharded = _load_base_checkpoint_index(base_path)
    pairs, all_adapter_keys = _parse_adapter_pairs(adapter_weights_path)
    merge_plan = _build_merge_plan(
        base_model_dir=base_path,
        weight_map=weight_map,
        adapter_cfg=adapter_cfg,
        pairs=pairs,
        all_adapter_keys=all_adapter_keys,
        param_wrapper_transposed=param_wrapper_transposed,
    )

    ops_by_shard: dict[str, list[PlannedTensorMerge]] = {}
    for op in merge_plan.values():
        ops_by_shard.setdefault(op.shard_name, []).append(op)

    untouched_shards = [s for s in all_shards if s not in ops_by_shard]
    modified_shards = [s for s in all_shards if s in ops_by_shard]

    merged_counts_by_category: dict[str, int] = {cat: 0 for cat in PARAM_CATEGORIES}
    num_2d_linear = 0
    num_3d_pw = 0
    num_2d_pw = 0
    num_shape_disambig = 0
    for op in merge_plan.values():
        merged_counts_by_category[op.category] = merged_counts_by_category.get(op.category, 0) + 1
        if op.kind == "linear_2d":
            num_2d_linear += 1
        elif op.kind == "param_wrapper_3d":
            num_3d_pw += 1
        elif op.kind == "param_wrapper_2d":
            num_2d_pw += 1
        if op.shape_disambiguated:
            num_shape_disambig += 1

    # Double-check zero forbidden categories in the final plan.
    if (
        merged_counts_by_category.get("router_gate", 0) != 0
        or merged_counts_by_category.get("vision", 0) != 0
        or merged_counts_by_category.get("ple_engram", 0) != 0
    ):
        raise RuntimeError(
            "Fail-closed invariant violated: forbidden category present in merge plan: "
            f"{merged_counts_by_category}"
        )

    if dry_run:
        peak_rss_bytes = _get_peak_rss_bytes()
        elapsed = time.perf_counter() - t_start
        return {
            "status": "DRY_RUN_OK",
            "dry_run": True,
            "base_model_dir": str(base_path),
            "adapter_dir": str(adapter_path),
            "output_dir": str(out_path),
            "adapter_sha256": adapter_sha256,
            "adapter_config_sha256": adapter_config_sha256,
            "adapter_config_summary": {
                "r": adapter_cfg["r"],
                "lora_alpha": adapter_cfg["lora_alpha"],
                "use_rslora": adapter_cfg["use_rslora"],
                "fan_in_fan_out": adapter_cfg["fan_in_fan_out"],
                "peft_version": adapter_cfg["peft_version"],
                "target_modules": adapter_cfg["target_modules"],
                "target_parameters": adapter_cfg["target_parameters"],
            },
            "is_sharded": is_sharded,
            "untouched_shard_mode": untouched_shard_mode,
            "symlink_mode": symlink_mode,
            "num_total_shards": len(all_shards),
            "num_modified_shards": len(modified_shards),
            "num_untouched_shards": len(untouched_shards),
            "num_symlinked_shards": len(untouched_shards) if untouched_shard_mode == "symlink" else 0,
            "num_hardlinked_shards": len(untouched_shards) if untouched_shard_mode == "hardlink" else 0,
            "num_copied_shards": len(untouched_shards) if untouched_shard_mode == "copy" else 0,
            "untouched_shards": untouched_shards,
            "symlinked_shards": untouched_shards if untouched_shard_mode == "symlink" else [],
            "modified_shards": modified_shards,
            "copied_support_files": [],
            "num_adapter_tensors": len(all_adapter_keys),
            "num_merged_tensors": len(merge_plan),
            "num_merged_2d_linear": num_2d_linear,
            "num_merged_3d_param_wrapper": num_3d_pw,
            "num_merged_2d_param_wrapper": num_2d_pw,
            "param_wrapper_shape_disambiguated_count": num_shape_disambig,
            "merged_counts_by_category": merged_counts_by_category,
            "max_abs_delta_w": None,
            "max_abs_delta_w_tensor": None,
            "max_abs_delta_w_by_category": {},
            "safety": {
                "router_gate_merged": 0,
                "vision_merged": 0,
                "ple_engram_merged": 0,
                "all_adapter_keys_consumed": True,
                "all_planned_base_tensors_merged": False,
                "all_merged_tensors_finite": True,
            },
            "peak_rss_bytes": peak_rss_bytes,
            "peak_rss_mb": round(peak_rss_bytes / (1024.0**2), 2),
            "peak_rss_gb": round(peak_rss_bytes / (1024.0**3), 4),
            "elapsed_seconds": round(elapsed, 3),
        }

    # 3. Live streaming merge!
    out_path.mkdir(parents=True, exist_ok=True)
    copied_support_files = _copy_support_files(base_path, out_path)

    max_abs_delta_w = 0.0
    max_abs_delta_w_tensor: str | None = None
    max_abs_delta_by_category: dict[str, float] = {}
    merged_base_keys: set[str] = set()

    with safe_open(str(adapter_weights_path), framework="pt", device="cpu") as adapter_sf:
        for idx, shard_name in enumerate(all_shards, start=1):
            src_shard = base_path / shard_name
            dst_shard = out_path / shard_name
            shard_ops = ops_by_shard.get(shard_name)

            if not shard_ops:
                # Zero-copy link/copy untouched shard (never reads tensor data into RAM).
                _link_or_copy_untouched_shard(
                    src_shard,
                    dst_shard,
                    untouched_shard_mode=untouched_shard_mode,
                    symlink_mode=symlink_mode,
                )
                if verbose:
                    print(
                        f"[merge_lora] ({idx}/{len(all_shards)}) {shard_name}: untouched -> {untouched_shard_mode}",
                        file=sys.stderr,
                    )
                continue

            op_by_key = {op.base_key: op for op in shard_ops}
            shard_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(src_shard), framework="pt", device="cpu") as shard_sf:
                shard_metadata = dict(shard_sf.metadata() or {})
                if "format" not in shard_metadata:
                    shard_metadata["format"] = "pt"
                shard_keys = list(shard_sf.keys())
                for k in shard_keys:
                    tensor = shard_sf.get_tensor(k)
                    op = op_by_key.get(k)
                    if op is not None:
                        lora_a = adapter_sf.get_tensor(op.lora_a_key)
                        lora_b = adapter_sf.get_tensor(op.lora_b_key)
                        merged_tensor, tensor_max_delta = _merge_single_tensor_inplace(
                            tensor,
                            lora_a,
                            lora_b,
                            op,
                            expert_chunk_size=expert_chunk_size,
                        )
                        del lora_a, lora_b, tensor
                        shard_tensors[k] = merged_tensor
                        merged_base_keys.add(k)

                        if tensor_max_delta >= max_abs_delta_w:
                            max_abs_delta_w = tensor_max_delta
                            max_abs_delta_w_tensor = k
                        prev_cat_max = max_abs_delta_by_category.get(op.category, 0.0)
                        if tensor_max_delta >= prev_cat_max:
                            max_abs_delta_by_category[op.category] = tensor_max_delta
                    else:
                        shard_tensors[k] = tensor

            tmp_shard = out_path / f".{shard_name}.tmp.{os.getpid()}"
            try:
                save_file(shard_tensors, str(tmp_shard), metadata=shard_metadata)
                os.replace(tmp_shard, dst_shard)
            except Exception:
                if tmp_shard.exists():
                    tmp_shard.unlink(missing_ok=True)
                raise
            finally:
                shard_tensors.clear()
                del shard_tensors
                gc.collect()

            if verbose:
                rss_gb = _get_peak_rss_bytes() / (1024.0**3)
                print(
                    f"[merge_lora] ({idx}/{len(all_shards)}) {shard_name}: merged {len(shard_ops)} tensor(s) "
                    f"(peak_rss={rss_gb:.2f} GiB)",
                    file=sys.stderr,
                )

    # 4. Final fail-closed completeness check before writing index + receipt.
    missing_merged = sorted(set(merge_plan.keys()) - merged_base_keys)
    if missing_merged:
        raise RuntimeError(
            f"Internal error: planned base tensor(s) were not merged during streaming: {missing_merged[:10]}"
        )

    if is_sharded and raw_index_data is not None:
        _atomic_write_json(out_path / INDEX_FILENAME, raw_index_data)

    peak_rss_bytes = _get_peak_rss_bytes()
    elapsed = time.perf_counter() - t_start

    receipt: dict[str, Any] = {
        "status": "PASS",
        "dry_run": False,
        "base_model_dir": str(base_path),
        "adapter_dir": str(adapter_path),
        "output_dir": str(out_path),
        "adapter_sha256": adapter_sha256,
        "adapter_config_sha256": adapter_config_sha256,
        "adapter_config_summary": {
            "r": adapter_cfg["r"],
            "lora_alpha": adapter_cfg["lora_alpha"],
            "use_rslora": adapter_cfg["use_rslora"],
            "fan_in_fan_out": adapter_cfg["fan_in_fan_out"],
            "peft_version": adapter_cfg["peft_version"],
            "target_modules": adapter_cfg["target_modules"],
            "target_parameters": adapter_cfg["target_parameters"],
        },
        "is_sharded": is_sharded,
        "untouched_shard_mode": untouched_shard_mode,
        "symlink_mode": symlink_mode,
        "num_total_shards": len(all_shards),
        "num_modified_shards": len(modified_shards),
        "num_untouched_shards": len(untouched_shards),
        "num_symlinked_shards": len(untouched_shards) if untouched_shard_mode == "symlink" else 0,
        "num_hardlinked_shards": len(untouched_shards) if untouched_shard_mode == "hardlink" else 0,
        "num_copied_shards": len(untouched_shards) if untouched_shard_mode == "copy" else 0,
        "untouched_shards": untouched_shards,
        "symlinked_shards": untouched_shards if untouched_shard_mode == "symlink" else [],
        "modified_shards": modified_shards,
        "copied_support_files": copied_support_files,
        "num_adapter_tensors": len(all_adapter_keys),
        "num_merged_tensors": len(merged_base_keys),
        "num_merged_2d_linear": num_2d_linear,
        "num_merged_3d_param_wrapper": num_3d_pw,
        "num_merged_2d_param_wrapper": num_2d_pw,
        "param_wrapper_shape_disambiguated_count": num_shape_disambig,
        "merged_counts_by_category": merged_counts_by_category,
        "max_abs_delta_w": max_abs_delta_w,
        "max_abs_delta_w_tensor": max_abs_delta_w_tensor,
        "max_abs_delta_w_by_category": max_abs_delta_by_category,
        "safety": {
            "router_gate_merged": 0,
            "vision_merged": 0,
            "ple_engram_merged": 0,
            "all_adapter_keys_consumed": True,
            "all_planned_base_tensors_merged": True,
            "all_merged_tensors_finite": True,
        },
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_mb": round(peak_rss_bytes / (1024.0**2), 2),
        "peak_rss_gb": round(peak_rss_bytes / (1024.0**3), 4),
        "elapsed_seconds": round(elapsed, 3),
    }

    _atomic_write_json(out_path / RECEIPT_FILENAME, receipt)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m g1.training.qwen4_moe.merge_lora",
        description="Streaming zero-CPU-OOM 2D + PEFT 0.22 3D ParamWrapper LoRA -> BF16 merger for Qwen4-35B-A3B.",
    )
    parser.add_argument(
        "--base-model",
        required=True,
        help="Path to base HuggingFace safetensors checkpoint directory (e.g. Qwen4-35B-A3B).",
    )
    parser.add_argument(
        "--adapter-dir",
        required=True,
        help="Path to PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for the merged BF16 checkpoint and merged-lora-receipt.json.",
    )
    parser.add_argument(
        "--untouched-shard-mode",
        choices=sorted(VALID_UNTOUCHED_SHARD_MODES),
        default="symlink",
        help="How to place untouched base shards such as PLE shards (default: symlink).",
    )
    parser.add_argument(
        "--symlink-mode",
        choices=sorted(VALID_SYMLINK_MODES),
        default="absolute",
        help="Symlink target mode when --untouched-shard-mode=symlink (default: absolute).",
    )
    parser.add_argument(
        "--expert-chunk-size",
        type=int,
        default=32,
        help="Experts processed per FP32 chunk for 3D ParamWrapper weights (default: 32).",
    )
    parser.add_argument(
        "--param-wrapper-transposed",
        choices=("auto", "true", "false"),
        default="auto",
        help="Override 3D ParamWrapper layout detection (default: auto).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing non-empty --output-dir.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate adapter keys, shapes, safety guards, and shard plan without writing files.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-shard progress logs on stderr.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.param_wrapper_transposed == "auto":
        pw_transposed: bool | None = None
    elif args.param_wrapper_transposed == "true":
        pw_transposed = True
    else:
        pw_transposed = False

    receipt = merge_qwen4_lora_streaming(
        base_model_dir=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        untouched_shard_mode=args.untouched_shard_mode,
        symlink_mode=args.symlink_mode,
        expert_chunk_size=args.expert_chunk_size,
        param_wrapper_transposed=pw_transposed,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        verbose=not args.quiet,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


__all__ = [
    "ADAPTER_CONFIG_FILENAME",
    "ADAPTER_WEIGHTS_FILENAME",
    "INDEX_FILENAME",
    "PlannedTensorMerge",
    "RECEIPT_FILENAME",
    "SINGLE_WEIGHTS_FILENAME",
    "VALID_SYMLINK_MODES",
    "VALID_UNTOUCHED_SHARD_MODES",
    "build_arg_parser",
    "main",
    "merge_qwen4_lora_streaming",
]


if __name__ == "__main__":
    raise SystemExit(main())
