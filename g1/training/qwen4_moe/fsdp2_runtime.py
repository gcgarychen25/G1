"""Unified FSDP2 + 41GB PLE CPU-Offload runtime for Qwen4-35B-A3B SFT, RL, and QAD.

Key Stage 7B/7C invariants:
  1. PLE / Engram CPU Offload (`verify_ple_cpu_offload`):
     Verifies all `engram` / `ple` parameters reside on CPU with `requires_grad=False`,
     estimates total host RSS across `world_size` ranks against `host_ram_gb`, and
     raises/warns cleanly if any PLE tensor is misplaced on CUDA or unfrozen.
  2. FSDP2 Decoder-Layer Sharding (`apply_qwen4_fsdp2`):
     Shards every transformer decoder layer via PyTorch 2.x `fully_shard` with
     `MixedPrecisionPolicy(param_dtype=mp_dtype, reduce_dtype=torch.float32)` while
     explicitly excluding CPU-offloaded PLE modules/parameters (`ignored_params`) and
     enabling non-reentrant gradient checkpointing. Handles non-distributed CPU tests
     cleanly without crashing.
  3. Atomic Flat vLLM LoRA Export (`save_fsdp2_lora_adapter`):
     Collectively unwraps any FSDP2 `DTensor` via `.full_tensor().cpu()` across all
     ranks and atomically writes `adapter_model.safetensors` + `adapter_config.json`
     on rank 0 for 0-second hot-swap on `vLLM --enable-lora`.
  4. Numerically Stable Chunked Policy Entropy (`compute_sequence_policy_entropy`):
     FP32 chunked `H = -sum(p * log p)` in nats over response tokens without
     materializing `[B*T, 248K]` FP32 probabilities in HBM.
  5. Verbatim Token-ID Turn Tensors (`build_exact_token_turn_tensors`):
     Constructs `input_ids = cat([prompt_token_ids, output_token_ids])` verbatim
     WITHOUT re-tokenizing prompt/response strings (eliminating the Stage 7A `0.4961`
     `<think>` boundary-shift bug), invoking ONLY `processor.image_processor` for
     multimodal `pixel_values` and `image_grid_thw`.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import warnings

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from g1.training.qwen4_moe.lora_targets import (
    is_mtp_module,
    is_ple_cpu_offload_param,
    is_ple_engram_module,
    is_vision_module,
    split_qwen4_lora_targets,
    summarize_trainable_params,
)

_GIB_BYTES = float(1024 ** 3)


@dataclass(frozen=True)
class PLEOffloadReport:
    """Audit report for Qwen4-35B-A3B CPU-offloaded PLE / Engram parameters."""

    num_ple_tensors: int
    num_ple_params: int
    per_rank_ple_bytes: int
    per_rank_ple_gb: float
    total_host_ram_ple_gb: float
    host_ram_gb: float
    world_size: int
    host_ram_utilization_frac: float
    fits_host_ram: bool
    cuda_misplaced_params: list[str] = field(default_factory=list)
    non_cpu_params: list[str] = field(default_factory=list)
    trainable_ple_params: list[str] = field(default_factory=list)
    ple_param_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_ple_cpu_offload(
    model: nn.Module,
    *,
    host_ram_gb: float = 256.0,
    world_size: int = 4,
    strict: bool = True,
    shared_mmap: bool = False,
) -> PLEOffloadReport:
    """Verify Qwen4-35B-A3B PLE / Engram table parameters live on CPU, are frozen, and fit host RAM.

    On real ``Qwen4MoeForConditionalGeneration``, Layer 2 has ``ple`` (``Qwen4MoeTextPLELayer``):
      - The 41 GB ``ple.ple_embedding.ngram_embedding.weight`` table (and legacy ``engram.*`` /
        ``ple_table.*`` tables) MUST reside on CPU with ``requires_grad=False``.
      - Small ``ple.{key_proj,value_proj,norm_key,norm_query,norm_conv,conv1d}`` parameters live
        on CUDA (zero CPU-vs-CUDA mismatch in ``Qwen4MoeTextPLELayer.forward``), while STILL being
        checked for ``requires_grad=False``.

    Args:
        model: Model (raw or PEFT-wrapped) to inspect.
        host_ram_gb: Node host memory budget in GiB (e.g. 256.0 on Perlmutter A100-80GB).
        world_size: Number of local training ranks on the node.
        strict: If True, raise :class:`RuntimeError` when any offloaded PLE table parameter is
            misplaced on CUDA/non-CPU or any PLE parameter has ``requires_grad=True``. If False,
            emit warnings and return ``ok=False``.
        shared_mmap: When True, all ranks share a single read-only ``mmap`` backing file so total
            physical host RSS is ``1x`` (not ``world_size x``).

    Returns:
        :class:`PLEOffloadReport` summarizing tensor counts, host RSS estimate, and invariant status.
    """
    if host_ram_gb <= 0.0:
        raise ValueError(f"host_ram_gb must be > 0, got {host_ram_gb}")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    ple_names: list[str] = []
    cuda_misplaced: list[str] = []
    non_cpu: list[str] = []
    trainable_ple: list[str] = []
    total_params = 0
    total_bytes = 0

    for name, param in model.named_parameters():
        if not is_ple_cpu_offload_param(name):
            continue
        ple_names.append(name)
        numel = int(param.numel())
        total_params += numel
        total_bytes += numel * int(param.element_size())

        local_t = getattr(param, "_local_tensor", param)
        dev_type = str(getattr(local_t.device, "type", "cpu")).lower()
        if dev_type == "cuda":
            cuda_misplaced.append(name)
            non_cpu.append(name)
        elif dev_type != "cpu":
            non_cpu.append(name)

        if bool(param.requires_grad):
            trainable_ple.append(name)

    per_rank_gb = total_bytes / _GIB_BYTES
    total_host_gb = per_rank_gb if shared_mmap else (per_rank_gb * float(world_size))
    util_frac = total_host_gb / float(host_ram_gb)
    fits_ram = total_host_gb <= float(host_ram_gb)

    warn_msgs: list[str] = []
    if cuda_misplaced:
        warn_msgs.append(
            f"PLE/Engram parameters misplaced on CUDA ({len(cuda_misplaced)}): {cuda_misplaced[:5]}"
        )
    elif non_cpu:
        warn_msgs.append(
            f"PLE/Engram parameters not on CPU ({len(non_cpu)}): {non_cpu[:5]}"
        )
    if trainable_ple:
        warn_msgs.append(
            f"PLE/Engram parameters must have requires_grad=False ({len(trainable_ple)}): {trainable_ple[:5]}"
        )
    if not fits_ram:
        warn_msgs.append(
            f"Estimated PLE host RSS {total_host_gb:.2f} GiB across {world_size} ranks "
            f"exceeds host_ram_gb={host_ram_gb:.1f} GiB."
        )
    elif util_frac > 0.85:
        warn_msgs.append(
            f"Estimated PLE host RSS {total_host_gb:.2f} GiB ({util_frac * 100:.1f}% of "
            f"{host_ram_gb:.1f} GiB) leaves tight host RAM headroom."
        )

    ok = (len(non_cpu) == 0) and (len(trainable_ple) == 0) and fits_ram
    report = PLEOffloadReport(
        num_ple_tensors=len(ple_names),
        num_ple_params=total_params,
        per_rank_ple_bytes=total_bytes,
        per_rank_ple_gb=per_rank_gb,
        total_host_ram_ple_gb=total_host_gb,
        host_ram_gb=float(host_ram_gb),
        world_size=int(world_size),
        host_ram_utilization_frac=util_frac,
        fits_host_ram=fits_ram,
        cuda_misplaced_params=cuda_misplaced,
        non_cpu_params=non_cpu,
        trainable_ple_params=trainable_ple,
        ple_param_names=ple_names,
        warnings=warn_msgs,
        ok=ok,
    )

    if cuda_misplaced or non_cpu or trainable_ple:
        msg = " | ".join(warn_msgs)
        if strict:
            raise RuntimeError(f"PLE CPU offload invariant violated: {msg}")
        warnings.warn(f"PLE CPU offload warning: {msg}", RuntimeWarning, stacklevel=2)
    elif warn_msgs:
        for wm in warn_msgs:
            warnings.warn(wm, RuntimeWarning, stacklevel=2)

    return report


@dataclass
class FSDP2ApplyReport:
    """Telemetry returned/attached after configuring FSDP2 on Qwen4-35B-A3B."""

    distributed_active: bool
    mp_param_dtype: str
    mp_reduce_dtype: str
    reshard_after_forward: bool
    grad_ckpt_enabled: bool
    sharded_layer_names: list[str] = field(default_factory=list)
    discovered_layer_names: list[str] = field(default_factory=list)
    skipped_ple_modules: list[str] = field(default_factory=list)
    ignored_ple_param_count: int = 0
    root_sharded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_decoder_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Locate transformer decoder layers on a Qwen4-35B-A3B (raw or PEFT-wrapped) model."""
    # Preferred canonical attribute paths first (handles PEFT base_model.model wrapping).
    candidate_paths: list[tuple[str, ...]] = [
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("base_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidate_paths:
        cur: Any = model
        found = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                found = False
                break
        if found and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            prefix = ".".join(path)
            return [(f"{prefix}.{i}", layer) for i, layer in enumerate(cur)]

    # Fallback: scan named_modules() for a non-vision, non-MTP, non-PLE ModuleList named "layers".
    for name, mod in model.named_modules():
        if not name or not isinstance(mod, nn.ModuleList) or len(mod) == 0:
            continue
        if is_vision_module(name) or is_mtp_module(name) or is_ple_engram_module(name):
            continue
        if name.rsplit(".", 1)[-1].lower() == "layers":
            return [(f"{name}.{i}", layer) for i, layer in enumerate(mod)]

    return []


def _collect_ple_modules_and_params(model: nn.Module) -> tuple[list[str], set[nn.Parameter]]:
    """Collect ONLY CPU-offloaded PLE table parameters (e.g. ``ngram_embedding.weight`` / ``engram``).

    On real ``Qwen4MoeForConditionalGeneration``, small ``ple.{key_proj,value_proj,norm_*,conv1d}``
    submodules are deliberately NOT ignored so they shard onto CUDA alongside Layer 2.
    """
    ple_mod_names: list[str] = []
    seen_mods: set[str] = set()
    ple_params: set[nn.Parameter] = set()
    for name, param in model.named_parameters():
        if is_ple_cpu_offload_param(name):
            ple_params.add(param)
            mod_name = name.rpartition(".")[0]
            if mod_name and mod_name not in seen_mods:
                seen_mods.add(mod_name)
                ple_mod_names.append(mod_name)
    return ple_mod_names, ple_params


def _enable_non_reentrant_grad_ckpt(model: nn.Module) -> bool:
    """Enable gradient checkpointing with `use_reentrant=False` and disable KV cache."""
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    base = getattr(getattr(model, "base_model", None), "model", None)
    if base is not None:
        base_cfg = getattr(base, "config", None)
        if base_cfg is not None and hasattr(base_cfg, "use_cache"):
            base_cfg.use_cache = False

    fn = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(fn):
        return False
    try:
        fn(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        fn()
    # Ensure frozen embedding outputs require grad so non-reentrant checkpointing flows gradients to LoRA.
    enable_in_grads = getattr(model, "enable_input_require_grads", None)
    if callable(enable_in_grads):
        try:
            enable_in_grads()
        except Exception:
            pass
    return True


def apply_qwen4_fsdp2(
    model: nn.Module,
    *,
    mp_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
    reshard_after_forward: bool = True,
    enable_grad_ckpt: bool = True,
    shard_root: bool = True,
    mesh: Any = None,
) -> nn.Module:
    """Apply PyTorch 2.x FSDP2 (`fully_shard`) per decoder layer while skipping CPU PLE modules.

    Uses ``MixedPrecisionPolicy(param_dtype=mp_dtype, reduce_dtype=reduce_dtype)`` and
    enables non-reentrant gradient checkpointing when ``enable_grad_ckpt=True``.
    Cleanly handles non-distributed unit test environments (when ``torch.distributed`` is
    not initialized) by validating policy construction, applying gradient checkpointing,
    and attaching :class:`FSDP2ApplyReport` at ``model._qwen4_fsdp2_report``.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(
        param_dtype=mp_dtype,
        reduce_dtype=reduce_dtype,
    )

    grad_ckpt_enabled = False
    if enable_grad_ckpt:
        grad_ckpt_enabled = _enable_non_reentrant_grad_ckpt(model)

    ple_mod_names, ple_params = _collect_ple_modules_and_params(model)
    decoder_layers = discover_decoder_layers(model)
    discovered_layer_names = [name for name, _ in decoder_layers]

    dist_active = bool(dist.is_available() and dist.is_initialized())
    sharded_layer_names: list[str] = []
    root_sharded = False

    if dist_active:
        fs_sig = inspect.signature(fully_shard).parameters
        supports_ignored = (
            "ignored_params" in fs_sig
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fs_sig.values())
        )

        for layer_name, layer in decoder_layers:
            if is_ple_engram_module(layer_name):
                continue
            layer_params = list(layer.parameters())
            layer_ignored = {p for p in layer_params if p in ple_params}
            if layer_params and len(layer_ignored) == len(layer_params):
                # Pure PLE layer — never move to GPU or shard via FSDP2.
                continue

            kwargs: dict[str, Any] = {
                "mp_policy": mp_policy,
                "reshard_after_forward": reshard_after_forward,
            }
            if mesh is not None:
                kwargs["mesh"] = mesh
            if supports_ignored and layer_ignored:
                kwargs["ignored_params"] = layer_ignored
            fully_shard(layer, **kwargs)
            sharded_layer_names.append(layer_name)

        if shard_root:
            root_kwargs: dict[str, Any] = {
                "mp_policy": mp_policy,
                "reshard_after_forward": reshard_after_forward,
            }
            if mesh is not None:
                root_kwargs["mesh"] = mesh
            if supports_ignored and ple_params:
                root_kwargs["ignored_params"] = ple_params
            fully_shard(model, **root_kwargs)
            root_sharded = True

    report = FSDP2ApplyReport(
        distributed_active=dist_active,
        mp_param_dtype=str(mp_dtype),
        mp_reduce_dtype=str(torch.float32),
        reshard_after_forward=bool(reshard_after_forward),
        grad_ckpt_enabled=grad_ckpt_enabled,
        sharded_layer_names=sharded_layer_names,
        discovered_layer_names=discovered_layer_names,
        skipped_ple_modules=ple_mod_names,
        ignored_ple_param_count=len(ple_params),
        root_sharded=root_sharded,
    )
    setattr(model, "_qwen4_fsdp2_report", report)
    return model


_PLE_SHARD_KEY_RE = re.compile(r"^(.*)\.shard_(\d+)\.weight$")
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _canonical_safetensor_key(param_name: str) -> str:
    """Map a raw or PEFT-wrapped parameter/buffer name back to its base safetensors key.

    Strips leading ``base_model.model.`` (if present) and all ``.base_layer`` wrapper
    segments (including double ``.base_layer.base_layer.`` from nested PEFT 0.22
    ``ParamWrapper`` layers on 3D ``mlp.experts.{gate_up_proj,down_proj}``).
    """
    key = param_name
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    while ".base_layer." in key:
        key = key.replace(".base_layer.", ".")
    if key.endswith(".base_layer"):
        key = key[: -len(".base_layer")]
    return key


def _resolve_parent_module_and_attr(model: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parent_path, sep, attr = dotted_name.rpartition(".")
    if not sep:
        return model, attr
    return model.get_submodule(parent_path), attr


def _is_dtensor(tensor: Any) -> bool:
    return (
        hasattr(tensor, "_local_tensor")
        and hasattr(tensor, "placements")
        and hasattr(tensor, "device_mesh")
    )


def _compute_dtensor_local_slices(dtensor: Any) -> tuple[slice, ...]:
    """Compute exact global tensor slices owned by this rank for an FSDP2 DTensor."""
    global_shape = tuple(int(s) for s in dtensor.shape)
    try:
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_shape, global_offset = compute_local_shape_and_global_offset(
            global_shape, dtensor.device_mesh, dtensor.placements
        )
        return tuple(slice(int(off), int(off) + int(sz)) for off, sz in zip(global_offset, local_shape))
    except Exception:
        # Exact torch.chunk fallback matching PyTorch Shard._local_shard_size_and_offset.
        starts = [0] * len(global_shape)
        sizes = list(global_shape)
        mesh = dtensor.device_mesh
        for mesh_dim, placement in enumerate(dtensor.placements):
            if hasattr(placement, "dim"):
                shard_dim = int(placement.dim)
                mesh_size = int(mesh.size(mesh_dim))
                local_coord = int(mesh.get_local_rank(mesh_dim))
                cur_size = sizes[shard_dim]
                chunk = (cur_size + mesh_size - 1) // mesh_size
                off = min(cur_size, chunk * local_coord)
                sz = max(0, min(cur_size, off + chunk) - off)
                starts[shard_dim] += off
                sizes[shard_dim] = sz
        return tuple(slice(st, st + sz) for st, sz in zip(starts, sizes))


def _copy_full_tensor_into_target(
    target: torch.Tensor,
    full_t: torch.Tensor,
    parent_mod: nn.Module,
    attr_name: str,
    *,
    is_buffer: bool = False,
    fallback_device: torch.device = torch.device("cpu"),
) -> None:
    """Copy a full CPU tensor into a regular Tensor, meta Tensor, or FSDP2 DTensor shard."""
    if tuple(full_t.shape) != tuple(target.shape):
        raise ValueError(
            f"Shape mismatch loading {attr_name!r}: checkpoint={tuple(full_t.shape)} vs model={tuple(target.shape)}"
        )

    if _is_dtensor(target):
        slices = _compute_dtensor_local_slices(target)
        local_slice = full_t[slices]
        local_dst = target._local_tensor
        if tuple(local_slice.shape) != tuple(local_dst.shape):
            raise ValueError(
                f"DTensor local shard shape mismatch for {attr_name!r}: "
                f"slice={tuple(local_slice.shape)} vs local_tensor={tuple(local_dst.shape)}"
            )
        if local_dst.device.type == "meta":
            raise RuntimeError(
                f"DTensor local tensor for {attr_name!r} is still on meta device; call to_empty(device) first."
            )
        with torch.no_grad():
            if local_slice.numel() > 0:
                local_dst.copy_(local_slice.to(dtype=local_dst.dtype, device=local_dst.device))
        return

    if target.device.type == "meta":
        mat = full_t.to(dtype=target.dtype, device=fallback_device).contiguous()
        if is_buffer:
            parent_mod._buffers[attr_name] = mat
        else:
            parent_mod._parameters[attr_name] = nn.Parameter(mat, requires_grad=bool(target.requires_grad))
        return

    with torch.no_grad():
        target.copy_(full_t.to(dtype=target.dtype, device=target.device))


def _materialize_non_ple_to_empty(model: nn.Module, device: torch.device) -> list[str]:
    """Materialize all non-PLE FSDP2/meta parameters & buffers onto ``device`` via ``to_empty``.

    Temporarily detaches CPU-offloaded PLE table parameters (``ngram_embedding.weight`` /
    ``engram``) so ``to_empty(device=device)`` never allocates the 41 GB table on GPU or CPU.
    """
    detached: list[tuple[nn.Module, str, nn.Parameter, str]] = []
    for mod_name, mod in model.named_modules():
        for attr_name in list(mod._parameters.keys()):
            param = mod._parameters.get(attr_name)
            if param is None:
                continue
            full_name = f"{mod_name}.{attr_name}" if mod_name else attr_name
            if is_ple_cpu_offload_param(full_name):
                detached.append((mod, attr_name, mod._parameters.pop(attr_name), full_name))

    try:
        model.to_empty(device=device)
    finally:
        for mod, attr_name, param, _ in detached:
            mod._parameters[attr_name] = param

    return [full_name for _, _, _, full_name in detached]


def _init_lora_parameters_post_empty(model: nn.Module, *, seed: int = 42) -> int:
    """Deterministically re-initialize LoRA ``lora_A`` (kaiming uniform) & ``lora_B`` (zeros) after ``to_empty``."""
    count = 0
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if "lora_" not in name:
            continue
        parent_mod, attr_name = _resolve_parent_module_and_attr(model, name)
        is_lora_b = ("lora_b" in name.lower()) and ("lora_embedding_b" not in name.lower())
        is_lora_emb_a = "lora_embedding_a" in name.lower()
        is_lora_emb_b = "lora_embedding_b" in name.lower()
        is_lora_a = ("lora_a" in name.lower()) and not is_lora_emb_a

        if is_lora_b or is_lora_emb_a:
            with torch.no_grad():
                dst = param._local_tensor if _is_dtensor(param) else param
                dst.zero_()
            count += 1
        elif is_lora_a or is_lora_emb_b:
            param_seed = (
                int(seed)
                + int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")
            ) % (2**63 - 1)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(param_seed)
            tmp = torch.empty(tuple(param.shape), dtype=torch.float32, device="cpu")
            if is_lora_emb_b:
                tmp.normal_(mean=0.0, std=1.0, generator=gen)
            elif tmp.ndim >= 2:
                fan_in = int(tmp.shape[1]) * math.prod(int(s) for s in tmp.shape[2:])
                gain = nn.init.calculate_gain("leaky_relu", math.sqrt(5))
                bound = math.sqrt(3.0) * gain / math.sqrt(max(1, fan_in))
                tmp.uniform_(-bound, bound, generator=gen)
            else:
                tmp.uniform_(-0.02, 0.02, generator=gen)
            _copy_full_tensor_into_target(param, tmp, parent_mod, attr_name)
            del tmp
            count += 1
    return count


@contextmanager
def _meta_large_modules(threshold_numel: int = 1_000_000):
    """Redirect large weight allocations to ``meta`` while recomputing tiny CPU buffers."""
    orig_emb = nn.Embedding.__init__
    orig_lin = nn.Linear.__init__
    orig_conv1d = nn.Conv1d.__init__

    def _patched_emb(self, num_embeddings, embedding_dim, *args, device=None, **kwargs):
        if int(num_embeddings) * int(embedding_dim) >= threshold_numel:
            device = torch.device("meta")
        return orig_emb(self, num_embeddings, embedding_dim, *args, device=device, **kwargs)

    def _patched_lin(self, in_features, out_features, *args, device=None, **kwargs):
        if int(in_features) * int(out_features) >= threshold_numel:
            device = torch.device("meta")
        return orig_lin(self, in_features, out_features, *args, device=device, **kwargs)

    def _patched_conv1d(self, in_channels, out_channels, kernel_size, *args, device=None, **kwargs):
        k = int(kernel_size[0]) if isinstance(kernel_size, (tuple, list)) else int(kernel_size)
        if int(in_channels) * int(out_channels) * k >= threshold_numel:
            device = torch.device("meta")
        return orig_conv1d(self, in_channels, out_channels, kernel_size, *args, device=device, **kwargs)

    nn.Embedding.__init__ = _patched_emb  # type: ignore[method-assign]
    nn.Linear.__init__ = _patched_lin  # type: ignore[method-assign]
    nn.Conv1d.__init__ = _patched_conv1d  # type: ignore[method-assign]
    try:
        yield
    finally:
        nn.Embedding.__init__ = orig_emb  # type: ignore[method-assign]
        nn.Linear.__init__ = orig_lin  # type: ignore[method-assign]
        nn.Conv1d.__init__ = orig_conv1d  # type: ignore[method-assign]


def _instantiate_buffer_template_cpu(
    mod: nn.Module,
    mod_name: str,
    full_config: Any,
) -> nn.Module | None:
    """Instantiate a zero-RAM CPU copy of ``type(mod)`` to recompute exact non-persistent buffers."""
    cls = type(mod)
    text_cfg = getattr(full_config, "text_config", None)
    if text_cfg is None and hasattr(full_config, "get_text_config"):
        try:
            text_cfg = full_config.get_text_config()
        except Exception:
            text_cfg = None
    vision_cfg = getattr(full_config, "vision_config", None)
    mod_cfg = getattr(mod, "config", None)

    layer_idx: int | None = getattr(mod, "layer_idx", None)
    if layer_idx is None:
        m = _LAYER_IDX_RE.search(mod_name)
        if m is not None:
            layer_idx = int(m.group(1))

    candidate_cfgs = [c for c in (mod_cfg, text_cfg, vision_cfg, full_config) if c is not None]
    try:
        sig = inspect.signature(cls.__init__)
        params = [p for p in sig.parameters.values() if p.name != "self"]
    except (TypeError, ValueError):
        params = []

    with _meta_large_modules():
        # 1. Try constructing from module's own saved scalar attributes (e.g. VisionRotaryEmbedding(dim, theta)).
        if params and all(p.name != "config" for p in params):
            kw: dict[str, Any] = {}
            ok = True
            for p in params:
                if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                if hasattr(mod, p.name):
                    kw[p.name] = getattr(mod, p.name)
                elif p.default is inspect.Parameter.empty:
                    ok = False
                    break
            if ok:
                try:
                    return cls(**kw)
                except Exception:
                    pass

        # 2. Try (config, layer_idx) and (config,) across candidate configs.
        for cfg_obj in candidate_cfgs:
            if layer_idx is not None:
                try:
                    return cls(cfg_obj, layer_idx)
                except Exception:
                    pass
                try:
                    return cls(config=cfg_obj, layer_idx=layer_idx)
                except Exception:
                    pass
            try:
                return cls(cfg_obj)
            except Exception:
                pass
            try:
                return cls(config=cfg_obj)
            except Exception:
                pass

        # 3. No-arg constructor fallback.
        try:
            return cls()
        except Exception:
            return None


def _recompute_unloaded_buffers(
    base_model: nn.Module,
    config: Any,
    device: torch.device,
    loaded_buffer_keys: set[str],
) -> list[str]:
    """Recompute exact values for non-persistent buffers (``inv_freq``, ``layer_multipliers``, ``ngram_heads_*``)."""
    recomputed: list[str] = []
    init_weights_fn = getattr(base_model, "_init_weights", None)

    for mod_name, mod in base_model.named_modules():
        direct_bufs = [
            (bname, buf)
            for bname, buf in mod.named_buffers(recurse=False)
            if buf is not None
        ]
        if not direct_bufs:
            continue

        unloaded: list[tuple[str, str, torch.Tensor]] = []
        for bname, buf in direct_bufs:
            full_key = _canonical_safetensor_key(f"{mod_name}.{bname}" if mod_name else bname)
            if full_key not in loaded_buffer_keys:
                unloaded.append((bname, full_key, buf))
        if not unloaded:
            continue

        # Strategy 1: Try HF PreTrainedModel._init_weights on parameter-free RotaryEmbedding modules.
        handled_by_init = False
        has_direct_params = any(True for _ in mod.named_parameters(recurse=False))
        if (
            callable(init_weights_fn)
            and not has_direct_params
            and "rotary" in type(mod).__name__.lower()
        ):
            try:
                with torch.no_grad():
                    init_weights_fn(mod)
                for bname, full_key, _ in unloaded:
                    cur = mod._buffers.get(bname)
                    if cur is not None and cur.device != device:
                        mod._buffers[bname] = cur.to(device)
                    recomputed.append(full_key)
                handled_by_init = True
            except Exception:
                handled_by_init = False

        if handled_by_init:
            continue

        # Strategy 2: Re-instantiate leaf module on CPU with large embeddings/linears routed to meta.
        tmp_mod = _instantiate_buffer_template_cpu(mod, mod_name, config)
        if tmp_mod is not None:
            copied_any = False
            for bname, full_key, cur_buf in unloaded:
                src_buf = tmp_mod._buffers.get(bname)
                if src_buf is not None and src_buf.device.type != "meta":
                    if cur_buf.device.type == "meta":
                        mod._buffers[bname] = src_buf.to(dtype=cur_buf.dtype, device=device).contiguous()
                    else:
                        with torch.no_grad():
                            cur_buf.copy_(src_buf.to(dtype=cur_buf.dtype, device=cur_buf.device))
                    recomputed.append(full_key)
                    copied_any = True
            if copied_any:
                continue

        # Strategy 3: Parameter-free reset_parameters fallback.
        reset_fn = getattr(mod, "reset_parameters", None)
        if callable(reset_fn) and not has_direct_params:
            try:
                with torch.no_grad():
                    reset_fn()
                for bname, full_key, _ in unloaded:
                    cur = mod._buffers.get(bname)
                    if cur is not None and cur.device != device:
                        mod._buffers[bname] = cur.to(device)
                    recomputed.append(full_key)
            except Exception:
                pass

    return recomputed


def _discover_checkpoint_weight_map(model_dir: Path) -> dict[str, str]:
    """Read ``model.safetensors.index.json`` or single/local ``*.safetensors`` into ``{key: abs_file}``."""
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        return {str(k): str(model_dir / str(v)) for k, v in weight_map.items()}

    single_path = model_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as sf:
            return {str(k): str(single_path) for k in sf.keys()}

    shard_files = [
        p for p in sorted(model_dir.glob("*.safetensors")) if p.name != "adapter_model.safetensors"
    ]
    if not shard_files:
        raise FileNotFoundError(
            f"No model.safetensors.index.json or *.safetensors found in {model_dir}"
        )
    out: dict[str, str] = {}
    for p in shard_files:
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                out[str(k)] = str(p)
    return out


def _stream_and_mmap_ple_table(
    *,
    shard_entries: list[tuple[str, str]],
    parent_mod: nn.Module,
    attr_name: str,
    target_param: nn.Parameter,
    cache_path: Path,
    rank: int,
) -> None:
    """Concatenate PLE shards sequentially on rank 0 into ``cache_path`` (<4 GB peak RAM), then read-only mmap on all ranks."""
    from safetensors import safe_open

    target_shape = tuple(int(s) for s in target_param.shape)
    target_dtype = target_param.dtype
    expected_bytes = int(target_param.numel()) * int(target_param.element_size())

    if rank == 0:
        needs_build = (not cache_path.is_file()) or (cache_path.stat().st_size != expected_bytes)
        if needs_build:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.parent / f".{cache_path.name}.{os.getpid()}.tmp"
            total_rows = 0
            bytes_written = 0
            cur_file: str | None = None
            cur_handle: Any = None
            try:
                with tmp_path.open("wb") as out_f:
                    for shard_key, shard_file in shard_entries:
                        if shard_file != cur_file:
                            if cur_handle is not None:
                                cur_handle.__exit__(None, None, None)
                                cur_handle = None
                            cur_handle = safe_open(shard_file, framework="pt", device="cpu")
                            cur_handle.__enter__()
                            cur_file = shard_file
                        shard_t = cur_handle.get_tensor(shard_key)
                        if shard_t.dtype != target_dtype:
                            shard_t = shard_t.to(dtype=target_dtype)
                        shard_t = shard_t.contiguous()
                        if len(target_shape) >= 2 and tuple(shard_t.shape[1:]) != target_shape[1:]:
                            raise ValueError(
                                f"PLE shard {shard_key!r} trailing shape {tuple(shard_t.shape[1:])} "
                                f"!= expected {target_shape[1:]}"
                            )
                        total_rows += int(shard_t.shape[0])
                        raw_u8 = shard_t.view(torch.uint8).numpy()
                        out_f.write(memoryview(raw_u8))
                        bytes_written += int(raw_u8.nbytes)
                        del raw_u8, shard_t
                    out_f.flush()
                    os.fsync(out_f.fileno())
                if total_rows != target_shape[0] or bytes_written != expected_bytes:
                    raise RuntimeError(
                        f"PLE cache build mismatch for {cache_path}: rows={total_rows}/{target_shape[0]}, "
                        f"bytes={bytes_written}/{expected_bytes}"
                    )
                os.replace(tmp_path, cache_path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
            finally:
                if cur_handle is not None:
                    cur_handle.__exit__(None, None, None)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if not cache_path.is_file() or cache_path.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"PLE mmap cache {cache_path} missing or size mismatch "
            f"(expected {expected_bytes} bytes)"
        )

    storage = torch.UntypedStorage.from_file(str(cache_path), shared=False, nbytes=expected_bytes)
    mmap_t = torch.empty((0,), dtype=target_dtype).set_(storage, 0, target_shape)
    parent_mod._parameters[attr_name] = nn.Parameter(mmap_t, requires_grad=False)


def load_safetensors_into_qwen4_fsdp2(
    model: nn.Module,
    model_path: str | Path,
    *,
    ple_cache_path: str | Path | None = None,
    device: torch.device | str | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Stream safetensors directly into FSDP2 shards + read-only mmap PLE cache (<4 GB transient RAM).

    Supports both multi-shard ``model.safetensors.index.json`` (including Qwen4's 128 PLE shards
    ``*.ngram_embedding.shard_{0..127}.weight``) and single-file ``model.safetensors`` checkpoints.
    Handles PEFT 0.22 ``base_model.model.`` and ``.base_layer`` (including nested 3D
    ``ParamWrapper`` ``.base_layer.base_layer.``) parameter mapping dynamically.
    """
    from safetensors import safe_open

    model_dir = Path(model_path).expanduser().resolve()
    weight_map = _discover_checkpoint_weight_map(model_dir)

    dist_active = bool(dist.is_available() and dist.is_initialized())
    if rank is None:
        rank = dist.get_rank() if dist_active else int(os.environ.get("RANK", "0"))
    if world_size is None:
        world_size = dist.get_world_size() if dist_active else int(os.environ.get("WORLD_SIZE", "1"))

    if device is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        fallback_device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        fallback_device = torch.device(device)

    default_ple_cache = (
        Path(ple_cache_path).expanduser()
        if ple_cache_path is not None and str(ple_cache_path).strip()
        else (model_dir.parent / "ple-cache-bf16.bin")
    )

    # Index non-LoRA model parameters and buffers by canonical safetensor key.
    param_map: dict[str, tuple[nn.Module, str, str, nn.Parameter]] = {}
    ple_param_keys: list[str] = []
    for full_name, param in model.named_parameters():
        if "lora_" in full_name:
            continue
        canon = _canonical_safetensor_key(full_name)
        parent_mod, attr_name = _resolve_parent_module_and_attr(model, full_name)
        param_map[canon] = (parent_mod, attr_name, full_name, param)
        if is_ple_cpu_offload_param(full_name):
            ple_param_keys.append(canon)

    buffer_map: dict[str, tuple[nn.Module, str, str, torch.Tensor]] = {}
    for full_name, buf in model.named_buffers():
        if buf is None:
            continue
        canon = _canonical_safetensor_key(full_name)
        parent_mod, attr_name = _resolve_parent_module_and_attr(model, full_name)
        buffer_map[canon] = (parent_mod, attr_name, full_name, buf)

    # Group sharded PLE keys (`*.shard_{i}.weight`) by their canonical unsharded key.
    sharded_ple_groups: dict[str, list[tuple[int, str, str]]] = {}
    ple_handled_ckpt_keys: set[str] = set()
    for ckpt_key, shard_file in weight_map.items():
        m = _PLE_SHARD_KEY_RE.match(ckpt_key)
        if m is not None:
            base_key = f"{m.group(1)}.weight"
            shard_idx = int(m.group(2))
            if base_key in param_map and base_key in ple_param_keys:
                sharded_ple_groups.setdefault(base_key, []).append((shard_idx, ckpt_key, shard_file))
                ple_handled_ckpt_keys.add(ckpt_key)

    loaded_param_keys: set[str] = set()
    loaded_buffer_keys: set[str] = set()
    ple_loaded_keys: list[str] = []
    ple_cache_paths: dict[str, str] = {}

    # 1. Stream & mmap PLE table(s) first (zero-copy shared physical RAM across all ranks).
    for ple_idx, ple_canon in enumerate(ple_param_keys):
        parent_mod, attr_name, _, param = param_map[ple_canon]
        cache_p = (
            default_ple_cache
            if len(ple_param_keys) == 1
            else default_ple_cache.with_name(f"{default_ple_cache.stem}-{ple_idx}{default_ple_cache.suffix}")
        )
        if ple_canon in sharded_ple_groups:
            shards = sorted(sharded_ple_groups[ple_canon], key=lambda item: item[0])
            expected_indices = list(range(len(shards)))
            actual_indices = [item[0] for item in shards]
            if actual_indices != expected_indices:
                raise RuntimeError(
                    f"Non-contiguous PLE shards for {ple_canon!r}: got indices {actual_indices[:10]}..."
                )
            shard_entries = [(ck, sf) for _, ck, sf in shards]
        elif ple_canon in weight_map:
            shard_entries = [(ple_canon, weight_map[ple_canon])]
            ple_handled_ckpt_keys.add(ple_canon)
        else:
            continue

        _stream_and_mmap_ple_table(
            shard_entries=shard_entries,
            parent_mod=parent_mod,
            attr_name=attr_name,
            target_param=param,
            cache_path=cache_p,
            rank=rank,
        )
        loaded_param_keys.add(ple_canon)
        ple_loaded_keys.append(ple_canon)
        ple_cache_paths[ple_canon] = str(cache_p)

    # 2. Stream all non-PLE shard files one at a time directly into FSDP2 DTensor shards.
    keys_by_file: dict[str, list[str]] = {}
    for ckpt_key, shard_file in weight_map.items():
        if ckpt_key in ple_handled_ckpt_keys:
            continue
        keys_by_file.setdefault(shard_file, []).append(ckpt_key)

    unexpected_keys: list[str] = []
    for shard_file in sorted(keys_by_file):
        with safe_open(shard_file, framework="pt", device="cpu") as sf:
            for ckpt_key in keys_by_file[shard_file]:
                if ckpt_key in param_map:
                    parent_mod, attr_name, _, param = param_map[ckpt_key]
                    full_t = sf.get_tensor(ckpt_key)
                    _copy_full_tensor_into_target(
                        param,
                        full_t,
                        parent_mod,
                        attr_name,
                        is_buffer=False,
                        fallback_device=fallback_device,
                    )
                    del full_t
                    loaded_param_keys.add(ckpt_key)
                elif ckpt_key in buffer_map:
                    parent_mod, attr_name, _, buf = buffer_map[ckpt_key]
                    full_t = sf.get_tensor(ckpt_key)
                    _copy_full_tensor_into_target(
                        buf,
                        full_t,
                        parent_mod,
                        attr_name,
                        is_buffer=True,
                        fallback_device=fallback_device,
                    )
                    del full_t
                    loaded_buffer_keys.add(ckpt_key)
                else:
                    unexpected_keys.append(ckpt_key)

    # Handle tied lm_head.weight if absent from safetensors and embed_tokens was loaded.
    if "lm_head.weight" in param_map and "lm_head.weight" not in loaded_param_keys:
        embed_candidates = [k for k in loaded_param_keys if k.endswith("embed_tokens.weight")]
        if embed_candidates:
            lm_parent, lm_attr, _, lm_param = param_map["lm_head.weight"]
            emb_parent, emb_attr, _, _ = param_map[embed_candidates[0]]
            emb_param = emb_parent._parameters[emb_attr]
            if emb_param is not None and tuple(emb_param.shape) == tuple(lm_param.shape):
                if _is_dtensor(lm_param) and _is_dtensor(emb_param):
                    with torch.no_grad():
                        lm_param._local_tensor.copy_(emb_param._local_tensor.to(dtype=lm_param._local_tensor.dtype))
                elif not _is_dtensor(lm_param) and not _is_dtensor(emb_param):
                    _copy_full_tensor_into_target(
                        lm_param,
                        emb_param.detach().cpu(),
                        lm_parent,
                        lm_attr,
                        fallback_device=fallback_device,
                    )
                loaded_param_keys.add("lm_head.weight")

    missing_param_keys = sorted(set(param_map.keys()) - loaded_param_keys)
    return {
        "model_dir": str(model_dir),
        "num_shard_files": len(set(weight_map.values())),
        "loaded_param_count": len(loaded_param_keys),
        "loaded_buffer_count": len(loaded_buffer_keys),
        "loaded_buffer_keys": sorted(loaded_buffer_keys),
        "ple_loaded_keys": ple_loaded_keys,
        "ple_cache_paths": ple_cache_paths,
        "missing_param_keys": missing_param_keys,
        "unexpected_keys_count": len(unexpected_keys),
        "unexpected_keys_preview": unexpected_keys[:10],
    }


def load_lora_adapter_into_fsdp2(
    peft_model: nn.Module,
    adapter_path: str | Path,
    *,
    adapter_name: str = "policy",
) -> int:
    """Load flat vLLM/PEFT ``adapter_model.safetensors`` directly into FSDP2-sharded LoRA DTensors."""
    from peft.utils.save_and_load import load_peft_weights

    weights = load_peft_weights(str(adapter_path), device="cpu")
    if not weights:
        raise ValueError(f"Empty LoRA weights at {adapter_path}")

    adapter_token = f".{adapter_name}."
    lora_params = [
        (n, p)
        for n, p in peft_model.named_parameters()
        if "lora_" in n and (adapter_token in n)
    ]
    if not lora_params:
        lora_params = [(n, p) for n, p in peft_model.named_parameters() if "lora_" in n]
    if not lora_params:
        raise ValueError(f"No LoRA parameters found on model for adapter_name={adapter_name!r}")

    loaded = 0
    missing: list[str] = []
    for pname, param in lora_params:
        flat_key = pname.replace(adapter_token, ".") if adapter_token in pname else pname
        candidates = [flat_key]
        if flat_key.startswith("base_model.model."):
            candidates.append(flat_key[len("base_model.model.") :])
        else:
            candidates.append(f"base_model.model.{flat_key}")
        # Also handle PEFT checkpoint keys that omit/include adapter_name.
        candidates.append(pname)

        matched_tensor: torch.Tensor | None = None
        for cand in candidates:
            if cand in weights:
                matched_tensor = weights[cand]
                break
        if matched_tensor is None:
            missing.append(flat_key)
            continue

        parent_mod, attr_name = _resolve_parent_module_and_attr(peft_model, pname)
        _copy_full_tensor_into_target(param, matched_tensor, parent_mod, attr_name)
        loaded += 1

    if loaded == 0 or missing:
        preview = ", ".join(missing[:8])
        raise RuntimeError(
            f"Incomplete LoRA adapter load for adapter={adapter_name!r} from {adapter_path}: "
            f"loaded={loaded}, missing={len(missing)} ({preview})"
        )
    return loaded


def load_qwen4_fsdp2_model(
    model_path: str | Path,
    *,
    lora_profile: str = "all_linear_moe",
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.0,
    adapter_name: str = "policy",
    include_deltanet_in_proj: bool = False,
    init_adapter: str = "",
    ref_adapter: str = "",
    mp_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
    experts_implementation: str = "auto",
    reshard_after_forward: bool = True,
    enable_grad_ckpt: bool = True,
    ple_cache_path: str | Path | None = None,
    host_ram_gb: float = 256.0,
    local_files_only: bool = True,
    device: torch.device | str | None = None,
    mesh: Any = None,
) -> nn.Module:
    """Zero-CPU-OOM FSDP2 + PLE-mmap loader for ``Qwen/Qwen4-35B-A3B`` on 4x A100-80GB (256 GB host RAM).

    Pipeline:
      1. Build model skeleton on ``torch.device("meta")`` in ``mp_dtype`` via ``from_config`` (0 RAM).
      2. Discover ``(target_modules, target_parameters)`` via :func:`split_qwen4_lora_targets` and
         wrap with PEFT 0.22 ``LoraConfig`` (including 3D ``mlp.experts.{gate_up_proj,down_proj}``
         and optional ``ref_frozen`` adapter for RL KL).
      3. Apply :func:`apply_qwen4_fsdp2` on meta tensors (ignoring ONLY ``ngram_embedding.weight``).
      4. Materialize sharded GPU params via ``to_empty(device)`` (18.2 GB/GPU) and initialize LoRA A/B.
      5. Stream safetensors directly into FSDP2 shards via :func:`load_safetensors_into_qwen4_fsdp2`
         (41 GB PLE read-only mmap shared across all ranks + <4 GB transient shard buffer),
         recompute non-persistent buffers, and load optional ``init_adapter`` / ``ref_adapter``.
      6. Verify 0 remaining ``meta`` tensors, PLE table on CPU & frozen, and ``summarize_trainable_params(strict=True)``.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForImageTextToText

    dist_active = bool(dist.is_available() and dist.is_initialized())
    rank = dist.get_rank() if dist_active else int(os.environ.get("RANK", "0"))
    world_size = dist.get_world_size() if dist_active else int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    )

    # 1. Load config & build zero-RAM meta skeleton in mp_dtype.
    cfg = AutoConfig.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    resolved_experts_impl = experts_implementation
    if resolved_experts_impl == "auto":
        if (
            target_device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(target_device) >= (8, 0)
            and (hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm"))
        ):
            resolved_experts_impl = "grouped_mm"
        else:
            resolved_experts_impl = "eager"

    prev_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(mp_dtype)
        with torch.device("meta"):
            from_cfg_kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "attn_implementation": attn_implementation,
                "dtype": mp_dtype,
            }
            if resolved_experts_impl and resolved_experts_impl != "eager":
                from_cfg_kwargs["experts_implementation"] = resolved_experts_impl
            try:
                base = AutoModelForImageTextToText.from_config(cfg, **from_cfg_kwargs)
            except TypeError:
                from_cfg_kwargs.pop("experts_implementation", None)
                try:
                    base = AutoModelForImageTextToText.from_config(cfg, **from_cfg_kwargs)
                except TypeError:
                    from_cfg_kwargs.pop("dtype", None)
                    base = AutoModelForImageTextToText.from_config(cfg, **from_cfg_kwargs)
    finally:
        torch.set_default_dtype(prev_default_dtype)

    if getattr(base, "config", None) is not None and hasattr(base.config, "use_cache"):
        base.config.use_cache = False

    # 2. Discover fail-closed (target_modules, target_parameters) & wrap PEFT on meta device.
    target_mods, target_params = split_qwen4_lora_targets(
        base,
        profile=lora_profile,
        include_deltanet_in_proj=include_deltanet_in_proj,
    )
    lora_kwargs: dict[str, Any] = {
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": target_mods,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if target_params:
        lora_kwargs["target_parameters"] = target_params
    lora_cfg = LoraConfig(**lora_kwargs)
    peft_model = get_peft_model(base, lora_cfg, adapter_name=adapter_name)

    same_as_ref = (
        bool(init_adapter)
        and bool(ref_adapter)
        and Path(init_adapter).resolve() == Path(ref_adapter).resolve()
    )
    has_ref_frozen = False
    deferred_ref_adapter = ""
    if bool(ref_adapter) and not same_as_ref:
        try:
            peft_model.add_adapter("ref_frozen", lora_cfg)
            has_ref_frozen = True
        except ValueError as exc:
            if "target_parameters" in str(exc):
                # PEFT currently limits a model to one active adapter config with target_parameters;
                # caller (rl_learner Pass 0) can swap ref_adapter weights cleanly before training.
                deferred_ref_adapter = str(ref_adapter)
            else:
                raise

    if hasattr(peft_model, "set_adapter"):
        peft_model.set_adapter(adapter_name)

    # Strictly freeze everything except policy LoRA weights BEFORE FSDP2 wrapping.
    adapter_marker = f".{adapter_name}."
    has_named = any(adapter_marker in n for n, _ in peft_model.named_parameters() if "lora_" in n)
    for name, param in peft_model.named_parameters():
        is_policy_lora = ("lora_" in name) and (adapter_marker in name if has_named else True)
        param.requires_grad_(is_policy_lora)

    # 3. Apply FSDP2 per decoder layer on meta tensors (ignoring ONLY ngram_embedding.weight).
    peft_model = apply_qwen4_fsdp2(
        peft_model,
        mp_dtype=mp_dtype,
        reshard_after_forward=reshard_after_forward,
        enable_grad_ckpt=enable_grad_ckpt,
        mesh=mesh,
    )

    # 4. Materialize sharded non-PLE parameters & buffers onto target_device, re-init LoRA A/B.
    _materialize_non_ple_to_empty(peft_model, target_device)
    _init_lora_parameters_post_empty(peft_model)

    # 5. Stream base safetensors directly into FSDP2 shards + zero-copy mmap PLE table.
    load_report = load_safetensors_into_qwen4_fsdp2(
        peft_model,
        model_path,
        ple_cache_path=ple_cache_path,
        device=target_device,
        rank=rank,
        world_size=world_size,
    )
    loaded_buf_set = set(load_report.get("loaded_buffer_keys") or [])
    base_inner = getattr(getattr(peft_model, "base_model", None), "model", base)
    recomputed_buffers = _recompute_unloaded_buffers(
        base_inner, cfg, target_device, loaded_buffer_keys=loaded_buf_set
    )
    load_report["recomputed_buffers"] = recomputed_buffers

    if init_adapter:
        load_report["init_adapter_tensors"] = load_lora_adapter_into_fsdp2(
            peft_model, init_adapter, adapter_name=adapter_name
        )
    if has_ref_frozen and ref_adapter:
        load_report["ref_adapter_tensors"] = load_lora_adapter_into_fsdp2(
            peft_model, ref_adapter, adapter_name="ref_frozen"
        )

    # 6. Strict post-load invariants: 0 meta tensors, PLE on CPU & frozen, safe trainable params.
    meta_params = [
        n
        for n, p in peft_model.named_parameters()
        if str(getattr(getattr(p, "_local_tensor", p).device, "type", "")).lower() == "meta"
    ]
    meta_buffers = [
        n
        for n, b in peft_model.named_buffers()
        if b is not None and str(getattr(b.device, "type", "")).lower() == "meta"
    ]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"Remaining meta tensors after load_qwen4_fsdp2_model: "
            f"params={meta_params[:8]} (total {len(meta_params)}), "
            f"buffers={meta_buffers[:8]} (total {len(meta_buffers)})"
        )

    ple_report = verify_ple_cpu_offload(
        peft_model,
        host_ram_gb=host_ram_gb,
        world_size=world_size,
        strict=True,
        shared_mmap=True,
    )
    param_summary = summarize_trainable_params(peft_model, strict=True)

    setattr(peft_model, "_qwen4_ple_report", ple_report)
    setattr(peft_model, "_qwen4_param_summary", param_summary)
    setattr(peft_model, "_qwen4_lora_target_modules", target_mods)
    setattr(peft_model, "_qwen4_lora_target_parameters", target_params)
    setattr(peft_model, "_qwen4_load_report", load_report)
    setattr(peft_model, "_qwen4_deferred_ref_adapter", deferred_ref_adapter)
    return peft_model


def _unwrap_tensor_to_cpu(tensor: Any) -> torch.Tensor:
    """Materialize a full CPU contiguous tensor from either a regular Tensor or FSDP2 DTensor."""
    if hasattr(tensor, "full_tensor") and callable(tensor.full_tensor):
        tensor = tensor.full_tensor()
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor after DTensor unwrap, got {type(tensor).__name__}")
    return tensor.detach().cpu().contiguous()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(_json_safe(x) for x in obj)
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return obj


def _extract_raw_lora_state_dict(peft_model: Any, adapter_name: str) -> dict[str, Any]:
    """Extract LoRA adapter tensors (keeping any DTensor intact for collective unwrapping)."""
    peft_cfg_map = getattr(peft_model, "peft_config", None)
    if isinstance(peft_cfg_map, dict) and adapter_name in peft_cfg_map:
        try:
            from peft import get_peft_model_state_dict

            sd = get_peft_model_state_dict(peft_model, adapter_name=adapter_name)
            if sd:
                return dict(sd)
        except Exception:
            pass

    # Fallback: scan named_parameters() directly for LoRA tensors (handles mocks & custom wrappers).
    raw: dict[str, Any] = {}
    adapter_token = f".{adapter_name}."
    all_lora = [(n, p) for n, p in peft_model.named_parameters() if "lora_" in n]
    matched = [(n, p) for n, p in all_lora if adapter_token in n]
    chosen = matched if matched else all_lora
    for name, param in chosen:
        flat_key = name.replace(adapter_token, ".") if adapter_token in name else name
        raw[flat_key] = param
    return raw


def _canonicalize_adapter_config(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    tp = cfg_dict.get("target_parameters")
    if isinstance(tp, list) and len(tp) > 1:
        def _param_rank(item: Any) -> tuple[int, int]:
            s = str(item).lower()
            if s.endswith("gate_up_proj"):
                return (0, 0)
            if s.endswith("down_proj"):
                return (1, 0)
            return (2, 0)

        cfg_dict = dict(cfg_dict)
        cfg_dict["target_parameters"] = sorted(tp, key=_param_rank)
    return cfg_dict


def _build_adapter_config_dict(
    peft_model: Any,
    adapter_name: str,
    adapter_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if adapter_config is not None:
        return _canonicalize_adapter_config(_json_safe(dict(adapter_config)))
    peft_cfg_map = getattr(peft_model, "peft_config", None)
    if isinstance(peft_cfg_map, dict) and adapter_name in peft_cfg_map:
        cfg_obj = peft_cfg_map[adapter_name]
        if hasattr(cfg_obj, "to_dict") and callable(cfg_obj.to_dict):
            return _canonicalize_adapter_config(_json_safe(cfg_obj.to_dict()))
        if isinstance(cfg_obj, dict):
            return _canonicalize_adapter_config(_json_safe(cfg_obj))
    return {
        "peft_type": "LORA",
        "auto_mapping": None,
        "bias": "none",
        "inference_mode": True,
        "task_type": "CAUSAL_LM",
    }


def _state_dict_sha256(cpu_sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(cpu_sd):
        t = cpu_sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_fsdp2_lora_adapter(
    peft_model: Any,
    out_dir: Path | str,
    *,
    adapter_name: str = "policy",
    rank: int = 0,
    adapter_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract FSDP2/DTensor LoRA weights collectively and write atomic vLLM-ready files on rank 0.

    All ranks participate in `.full_tensor()` unwrapping in identical sorted key order so
    FSDP2 all-gathers never deadlock. Only ``rank == 0`` writes atomic
    ``adapter_model.safetensors`` and ``adapter_config.json`` suitable for 0-second
    hot-swap via ``vLLM --enable-lora``.
    """
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    raw_sd = _extract_raw_lora_state_dict(peft_model, adapter_name=adapter_name)
    if not raw_sd:
        raise ValueError(f"No LoRA tensors found for adapter_name={adapter_name!r}")

    cpu_sd: dict[str, torch.Tensor] = {}
    for key in sorted(raw_sd):
        cpu_sd[key] = _unwrap_tensor_to_cpu(raw_sd[key])

    digest = _state_dict_sha256(cpu_sd)
    weights_path = out_path / "adapter_model.safetensors"
    config_path = out_path / "adapter_config.json"

    if rank == 0:
        out_path.mkdir(parents=True, exist_ok=True)
        tmp_weights = out_path / ".adapter_model.safetensors.tmp"
        save_file(cpu_sd, str(tmp_weights))
        os.replace(tmp_weights, weights_path)

        cfg_dict = _build_adapter_config_dict(peft_model, adapter_name, adapter_config=adapter_config)
        tmp_cfg = out_path / ".adapter_config.json.tmp"
        tmp_cfg.write_text(json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_cfg, config_path)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    return {
        "out_dir": str(out_path),
        "weights_path": str(weights_path),
        "config_path": str(config_path),
        "adapter_name": adapter_name,
        "num_tensors": len(cpu_sd),
        "sha256": digest,
        "written_by_rank": (rank == 0),
    }


def save_fsdp2_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: Path | str,
    *,
    rank: int = 0,
) -> None:
    """Persist AdamW state atomically on CPU (supporting both FSDP2 DTensor and single-rank states)."""
    out_path = Path(path)
    if dist.is_available() and dist.is_initialized():
        try:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_optimizer_state_dict,
            )

            full_opt_sd = get_optimizer_state_dict(
                model,
                optimizer,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
        except Exception:
            full_opt_sd = _cpu_unwrap_optimizer_state_dict(optimizer.state_dict())
    else:
        full_opt_sd = _cpu_unwrap_optimizer_state_dict(optimizer.state_dict())

    if rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.parent / f".{out_path.name}.tmp"
        torch.save(full_opt_sd, str(tmp))
        os.replace(tmp, out_path)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def load_fsdp2_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: Path | str,
    *,
    device: torch.device,
    lr: float,
    weight_decay: float,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.98,
) -> bool:
    """Reload persistent AdamW state across RL waves / SFT resumes while honoring current hyperparams."""
    opt_path = Path(path) if path else None
    if opt_path is None or not opt_path.is_file():
        return False

    state = torch.load(str(opt_path), map_location="cpu", weights_only=True)
    if dist.is_available() and dist.is_initialized():
        try:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                set_optimizer_state_dict,
            )

            set_optimizer_state_dict(
                model,
                optimizer,
                optim_state_dict=state,
                options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
            )
        except Exception:
            optimizer.load_state_dict(state)
    else:
        optimizer.load_state_dict(state)
        for st in optimizer.state.values():
            for k, v in list(st.items()):
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)

    for grp in optimizer.param_groups:
        grp["lr"] = float(lr)
        grp["weight_decay"] = float(weight_decay)
        grp["betas"] = (float(adam_beta1), float(adam_beta2))
    return True


def _cpu_unwrap_optimizer_state_dict(sd: dict[str, Any]) -> dict[str, Any]:
    cpu_state: dict[Any, Any] = {}
    for k, st in sd.get("state", {}).items():
        if isinstance(st, dict):
            cpu_state[k] = {
                sk: (_unwrap_tensor_to_cpu(sv) if (isinstance(sv, torch.Tensor) or hasattr(sv, "full_tensor")) else sv)
                for sk, sv in st.items()
            }
        else:
            cpu_state[k] = st
    return {"state": cpu_state, "param_groups": sd.get("param_groups", [])}


def compute_sequence_policy_entropy(
    logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    chunk_size: int = 128,
) -> tuple[float, int]:
    """Compute numerically stable FP32 chunked token entropy ``H = -sum(p * log p)`` in nats.

    Avoids materializing a full ``[B * T, V]`` FP32 tensor in HBM for large vocabularies
    (e.g. Qwen4's ~248K vocab).

    Args:
        logits: Tensor of shape ``[T, V]`` or ``[B, T, V]``.
        mask: Optional boolean/numeric mask of shape ``[T]`` or ``[B, T]`` selecting
            supervised/response positions.
        chunk_size: Number of token positions processed per FP32 chunk.

    Returns:
        ``(mean_entropy_nats, num_valid_tokens)``. Returns ``(0.0, 0)`` if no tokens are valid.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if logits.ndim == 2:
        flat_logits = logits
        expected_mask_shape = (int(logits.shape[0]),)
    elif logits.ndim == 3:
        bsz, seq_len, vocab = logits.shape
        flat_logits = logits.reshape(bsz * seq_len, vocab)
        expected_mask_shape = (int(bsz), int(seq_len))
    else:
        raise ValueError(f"Expected 2D [T, V] or 3D [B, T, V] logits, got shape {tuple(logits.shape)}")

    if mask is not None:
        if tuple(mask.shape) != expected_mask_shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} does not match logits leading shape {expected_mask_shape}"
            )
        valid_idx = mask.reshape(-1).bool().nonzero(as_tuple=False).squeeze(-1)
    else:
        valid_idx = torch.arange(flat_logits.shape[0], device=flat_logits.device)

    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return 0.0, 0

    entropy_sum = 0.0
    with torch.no_grad():
        for start in range(0, n_valid, chunk_size):
            idx_chunk = valid_idx[start : start + chunk_size]
            c = flat_logits.index_select(0, idx_chunk).float()
            log_p = F.log_softmax(c, dim=-1)
            p = torch.exp(log_p)
            # Safe 0 * (-inf) -> 0 handling for masked / -inf logits.
            terms = torch.where(p > 0.0, p * log_p, torch.zeros_like(log_p))
            h_tok = torch.clamp(-terms.sum(dim=-1), min=0.0)
            entropy_sum += float(h_tok.sum().item())

    return entropy_sum / float(n_valid), n_valid


def gather_response_logprobs(
    logits: torch.Tensor,
    full_input_ids: torch.Tensor,
    prompt_len: int,
    response_len: int,
) -> torch.Tensor:
    """Extract exact FP32 per-token log-probabilities for ``response_len`` tokens starting at ``prompt_len``.

    Supports both full-sequence logits ``[1, P + R, V]`` and ``logits_to_keep = R + 1``
    sliced logits ``[1, R + 1, V]``.
    """
    if response_len <= 0:
        return torch.empty((0,), dtype=torch.float32, device=logits.device)
    if prompt_len < 1:
        raise ValueError(f"prompt_len must be >= 1, got {prompt_len}")

    seq_logits = int(logits.shape[1])
    total_len = int(full_input_ids.shape[1])
    if seq_logits == response_len + 1:
        resp_logits = logits[0, :response_len, :].float()
    elif seq_logits == total_len:
        resp_logits = logits[0, prompt_len - 1 : prompt_len - 1 + response_len, :].float()
    else:
        raise ValueError(
            f"Unexpected logits seq dim {seq_logits} (expected {response_len + 1} for sliced or {total_len} for full)"
        )
    target_ids = full_input_ids[0, prompt_len : prompt_len + response_len].long()
    log_probs = F.log_softmax(resp_logits, dim=-1)
    return log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)


def build_exact_token_turn_tensors(
    processor: Any,
    prompt_token_ids: Sequence[int],
    output_token_ids: Sequence[int],
    image_paths: Sequence[str],
    device: torch.device | str,
    *,
    image_cache: dict[str, Any] | None = None,
    max_seq_len: int = 32768,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Build exact verbatim token-ID + multimodal tensors WITHOUT re-tokenizing text strings.

    CRITICAL Stage 7B invariant:
      Constructs ``input_ids = cat([prompt_token_ids, output_token_ids])`` verbatim so
      prompt/response `<think>` boundaries NEVER shift (eliminating the Stage 7A `0.4961`
      re-tokenization drift). When ``image_paths`` is non-empty, invokes ONLY
      ``processor.image_processor(images=..., return_tensors="pt")`` to produce
      ``pixel_values`` and ``image_grid_thw`` (never calling text tokenization).

    Returns:
        ``(model_inputs, prompt_len, response_len)`` with all tensors on ``device``.
    """
    p_ids = [int(x) for x in prompt_token_ids]
    r_ids = [int(x) for x in output_token_ids]
    prompt_len = len(p_ids)
    response_len = len(r_ids)

    if prompt_len < 1:
        raise ValueError("prompt_token_ids must be non-empty.")
    if prompt_len + response_len > max_seq_len:
        raise ValueError(
            f"Exact token turn exceeds max_seq_len={max_seq_len} "
            f"(prompt={prompt_len}, response={response_len}, total={prompt_len + response_len})."
        )

    dev = torch.device(device)
    prompt_t = torch.tensor([p_ids], dtype=torch.long)
    resp_t = torch.tensor([r_ids], dtype=torch.long) if response_len > 0 else torch.empty((1, 0), dtype=torch.long)
    full_ids = torch.cat([prompt_t, resp_t], dim=1)
    full_mask = torch.ones_like(full_ids)

    model_inputs: dict[str, torch.Tensor] = {
        "input_ids": full_ids.to(dev),
        "attention_mask": full_mask.to(dev),
    }

    if image_paths:
        image_processor = getattr(processor, "image_processor", None)
        if image_processor is None or not callable(image_processor):
            raise AttributeError(
                "processor must expose a callable `.image_processor` when image_paths is non-empty "
                "(never fall back to text re-tokenization)."
            )

        from PIL import Image

        pil_images: list[Any] = []
        opened_to_close: list[Any] = []
        try:
            for p_str in image_paths:
                key = str(p_str)
                if image_cache is not None and key in image_cache:
                    pil_images.append(image_cache[key])
                else:
                    with Image.open(key) as im:
                        rgb = im.convert("RGB")
                    if image_cache is not None:
                        image_cache[key] = rgb
                    else:
                        opened_to_close.append(rgb)
                    pil_images.append(rgb)

            vis_enc = image_processor(images=pil_images, return_tensors="pt")
        finally:
            for im in opened_to_close:
                im.close()

        for k, v in vis_enc.items():
            if k in {"input_ids", "attention_mask"}:
                continue
            if isinstance(v, torch.Tensor):
                if k in {"mm_token_type_ids", "token_type_ids"} and v.ndim == 2 and int(v.shape[1]) == prompt_len:
                    pad_zeros = torch.zeros((v.shape[0], response_len), dtype=v.dtype)
                    v = torch.cat([v, pad_zeros], dim=1)
                model_inputs[k] = v.to(dev)

        if "mm_token_type_ids" not in model_inputs:
            img_tok_id = getattr(processor, "image_token_id", None)
            if not isinstance(img_tok_id, int) or img_tok_id < 0:
                img_tok_id = 248056  # Canonical Qwen4 <|image_pad|> token ID (never calls processor.tokenizer)
            if bool((full_ids == img_tok_id).any().item()):
                mm_type_ids = (full_ids == img_tok_id).to(dtype=torch.long)
                vid_tok_id = getattr(processor, "video_token_id", None)
                if isinstance(vid_tok_id, int) and vid_tok_id >= 0:
                    mm_type_ids = torch.where(
                        full_ids == vid_tok_id,
                        torch.full_like(mm_type_ids, 2),
                        mm_type_ids,
                    )
                model_inputs["mm_token_type_ids"] = mm_type_ids.to(dev)

    return model_inputs, prompt_len, response_len


def set_fsdp2_grad_sync(model: nn.Module, requires_sync: bool) -> None:
    """Toggle FSDP2 gradient reduce-scatter sync for multi-turn gradient accumulation."""
    for mod in model.modules():
        fn = getattr(mod, "set_requires_gradient_sync", None)
        if callable(fn):
            try:
                fn(bool(requires_sync), recurse=False)
            except TypeError:
                fn(bool(requires_sync))


__all__ = [
    "FSDP2ApplyReport",
    "PLEOffloadReport",
    "apply_qwen4_fsdp2",
    "build_exact_token_turn_tensors",
    "compute_sequence_policy_entropy",
    "discover_decoder_layers",
    "gather_response_logprobs",
    "load_fsdp2_optimizer_state",
    "load_lora_adapter_into_fsdp2",
    "load_qwen4_fsdp2_model",
    "load_safetensors_into_qwen4_fsdp2",
    "save_fsdp2_lora_adapter",
    "save_fsdp2_optimizer_state",
    "set_fsdp2_grad_sync",
    "verify_ple_cpu_offload",
]
