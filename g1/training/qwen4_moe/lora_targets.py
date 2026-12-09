"""Fail-closed LoRA target discovery & parameter audit for Qwen4-35B-A3B Sparse MoE.

Implements the two validated Stage 7B/7C MoE LoRA profiles following Thinking Machines
*LoRA Without Regret*:
  - ``"shared_backbone"``: Attention (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``) +
    Gated DeltaNet (``out_proj``, optionally ``in_proj_*`` only after parity audit) +
    Shared Expert (``shared_expert.{gate_proj,up_proj,down_proj}``).
  - ``"all_linear_moe"``: ``"shared_backbone"`` PLUS all 256 routed MoE experts
    (unfused ``experts.*.{gate_proj,up_proj,down_proj}`` or fused 3D
    ``gate_up_proj`` / ``down_proj`` discovered dynamically from ``named_modules()``).

Fail-closed safety invariants (``assert_safe_qwen4_lora_targets``):
  - Vision Encoder (``visual``, ``vision_tower``, ``vision_model``, ``merger``,
    ``multi_modal_projector``) is ALWAYS frozen and rejected.
  - MoE Router Gate (``*.mlp.gate``, ``*.router``, ``*.block_sparse_moe.gate``,
    ``*.shared_expert_gate``) is ALWAYS frozen and rejected — carefully distinguishing
    router ``gate`` from FFN ``gate_proj`` / ``gate_up_proj``.
  - ``lm_head``, ``embed_tokens``, ``engram``, ``ple``, ``mtp`` head, and all norm
    layers are ALWAYS frozen and rejected.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch.nn as nn

VALID_LORA_PROFILES: frozenset[str] = frozenset({"shared_backbone", "all_linear_moe"})

ATTENTION_PROJECTIONS: frozenset[str] = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
DELTANET_OUT_PROJECTIONS: frozenset[str] = frozenset({"out_proj"})
MLP_FFN_PROJECTIONS: frozenset[str] = frozenset({"gate_proj", "up_proj", "down_proj", "gate_up_proj"})
FUSED_EXPERT_PROJECTIONS: frozenset[str] = frozenset({"gate_up_proj", "down_proj"})
FUSED_EXPERT_PROJECTION_ORDER: tuple[str, ...] = ("gate_up_proj", "down_proj")

PARAM_CATEGORIES: tuple[str, ...] = (
    "attention",
    "deltanet",
    "shared_expert",
    "routed_experts",
    "router_gate",
    "vision",
    "ple_engram",
    "other",
)

_VISION_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "visual",
        "vision_tower",
        "vision_model",
        "vision_encoder",
        "merger",
        "multi_modal_projector",
        "mm_projector",
        "patch_embed",
    }
)
_ROUTER_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "gate",
        "router",
        "router_gate",
        "moe_gate",
        "shared_expert_gate",
    }
)
_HEAD_EMBED_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "lm_head",
        "embed_tokens",
        "wte",
        "word_embeddings",
        "tok_embeddings",
        "output_head",
    }
)
_NORM_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "norm",
        "ln_1",
        "ln_2",
        "ln_f",
        "final_norm",
    }
)
_PEFT_WRAPPER_SEGMENTS: frozenset[str] = frozenset(
    {
        "lora_a",
        "lora_b",
        "lora_embedding_a",
        "lora_embedding_b",
        "lora_magnitude_vector",
        "base_layer",
        "modules_to_save",
        "original_module",
    }
)
_PARAM_LEAF_NAMES: frozenset[str] = frozenset({"weight", "bias"})


def _canonical_module_segments(name: str, *, strip_param_leaf: bool = False) -> list[str]:
    """Split module or parameter name into lowercase segments, stripping PEFT wrappers."""
    segs = [s.strip().lower() for s in name.split(".") if s.strip()]
    if len(segs) >= 2 and segs[0] == "base_model" and segs[1] == "model":
        segs = segs[2:]
    out: list[str] = []
    for seg in segs:
        if seg in _PEFT_WRAPPER_SEGMENTS:
            break
        out.append(seg)
    if strip_param_leaf and out and out[-1] in _PARAM_LEAF_NAMES:
        out = out[:-1]
    return out


def _subtokens(segment: str) -> list[str]:
    return [tok for tok in segment.split("_") if tok]


def is_vision_module(name: str) -> bool:
    """Return True if ``name`` belongs to the vision encoder or multimodal projector."""
    segs = _canonical_module_segments(name)
    for seg in segs:
        if seg in _VISION_EXACT_SEGMENTS:
            return True
        if "visual" in seg or "vision" in seg or "multi_modal_projector" in seg or "mm_projector" in seg:
            return True
        if "merger" in _subtokens(seg):
            return True
    return False


def is_ple_engram_module(name: str) -> bool:
    """Return True if ``name`` belongs to a CPU-offloaded PLE / Engram table or layer."""
    segs = _canonical_module_segments(name)
    for seg in segs:
        if "engram" in seg or "per_layer_embedding" in seg:
            return True
        if "ple" in _subtokens(seg):
            return True
    return False


def is_ple_cpu_offload_param(name: str) -> bool:
    """Return True ONLY for the large CPU-offloaded PLE / Engram embedding table parameter(s).

    On real ``Qwen4MoeForConditionalGeneration``, Layer 2 has ``ple`` (``Qwen4MoeTextPLELayer``):
      - ``ple.ple_embedding.ngram_embedding.weight`` (41 GB table) MUST remain on CPU and in
        FSDP2 ``ignored_params`` (``Qwen4MoeTextNGramEmbedding.forward`` natively routes lookup
        indices to the embedding table's execution device and returns activations to CUDA).
      - Small ``ple.{key_proj,value_proj,norm_key,norm_query,norm_conv,conv1d}`` parameters
        MUST live on CUDA so there is zero CPU-vs-CUDA mismatch in ``Qwen4MoeTextPLELayer.forward``.
    Also matches legacy/mock ``engram.*`` and ``ple_table.*`` embedding tables.
    """
    if not is_ple_engram_module(name):
        return False
    segs = _canonical_module_segments(name, strip_param_leaf=True)
    if any(
        ("ngram_embedding" in seg) or ("ple_table" in seg) or ("per_layer_embedding" in seg)
        for seg in segs
    ):
        return True
    if any("engram" in seg for seg in segs):
        leaf = segs[-1] if segs else ""
        if any(tok in leaf for tok in ("proj", "norm", "conv")):
            return False
        return True
    return False


def is_mtp_module(name: str) -> bool:
    """Return True if ``name`` belongs to a Multi-Token Prediction (MTP) auxiliary head."""
    segs = _canonical_module_segments(name)
    for seg in segs:
        if seg == "mtp" or seg.startswith("mtp_") or "multi_token_prediction" in seg:
            return True
        if "mtp" in _subtokens(seg):
            return True
    return False


def is_lm_head_or_embed_module(name: str) -> bool:
    """Return True if ``name`` belongs to ``lm_head`` or token embeddings."""
    segs = _canonical_module_segments(name)
    for seg in segs:
        if seg in _HEAD_EMBED_EXACT_SEGMENTS or "lm_head" in seg or "embed_tokens" in seg:
            return True
    return False


def is_norm_module(name: str) -> bool:
    """Return True if ``name`` belongs to any normalization layer."""
    segs = _canonical_module_segments(name)
    for seg in segs:
        if seg in _NORM_EXACT_SEGMENTS or "norm" in seg:
            return True
    return False


def is_router_gate_module(name: str) -> bool:
    """Return True if ``name`` is a MoE router gate (never matching FFN ``gate_proj`` / ``gate_up_proj``)."""
    segs = _canonical_module_segments(name, strip_param_leaf=True)
    for seg in segs:
        if seg in _ROUTER_EXACT_SEGMENTS:
            return True
        if "router" in _subtokens(seg):
            return True
    return False


def assert_safe_qwen4_lora_targets(module_names: Sequence[str]) -> list[str]:
    """Fail-closed validator ensuring LoRA targets never touch forbidden Qwen4-35B-A3B modules.

    Rejects:
      - Empty lists or blank entries
      - Vision Encoder (``visual``, ``vision_tower``, ``vision_model``, ``merger``,
        ``multi_modal_projector``)
      - MoE Router Gate (``*.mlp.gate``, ``*.router``, ``*.block_sparse_moe.gate``,
        ``*.shared_expert_gate``), while permitting FFN ``gate_proj`` and ``gate_up_proj``
      - ``lm_head``, ``embed_tokens``, ``engram``, ``ple``, ``mtp`` head, and any norm layer
    """
    if not module_names:
        raise ValueError("LoRA target module list must not be empty.")

    validated: list[str] = []
    violations: list[str] = []

    for raw in module_names:
        if not isinstance(raw, str) or not raw.strip():
            violations.append(f"{raw!r} (invalid_empty_name)")
            continue
        name = raw.strip()
        reasons: list[str] = []
        if is_vision_module(name):
            reasons.append("vision_encoder")
        if is_router_gate_module(name):
            reasons.append("moe_router_gate")
        if is_lm_head_or_embed_module(name):
            reasons.append("lm_head_or_embed_tokens")
        if is_ple_engram_module(name):
            reasons.append("ple_engram")
        if is_mtp_module(name):
            reasons.append("mtp_head")
        if is_norm_module(name):
            reasons.append("norm_layer")
        if reasons:
            violations.append(f"{name} ({', '.join(reasons)})")
        else:
            validated.append(name)

    if violations:
        preview = "; ".join(violations[:12])
        extra = f" ... (+{len(violations) - 12} more)" if len(violations) > 12 else ""
        raise ValueError(
            f"Unsafe Qwen4-35B-A3B LoRA target(s) rejected by fail-closed safety guard: {preview}{extra}"
        )
    return validated


def _is_forbidden_any(name: str) -> bool:
    return (
        is_vision_module(name)
        or is_router_gate_module(name)
        or is_lm_head_or_embed_module(name)
        or is_ple_engram_module(name)
        or is_mtp_module(name)
        or is_norm_module(name)
    )


def _is_in_routed_experts(segs: list[str]) -> bool:
    return "experts" in segs and "shared_expert" not in segs and "shared_experts" not in segs


def _is_deltanet_in_proj(leaf: str) -> bool:
    return leaf == "in_proj" or leaf.startswith("in_proj_")


def _has_direct_weight_param(module: nn.Module) -> bool:
    for pname, param in module.named_parameters(recurse=False):
        if pname == "weight" and param.ndim >= 2:
            return True
    return False


def _collect_qwen4_lora_targets(
    model: nn.Module,
    profile: str = "all_linear_moe",
    *,
    include_deltanet_in_proj: bool = False,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Internal helper returning ``(module_targets, direct_3d_param_pairs)``.

    Each item in ``direct_3d_param_pairs`` is ``(container_name, param_name)`` ordered with
    ``gate_up_proj`` before ``down_proj`` per container to match PEFT 0.22 + vLLM
    ``FusedMoE3DWithLoRA`` / ``peft_helper.py``.
    """
    if profile not in VALID_LORA_PROFILES:
        raise ValueError(
            f"Unsupported Qwen4 LoRA profile={profile!r}; expected one of {sorted(VALID_LORA_PROFILES)}"
        )

    module_targets: list[str] = []
    seen_mods: set[str] = set()
    expert_containers: list[tuple[str, nn.Module]] = []
    matched_under_container: set[str] = set()

    def _add_mod(mod_name: str) -> None:
        if mod_name not in seen_mods:
            seen_mods.add(mod_name)
            module_targets.append(mod_name)

    for name, module in model.named_modules():
        if not name:
            continue
        if _is_forbidden_any(name):
            continue

        segs = _canonical_module_segments(name)
        if not segs:
            continue
        leaf = segs[-1]

        if leaf == "experts" and not ("shared_expert" in segs or "shared_experts" in segs):
            expert_containers.append((name, module))

        if _is_in_routed_experts(segs):
            if profile != "all_linear_moe":
                continue
            is_unfused_expert_linear = isinstance(module, nn.Linear) and leaf in MLP_FFN_PROJECTIONS
            is_fused_expert_submodule = (
                leaf in FUSED_EXPERT_PROJECTIONS
                and (isinstance(module, nn.Linear) or _has_direct_weight_param(module))
            )
            if is_unfused_expert_linear or is_fused_expert_submodule:
                _add_mod(name)
                # Track container prefix so direct-parameter fallback is skipped when submodules exist.
                parts = name.split(".")
                for i, part in enumerate(parts):
                    if part.lower() == "experts":
                        matched_under_container.add(".".join(parts[: i + 1]))
            continue

        # Non-routed text backbone projections (must be nn.Linear)
        if not isinstance(module, nn.Linear):
            continue

        if leaf in ATTENTION_PROJECTIONS:
            _add_mod(name)
        elif leaf in DELTANET_OUT_PROJECTIONS:
            _add_mod(name)
        elif include_deltanet_in_proj and _is_deltanet_in_proj(leaf):
            _add_mod(name)
        elif leaf in MLP_FFN_PROJECTIONS:
            # Matches shared_expert.{gate,up,down}_proj (and any dense layer FFN projections).
            _add_mod(name)

    direct_param_pairs: list[tuple[str, str]] = []
    # Support fused 3D MoE experts where `mlp.experts` owns direct 3D nn.Parameters
    # (`gate_up_proj`, `down_proj`) rather than child submodules.
    if profile == "all_linear_moe":
        order_rank = {name: idx for idx, name in enumerate(FUSED_EXPERT_PROJECTION_ORDER)}
        for container_name, container_mod in expert_containers:
            if container_name in matched_under_container:
                continue
            found_params: list[str] = []
            for pname, param in container_mod.named_parameters(recurse=False):
                if pname.lower() in FUSED_EXPERT_PROJECTIONS and param.ndim >= 2:
                    found_params.append(pname)
            # Canonical order: gate_up_proj FIRST, down_proj SECOND (matches PEFT 0.22 + vLLM peft_helper.py).
            found_params.sort(key=lambda p: (order_rank.get(p.lower(), len(order_rank)), p))
            for pname in found_params:
                direct_param_pairs.append((container_name, pname))

    return module_targets, direct_param_pairs


def split_qwen4_lora_targets(
    model: nn.Module,
    profile: str = "all_linear_moe",
    *,
    include_deltanet_in_proj: bool = False,
) -> tuple[list[str], list[str]]:
    """Discover PEFT 0.22 ``(target_modules, target_parameters)`` on a Qwen4-35B-A3B model.

    For real ``Qwen4MoeForConditionalGeneration`` (``Qwen4MoeTextExperts`` holding direct 3D
    ``nn.Parameter`` tensors ``gate_up_proj`` and ``down_proj``):
      - ``target_modules`` contains all safe ``nn.Linear`` submodules (QSA ``q/k/v/o_proj``,
        DeltaNet ``out_proj`` [+ optional ``in_proj_*``], ``shared_expert.{gate,up,down}_proj``).
      - ``target_parameters`` contains deduplicated suffix patterns in exact vLLM
        ``peft_helper.py`` / ``FusedMoE3DWithLoRA`` order:
        ``["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]``.

    For unfused per-expert ``nn.Linear`` or fused child-submodule experts, ``target_parameters``
    is ``[]`` and all expert targets appear in ``target_modules``.

    Both returned non-empty lists are fail-closed validated via
    :func:`assert_safe_qwen4_lora_targets`.
    """
    module_targets, direct_param_pairs = _collect_qwen4_lora_targets(
        model,
        profile=profile,
        include_deltanet_in_proj=include_deltanet_in_proj,
    )

    order_rank = {name: idx for idx, name in enumerate(FUSED_EXPERT_PROJECTION_ORDER)}
    by_suffix: dict[str, list[str]] = {}
    for container_name, pname in direct_param_pairs:
        parts = container_name.split(".")
        suffix = ".".join(parts[-2:]) if len(parts) >= 2 else container_name
        bucket = by_suffix.setdefault(suffix, [])
        if pname not in bucket:
            bucket.append(pname)

    target_parameters: list[str] = []
    for suffix, pnames in by_suffix.items():
        pnames.sort(key=lambda p: (order_rank.get(p.lower(), len(order_rank)), p))
        for pname in pnames:
            target_parameters.append(f"{suffix}.{pname}")

    if not module_targets and not target_parameters:
        raise ValueError(
            f"No eligible Qwen4-35B-A3B LoRA targets discovered for profile={profile!r}."
        )

    validated_modules = assert_safe_qwen4_lora_targets(module_targets) if module_targets else []
    validated_params = assert_safe_qwen4_lora_targets(target_parameters) if target_parameters else []
    return validated_modules, validated_params


def discover_qwen4_lora_targets(
    model: nn.Module,
    profile: str = "all_linear_moe",
    *,
    include_deltanet_in_proj: bool = False,
) -> list[str]:
    """Discover exact safe LoRA target module names on a Qwen4-35B-A3B model.

    Args:
        model: Qwen4-35B-A3B (or compatible MoE VLM) module tree.
        profile: ``"shared_backbone"`` or ``"all_linear_moe"``.
        include_deltanet_in_proj: Include Gated DeltaNet ``in_proj_*`` linear projections
            (disabled by default pending vLLM Punica parity verification).

    Returns:
        Deterministic, deduplicated list of exact module names verified by
        :func:`assert_safe_qwen4_lora_targets`.
    """
    module_targets, direct_param_pairs = _collect_qwen4_lora_targets(
        model,
        profile=profile,
        include_deltanet_in_proj=include_deltanet_in_proj,
    )

    targets: list[str] = list(module_targets)
    seen: set[str] = set(targets)
    for container_name, pname in direct_param_pairs:
        full_name = f"{container_name}.{pname}"
        if full_name not in seen:
            seen.add(full_name)
            targets.append(full_name)

    if not targets:
        raise ValueError(
            f"No eligible Qwen4-35B-A3B LoRA targets discovered for profile={profile!r}."
        )

    return assert_safe_qwen4_lora_targets(targets)


def classify_qwen4_param(param_name: str) -> str:
    """Classify a model or PEFT parameter into a canonical Qwen4-35B-A3B audit category."""
    if is_vision_module(param_name):
        return "vision"
    if is_ple_engram_module(param_name):
        return "ple_engram"
    if is_router_gate_module(param_name):
        return "router_gate"
    if is_mtp_module(param_name) or is_lm_head_or_embed_module(param_name) or is_norm_module(param_name):
        return "other"

    segs = _canonical_module_segments(param_name, strip_param_leaf=True)
    if not segs:
        return "other"
    leaf = segs[-1]

    if "shared_expert" in segs or "shared_experts" in segs:
        return "shared_expert"
    if "experts" in segs:
        return "routed_experts"
    if (
        any(s in {"linear_attn", "deltanet", "gated_deltanet"} for s in segs)
        or leaf in {"out_proj", "conv1d", "a_log", "dt_bias"}
        or _is_deltanet_in_proj(leaf)
    ):
        return "deltanet"
    if (
        any(s in {"self_attn", "attn", "qsa"} for s in segs)
        or leaf in ATTENTION_PROJECTIONS
    ):
        return "attention"
    return "other"


def summarize_trainable_params(model: nn.Module, *, strict: bool = False) -> dict[str, Any]:
    """Break down trainable vs. frozen parameter counts by Qwen4-35B-A3B component category.

    Explicitly checks ``router_gate_trainable == 0`` and ``vision_trainable == 0``
    (as well as ``ple_engram_trainable == 0``). When ``strict=True``, raises
    :class:`ValueError` if any forbidden component has trainable parameters.
    """
    by_category: dict[str, dict[str, int]] = {
        cat: {"trainable": 0, "frozen": 0, "total": 0}
        for cat in PARAM_CATEGORIES
    }
    total_params = 0
    trainable_params = 0

    for name, param in model.named_parameters():
        numel = int(param.numel())
        cat = classify_qwen4_param(name)
        entry = by_category[cat]
        entry["total"] += numel
        total_params += numel
        if param.requires_grad:
            entry["trainable"] += numel
            trainable_params += numel
        else:
            entry["frozen"] += numel

    frozen_params = total_params - trainable_params
    router_gate_trainable = by_category["router_gate"]["trainable"]
    vision_trainable = by_category["vision"]["trainable"]
    ple_engram_trainable = by_category["ple_engram"]["trainable"]
    safe = (router_gate_trainable == 0) and (vision_trainable == 0) and (ple_engram_trainable == 0)

    summary: dict[str, Any] = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_fraction": (trainable_params / total_params) if total_params > 0 else 0.0,
        "by_category": by_category,
        "router_gate_trainable": router_gate_trainable,
        "vision_trainable": vision_trainable,
        "ple_engram_trainable": ple_engram_trainable,
        "router_gate_frozen": router_gate_trainable == 0,
        "vision_frozen": vision_trainable == 0,
        "ple_engram_frozen": ple_engram_trainable == 0,
        "safe": safe,
    }

    if strict and not safe:
        raise ValueError(
            "Trainable parameter safety violation: "
            f"router_gate_trainable={router_gate_trainable}, "
            f"vision_trainable={vision_trainable}, "
            f"ple_engram_trainable={ple_engram_trainable}"
        )
    return summary


__all__ = [
    "ATTENTION_PROJECTIONS",
    "DELTANET_OUT_PROJECTIONS",
    "FUSED_EXPERT_PROJECTIONS",
    "FUSED_EXPERT_PROJECTION_ORDER",
    "MLP_FFN_PROJECTIONS",
    "PARAM_CATEGORIES",
    "VALID_LORA_PROFILES",
    "assert_safe_qwen4_lora_targets",
    "classify_qwen4_param",
    "discover_qwen4_lora_targets",
    "is_lm_head_or_embed_module",
    "is_mtp_module",
    "is_norm_module",
    "is_ple_cpu_offload_param",
    "is_ple_engram_module",
    "is_router_gate_module",
    "is_vision_module",
    "split_qwen4_lora_targets",
    "summarize_trainable_params",
]
