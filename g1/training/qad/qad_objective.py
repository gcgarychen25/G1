"""Stage 8 Mixed-Precision 4-Bit On-Policy QAD objective and `<think>` loop-collapse diagnostics.

Cleanly reuses the log-space zero-cancellation Top-K + Tail-Bucket distillation primitives
from ``g1.training.opd.objective`` (``pack_teacher_topk``, ``TopKTailJSDLoss``,
``ReverseKLLoss``, ``build_distill_loss``) without duplicating any log-space divergence math.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch

from g1.training.opd.objective import (
    DistillLoss,
    ReverseKLLoss,
    TeacherTopKTargets,
    TopKTailJSDLoss,
    TurnLossOutput,
    aggregate_episode_then_turn,
    build_distill_loss,
    pack_teacher_topk,
)

VALID_QAD_ARMS: frozenset[str] = frozenset({"ptq_eval", "static_qad", "on_policy_qad"})
VALID_QAD_LOSSES: frozenset[str] = frozenset({"reverse_kl", "jsd_0.5", "hybrid_rkl_jsd"})


@dataclass(frozen=True)
class QADConfig:
    """Configuration for Stage 8 PTQ / Static QAD / On-Policy QAD arms."""

    arm: str = "on_policy_qad"        # "ptq_eval" | "static_qad" | "on_policy_qad"
    distill_loss: str = "reverse_kl"  # "reverse_kl" | "jsd_0.5" | "hybrid_rkl_jsd"
    topk: int = 64
    tau: float = 1.0
    rkl_weight: float = 0.7           # Used for "hybrid_rkl_jsd": w * RKL + (1 - w) * JSD_0.5
    think_end_token_id: int = 248069  # Qwen "</think>" token

    def validate(self) -> None:
        if self.arm not in VALID_QAD_ARMS:
            raise ValueError(
                f"Unsupported QAD arm={self.arm!r}; expected one of {sorted(VALID_QAD_ARMS)}"
            )
        if self.distill_loss not in VALID_QAD_LOSSES:
            raise ValueError(
                f"Unsupported distill_loss={self.distill_loss!r}; expected one of {sorted(VALID_QAD_LOSSES)}"
            )
        if type(self.topk) is not int or self.topk < 1:
            raise ValueError(f"topk must be a positive integer, got {self.topk!r}")
        if type(self.tau) not in (int, float) or not math.isfinite(self.tau) or self.tau <= 0.0:
            raise ValueError(f"tau must be positive and finite, got {self.tau!r}")
        if (
            type(self.rkl_weight) not in (int, float)
            or not math.isfinite(self.rkl_weight)
            or not (0.0 <= float(self.rkl_weight) <= 1.0)
        ):
            raise ValueError(f"rkl_weight must lie in [0, 1], got {self.rkl_weight!r}")
        if type(self.think_end_token_id) is not int or self.think_end_token_id < 0:
            raise ValueError(
                f"think_end_token_id must be a non-negative integer, got {self.think_end_token_id!r}"
            )


class HybridRKLJSDLoss(DistillLoss):
    """Convex combination ``rkl_weight * ReverseKL + (1 - rkl_weight) * JSD_0.5``.

    Composes :class:`ReverseKLLoss` and :class:`TopKTailJSDLoss` directly from
    ``g1.training.opd.objective`` with zero duplicated log-space math.
    """

    def __init__(self, rkl_weight: float = 0.7) -> None:
        if (
            type(rkl_weight) not in (int, float)
            or not math.isfinite(rkl_weight)
            or not (0.0 <= float(rkl_weight) <= 1.0)
        ):
            raise ValueError(f"rkl_weight must lie in [0, 1], got {rkl_weight!r}")
        self.rkl_weight = float(rkl_weight)
        self._rkl = build_distill_loss("reverse_kl")
        self._jsd = build_distill_loss("jsd_0.5")

    def compute_turn_loss(
        self,
        student_logits: torch.Tensor,
        targets: TeacherTopKTargets,
    ) -> TurnLossOutput:
        rkl_out = self._rkl.compute_turn_loss(student_logits, targets)
        jsd_out = self._jsd.compute_turn_loss(student_logits, targets)
        combined = self.rkl_weight * rkl_out.loss + (1.0 - self.rkl_weight) * jsd_out.loss
        return TurnLossOutput(
            loss=combined,
            mean_jsd=float(combined.detach().item()),
            student_target_logprobs=rkl_out.student_target_logprobs,
            teacher_target_logprobs=rkl_out.teacher_target_logprobs,
            mean_other_prob_teacher=rkl_out.mean_other_prob_teacher,
            mean_other_prob_student=rkl_out.mean_other_prob_student,
            num_tokens=rkl_out.num_tokens,
        )


def build_qad_distill_loss(cfg: QADConfig) -> DistillLoss:
    """Build the configured Stage 8 QAD divergence objective."""
    cfg.validate()
    if cfg.distill_loss == "hybrid_rkl_jsd":
        return HybridRKLJSDLoss(rkl_weight=cfg.rkl_weight)
    return build_distill_loss(cfg.distill_loss)


def compute_qad_turn_loss(
    student_logits: torch.Tensor,
    teacher_targets: TeacherTopKTargets,
    cfg: QADConfig,
) -> TurnLossOutput:
    """Compute scalar per-turn QAD distillation loss for a fake-quantized student turn.

    Reuses ``g1.training.opd.objective`` (``ReverseKLLoss``, ``TopKTailJSDLoss``,
    ``build_distill_loss``) and enforces shape and temperature parity against ``cfg``.
    """
    cfg.validate()
    if student_logits.ndim != 2:
        raise ValueError(
            f"Expected 2D student_logits [L, V], got shape {tuple(student_logits.shape)}"
        )
    expected_len = int(teacher_targets.target_ids.shape[0])
    if int(student_logits.shape[0]) != expected_len:
        raise ValueError(
            f"student_logits length ({int(student_logits.shape[0])}) != "
            f"teacher_targets length ({expected_len})"
        )
    if not math.isclose(float(teacher_targets.tau), float(cfg.tau), rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(
            f"Temperature mismatch: teacher_targets.tau={teacher_targets.tau} != cfg.tau={cfg.tau}"
        )

    loss_fn = build_qad_distill_loss(cfg)
    return loss_fn.compute_turn_loss(student_logits, teacher_targets)


def compute_repetition_loop_metrics(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    think_end_token_id: int = 248069,
    ngram: int = 8,
    repeat_frac_threshold: float = 0.25,
    max_unclosed_think_tokens: int = 2048,
) -> dict[str, Any]:
    """Quantitatively detect 4-bit overthinking and `<think>` repetition-loop collapse.

    Args:
        token_ids: Generated response token IDs for one assistant turn.
        think_end_token_id: Token ID for ``</think>`` (Qwen default ``248069``).
        ngram: N-gram width for measuring repeated spans (default ``8``).
        repeat_frac_threshold: ``repeated_ngram_frac >= threshold`` flags loop collapse.
        max_unclosed_think_tokens: Unclosed ``<think>`` strictly longer than this flags collapse.

    Returns:
        Dictionary with keys:
          - ``total_tokens`` (int)
          - ``think_tokens`` (int): tokens preceding first ``</think>``, or ``total_tokens`` if unclosed
          - ``has_closed_think`` (bool)
          - ``unique_ngram_ratio`` (float): ``unique_ngrams / total_ngrams`` (``1.0`` if ``len < ngram``)
          - ``repeated_ngram_frac`` (float): ``1.0 - unique_ngram_ratio`` (``0.0`` if ``len < ngram``)
          - ``is_loop_collapse`` (bool)
    """
    if type(ngram) is not int or ngram < 1:
        raise ValueError(f"ngram must be a positive integer, got {ngram!r}")
    if type(think_end_token_id) is not int or think_end_token_id < 0:
        raise ValueError(
            f"think_end_token_id must be a non-negative integer, got {think_end_token_id!r}"
        )
    if (
        type(repeat_frac_threshold) not in (int, float)
        or not math.isfinite(repeat_frac_threshold)
        or not (0.0 < float(repeat_frac_threshold) <= 1.0)
    ):
        raise ValueError(
            f"repeat_frac_threshold must lie in (0, 1], got {repeat_frac_threshold!r}"
        )
    if type(max_unclosed_think_tokens) is not int or max_unclosed_think_tokens < 1:
        raise ValueError(
            f"max_unclosed_think_tokens must be a positive integer, got {max_unclosed_think_tokens!r}"
        )

    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim != 1:
            raise ValueError(f"Expected 1D token_ids tensor, got shape {tuple(token_ids.shape)}")
        tokens = [int(t) for t in token_ids.detach().cpu().tolist()]
    else:
        tokens = [int(t) for t in token_ids]

    total_tokens = len(tokens)
    if think_end_token_id in tokens:
        has_closed_think = True
        think_tokens = tokens.index(think_end_token_id)
    else:
        has_closed_think = False
        think_tokens = total_tokens

    if total_tokens < ngram:
        unique_ngram_ratio = 1.0
        repeated_ngram_frac = 0.0
    else:
        num_ngrams = total_tokens - ngram + 1
        seen = {tuple(tokens[i : i + ngram]) for i in range(num_ngrams)}
        unique_ngram_ratio = float(len(seen)) / float(num_ngrams)
        repeated_ngram_frac = float(num_ngrams - len(seen)) / float(num_ngrams)

    is_loop_collapse = bool(
        (repeated_ngram_frac >= float(repeat_frac_threshold))
        or ((not has_closed_think) and (think_tokens > max_unclosed_think_tokens))
    )

    return {
        "total_tokens": total_tokens,
        "think_tokens": think_tokens,
        "has_closed_think": has_closed_think,
        "unique_ngram_ratio": unique_ngram_ratio,
        "repeated_ngram_frac": repeated_ngram_frac,
        "is_loop_collapse": is_loop_collapse,
    }


__all__ = [
    "VALID_QAD_ARMS",
    "VALID_QAD_LOSSES",
    "QADConfig",
    "HybridRKLJSDLoss",
    "build_qad_distill_loss",
    "compute_qad_turn_loss",
    "compute_repetition_loop_metrics",
    # Re-exported OPD log-space primitives (zero duplication)
    "DistillLoss",
    "ReverseKLLoss",
    "TeacherTopKTargets",
    "TopKTailJSDLoss",
    "TurnLossOutput",
    "aggregate_episode_then_turn",
    "build_distill_loss",
    "pack_teacher_topk",
]
