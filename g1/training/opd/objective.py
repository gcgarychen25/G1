"""Log-space zero-cancellation Top-K + Tail-Bucket JSD_0.5 and pluggable distillation losses."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class TeacherTopKTargets:
    """Compact teacher distribution on support S_t = TopK(p_T) U {y_t} plus exact log OTHER."""
    support_ids: torch.Tensor       # [L, K+1] int64 (token IDs in S_t; unused slot K = 0)
    support_valid: torch.Tensor     # [L, K+1] bool (False at slot K when y_t was already in TopK)
    teacher_log_probs: torch.Tensor # [L, K+1] float32 (log p_T(v); 0.0 at invalid slot)
    teacher_log_other: torch.Tensor # [L] float32 (exact logsumexp of log p_T over V \ S_t)
    target_ids: torch.Tensor        # [L] int64 (sampled student output_ids y_t)
    tau: float = 1.0

    def to(self, device: torch.device | str) -> "TeacherTopKTargets":
        return TeacherTopKTargets(
            support_ids=self.support_ids.to(device),
            support_valid=self.support_valid.to(device),
            teacher_log_probs=self.teacher_log_probs.to(device),
            teacher_log_other=self.teacher_log_other.to(device),
            target_ids=self.target_ids.to(device),
            tau=self.tau,
        )

    def cpu(self) -> "TeacherTopKTargets":
        return self.to("cpu")


@dataclass
class TurnLossOutput:
    loss: torch.Tensor                 # scalar mean token loss over L response tokens
    mean_jsd: float
    student_target_logprobs: torch.Tensor  # [L] float32 detached log q_S(y_t)
    teacher_target_logprobs: torch.Tensor  # [L] float32 detached log p_T(y_t)
    mean_other_prob_teacher: float
    mean_other_prob_student: float
    num_tokens: int


def pack_teacher_topk(
    teacher_logits: torch.Tensor,
    target_ids: torch.Tensor,
    k: int = 64,
    tau: float = 1.0,
) -> TeacherTopKTargets:
    """Compress teacher logits [L, V] to exact Top-K U {y_t} + log-space OTHER without 1-sum cancellation."""
    if teacher_logits.ndim != 2:
        raise ValueError(f"Expected 2D teacher_logits [L, V], got {tuple(teacher_logits.shape)}")
    L, V = teacher_logits.shape
    if target_ids.shape != (L,):
        raise ValueError(f"Expected target_ids shape ({L},), got {tuple(target_ids.shape)}")
    k_eff = min(int(k), V - 1)
    if k_eff < 1:
        raise ValueError("Vocabulary must exceed 1 for Top-K + OTHER")

    log_p = F.log_softmax(teacher_logits.float() / float(tau), dim=-1)  # [L, V] FP32
    top_log_p, top_ids = torch.topk(log_p, k=k_eff, dim=-1)             # [L, K]

    y = target_ids.to(device=log_p.device, dtype=torch.long)            # [L]
    in_topk = (top_ids == y.unsqueeze(-1)).any(dim=-1)                  # [L]
    y_log_p = log_p.gather(-1, y.unsqueeze(-1)).squeeze(-1)             # [L]

    extra_valid = ~in_topk                                              # [L]
    extra_ids = torch.where(extra_valid, y, torch.zeros_like(y))        # [L]
    extra_log_p = torch.where(extra_valid, y_log_p, torch.zeros_like(y_log_p))

    support_ids = torch.cat([top_ids, extra_ids.unsqueeze(-1)], dim=-1)          # [L, K+1]
    support_valid = torch.cat(
        [torch.ones((L, k_eff), dtype=torch.bool, device=log_p.device), extra_valid.unsqueeze(-1)],
        dim=-1,
    )
    teacher_log_probs = torch.cat([top_log_p, extra_log_p.unsqueeze(-1)], dim=-1)

    # Mask all valid indices in S_t to -inf, then compute exact logsumexp over V \ S_t.
    mask = torch.zeros((L, V), dtype=torch.bool, device=log_p.device)
    mask.scatter_(1, top_ids, True)
    mask.scatter_(1, y.unsqueeze(-1), True)
    masked_log_p = log_p.masked_fill(mask, float("-inf"))
    teacher_log_other = torch.logsumexp(masked_log_p, dim=-1)           # [L]

    return TeacherTopKTargets(
        support_ids=support_ids.detach(),
        support_valid=support_valid.detach(),
        teacher_log_probs=teacher_log_probs.detach(),
        teacher_log_other=teacher_log_other.detach(),
        target_ids=y.detach(),
        tau=float(tau),
    )


class DistillLoss(ABC):
    """Pluggable divergence objective over teacher Top-K + OTHER targets."""

    @abstractmethod
    def compute_turn_loss(
        self,
        student_logits: torch.Tensor,
        targets: TeacherTopKTargets,
    ) -> TurnLossOutput:
        """Compute scalar mean token loss for one turn [L, V]."""


class TopKTailJSDLoss(DistillLoss):
    """Exact log-space symmetric JSD_beta (default beta=0.5) on S_t U {OTHER}."""

    def __init__(self, beta: float = 0.5):
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must lie in (0, 1), got {beta}")
        self.beta = float(beta)
        self._log_beta = math.log(self.beta)
        self._log_one_minus_beta = math.log(1.0 - self.beta)

    def compute_turn_loss(
        self,
        student_logits: torch.Tensor,
        targets: TeacherTopKTargets,
    ) -> TurnLossOutput:
        if student_logits.ndim != 2:
            raise ValueError(f"Expected 2D student_logits [L, V], got {tuple(student_logits.shape)}")
        L, V = student_logits.shape
        device = student_logits.device
        tgt = targets.to(device)

        log_q = F.log_softmax(student_logits.float() / tgt.tau, dim=-1)   # [L, V] FP32
        student_target_lp = log_q.gather(-1, tgt.target_ids.unsqueeze(-1)).squeeze(-1).detach()

        # Gather log q_S on S_t and exact logsumexp over V \ S_t preserving full autograd gradients.
        log_q_support = log_q.gather(-1, tgt.support_ids)                 # [L, K+1]
        mask = torch.zeros((L, V), dtype=torch.bool, device=device)
        mask.scatter_(1, tgt.support_ids[:, :-1], True)
        mask.scatter_(1, tgt.target_ids.unsqueeze(-1), True)
        masked_log_q = log_q.masked_fill(mask, float("-inf"))
        log_q_other = torch.logsumexp(masked_log_q, dim=-1)               # [L]

        # Concatenate S_t and OTHER into [L, K+2].
        valid = torch.cat([tgt.support_valid, torch.ones((L, 1), dtype=torch.bool, device=device)], dim=-1)
        log_p_all = torch.cat([tgt.teacher_log_probs, tgt.teacher_log_other.unsqueeze(-1)], dim=-1)
        log_q_all = torch.cat([log_q_support, log_q_other.unsqueeze(-1)], dim=-1)

        # Replace invalid slots safely before logaddexp / exp so gradients never produce 0*inf=NaN.
        safe_zero = torch.zeros_like(log_q_all)
        log_p_safe = torch.where(valid, log_p_all, safe_zero)
        log_q_safe = torch.where(valid, log_q_all, safe_zero)

        # log m = log(beta * p_T + (1 - beta) * q_S)
        log_m = torch.logaddexp(log_p_safe + self._log_beta, log_q_safe + self._log_one_minus_beta)
        p_safe = torch.where(valid, torch.exp(log_p_safe), safe_zero)
        q_safe = torch.where(valid, torch.exp(log_q_safe), safe_zero)

        kl_p_m = p_safe * (log_p_safe - log_m)
        kl_q_m = q_safe * (log_q_safe - log_m)
        per_bucket = self.beta * kl_p_m + (1.0 - self.beta) * kl_q_m
        per_token = torch.where(valid, per_bucket, safe_zero).sum(dim=-1)  # [L]
        loss = per_token.mean()

        # Teacher log prob on sampled y_t (for diagnostics).
        y_matches = (tgt.support_ids == tgt.target_ids.unsqueeze(-1)) & tgt.support_valid
        teacher_target_lp = (torch.where(y_matches, tgt.teacher_log_probs, torch.zeros_like(tgt.teacher_log_probs))).sum(dim=-1).detach()

        return TurnLossOutput(
            loss=loss,
            mean_jsd=float(loss.detach().item()),
            student_target_logprobs=student_target_lp,
            teacher_target_logprobs=teacher_target_lp,
            mean_other_prob_teacher=float(torch.exp(tgt.teacher_log_other).mean().item()),
            mean_other_prob_student=float(torch.exp(log_q_other.detach()).mean().item()),
            num_tokens=L,
        )


class ReverseKLLoss(DistillLoss):
    """Optional pluggable reverse-KL ablation on S_t U {OTHER}."""

    def compute_turn_loss(
        self,
        student_logits: torch.Tensor,
        targets: TeacherTopKTargets,
    ) -> TurnLossOutput:
        L, V = student_logits.shape
        device = student_logits.device
        tgt = targets.to(device)

        log_q = F.log_softmax(student_logits.float() / tgt.tau, dim=-1)
        student_target_lp = log_q.gather(-1, tgt.target_ids.unsqueeze(-1)).squeeze(-1).detach()

        log_q_support = log_q.gather(-1, tgt.support_ids)
        mask = torch.zeros((L, V), dtype=torch.bool, device=device)
        mask.scatter_(1, tgt.support_ids[:, :-1], True)
        mask.scatter_(1, tgt.target_ids.unsqueeze(-1), True)
        log_q_other = torch.logsumexp(log_q.masked_fill(mask, float("-inf")), dim=-1)

        valid = torch.cat([tgt.support_valid, torch.ones((L, 1), dtype=torch.bool, device=device)], dim=-1)
        log_p_all = torch.cat([tgt.teacher_log_probs, tgt.teacher_log_other.unsqueeze(-1)], dim=-1)
        log_q_all = torch.cat([log_q_support, log_q_other.unsqueeze(-1)], dim=-1)

        safe_zero = torch.zeros_like(log_q_all)
        log_p_safe = torch.where(valid, log_p_all, safe_zero)
        log_q_safe = torch.where(valid, log_q_all, safe_zero)
        q_safe = torch.where(valid, torch.exp(log_q_safe), safe_zero)
        per_token = torch.where(valid, q_safe * (log_q_safe - log_p_safe), safe_zero).sum(dim=-1)
        loss = per_token.mean()

        y_matches = (tgt.support_ids == tgt.target_ids.unsqueeze(-1)) & tgt.support_valid
        teacher_target_lp = torch.where(y_matches, tgt.teacher_log_probs, torch.zeros_like(tgt.teacher_log_probs)).sum(dim=-1).detach()
        return TurnLossOutput(
            loss=loss,
            mean_jsd=float(loss.detach().item()),
            student_target_logprobs=student_target_lp,
            teacher_target_logprobs=teacher_target_lp,
            mean_other_prob_teacher=float(torch.exp(tgt.teacher_log_other).mean().item()),
            mean_other_prob_student=float(torch.exp(log_q_other.detach()).mean().item()),
            num_tokens=L,
        )


def build_distill_loss(name: str = "jsd_0.5") -> DistillLoss:
    if name == "jsd_0.5":
        return TopKTailJSDLoss(beta=0.5)
    if name == "reverse_kl":
        return ReverseKLLoss()
    raise ValueError(f"Unsupported distill loss: {name}")


def aggregate_episode_then_turn(episode_turn_losses: list[list[torch.Tensor]]) -> torch.Tensor:
    """Episode-then-turn mean normalization: equal weight per turn inside an episode, equal weight per episode."""
    non_empty = [turns for turns in episode_turn_losses if turns]
    if not non_empty:
        raise ValueError("Cannot aggregate empty episode batch")
    ep_means = [torch.stack(turns).mean() for turns in non_empty]
    return torch.stack(ep_means).mean()
