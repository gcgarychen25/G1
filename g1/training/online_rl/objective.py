"""Numerically stable FP32 RLOO-N + Truncated Importance Sampling (TIS) + Schulman k3 KL loss.

Combines the proven stability mechanisms from Dr. GRPO, DAPO, and Marin Snowball v0.1:
  - Unbiased Leave-One-Out advantage without 1/std(r) difficulty bias or partial-MER explosion
  - Neutral infra masking (A_i = 0 for flaked OSWorld VMs; keeps valid group when n_valid >= 2)
  - Dynamic Sampling drop of zero-variance groups (all equal rewards)
  - Truncated Importance Sampling (TIS) + Dual-Clip PPO guard against vLLM-vs-PEFT logprob mismatch
  - Configurable DAPO Clip-Higher (eps_high) and Schulman k3 non-negative KL to frozen Stage 1 ep2
  - Exact sum-of-token-loss return so the DDP trainer normalizes by global valid tokens (Token-Mean)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class RLObjectiveConfig:
    advantage_mode: str = "grpo_std"  # "grpo_std" (CUA-Lite Bessel GRPO) | "rloo" | "dr_grpo"
    loss_norm_mode: str = "trajectory_mean"  # "trajectory_mean" (CUA-Lite 1/L_i) | "token_mean"
    eps_low: float = 0.20
    eps_high: float = 0.28        # DAPO Clip-Higher (set 0.20 for symmetric PPO clip)
    tis_cap: float = 2.0          # Truncated Importance Sampling cap C on pi_old_trainer / pi_vllm
    dual_clip_c: float = 3.0      # Dual-Clip PPO lower bound on negative-advantage surrogate
    beta_kl: float = 0.002        # Light frozen Stage 1 ep2 reference KL tether (0.0 disables ref pass)
    min_valid_group: int = 2      # Minimum valid OSWorld rollouts needed to keep a prompt group
    var_eps: float = 1e-6
    terminal_done_neg_weight: float = 1.0  # Optional >1.0 credit boost on r=0 premature Done. turn
    luffy_gamma: float = 0.1      # LUFFY off-policy shaping f(p) = p / (p + gamma)

    def validate(self) -> None:
        if self.advantage_mode not in {"rloo", "dr_grpo", "grpo_std"}:
            raise ValueError(f"Unsupported advantage_mode={self.advantage_mode!r}")
        if self.loss_norm_mode not in {"trajectory_mean", "token_mean"}:
            raise ValueError(f"Unsupported loss_norm_mode={self.loss_norm_mode!r}")
        if not (0.0 < self.eps_low < 1.0):
            raise ValueError(f"eps_low must lie in (0, 1), got {self.eps_low}")
        if not (0.0 < self.eps_high < 5.0):
            raise ValueError(f"eps_high must lie in (0, 5), got {self.eps_high}")
        if self.tis_cap <= 0.0:
            raise ValueError(f"tis_cap must be > 0, got {self.tis_cap}")
        if self.dual_clip_c < 1.0:
            raise ValueError(f"dual_clip_c must be >= 1.0, got {self.dual_clip_c}")
        if self.beta_kl < 0.0:
            raise ValueError(f"beta_kl must be >= 0, got {self.beta_kl}")
        if self.min_valid_group < 2:
            raise ValueError(f"min_valid_group must be >= 2, got {self.min_valid_group}")
        if self.luffy_gamma <= 0.0:
            raise ValueError(f"luffy_gamma must be > 0, got {self.luffy_gamma}")


@dataclass
class TurnRLOutput:
    loss_sum: torch.Tensor       # Differentiable scalar sum of per-token losses over L tokens
    num_tokens: int
    pg_loss_sum: float
    kl_sum: float
    mean_tis_weight: float
    tis_clipped_tokens: int
    ppo_clipped_tokens: int
    max_abs_engine_logp_diff: float
    mean_abs_engine_logp_diff: float


def compute_rloo_advantages(
    rewards: Sequence[float | None],
    valid_mask: Sequence[bool],
    *,
    advantage_mode: str = "rloo",
    min_valid_group: int = 2,
    var_eps: float = 1e-6,
) -> tuple[list[float], bool]:
    """Compute group advantages with neutral infra masking and Dynamic Sampling filtering.

    Returns ``(advantages, is_active_group)``.
    Invalid rollouts always receive ``0.0`` advantage (neutral mask).
    """
    if len(rewards) != len(valid_mask):
        raise ValueError(f"rewards ({len(rewards)}) and valid_mask ({len(valid_mask)}) length mismatch")

    n = len(rewards)
    valid_indices = [
        i for i in range(n)
        if valid_mask[i] and rewards[i] is not None
    ]
    n_valid = len(valid_indices)
    if n_valid < min_valid_group:
        return [0.0] * n, False

    valid_vals = [float(rewards[i]) for i in valid_indices]
    if max(valid_vals) - min(valid_vals) <= var_eps:
        # Dynamic Sampling: drop 0/G dead and G/G saturated zero-variance groups.
        return [0.0] * n, False

    mean_r = sum(valid_vals) / n_valid
    advs = [0.0] * n

    if advantage_mode == "rloo":
        # Exact unbiased leave-one-out: r_i - (1/(G_v - 1)) * sum_{j!=i} r_j = (G_v/(G_v - 1))*(r_i - mean)
        scale = n_valid / float(n_valid - 1)
        for i in valid_indices:
            advs[i] = scale * (float(rewards[i]) - mean_r)
    elif advantage_mode == "dr_grpo":
        for i in valid_indices:
            advs[i] = float(rewards[i]) - mean_r
    elif advantage_mode == "grpo_std":
        # Exact Bessel-corrected std (correction=1), matching CUA-Lite grpo.py & veRL/Slime.
        var = sum((v - mean_r) ** 2 for v in valid_vals) / max(1, n_valid - 1)
        std = var ** 0.5
        for i in valid_indices:
            advs[i] = (float(rewards[i]) - mean_r) / (std + var_eps)
    else:
        raise ValueError(f"Unsupported advantage_mode={advantage_mode!r}")

    return advs, True


def compute_rloo_tis_turn_loss(
    cur_logp: torch.Tensor,
    old_trainer_logp: torch.Tensor,
    vllm_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantage: float,
    cfg: RLObjectiveConfig,
    *,
    turn_weight: float = 1.0,
) -> TurnRLOutput:
    """Compute sum-of-token RLOO-N + TIS + Dual-Clip PPO + Schulman k3 KL loss for one turn.

    All logp inputs are 1D tensors of shape ``[L]`` over the turn's generated response tokens.
    """
    cfg.validate()
    if cur_logp.ndim != 1:
        raise ValueError(f"Expected 1D cur_logp [L], got {tuple(cur_logp.shape)}")
    L = int(cur_logp.shape[0])
    if L == 0:
        zero = cur_logp.sum() * 0.0
        return TurnRLOutput(
            loss_sum=zero,
            num_tokens=0,
            pg_loss_sum=0.0,
            kl_sum=0.0,
            mean_tis_weight=1.0,
            tis_clipped_tokens=0,
            ppo_clipped_tokens=0,
            max_abs_engine_logp_diff=0.0,
            mean_abs_engine_logp_diff=0.0,
        )

    cur = cur_logp.float()
    old_tr = old_trainer_logp.detach().float()
    old_sv = vllm_logp.detach().float()
    ref = ref_logp.detach().float()

    if not (old_tr.shape == cur.shape == old_sv.shape == ref.shape):
        raise ValueError(
            f"Logprob shape mismatch: cur={tuple(cur.shape)}, old_tr={tuple(old_tr.shape)}, "
            f"vllm={tuple(old_sv.shape)}, ref={tuple(ref.shape)}"
        )

    # 1. Truncated Importance Sampling weight correcting vLLM Punica vs PyTorch PEFT mismatch.
    engine_diff = old_tr - old_sv
    raw_tis = torch.exp(torch.clamp(engine_diff, min=-10.0, max=10.0))
    tis_w = torch.clamp(raw_tis, max=float(cfg.tis_cap)).detach()
    tis_clipped = int((raw_tis > float(cfg.tis_cap)).sum().item())

    # 2. PPO / DAPO Clip-Higher surrogate with Dual-Clip guard for negative advantages.
    eff_adv = float(advantage) * float(turn_weight)
    ratio = torch.exp(torch.clamp(cur - old_tr, min=-10.0, max=10.0))
    ratio_clipped = torch.clamp(ratio, min=1.0 - float(cfg.eps_low), max=1.0 + float(cfg.eps_high))

    surr1 = ratio * eff_adv
    surr2 = ratio_clipped * eff_adv
    surr = torch.minimum(surr1, surr2)
    if eff_adv < 0.0:
        # Dual-Clip PPO (Ye et al., 2020): prevents unbounded penalty when ratio >> 1 and A < 0.
        surr = torch.maximum(surr, torch.full_like(surr, float(cfg.dual_clip_c) * eff_adv))

    pg_token_loss = -(tis_w * surr)
    ppo_clipped = int(
        ((ratio > 1.0 + float(cfg.eps_high)) if eff_adv > 0.0 else (ratio < 1.0 - float(cfg.eps_low)))
        .sum()
        .item()
    )

    # 3. Schulman k3 KL penalty against frozen Stage 1 ep2 reference LoRA (strictly >= 0).
    if cfg.beta_kl > 0.0:
        log_ref_ratio = torch.clamp(ref - cur, min=-10.0, max=10.0)
        kl_tok = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
        kl_tok = torch.clamp(kl_tok, min=0.0)
    else:
        kl_tok = torch.zeros_like(cur)

    total_token_loss = pg_token_loss + float(cfg.beta_kl) * kl_tok
    loss_sum = total_token_loss.sum()

    abs_diff = engine_diff.abs()
    return TurnRLOutput(
        loss_sum=loss_sum,
        num_tokens=L,
        pg_loss_sum=float(pg_token_loss.detach().sum().item()),
        kl_sum=float(kl_tok.detach().sum().item()),
        mean_tis_weight=float(tis_w.mean().item()),
        tis_clipped_tokens=tis_clipped,
        ppo_clipped_tokens=ppo_clipped,
        max_abs_engine_logp_diff=float(abs_diff.max().item()),
        mean_abs_engine_logp_diff=float(abs_diff.mean().item()),
    )


def compute_luffy_offpolicy_turn_loss(
    cur_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantage: float,
    cfg: RLObjectiveConfig,
    *,
    turn_weight: float = 1.0,
) -> TurnRLOutput:
    """Compute exact differentiable LUFFY off-policy turn loss for a verified teacher trace.

    Uses policy-shaping surrogate ``f(p) = p / (p + gamma)`` directly on ``p = exp(cur_logp)``
    (no PPO clip, no vLLM TIS since teacher rollouts have no student behavior logprob):
        L_tok = -(f(pi_theta(y_t | s_t)) * eff_adv) + beta_kl * k3_KL(ref || cur)
    Its exact gradient w.r.t. log pi_theta is ``-eff_adv * gamma * p / (p + gamma)^2``,
    boosting under-confident tokens around ``p ~= gamma`` while smoothly decaying as ``p -> 1``.
    """
    cfg.validate()
    if cur_logp.ndim != 1:
        raise ValueError(f"Expected 1D cur_logp [L], got {tuple(cur_logp.shape)}")
    L = int(cur_logp.shape[0])
    if L == 0:
        zero = cur_logp.sum() * 0.0
        return TurnRLOutput(
            loss_sum=zero,
            num_tokens=0,
            pg_loss_sum=0.0,
            kl_sum=0.0,
            mean_tis_weight=1.0,
            tis_clipped_tokens=0,
            ppo_clipped_tokens=0,
            max_abs_engine_logp_diff=0.0,
            mean_abs_engine_logp_diff=0.0,
        )

    cur = cur_logp.float()
    ref = ref_logp.detach().float()
    if ref.shape != cur.shape:
        raise ValueError(f"Logprob shape mismatch: cur={tuple(cur.shape)}, ref={tuple(ref.shape)}")

    gamma = float(cfg.luffy_gamma)
    eff_adv = float(advantage) * float(turn_weight)
    p = torch.exp(torch.clamp(cur, min=-30.0, max=0.0))
    shaped = p / (p + gamma)
    pg_token_loss = -(shaped * eff_adv)

    if cfg.beta_kl > 0.0:
        log_ref_ratio = torch.clamp(ref - cur, min=-10.0, max=10.0)
        kl_tok = torch.clamp(torch.exp(log_ref_ratio) - log_ref_ratio - 1.0, min=0.0)
    else:
        kl_tok = torch.zeros_like(cur)

    total_token_loss = pg_token_loss + float(cfg.beta_kl) * kl_tok
    return TurnRLOutput(
        loss_sum=total_token_loss.sum(),
        num_tokens=L,
        pg_loss_sum=float(pg_token_loss.detach().sum().item()),
        kl_sum=float(kl_tok.detach().sum().item()),
        mean_tis_weight=1.0,
        tis_clipped_tokens=0,
        ppo_clipped_tokens=0,
        max_abs_engine_logp_diff=0.0,
        mean_abs_engine_logp_diff=0.0,
    )
