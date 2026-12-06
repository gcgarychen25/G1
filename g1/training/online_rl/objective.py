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
    offpolicy_shaping_mode: str = "luffy"  # "luffy" | "one_minus_p" (non-vanishing (1-p) shaping)
    think_end_token_id: int = 248069       # Qwen3.5 "</think>" special token
    eos_token_id: int = 248046             # Qwen3.5 "<|im_end|>" EOS token
    offpolicy_think_weight: float = 1.0    # <1.0 (e.g. 0.15) damps teacher <think> prose vs Action/<tool_call>
    offpolicy_stop_floor: float = 0.0      # >0.0 (e.g. 0.25) floors positive weight ONLY on </think> (NEVER <|im_end|>)
    offpolicy_mask_tool_eos: bool = False  # Zeroes <|im_end|> on single-tool teacher turns so ep2 compound tool calls stay intact
    offpolicy_done_turn_weight: float = 1.0  # <1.0 (e.g. 0.20) damps teacher terminal Done. turns to prevent premature Done.
    neg_delimiter_guard: bool = False      # Zeroes negative PG penalty on </think> (and non-Done <|im_end|>)
    neg_think_weight: float = 1.0          # <1.0 (e.g. 0.25) focuses negative credit on wrong <tool_call> when </think> present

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
        if self.offpolicy_shaping_mode not in {"luffy", "one_minus_p"}:
            raise ValueError(f"Unsupported offpolicy_shaping_mode={self.offpolicy_shaping_mode!r}")
        if not (0.0 <= self.offpolicy_think_weight <= 1.0):
            raise ValueError(f"offpolicy_think_weight must lie in [0, 1], got {self.offpolicy_think_weight}")
        if not (0.0 <= self.offpolicy_stop_floor <= 1.0):
            raise ValueError(f"offpolicy_stop_floor must lie in [0, 1], got {self.offpolicy_stop_floor}")
        if not (0.0 <= self.offpolicy_done_turn_weight <= 1.0):
            raise ValueError(f"offpolicy_done_turn_weight must lie in [0, 1], got {self.offpolicy_done_turn_weight}")
        if not (0.0 <= self.neg_think_weight <= 1.0):
            raise ValueError(f"neg_think_weight must lie in [0, 1], got {self.neg_think_weight}")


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


def compute_offpolicy_one_minus_p_weights(
    p: torch.Tensor,
    target_ids: Sequence[int] | torch.Tensor | None,
    cfg: RLObjectiveConfig,
    *,
    is_done_call: bool = False,
) -> torch.Tensor:
    """Compute detached per-token `(1 - p)` weights with `<think>` damping, `</think>` floor, and compound-tool EOS guard."""
    base_w = (1.0 - p).detach()
    if target_ids is None or (
        cfg.offpolicy_think_weight == 1.0
        and cfg.offpolicy_stop_floor == 0.0
        and not cfg.offpolicy_mask_tool_eos
    ):
        return base_w
    ids = target_ids.detach().cpu().tolist() if isinstance(target_ids, torch.Tensor) else [int(x) for x in target_ids]
    if len(ids) != int(p.shape[0]):
        raise ValueError(f"target_ids length {len(ids)} != logp length {int(p.shape[0])}")
    think_end_idx = ids.index(cfg.think_end_token_id) if cfg.think_end_token_id in ids else -1
    region = [1.0] * len(ids)
    floor = [0.0] * len(ids)
    if think_end_idx > 0 and cfg.offpolicy_think_weight != 1.0:
        tw = float(cfg.offpolicy_think_weight)
        for i in range(think_end_idx):
            region[i] = tw
    if cfg.offpolicy_stop_floor > 0.0:
        sf = float(cfg.offpolicy_stop_floor)
        for i, tok in enumerate(ids):
            # Floor ONLY </think> (248069) — NEVER floor <|im_end|> (248046), which would truncate
            # ep2's compound multi-<tool_call> turns (mouse_move + left_click_drag, type + click OK)!
            if tok == cfg.think_end_token_id:
                floor[i] = sf
    if cfg.offpolicy_mask_tool_eos and not is_done_call:
        for i, tok in enumerate(ids):
            if tok == cfg.eos_token_id:
                region[i] = 0.0
                floor[i] = 0.0
    reg_t = torch.tensor(region, dtype=base_w.dtype, device=base_w.device)
    flr_t = torch.tensor(floor, dtype=base_w.dtype, device=base_w.device)
    return torch.maximum(reg_t * base_w, flr_t)


def compute_negative_turn_token_mask(
    L: int,
    target_ids: Sequence[int] | torch.Tensor | None,
    cfg: RLObjectiveConfig,
    *,
    is_done_call: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute per-token mask for `advantage < 0` on-policy turns to prevent `</think>` suppression.

    - If `</think>` (`248069`) is present (normal closed thought):
        * `</think>` receives weight `0.0` (never penalize finishing `<think>`).
        * `<|im_end|>` receives `0.0` on tool-call turns and `1.0` on premature `Done.` turns.
        * `<think>` interior tokens receive `cfg.neg_think_weight` (e.g. `0.25`), focusing negative
          credit on the wrong `<tool_call>` / premature `Done.` payload.
    - If `</think>` is ABSENT (`2048`-token `no_end_think` runaway overflow):
        * Every token receives `1.0` full negative penalty to actively suppress `<think>` runaways.
    """
    dev = device if device is not None else torch.device("cpu")
    if (not cfg.neg_delimiter_guard) or target_ids is None:
        return torch.ones((L,), dtype=torch.float32, device=dev)
    ids = target_ids.detach().cpu().tolist() if isinstance(target_ids, torch.Tensor) else [int(x) for x in target_ids]
    if len(ids) != L:
        raise ValueError(f"target_ids length {len(ids)} != logp length {L}")
    if cfg.think_end_token_id not in ids:
        # Unclosed runaway <think> turn -> full 1.0 negative penalty on all tokens!
        return torch.ones((L,), dtype=torch.float32, device=dev)
    think_end_idx = ids.index(cfg.think_end_token_id)
    mask = [1.0] * L
    ntw = float(cfg.neg_think_weight)
    for i in range(think_end_idx):
        mask[i] = ntw
    mask[think_end_idx] = 0.0
    if not is_done_call:
        for i, tok in enumerate(ids):
            if tok == cfg.eos_token_id:
                mask[i] = 0.0
    return torch.tensor(mask, dtype=torch.float32, device=dev)


def compute_rloo_tis_turn_loss(
    cur_logp: torch.Tensor,
    old_trainer_logp: torch.Tensor,
    vllm_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantage: float,
    cfg: RLObjectiveConfig,
    *,
    turn_weight: float = 1.0,
    target_ids: Sequence[int] | torch.Tensor | None = None,
    is_done_call: bool = False,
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
        neg_mask = compute_negative_turn_token_mask(
            L, target_ids, cfg, is_done_call=is_done_call, device=cur.device
        )
        pg_token_loss = -(tis_w * surr) * neg_mask
    else:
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
    target_ids: Sequence[int] | torch.Tensor | None = None,
    is_done_call: bool = False,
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

    eff_adv = float(advantage) * float(turn_weight)
    p = torch.exp(torch.clamp(cur, min=-30.0, max=0.0))
    if cfg.offpolicy_shaping_mode == "one_minus_p":
        # Delimiter-symmetric, action-focused (1 - p) policy shaping:
        #   dL / d(log pi_theta) = -eff_adv * w_t
        #   dL / d(logit_{y_t})  = -eff_adv * w_t * (1 - p_t)
        w = compute_offpolicy_one_minus_p_weights(p, target_ids, cfg, is_done_call=is_done_call)
        pg_token_loss = -(w * cur * eff_adv)
    else:
        gamma = float(cfg.luffy_gamma)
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
