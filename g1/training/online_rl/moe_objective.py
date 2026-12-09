"""Numerically stable FP32 MoE RL objective suite for Stage 7B/7C (`Qwen4-35B-A3B`).

Implements the sparse-MoE online RL primitives designed for 256-expert routing stability
under decoupled vLLM <-> FSDP2 training:
  - GSPO (Qwen Group Sequence Policy Optimization): length-normalized sequence-level
    importance ratio with DAPO Clip-Higher + Dual-Clip guard and exact per-token gradient parity
  - CISPO (MiniMax-M1 Clipped Importance Sampling Policy Optimization): detached clipped
    token-level IS weights preserving non-zero gradients on clipped reflective/fork tokens
  - GRPO-TIS: standard token-level PPO/DAPO Clip-Higher + Dual-Clip baseline
  - TIM (Train-Inference Mismatch) correction:
      * Score Centering (Marek & Ryabinin 2026): batch-centered additive log-drift cancellation
        with symmetric bounded weights [1/C, C] and zero distortion under constant engine bias
      * TIS: truncated importance sampling cap C on exp(old_trainer_logp - vllm_logp)
      * R3 / none: identity multiplier (exact inference route replay or disabled TIM)
  - Schulman k3 non-negative KL penalty against frozen reference policy
  - Deterministic Qwen4 XML format reward verifier for Direct Zero-RL
  - ScaleCUA Frontier Sampling for curriculum task selection
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
import re
from typing import Sequence

import torch

from g1.training.online_rl.objective import compute_rloo_advantages

__all__ = [
    "MoERLConfig",
    "MoETurnRLOutput",
    "compute_rloo_advantages",
    "estimate_batch_tim_bias",
    "compute_moe_turn_loss",
    "compute_qwen4_format_reward",
    "select_frontier_tasks",
]

_SPECIAL_TRAILING_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>")
_IDENT_RE = r"[A-Za-z_][A-Za-z0-9_.-]*"
_FUNC_OPEN_RE = re.compile(rf"^<function=({_IDENT_RE})>")
_PARAM_OPEN_RE = re.compile(rf"^<parameter=({_IDENT_RE})>")
_TOOL_XML_MARKER_RE = re.compile(
    r"</?tool_call\b|</?function\b|</?parameter\b",
    re.IGNORECASE,
)
_TRUNCATED_JSON_TOOL_RE = re.compile(
    r'^\{\s*(?:"(?:function|tool_name|tool_call|tool_calls|action_type)"\s*:|"name"\s*:\s*"[^"]*"\s*,\s*"(?:arguments|parameters|params)"\s*:)',
)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_JSON_ACTION_HINT_KEYS = frozenset(
    {
        "coordinate",
        "coordinates",
        "x",
        "y",
        "text",
        "key",
        "keys",
        "button",
        "direction",
        "params",
        "arguments",
        "parameters",
    }
)


@dataclass(frozen=True)
class MoERLConfig:
    policy_loss_mode: str = "gspo"  # "gspo" | "cispo" | "grpo_tis"
    tim_correction_mode: str = "score_centering"  # "score_centering" | "tis" | "r3" | "none"
    advantage_mode: str = "grpo_std"  # "grpo_std" | "rloo" | "dr_grpo"
    loss_norm_mode: str = "trajectory_mean"  # "trajectory_mean" | "token_mean"
    eps_low: float = 0.20
    eps_high: float = 0.28
    cispo_eps_low: float = 0.20
    cispo_eps_high: float = 0.28
    tis_cap: float = 2.0
    dual_clip_c: float = 3.0
    score_center_clip: float = 2.0
    beta_kl: float = 0.002
    kl_log_ratio_clip: float = 5.0
    min_valid_group: int = 2
    var_eps: float = 1e-6
    format_reward_weight: float = 0.0

    def validate(self) -> None:
        if self.policy_loss_mode not in {"gspo", "cispo", "grpo_tis"}:
            raise ValueError(f"Unsupported policy_loss_mode={self.policy_loss_mode!r}")
        if self.tim_correction_mode not in {"score_centering", "tis", "r3", "none"}:
            raise ValueError(f"Unsupported tim_correction_mode={self.tim_correction_mode!r}")
        if self.advantage_mode not in {"grpo_std", "rloo", "dr_grpo"}:
            raise ValueError(f"Unsupported advantage_mode={self.advantage_mode!r}")
        if self.loss_norm_mode not in {"trajectory_mean", "token_mean"}:
            raise ValueError(f"Unsupported loss_norm_mode={self.loss_norm_mode!r}")
        if not math.isfinite(self.eps_low) or not (0.0 < self.eps_low < 1.0):
            raise ValueError(f"eps_low must lie in (0, 1), got {self.eps_low}")
        if not math.isfinite(self.eps_high) or not (0.0 < self.eps_high < 5.0):
            raise ValueError(f"eps_high must lie in (0, 5), got {self.eps_high}")
        if not math.isfinite(self.cispo_eps_low) or not (0.0 < self.cispo_eps_low < 1.0):
            raise ValueError(f"cispo_eps_low must lie in (0, 1), got {self.cispo_eps_low}")
        if not math.isfinite(self.cispo_eps_high) or not (0.0 < self.cispo_eps_high < 5.0):
            raise ValueError(f"cispo_eps_high must lie in (0, 5), got {self.cispo_eps_high}")
        if not math.isfinite(self.tis_cap) or self.tis_cap < 1.0:
            raise ValueError(f"tis_cap must be finite and >= 1.0, got {self.tis_cap}")
        if not math.isfinite(self.dual_clip_c) or self.dual_clip_c < 1.0:
            raise ValueError(f"dual_clip_c must be finite and >= 1.0, got {self.dual_clip_c}")
        if not math.isfinite(self.score_center_clip) or self.score_center_clip <= 0.0:
            raise ValueError(f"score_center_clip must be finite and > 0, got {self.score_center_clip}")
        if not math.isfinite(self.beta_kl) or self.beta_kl < 0.0:
            raise ValueError(f"beta_kl must be finite and >= 0, got {self.beta_kl}")
        if not math.isfinite(self.kl_log_ratio_clip) or self.kl_log_ratio_clip <= 0.0:
            raise ValueError(f"kl_log_ratio_clip must be finite and > 0, got {self.kl_log_ratio_clip}")
        if isinstance(self.min_valid_group, bool) or not isinstance(self.min_valid_group, int) or self.min_valid_group < 2:
            raise ValueError(f"min_valid_group must be an int >= 2, got {self.min_valid_group!r}")
        if not math.isfinite(self.var_eps) or self.var_eps <= 0.0:
            raise ValueError(f"var_eps must be finite and > 0, got {self.var_eps}")
        if not math.isfinite(self.format_reward_weight) or not (0.0 <= self.format_reward_weight <= 1.0):
            raise ValueError(f"format_reward_weight must lie in [0, 1], got {self.format_reward_weight}")


@dataclass
class MoETurnRLOutput:
    loss_sum: torch.Tensor  # differentiable scalar sum over L tokens (caller divides by ep/batch denom)
    num_tokens: int
    pg_loss_sum: float
    kl_sum: float
    seq_ratio: float
    clipped_tokens: int
    seq_clipped: bool
    mean_abs_engine_logp_diff: float
    max_abs_engine_logp_diff: float
    mean_tim_correction: float
    uncapped_is_max: float


def estimate_batch_tim_bias(engine_diffs: Sequence[torch.Tensor]) -> float:
    """Compute global token-weighted mean of ``old_trainer_logp - vllm_logp`` across 1D tensors.

    Returns ``0.0`` when ``engine_diffs`` is empty or contains zero tokens.
    """
    total_sum = 0.0
    total_tokens = 0
    for idx, diff in enumerate(engine_diffs):
        if not isinstance(diff, torch.Tensor) or diff.ndim != 1:
            shape = tuple(diff.shape) if isinstance(diff, torch.Tensor) else type(diff).__name__
            raise ValueError(f"Expected 1D tensor at engine_diffs[{idx}], got {shape}")
        n = int(diff.shape[0])
        if n == 0:
            continue
        diff_f = diff.detach().float()
        if not bool(torch.isfinite(diff_f).all().item()):
            raise ValueError(f"Non-finite engine_diff values at engine_diffs[{idx}]")
        total_sum += float(diff_f.sum().item())
        total_tokens += n
    if total_tokens == 0:
        return 0.0
    return total_sum / float(total_tokens)


def compute_moe_turn_loss(
    cur_logp: torch.Tensor,
    old_trainer_logp: torch.Tensor,
    vllm_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantage: float,
    cfg: MoERLConfig,
    *,
    turn_weight: float = 1.0,
    batch_tim_bias: float = 0.0,
) -> MoETurnRLOutput:
    """Compute differentiable FP32 sum-of-token MoE RL loss for a single response turn.

    All logp inputs are 1D tensors of shape ``[L]`` over the turn's generated response tokens.
    The returned ``loss_sum`` is scaled to exact sum-of-token magnitude so the caller divides
    by either the episode token count (``trajectory_mean``) or global minibatch token count
    (``token_mean``).
    """
    cfg.validate()
    if not math.isfinite(float(advantage)):
        raise ValueError(f"advantage must be finite, got {advantage}")
    if not math.isfinite(float(turn_weight)):
        raise ValueError(f"turn_weight must be finite, got {turn_weight}")
    if not math.isfinite(float(batch_tim_bias)):
        raise ValueError(f"batch_tim_bias must be finite, got {batch_tim_bias}")

    if cur_logp.ndim != 1:
        raise ValueError(f"Expected 1D cur_logp [L], got {tuple(cur_logp.shape)}")
    if not (old_trainer_logp.shape == cur_logp.shape == vllm_logp.shape == ref_logp.shape):
        raise ValueError(
            f"Logprob shape mismatch: cur={tuple(cur_logp.shape)}, "
            f"old_tr={tuple(old_trainer_logp.shape)}, "
            f"vllm={tuple(vllm_logp.shape)}, ref={tuple(ref_logp.shape)}"
        )

    L = int(cur_logp.shape[0])
    if L == 0:
        zero = cur_logp.float().sum() * 0.0
        return MoETurnRLOutput(
            loss_sum=zero,
            num_tokens=0,
            pg_loss_sum=0.0,
            kl_sum=0.0,
            seq_ratio=1.0,
            clipped_tokens=0,
            seq_clipped=False,
            mean_abs_engine_logp_diff=0.0,
            max_abs_engine_logp_diff=0.0,
            mean_tim_correction=1.0,
            uncapped_is_max=1.0,
        )

    cur = cur_logp.float()
    old_tr = old_trainer_logp.detach().float()
    old_sv = vllm_logp.detach().float()
    ref = ref_logp.detach().float()

    if not (
        bool(torch.isfinite(cur).all().item())
        and bool(torch.isfinite(old_tr).all().item())
        and bool(torch.isfinite(old_sv).all().item())
        and bool(torch.isfinite(ref).all().item())
    ):
        raise ValueError("Non-finite values detected in logprob inputs")

    # 1. Train-Inference Mismatch (TIM) diagnostics and correction weights.
    engine_diff = old_tr - old_sv
    abs_diff = engine_diff.abs()
    mean_abs_diff = float(abs_diff.mean().item())
    max_abs_diff = float(abs_diff.max().item())
    uncapped_is_max = float(torch.exp(torch.clamp(engine_diff, min=-20.0, max=20.0)).max().item())

    if cfg.tim_correction_mode in {"r3", "none"}:
        w_tim = torch.ones_like(cur)
    elif cfg.tim_correction_mode == "tis":
        raw_tis = torch.exp(torch.clamp(engine_diff, min=-10.0, max=10.0))
        w_tim = torch.clamp(raw_tis, max=float(cfg.tis_cap)).detach()
    elif cfg.tim_correction_mode == "score_centering":
        # Marek & Ryabinin (2026) additive TIM drift cancellation: subtracting global batch
        # drift eliminates systematic engine offset (constant bias c -> w_tim == 1.0 exactly)
        # while symmetric [1/C, C] clamping bounds per-token MoE router-flip variance.
        sc_clip = float(cfg.score_center_clip)
        centered_diff = torch.clamp(
            engine_diff - float(batch_tim_bias),
            min=-sc_clip,
            max=sc_clip,
        )
        tis_cap = float(cfg.tis_cap)
        w_tim = torch.clamp(
            torch.exp(torch.clamp(centered_diff, min=-20.0, max=20.0)),
            min=1.0 / tis_cap,
            max=tis_cap,
        ).detach()
    else:
        raise ValueError(f"Unsupported tim_correction_mode={cfg.tim_correction_mode!r}")

    mean_tim_correction = float(w_tim.mean().item())

    # 2. Policy optimization objective (GSPO / CISPO / GRPO-TIS).
    eff_adv = float(advantage) * float(turn_weight)
    token_log_ratio = cur - old_tr
    seq_log_ratio = token_log_ratio.mean()
    seq_ratio_t = torch.exp(torch.clamp(seq_log_ratio, min=-10.0, max=10.0))
    seq_ratio_val = float(seq_ratio_t.detach().item())

    if cfg.policy_loss_mode == "gspo":
        # Qwen Group Sequence Policy Optimization: sequence-level geometric-mean ratio.
        # Scaling by L cancels the 1/L from mean() so d(loss_sum)/d(cur_logp[t]) equals
        # -(w_tim_seq * seq_ratio * eff_adv) identically for every unclipped token t.
        eps_low = float(cfg.eps_low)
        eps_high = float(cfg.eps_high)
        seq_ratio_clipped = torch.clamp(seq_ratio_t, min=1.0 - eps_low, max=1.0 + eps_high)
        surr = torch.minimum(seq_ratio_t * eff_adv, seq_ratio_clipped * eff_adv)
        if eff_adv < 0.0:
            surr = torch.maximum(surr, torch.full_like(surr, float(cfg.dual_clip_c) * eff_adv))
        w_tim_seq = w_tim.mean().detach()
        pg_loss_sum_t = -(w_tim_seq * surr) * float(L)
        seq_clipped = bool(
            (eff_adv > 0.0 and seq_ratio_val > 1.0 + eps_high)
            or (
                eff_adv < 0.0
                and (seq_ratio_val < 1.0 - eps_low or seq_ratio_val > float(cfg.dual_clip_c))
            )
        )
        clipped_tokens = L if seq_clipped else 0
    elif cfg.policy_loss_mode == "cispo":
        # MiniMax-M1 Clipped IS Policy Optimization: detached clipped IS weight multiplies
        # cur_logp directly so gradients ALWAYS flow through cur even outside clip bounds.
        r_t = torch.exp(torch.clamp(token_log_ratio, min=-10.0, max=10.0))
        low_b = 1.0 - float(cfg.cispo_eps_low)
        high_b = 1.0 + float(cfg.cispo_eps_high)
        cispo_w = torch.clamp(r_t, min=low_b, max=high_b).detach()
        pg_token_loss = -(w_tim * cispo_w * eff_adv * cur)
        pg_loss_sum_t = pg_token_loss.sum()
        clipped_tokens = int(((r_t < low_b) | (r_t > high_b)).sum().item())
        seq_clipped = False
    elif cfg.policy_loss_mode == "grpo_tis":
        # Token-level PPO / DAPO Clip-Higher + Dual-Clip + TIM correction weight.
        eps_low = float(cfg.eps_low)
        eps_high = float(cfg.eps_high)
        r_t = torch.exp(torch.clamp(token_log_ratio, min=-10.0, max=10.0))
        r_clipped = torch.clamp(r_t, min=1.0 - eps_low, max=1.0 + eps_high)
        surr = torch.minimum(r_t * eff_adv, r_clipped * eff_adv)
        if eff_adv < 0.0:
            surr = torch.maximum(surr, torch.full_like(surr, float(cfg.dual_clip_c) * eff_adv))
        pg_token_loss = -(w_tim * surr)
        pg_loss_sum_t = pg_token_loss.sum()
        if eff_adv > 0.0:
            clipped_tokens = int((r_t > 1.0 + eps_high).sum().item())
        elif eff_adv < 0.0:
            clipped_tokens = int(((r_t < 1.0 - eps_low) | (r_t > float(cfg.dual_clip_c))).sum().item())
        else:
            clipped_tokens = 0
        seq_clipped = False
    else:
        raise ValueError(f"Unsupported policy_loss_mode={cfg.policy_loss_mode!r}")

    # 3. Schulman k3 KL penalty against frozen reference (strictly non-negative, outlier-clamped
    #    for 256-expert MoE routing-flip safety so single-token flips cannot emit exp(10) grad bombs).
    if cfg.beta_kl > 0.0:
        kl_clip = float(cfg.kl_log_ratio_clip)
        log_ref_ratio = torch.clamp(ref - cur, min=-kl_clip, max=kl_clip)
        kl_tok = torch.clamp(torch.exp(log_ref_ratio) - log_ref_ratio - 1.0, min=0.0)
        kl_sum_t = kl_tok.sum()
    else:
        kl_sum_t = torch.zeros((), dtype=torch.float32, device=cur.device)

    loss_sum = pg_loss_sum_t + float(cfg.beta_kl) * kl_sum_t
    return MoETurnRLOutput(
        loss_sum=loss_sum,
        num_tokens=L,
        pg_loss_sum=float(pg_loss_sum_t.detach().item()),
        kl_sum=float(kl_sum_t.detach().item()),
        seq_ratio=seq_ratio_val,
        clipped_tokens=clipped_tokens,
        seq_clipped=seq_clipped,
        mean_abs_engine_logp_diff=mean_abs_diff,
        max_abs_engine_logp_diff=max_abs_diff,
        mean_tim_correction=mean_tim_correction,
        uncapped_is_max=uncapped_is_max,
    )


def _strip_special_end_tokens(text: str) -> str:
    cleaned = text.strip()
    changed = True
    while changed:
        changed = False
        for tok in _SPECIAL_TRAILING_TOKENS:
            if cleaned.endswith(tok):
                cleaned = cleaned[: -len(tok)].rstrip()
                changed = True
    return cleaned


def _is_tool_json_object(obj: object) -> bool:
    if isinstance(obj, list):
        return any(_is_tool_json_object(item) for item in obj)
    if not isinstance(obj, dict):
        return False
    keys = set(obj.keys())
    if "name" in keys and bool(keys & {"arguments", "parameters", "params"}):
        return True
    if "function" in keys and isinstance(obj["function"], (str, dict)):
        return True
    if keys & {"tool", "tool_call", "tool_calls", "tool_name", "action_type"}:
        return True
    if "action" in keys and bool(keys & _JSON_ACTION_HINT_KEYS):
        return True
    return False


def _has_raw_json_tool_leakage(text: str) -> bool:
    if not text:
        return False
    candidates = [text]
    for m in _CODE_FENCE_RE.finditer(text):
        fenced = m.group(1).strip()
        if fenced:
            candidates.append(fenced)

    decoder = json.JSONDecoder()
    for cand in candidates:
        pos = 0
        while True:
            brace = cand.find("{", pos)
            if brace < 0:
                break
            try:
                parsed, end = decoder.raw_decode(cand, brace)
            except json.JSONDecodeError:
                if _TRUNCATED_JSON_TOOL_RE.match(cand[brace:]):
                    return True
                pos = brace + 1
                continue
            if _is_tool_json_object(parsed):
                return True
            pos = end
    return False


def _validate_single_tool_call_body(body: str) -> bool:
    inner = body.strip()
    m_fn = _FUNC_OPEN_RE.match(inner)
    if m_fn is None or not inner.endswith("</function>"):
        return False
    fn_content = inner[m_fn.end() : -len("</function>")]

    # Validate zero or more well-formed <parameter=NAME>VALUE</parameter> blocks.
    idx = 0
    n = len(fn_content)
    while idx < n:
        while idx < n and fn_content[idx].isspace():
            idx += 1
        if idx >= n:
            break
        m_param = _PARAM_OPEN_RE.match(fn_content[idx:])
        if m_param is None:
            return False
        val_start = idx + m_param.end()
        close_idx = fn_content.find("</parameter>", val_start)
        if close_idx < 0:
            return False
        val_text = fn_content[val_start:close_idx]
        if _TOOL_XML_MARKER_RE.search(val_text):
            return False
        idx = close_idx + len("</parameter>")
    return True


def _validate_payload(payload: str) -> str:
    """Return payload status: ``'clean_tool'``, ``'clean_terminal'``, ``'trailing_suffix'``, or ``'broken'``."""
    if not payload or not payload.strip():
        return "broken"

    if not _TOOL_XML_MARKER_RE.search(payload):
        if _has_raw_json_tool_leakage(payload):
            return "broken"
        return "clean_terminal"

    # Parse all top-level <tool_call>...</tool_call> blocks sequentially.
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    pos = 0
    n = len(payload)
    block_count = 0
    first_block = True

    while pos < n:
        next_open = payload.find(open_tag, pos)
        if next_open < 0:
            break
        prefix = payload[pos:next_open]
        if _TOOL_XML_MARKER_RE.search(prefix) or _has_raw_json_tool_leakage(prefix):
            return "broken"
        if not first_block and prefix.strip():
            # Non-whitespace junk between compound tool calls is a format violation.
            return "broken"
        first_block = False

        body_start = next_open + len(open_tag)
        next_close = payload.find(close_tag, body_start)
        if next_close < 0:
            return "broken"
        body = payload[body_start:next_close]
        if open_tag in body:
            return "broken"
        if not _validate_single_tool_call_body(body):
            return "broken"
        block_count += 1
        pos = next_close + len(close_tag)

    if block_count == 0:
        return "broken"

    suffix = payload[pos:]
    if _TOOL_XML_MARKER_RE.search(suffix) or _has_raw_json_tool_leakage(suffix):
        return "broken"
    if suffix.strip():
        return "trailing_suffix"
    return "clean_tool"


def compute_qwen4_format_reward(response_text: str, *, require_think: bool = True) -> float:
    """Deterministic Qwen4 XML format verifier in ``[0.0, 1.0]`` for Direct Zero-RL.

    Checks:
      1. Balanced ``<think>...</think>`` (or prompt-prefixed closing ``</think>``) with no
         unclosed or duplicated ``<think>`` blocks.
      2. Payload after ``</think>`` contains either one or more well-formed
         ``<tool_call><function=...>...</function></tool_call>`` blocks with balanced
         ``<parameter=...>...</parameter>`` tags, OR a non-empty plain terminal response
         without broken XML tags or raw JSON tool leakage.

    Returns ``1.0`` if spotless, ``0.5`` if partially valid (e.g., valid XML tool call without
    clean think closure when ``require_think=True``, or valid tool call with plain trailing
    suffix), and ``0.0`` for empty, broken XML, raw JSON tool leakage, or runaway unclosed think.
    """
    if not isinstance(response_text, str):
        return 0.0
    text = _strip_special_end_tokens(response_text)
    if not text:
        return 0.0

    n_open_think = text.count("<think>")
    n_close_think = text.count("</think>")

    think_status: str
    payload: str
    if n_open_think == 0 and n_close_think == 0:
        # Reject half-open/truncated think tags like "<think" or "</think".
        if "<think" in text or "</think" in text:
            return 0.0
        think_status = "missing"
        payload = text
    elif n_open_think == 0 and n_close_think == 1:
        # Prompt ended with "<think>\n", model cleanly closed with "</think>".
        close_idx = text.index("</think>")
        think_status = "clean"
        payload = text[close_idx + len("</think>") :]
    elif n_open_think == 1 and n_close_think == 1:
        open_idx = text.index("<think>")
        close_idx = text.index("</think>")
        if close_idx < open_idx or text[:open_idx].strip():
            return 0.0
        think_status = "clean"
        payload = text[close_idx + len("</think>") :]
    else:
        # Unclosed <think>, duplicate <think>, or extra </think>.
        return 0.0

    # Reject any residual malformed think fragments inside payload.
    if "<think" in payload or "</think" in payload:
        return 0.0

    payload_status = _validate_payload(payload)
    if payload_status == "broken":
        return 0.0

    if think_status == "clean":
        if payload_status in {"clean_tool", "clean_terminal"}:
            return 1.0
        if payload_status == "trailing_suffix":
            return 0.5
        return 0.0

    # think_status == "missing"
    if not require_think:
        if payload_status in {"clean_tool", "clean_terminal"}:
            return 1.0
        if payload_status == "trailing_suffix":
            return 0.5
        return 0.0

    # require_think=True but </think> is missing:
    # - Clean XML tool call clearly exited thinking -> partial credit (0.5).
    # - Plain text without </think> is indistinguishable from runaway unclosed <think> -> 0.0.
    if payload_status == "clean_tool":
        return 0.5
    return 0.0


def select_frontier_tasks(
    task_history: dict[str, list[float]],
    candidate_task_ids: list[str],
    budget: int,
    *,
    seed: int = 42,
    dead_patience: int = 3,
) -> list[str]:
    """ScaleCUA Frontier Sampling over candidate tasks with deterministic seeded selection.

    Buckets unique candidate tasks into 4 priority tiers:
      1. ``frontier``: seen tasks with ``0 < pass_rate < 1`` (highest priority).
      2. ``unseen``: never-attempted tasks (second priority; mixed with ``frontier`` up to a
         25% exploration reserve when ``budget >= 4`` so new tasks steadily enter every wave).
      3. ``dead_recent``: ``pass_rate == 0`` with fewer than ``dead_patience`` attempts.
      4. ``saturated_or_dead``: ``pass_rate == 1.0`` or ``pass_rate == 0.0`` for
         ``>= dead_patience`` attempts (lowest priority, only backfilled to meet ``budget``).

    Samples without replacement up to ``min(budget, len(unique_candidates))``.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(f"budget must be an int >= 0, got {budget!r}")
    if isinstance(dead_patience, bool) or not isinstance(dead_patience, int) or dead_patience < 1:
        raise ValueError(f"dead_patience must be an int >= 1, got {dead_patience!r}")

    unique_candidates = list(dict.fromkeys(candidate_task_ids))
    target = min(budget, len(unique_candidates))
    if target == 0:
        return []

    eps = 1e-9
    frontier: list[str] = []
    unseen: list[str] = []
    dead_recent_by_attempts: dict[int, list[str]] = {}
    saturated_or_dead: list[str] = []

    for tid in unique_candidates:
        hist = task_history.get(tid)
        if not hist:
            unseen.append(tid)
            continue
        n_obs = len(hist)
        pass_rate = sum(float(r) for r in hist) / float(n_obs)
        if eps < pass_rate < 1.0 - eps:
            frontier.append(tid)
        elif pass_rate <= eps:
            if n_obs < dead_patience:
                dead_recent_by_attempts.setdefault(n_obs, []).append(tid)
            else:
                saturated_or_dead.append(tid)
        else:
            saturated_or_dead.append(tid)

    rng = random.Random(seed)
    rng.shuffle(frontier)
    rng.shuffle(unseen)

    dead_recent: list[str] = []
    for n_obs in sorted(dead_recent_by_attempts.keys()):
        bucket = dead_recent_by_attempts[n_obs]
        rng.shuffle(bucket)
        dead_recent.extend(bucket)
    rng.shuffle(saturated_or_dead)

    # Mix frontier (dominant >=75% priority) with an unseen exploration reserve (~25% when
    # budget >= 4) so unseen tasks enter steadily even once len(frontier) >= budget.
    unseen_reserve = min(len(unseen), target // 4) if (frontier and unseen) else 0
    frontier_take = min(len(frontier), target - unseen_reserve)
    remaining_after_frontier = target - frontier_take
    unseen_take = min(len(unseen), remaining_after_frontier)

    selected: list[str] = []
    selected.extend(frontier[:frontier_take])
    selected.extend(unseen[:unseen_take])

    if len(selected) < target:
        need = target - len(selected)
        selected.extend(dead_recent[:need])
    if len(selected) < target:
        need = target - len(selected)
        selected.extend(saturated_or_dead[:need])

    return selected
