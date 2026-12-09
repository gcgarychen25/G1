"""Unit tests for Stage 7B/7C MoE RL objective suite (GSPO, CISPO, Score Centering, XML format reward, Frontier Sampling)."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import math

import pytest
import torch

from g1.training.online_rl.moe_objective import (
    MoERLConfig,
    MoETurnRLOutput,
    compute_moe_turn_loss,
    compute_qwen4_format_reward,
    compute_rloo_advantages,
    estimate_batch_tim_bias,
    select_frontier_tasks,
)
from g1.training.online_rl.objective import (
    RLObjectiveConfig,
    compute_rloo_tis_turn_loss,
)


def test_moe_rl_config_defaults_immutability_and_fail_closed_validation():
    cfg = MoERLConfig()
    cfg.validate()
    assert cfg.policy_loss_mode == "gspo"
    assert cfg.tim_correction_mode == "score_centering"
    assert cfg.advantage_mode == "grpo_std"
    assert cfg.loss_norm_mode == "trajectory_mean"
    assert cfg.eps_low == 0.20
    assert cfg.eps_high == 0.28
    assert cfg.cispo_eps_low == 0.20
    assert cfg.cispo_eps_high == 0.28
    assert cfg.tis_cap == 2.0
    assert cfg.dual_clip_c == 3.0
    assert cfg.score_center_clip == 2.0
    assert cfg.beta_kl == 0.002
    assert cfg.min_valid_group == 2
    assert cfg.var_eps == 1e-6
    assert cfg.format_reward_weight == 0.0

    with pytest.raises(FrozenInstanceError):
        cfg.beta_kl = 0.01  # type: ignore[misc]

    invalid_kwargs_list = [
        {"policy_loss_mode": "ppo"},
        {"tim_correction_mode": "magic"},
        {"advantage_mode": "gae"},
        {"loss_norm_mode": "sum"},
        {"eps_low": 0.0},
        {"eps_low": 1.0},
        {"eps_low": float("nan")},
        {"eps_high": 0.0},
        {"eps_high": 5.0},
        {"cispo_eps_low": 0.0},
        {"cispo_eps_low": 1.0},
        {"cispo_eps_high": -0.1},
        {"cispo_eps_high": float("inf")},
        {"tis_cap": 0.99},
        {"tis_cap": 0.0},
        {"dual_clip_c": 0.5},
        {"score_center_clip": 0.0},
        {"score_center_clip": -1.0},
        {"beta_kl": -1e-4},
        {"beta_kl": float("nan")},
        {"min_valid_group": 1},
        {"min_valid_group": True},
        {"var_eps": 0.0},
        {"format_reward_weight": -0.01},
        {"format_reward_weight": 1.01},
    ]
    for kwargs in invalid_kwargs_list:
        with pytest.raises(ValueError):
            MoERLConfig(**kwargs).validate()


def test_reexported_compute_rloo_advantages_works():
    adv, active = compute_rloo_advantages([1.0, 0.0, 0.0, 0.0], [True] * 4, advantage_mode="rloo")
    assert active is True
    assert adv == pytest.approx([1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0])

    adv_std, active_std = compute_rloo_advantages([1.0, 0.0, 0.0, 0.0], [True] * 4, advantage_mode="grpo_std")
    assert active_std is True
    assert adv_std[0] == pytest.approx(1.5, abs=1e-4)


def test_estimate_batch_tim_bias_token_weighted_and_edge_cases():
    assert estimate_batch_tim_bias([]) == 0.0
    assert estimate_batch_tim_bias([torch.empty(0), torch.empty(0)]) == 0.0

    # Turn 0 has 2 tokens (+1.0 each), Turn 1 has 6 tokens (+3.0 each), Turn 2 empty.
    # Token-weighted global mean = (2*1 + 6*3) / 8 = 2.5 (NOT turn average 2.0!).
    d0 = torch.tensor([1.0, 1.0], dtype=torch.bfloat16, requires_grad=True)
    d1 = torch.tensor([3.0] * 6, dtype=torch.float32)
    d2 = torch.empty(0, dtype=torch.float32)
    bias = estimate_batch_tim_bias([d0, d1, d2])
    assert bias == pytest.approx(2.5, abs=1e-5)

    with pytest.raises(ValueError):
        estimate_batch_tim_bias([torch.zeros((2, 2))])
    with pytest.raises(ValueError):
        estimate_batch_tim_bias([torch.tensor([0.1, float("nan")])])


def test_gspo_exact_per_token_gradient_and_sequence_clipping():
    # 1. Exact gradient identity: d(loss_sum)/d(cur_logp[t]) == -(w_tim_seq * seq_ratio * eff_adv)
    # even when individual token diffs vary widely around a moderate mean.
    cfg = MoERLConfig(
        policy_loss_mode="gspo",
        tim_correction_mode="none",
        eps_low=0.20,
        eps_high=0.28,
        beta_kl=0.0,
    )
    old_tr = torch.tensor([-2.0, -1.5, -0.8, -1.2], dtype=torch.float32)
    # Per-token log-ratios: [+0.5, -0.3, +0.4, -0.2] -> mean = +0.10 -> seq_ratio = exp(0.10) ~= 1.10517
    cur = (old_tr + torch.tensor([0.5, -0.3, 0.4, -0.2])).detach().requires_grad_(True)
    vllm_lp = old_tr.clone()
    ref_lp = old_tr.clone()

    out = compute_moe_turn_loss(cur, old_tr, vllm_lp, ref_lp, advantage=1.5, cfg=cfg, turn_weight=0.8)
    assert isinstance(out, MoETurnRLOutput)
    expected_seq_ratio = math.exp(0.10)
    eff_adv = 1.5 * 0.8
    assert out.num_tokens == 4
    assert out.seq_ratio == pytest.approx(expected_seq_ratio, rel=1e-5)
    assert out.seq_clipped is False
    assert out.clipped_tokens == 0
    assert out.pg_loss_sum == pytest.approx(-(expected_seq_ratio * eff_adv) * 4.0, rel=1e-5)
    assert out.kl_sum == 0.0

    out.loss_sum.backward()
    assert cur.grad is not None
    expected_grad = -(expected_seq_ratio * eff_adv)
    # Every single token receives the exact same sequence-level gradient!
    assert torch.allclose(cur.grad, torch.full((4,), expected_grad), atol=1e-5)

    # 2. Verify GSPO positive sequence clip zeroes gradient & sets seq_clipped=True, clipped_tokens=L
    # mean log-ratio = +0.40 -> seq_ratio = exp(0.40) ~= 1.4918 > 1.28
    cur_pos_clip = (old_tr + 0.40).detach().requires_grad_(True)
    out_pc = compute_moe_turn_loss(cur_pos_clip, old_tr, vllm_lp, ref_lp, advantage=1.0, cfg=cfg)
    assert out_pc.seq_clipped is True
    assert out_pc.clipped_tokens == 4
    assert out_pc.pg_loss_sum == pytest.approx(-(1.28 * 1.0) * 4.0, rel=1e-5)
    out_pc.loss_sum.backward()
    assert cur_pos_clip.grad is not None
    assert torch.allclose(cur_pos_clip.grad, torch.zeros(4), atol=1e-7)

    # 3. Verify GSPO negative lower sequence clip (seq_ratio < 1 - eps_low = 0.80)
    cur_neg_low = (old_tr - 0.50).detach().requires_grad_(True)
    out_nl = compute_moe_turn_loss(cur_neg_low, old_tr, vllm_lp, ref_lp, advantage=-1.0, cfg=cfg)
    assert out_nl.seq_clipped is True
    assert out_nl.clipped_tokens == 4
    assert out_nl.pg_loss_sum == pytest.approx(-(0.80 * (-1.0)) * 4.0, rel=1e-5)
    out_nl.loss_sum.backward()
    assert torch.allclose(cur_neg_low.grad, torch.zeros(4), atol=1e-7)

    # 4. Verify GSPO negative Dual-Clip guard (seq_ratio = exp(2.0) = 7.39 > dual_clip_c = 3.0)
    cur_neg_dual = (old_tr + 2.0).detach().requires_grad_(True)
    out_nd = compute_moe_turn_loss(cur_neg_dual, old_tr, vllm_lp, ref_lp, advantage=-1.2, cfg=cfg)
    assert out_nd.seq_clipped is True
    assert out_nd.clipped_tokens == 4
    assert out_nd.pg_loss_sum == pytest.approx(3.0 * 1.2 * 4.0, rel=1e-5)
    out_nd.loss_sum.backward()
    assert torch.allclose(cur_neg_dual.grad, torch.zeros(4), atol=1e-7)

    # 5. Negative advantage in (1 + eps_high, dual_clip_c) remains unclipped with exact GSPO grad
    # and scales cleanly by w_tim_seq under score_centering!
    cfg_sc = MoERLConfig(
        policy_loss_mode="gspo",
        tim_correction_mode="score_centering",
        eps_low=0.20,
        eps_high=0.28,
        dual_clip_c=3.0,
        beta_kl=0.0,
    )
    # seq_ratio = exp(0.693147) ~= 2.0 in (1.28, 3.0); engine_diff = [0.2, 0.2, 0.2, 0.2], bias = 0.0
    cur_neg_mid = (old_tr + math.log(2.0)).detach().requires_grad_(True)
    vllm_shifted = old_tr - 0.2
    out_nm = compute_moe_turn_loss(
        cur_neg_mid, old_tr, vllm_shifted, ref_lp, advantage=-1.0, cfg=cfg_sc, batch_tim_bias=0.0
    )
    assert out_nm.seq_clipped is False
    assert out_nm.clipped_tokens == 0
    expected_w_seq = math.exp(0.2)
    assert out_nm.mean_tim_correction == pytest.approx(expected_w_seq, rel=1e-5)
    out_nm.loss_sum.backward()
    # d(loss_sum)/d(cur_t) = -(w_tim_seq * seq_ratio * eff_adv) = +(exp(0.2) * 2.0)
    assert torch.allclose(cur_neg_mid.grad, torch.full((4,), expected_w_seq * 2.0), atol=1e-4)


def test_gspo_trajectory_mean_and_token_mean_scale_parity_at_on_policy():
    # At cur == old_tr, GSPO and GRPO-TIS must have identical loss_sum and identical gradients,
    # guaranteeing compatibility with both trajectory_mean (1/L_i) and token_mean denoms.
    old_tr = torch.tensor([-1.1, -0.4, -2.3, -0.7, -1.8], dtype=torch.float32)
    cur_gspo = old_tr.clone().requires_grad_(True)
    cur_grpo = old_tr.clone().requires_grad_(True)

    cfg_gspo = MoERLConfig(policy_loss_mode="gspo", tim_correction_mode="none", beta_kl=0.01)
    cfg_grpo = MoERLConfig(policy_loss_mode="grpo_tis", tim_correction_mode="none", beta_kl=0.01)
    ref_lp = old_tr - 0.15

    out_g = compute_moe_turn_loss(cur_gspo, old_tr, old_tr, ref_lp, advantage=0.75, cfg=cfg_gspo)
    out_r = compute_moe_turn_loss(cur_grpo, old_tr, old_tr, ref_lp, advantage=0.75, cfg=cfg_grpo)
    assert out_g.loss_sum.item() == pytest.approx(out_r.loss_sum.item(), rel=1e-6)
    assert out_g.pg_loss_sum == pytest.approx(out_r.pg_loss_sum, rel=1e-6)
    assert out_g.kl_sum == pytest.approx(out_r.kl_sum, rel=1e-6)

    (out_g.loss_sum / 5.0).backward()
    (out_r.loss_sum / 5.0).backward()
    assert torch.allclose(cur_gspo.grad, cur_grpo.grad, atol=1e-6)


def test_cispo_preserves_nonzero_gradient_on_clipped_tokens():
    cfg_cispo = MoERLConfig(
        policy_loss_mode="cispo",
        tim_correction_mode="none",
        cispo_eps_low=0.20,
        cispo_eps_high=0.28,
        beta_kl=0.0,
    )
    cfg_grpo = MoERLConfig(
        policy_loss_mode="grpo_tis",
        tim_correction_mode="none",
        eps_low=0.20,
        eps_high=0.28,
        beta_kl=0.0,
    )

    old_tr = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)
    # Token 0: r_0 = exp(+2.0) = 7.39 (> 1.28, upper clipped!)
    # Token 1: r_1 = exp(0.0)  = 1.00 (unclipped)
    # Token 2: r_2 = exp(-3.0) = 0.05 (< 0.80, lower clipped!)
    diffs = torch.tensor([2.0, 0.0, -3.0], dtype=torch.float32)
    cur_c = (old_tr + diffs).detach().requires_grad_(True)
    cur_g = (old_tr + diffs).detach().requires_grad_(True)

    out_c = compute_moe_turn_loss(cur_c, old_tr, old_tr, old_tr, advantage=1.5, cfg=cfg_cispo)
    out_g = compute_moe_turn_loss(cur_g, old_tr, old_tr, old_tr, advantage=1.5, cfg=cfg_grpo)

    assert out_c.clipped_tokens == 2
    assert out_c.seq_clipped is False
    out_c.loss_sum.backward()
    out_g.loss_sum.backward()

    # CISPO gradient flows cleanly on ALL 3 tokens with detached clipped weights [1.28, 1.0, 0.80]!
    expected_cispo_grad = -torch.tensor([1.28, 1.0, 0.80]) * 1.5
    assert cur_c.grad is not None
    assert torch.allclose(cur_c.grad, expected_cispo_grad, atol=1e-5)
    # In contrast, PPO/GRPO zeroes token 0's gradient completely when upper-clipped!
    assert cur_g.grad is not None
    assert cur_g.grad[0].item() == pytest.approx(0.0, abs=1e-7)

    # Also verify negative advantage: gradient pushes logp DOWN on every token even when clipped
    cur_c_neg = (old_tr + diffs).detach().requires_grad_(True)
    out_cn = compute_moe_turn_loss(cur_c_neg, old_tr, old_tr, old_tr, advantage=-2.0, cfg=cfg_cispo)
    out_cn.loss_sum.backward()
    assert torch.allclose(cur_c_neg.grad, torch.tensor([1.28, 1.0, 0.80]) * 2.0, atol=1e-5)


def test_grpo_tis_exact_parity_with_stage3_objective():
    moe_cfg = MoERLConfig(
        policy_loss_mode="grpo_tis",
        tim_correction_mode="tis",
        eps_low=0.20,
        eps_high=0.28,
        tis_cap=2.0,
        dual_clip_c=3.0,
        beta_kl=0.02,
    )
    ref_cfg = RLObjectiveConfig(
        eps_low=0.20,
        eps_high=0.28,
        tis_cap=2.0,
        dual_clip_c=3.0,
        beta_kl=0.02,
    )
    old_tr = torch.tensor([-1.2, -0.5, -2.1, -0.9], dtype=torch.float32)
    vllm_lp = torch.tensor([-4.2, -0.5, -1.8, -1.4], dtype=torch.float32)
    ref_lp = torch.tensor([-1.0, -0.7, -2.0, -1.1], dtype=torch.float32)

    for adv in (1.25, -1.5):
        cur1 = (old_tr + torch.tensor([0.35, -0.1, 1.8, -0.4])).detach().requires_grad_(True)
        cur2 = cur1.detach().clone().requires_grad_(True)
        o_moe = compute_moe_turn_loss(cur1, old_tr, vllm_lp, ref_lp, advantage=adv, cfg=moe_cfg, turn_weight=1.1)
        o_s3 = compute_rloo_tis_turn_loss(cur2, old_tr, vllm_lp, ref_lp, advantage=adv, cfg=ref_cfg, turn_weight=1.1)
        assert o_moe.loss_sum.item() == pytest.approx(o_s3.loss_sum.item(), rel=1e-6)
        assert o_moe.pg_loss_sum == pytest.approx(o_s3.pg_loss_sum, rel=1e-6)
        assert o_moe.kl_sum == pytest.approx(o_s3.kl_sum, rel=1e-6)
        assert o_moe.mean_tim_correction == pytest.approx(o_s3.mean_tis_weight, rel=1e-6)
        assert o_moe.max_abs_engine_logp_diff == pytest.approx(o_s3.max_abs_engine_logp_diff, rel=1e-6)
        o_moe.loss_sum.backward()
        o_s3.loss_sum.backward()
        assert torch.allclose(cur1.grad, cur2.grad, atol=1e-6)


def test_score_centering_cancels_constant_tim_bias_and_bounds_router_flips():
    # Constant systematic TIM offset (like Stage 7A's +0.4961 drift across a batch):
    # Score Centering must cancel it IDENTICALLY -> w_tim == 1.0, zero gradient distortion!
    for const_bias in (0.4961, -0.75):
        old_tr_a = torch.tensor([-1.0, -1.5, -2.0], dtype=torch.float32)
        vllm_a = old_tr_a - const_bias
        old_tr_b = torch.tensor([-0.8, -1.2], dtype=torch.float32)
        vllm_b = old_tr_b - const_bias

        batch_bias = estimate_batch_tim_bias([old_tr_a - vllm_a, old_tr_b - vllm_b])
        assert batch_bias == pytest.approx(const_bias, abs=1e-6)

        cur_sc = (old_tr_a + 0.05).detach().requires_grad_(True)
        cur_none = cur_sc.detach().clone().requires_grad_(True)
        cur_tis = cur_sc.detach().clone().requires_grad_(True)

        cfg_sc = MoERLConfig(policy_loss_mode="gspo", tim_correction_mode="score_centering", beta_kl=0.0)
        cfg_none = MoERLConfig(policy_loss_mode="gspo", tim_correction_mode="none", beta_kl=0.0)
        cfg_tis = MoERLConfig(policy_loss_mode="gspo", tim_correction_mode="tis", beta_kl=0.0)

        out_sc = compute_moe_turn_loss(
            cur_sc, old_tr_a, vllm_a, old_tr_a, advantage=1.0, cfg=cfg_sc, batch_tim_bias=batch_bias
        )
        out_none = compute_moe_turn_loss(
            cur_none, old_tr_a, vllm_a, old_tr_a, advantage=1.0, cfg=cfg_none
        )
        out_tis = compute_moe_turn_loss(
            cur_tis, old_tr_a, vllm_a, old_tr_a, advantage=1.0, cfg=cfg_tis
        )

        assert out_sc.mean_tim_correction == pytest.approx(1.0, abs=1e-6)
        assert out_sc.pg_loss_sum == pytest.approx(out_none.pg_loss_sum, rel=1e-6)
        assert out_sc.mean_abs_engine_logp_diff == pytest.approx(abs(const_bias), abs=1e-6)
        assert out_sc.max_abs_engine_logp_diff == pytest.approx(abs(const_bias), abs=1e-6)
        assert out_sc.uncapped_is_max == pytest.approx(math.exp(const_bias), rel=1e-5)

        # Standard TIS suffers systematic bias exp(const_bias) != 1.0
        assert out_tis.mean_tim_correction == pytest.approx(min(math.exp(const_bias), 2.0), rel=1e-5)
        assert abs(out_tis.mean_tim_correction - 1.0) > 0.4

        out_sc.loss_sum.backward()
        out_none.loss_sum.backward()
        assert torch.allclose(cur_sc.grad, cur_none.grad, atol=1e-6)

    # Router-flip outlier test: huge +4.1 / -4.1 MoE routing spikes (exp(4.1) ~= 60.3x)
    # must be symmetrically bounded in [1/tis_cap, tis_cap] under score_centering!
    old_tr = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float32)
    noise = torch.tensor([0.5 + 4.1, 0.5 - 4.1, 0.5 + 0.1, 0.5 - 0.1], dtype=torch.float32)
    vllm_lp = old_tr - noise
    bias = estimate_batch_tim_bias([old_tr - vllm_lp])
    assert bias == pytest.approx(0.5, abs=1e-5)

    cfg_sc = MoERLConfig(
        policy_loss_mode="cispo",
        tim_correction_mode="score_centering",
        tis_cap=2.0,
        score_center_clip=2.0,
        beta_kl=0.0,
    )
    cur = old_tr.clone().requires_grad_(True)
    out = compute_moe_turn_loss(cur, old_tr, vllm_lp, old_tr, advantage=1.0, cfg=cfg_sc, batch_tim_bias=bias)
    assert out.uncapped_is_max == pytest.approx(math.exp(4.6), rel=1e-4)
    # Centered weights are [2.0, 0.5, exp(0.1), exp(-0.1)]
    expected_w = torch.tensor([2.0, 0.5, math.exp(0.1), math.exp(-0.1)])
    assert out.mean_tim_correction == pytest.approx(float(expected_w.mean().item()), rel=1e-5)
    out.loss_sum.backward()
    assert torch.allclose(cur.grad, -expected_w, atol=1e-5)


def test_r3_and_none_tim_modes_keep_unit_weight_with_diagnostics():
    old_tr = torch.tensor([-1.0, -2.0], dtype=torch.float32)
    vllm_lp = torch.tensor([-4.0, -1.0], dtype=torch.float32)
    for mode in ("r3", "none"):
        cfg = MoERLConfig(policy_loss_mode="gspo", tim_correction_mode=mode, beta_kl=0.0)
        cur = old_tr.clone().requires_grad_(True)
        out = compute_moe_turn_loss(cur, old_tr, vllm_lp, old_tr, advantage=1.0, cfg=cfg, batch_tim_bias=1.0)
        assert out.mean_tim_correction == pytest.approx(1.0)
        assert out.max_abs_engine_logp_diff == pytest.approx(3.0)
        assert out.mean_abs_engine_logp_diff == pytest.approx(2.0)
        assert out.uncapped_is_max == pytest.approx(math.exp(3.0), rel=1e-5)


def test_schulman_k3_kl_empty_turn_bf16_zero_adv_and_error_guards():
    # 1. Schulman k3 KL is strictly non-negative and zero at cur == ref
    cfg = MoERLConfig(policy_loss_mode="gspo", tim_correction_mode="score_centering", beta_kl=0.05)
    cur = torch.tensor([-0.3, -2.5, -1.0], dtype=torch.float32, requires_grad=True)
    ref = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)
    out = compute_moe_turn_loss(cur, cur.detach(), cur.detach(), ref, advantage=0.0, cfg=cfg)
    assert out.kl_sum > 0.0
    assert out.pg_loss_sum == pytest.approx(0.0, abs=1e-7)
    out.loss_sum.backward()
    assert cur.grad is not None
    # d(k3)/d(cur) = 1 - exp(ref - cur): positive when cur > ref (push down), negative when cur < ref (push up), 0 at eq
    assert cur.grad[0].item() > 0.0
    assert cur.grad[1].item() < 0.0
    assert cur.grad[2].item() == pytest.approx(0.0, abs=1e-7)

    # 2. Empty turn L == 0 returns differentiable 0.0 and neutral telemetry
    empty = torch.empty(0, dtype=torch.float32, requires_grad=True)
    out_empty = compute_moe_turn_loss(empty, empty.detach(), empty.detach(), empty.detach(), advantage=1.0, cfg=cfg)
    assert out_empty.num_tokens == 0
    assert out_empty.loss_sum.item() == 0.0
    assert out_empty.seq_ratio == 1.0
    assert out_empty.mean_tim_correction == 1.0
    assert out_empty.uncapped_is_max == 1.0
    assert out_empty.seq_clipped is False
    out_empty.loss_sum.backward()
    assert empty.grad is not None and empty.grad.shape == (0,)

    # 3. Advantage == 0.0 with beta_kl == 0.0 still supports backward across all 3 policy modes + BF16
    for mode in ("gspo", "cispo", "grpo_tis"):
        cfg0 = MoERLConfig(policy_loss_mode=mode, tim_correction_mode="score_centering", beta_kl=0.0)
        cur_bf16 = torch.tensor([-1.0, -2.0], dtype=torch.bfloat16, requires_grad=True)
        out0 = compute_moe_turn_loss(cur_bf16, cur_bf16.detach(), cur_bf16.detach(), cur_bf16.detach(), advantage=0.0, cfg=cfg0)
        assert out0.loss_sum.dtype == torch.float32
        out0.loss_sum.backward()
        assert cur_bf16.grad is not None
        assert torch.isfinite(cur_bf16.grad).all()

    # 4. Extreme logp gaps remain strictly finite (no NaN/Inf overflow)
    cur_ext = torch.tensor([-50.0, -0.01], dtype=torch.float32, requires_grad=True)
    out_ext = compute_moe_turn_loss(
        cur_ext,
        torch.tensor([-0.01, -50.0]),
        torch.tensor([-50.0, -0.01]),
        torch.tensor([-0.01, -50.0]),
        advantage=-1.0,
        cfg=cfg,
    )
    assert torch.isfinite(out_ext.loss_sum)
    out_ext.loss_sum.backward()
    assert torch.isfinite(cur_ext.grad).all()

    # 5. Shape mismatch & non-finite inputs fail closed
    with pytest.raises(ValueError):
        compute_moe_turn_loss(torch.zeros((2, 2)), torch.zeros((2, 2)), torch.zeros((2, 2)), torch.zeros((2, 2)), 1.0, cfg)
    with pytest.raises(ValueError):
        compute_moe_turn_loss(torch.zeros(2), torch.zeros(3), torch.zeros(2), torch.zeros(2), 1.0, cfg)
    with pytest.raises(ValueError):
        compute_moe_turn_loss(torch.tensor([float("nan")]), torch.zeros(1), torch.zeros(1), torch.zeros(1), 1.0, cfg)
    with pytest.raises(ValueError):
        compute_moe_turn_loss(torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), float("nan"), cfg)


def test_qwen4_format_reward_spotless_cases():
    # 1. Explicit <think>...</think> + standard Qwen4 XML tool call
    resp_full = (
        "<think>\nI see the File menu at [42, 18]. Let me click it.\n</think>\n"
        "<tool_call>\n"
        "<function=computer_use>\n"
        "<parameter=action>\nleft_click\n</parameter>\n"
        "<parameter=coordinate>\n[42, 18]\n</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>"
    )
    assert compute_qwen4_format_reward(resp_full) == 1.0

    # 2. Prompt-prefixed <think>: only closing </think> in generated response
    resp_prefixed = (
        "Need to type the formula into cell B2.\n"
        "</think>\n"
        "<tool_call>\n"
        "<function=computer_use>\n"
        "<parameter=action>type</parameter>\n"
        "<parameter=text>=IF(A1<10, \"low\", \"high\")</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    assert compute_qwen4_format_reward(resp_prefixed) == 1.0

    # 3. Compound multi-<tool_call> turn & zero-parameter function call
    resp_compound = (
        "<think>Move and click.</think>\n"
        "<tool_call><function=computer_use><parameter=action>mouse_move</parameter></function></tool_call>\n"
        "<tool_call><function=screenshot></function></tool_call>"
    )
    assert compute_qwen4_format_reward(resp_compound) == 1.0

    # 4. Mentioning <tool_call> inside <think> prose must NOT trigger false failure
    resp_mention = (
        "<think>I should emit a <tool_call> to press Enter.</think>\n"
        "<tool_call><function=computer_use><parameter=action>key</parameter></function></tool_call>"
    )
    assert compute_qwen4_format_reward(resp_mention) == 1.0

    # 5. Clean plain terminal response (including innocent non-tool JSON mention)
    assert compute_qwen4_format_reward("<think>Task verified.</think>\nDone.") == 1.0
    assert compute_qwen4_format_reward("All done.\n</think>\nUpdated config to {\"name\": \"Alice\", \"role\": \"admin\"}.") == 1.0

    # 6. Multiline HTML / comparison operators inside <parameter=text> stay spotless
    resp_html_param = (
        "<think>Insert HTML snippet.</think>\n"
        "<tool_call>\n"
        "<function=computer_use>\n"
        "<parameter=action>type</parameter>\n"
        "<parameter=text>\n<div>a < b && c > d</div>\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    assert compute_qwen4_format_reward(resp_html_param) == 1.0

    # 7. require_think=False accepts direct spotless XML tool call or terminal response
    direct_tool = "<tool_call><function=computer_use><parameter=action>left_click</parameter></function></tool_call>"
    assert compute_qwen4_format_reward(direct_tool, require_think=False) == 1.0
    assert compute_qwen4_format_reward("Done.", require_think=False) == 1.0


def test_qwen4_format_reward_partial_and_broken_cases():
    # Partial (0.5): valid XML tool call without </think> when require_think=True
    no_think_tool = (
        "<tool_call>\n"
        "<function=computer_use>\n"
        "<parameter=action>left_click</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    assert compute_qwen4_format_reward(no_think_tool, require_think=True) == 0.5
    assert compute_qwen4_format_reward("Clicking the button.\n" + no_think_tool, require_think=True) == 0.5

    # Partial (0.5): spotless think + valid tool call + plain trailing suffix violation
    trailing_suffix = "<think>Click OK.</think>\n" + no_think_tool + "\nDone clicking."
    assert compute_qwen4_format_reward(trailing_suffix, require_think=True) == 0.5

    # Broken (0.0): empty, whitespace, special-token-only, empty payload after </think>
    for bad in [
        "",
        "   \n\t  ",
        "<|im_end|>",
        "<think>Finished thinking.</think>   ",
        "Finished thinking.</think>\n<|im_end|>",
    ]:
        assert compute_qwen4_format_reward(bad) == 0.0

    # Broken (0.0): runaway unclosed think (explicit <think> or implicit prompt-opened think)
    assert compute_qwen4_format_reward("<think>I am thinking forever...") == 0.0
    assert compute_qwen4_format_reward("<think>Unclosed " + no_think_tool) == 0.0
    assert compute_qwen4_format_reward("I am still thinking without closing tag...", require_think=True) == 0.0
    assert compute_qwen4_format_reward("</think>reversed<think>tag") == 0.0
    assert compute_qwen4_format_reward("<think>a</think><think>b</think>Done.") == 0.0
    assert compute_qwen4_format_reward("stray prefix <think>a</think>Done.") == 0.0

    # Broken (0.0): malformed XML tool tags & JSON-in-tool_call
    broken_xml_cases = [
        "<think>ok</think>\n<tool_call><function=click><parameter=x>10</parameter>",
        "<think>ok</think>\n<tool_call><function=click></tool_call>",
        "<think>ok</think>\n<tool_call><parameter=x>10</parameter></tool_call>",
        "<think>ok</think>\n<tool_call><function=click><parameter=x>10</function></tool_call>",
        "<think>ok</think>\n<tool_call><function=></function></tool_call>",
        "<think>ok</think>\n<tool_call><function=click><parameter=>10</parameter></function></tool_call>",
        "<think>ok</think>\n<tool_call><function=click>stray text<parameter=x>10</parameter></function></tool_call>",
        "<think>ok</think>\n<tool_call>{\"name\": \"click\", \"arguments\": {}}</tool_call>",
        "<think>ok</think>\n<function=click></function>",
        "<think>ok</think>\n<tool_call",
        "<think>ok</think>\n<tool_call><function=a></function><function=b></function></tool_call>",
        "<think>ok</think>\n<tool_call><function=a></function></tool_call> junk <tool_call><function=b></function></tool_call>",
    ]
    for case in broken_xml_cases:
        assert compute_qwen4_format_reward(case) == 0.0, f"Expected 0.0 for {case!r}"

    # Broken (0.0): stray raw JSON tool leakage (raw, fenced, or truncated)
    json_leakage_cases = [
        '<think>ok</think>\n{"name": "computer_use", "arguments": {"action": "left_click"}}',
        '<think>ok</think>\n```json\n{"action": "left_click", "coordinate": [100, 200]}\n```',
        '<think>ok</think>\n{"function": "computer_use", "parameters": {"action": "key"}}',
        '<think>ok</think>\n{"name": "computer_use", "arguments": {"action": ',
    ]
    for case in json_leakage_cases:
        assert compute_qwen4_format_reward(case) == 0.0, f"Expected 0.0 for {case!r}"


def test_select_frontier_tasks_priority_mixing_patience_and_determinism():
    frontier_ids = [f"f_{i}" for i in range(10)]
    unseen_ids = [f"u_{i}" for i in range(10)]
    dead_recent_1 = [f"dr1_{i}" for i in range(3)]
    dead_recent_2 = [f"dr2_{i}" for i in range(3)]
    dead_old = [f"dold_{i}" for i in range(4)]
    sat_ids = [f"sat_{i}" for i in range(4)]

    history: dict[str, list[float]] = {}
    for tid in frontier_ids:
        history[tid] = [1.0, 0.0]
    history["u_0"] = []  # empty list -> still unseen
    for tid in dead_recent_1:
        history[tid] = [0.0]  # 1 < dead_patience=3 -> dead_recent
    for tid in dead_recent_2:
        history[tid] = [0.0, 0.0]  # 2 < dead_patience=3 -> dead_recent
    for tid in dead_old:
        history[tid] = [0.0, 0.0, 0.0]  # 3 >= dead_patience=3 -> saturated_or_dead
    for tid in sat_ids:
        history[tid] = [1.0, 1.0]  # pass_rate == 1.0 -> saturated_or_dead

    candidates = sat_ids + dead_old + dead_recent_2 + dead_recent_1 + unseen_ids + frontier_ids + ["f_0", "u_1"]

    # 1. Budget=8: frontier dominates (6/8 = 75%), unseen enters steadily (2/8 = 25%), ZERO dead/saturated!
    pick8 = select_frontier_tasks(history, candidates, budget=8, seed=42, dead_patience=3)
    assert len(pick8) == 8
    assert len(set(pick8)) == 8
    n_f = sum(t in frontier_ids for t in pick8)
    n_u = sum(t in unseen_ids for t in pick8)
    assert n_f == 6 and n_u == 2
    assert not any(t in (dead_recent_1 + dead_recent_2 + dead_old + sat_ids) for t in pick8)

    # 2. Determinism for same seed & variation across seeds
    assert pick8 == select_frontier_tasks(history, candidates, budget=8, seed=42, dead_patience=3)
    pick8_alt = select_frontier_tasks(history, candidates, budget=8, seed=99, dead_patience=3)
    assert len(pick8_alt) == 8 and pick8_alt != pick8

    # 3. Budget=23: takes all 10 frontier + all 10 unseen + 3 dead_recent (preferring 1-attempt before 2-attempt), 0 sat/dead_old
    pick23 = select_frontier_tasks(history, candidates, budget=23, seed=42, dead_patience=3)
    assert len(pick23) == 23
    assert set(frontier_ids).issubset(pick23)
    assert set(unseen_ids).issubset(pick23)
    assert set(dead_recent_1).issubset(pick23)
    assert not any(t in (dead_old + sat_ids) for t in pick23)

    # 4. Budget=30: takes all frontier + unseen + dead_recent (26), backfills 4 from saturated_or_dead
    pick30 = select_frontier_tasks(history, candidates, budget=30, seed=42, dead_patience=3)
    assert len(pick30) == 30
    assert set(frontier_ids + unseen_ids + dead_recent_1 + dead_recent_2).issubset(pick30)
    assert sum(t in (dead_old + sat_ids) for t in pick30) == 4

    # 5. Budget > unique candidates returns exact deduplicated count (34)
    pick_all = select_frontier_tasks(history, candidates, budget=100, seed=42, dead_patience=3)
    assert len(pick_all) == 34 and len(set(pick_all)) == 34

    # 6. Budget == 0, empty candidates, small-budget frontier dominance, spillover to unseen, partial reward, dead_patience=2
    assert select_frontier_tasks(history, candidates, budget=0) == []
    assert select_frontier_tasks(history, [], budget=5) == []
    pick2 = select_frontier_tasks(history, candidates, budget=2, seed=42, dead_patience=3)
    assert len(pick2) == 2 and all(t in frontier_ids for t in pick2)
    # When fewer frontier tasks exist than 75% share, unseen cleanly absorbs remaining slots
    small_frontier_cands = frontier_ids[:2] + unseen_ids + dead_recent_1
    pick10 = select_frontier_tasks(history, small_frontier_cands, budget=10, seed=42, dead_patience=3)
    assert len(pick10) == 10
    assert set(frontier_ids[:2]).issubset(pick10)
    assert sum(t in unseen_ids for t in pick10) == 8
    partial_hist = {"p": [0.4], "s": [1.0], "d": [0.0, 0.0]}
    assert select_frontier_tasks(partial_hist, ["s", "d", "p"], budget=1, seed=7, dead_patience=2) == ["p"]

    with pytest.raises(ValueError):
        select_frontier_tasks(history, candidates, budget=-1)
    with pytest.raises(ValueError):
        select_frontier_tasks(history, candidates, budget=4, dead_patience=0)


def test_kl_log_ratio_clip_bounds_moe_routing_flip_outlier():
    # Single 256-expert top-8 routing flip with ref - cur = 9.6 must be safely bounded by
    # kl_log_ratio_clip=5.0 instead of emitting an exp(9.6) ~= 14,765 KL gradient bomb.
    ref = torch.tensor([-0.5, -0.5, -0.5, -0.5], dtype=torch.float32)
    cur_safe = torch.tensor([-10.1, -0.52, -0.49, -0.51], dtype=torch.float32, requires_grad=True)
    cfg_safe = MoERLConfig(policy_loss_mode="cispo", tim_correction_mode="none", beta_kl=0.01, kl_log_ratio_clip=5.0)
    out_safe = compute_moe_turn_loss(cur_safe, ref, ref, ref, advantage=0.0, cfg=cfg_safe)
    expected_cap = math.exp(5.0) - 5.0 - 1.0
    assert out_safe.kl_sum < expected_cap + 0.05
    out_safe.loss_sum.backward()
    assert cur_safe.grad is not None
    # Clamped outlier token produces 0 KL gradient explosion; non-outlier tokens stay smoothly bounded
    assert abs(float(cur_safe.grad[0].item())) == 0.0
    assert all(abs(float(g)) < 0.01 for g in cur_safe.grad.tolist())

    with pytest.raises(ValueError):
        MoERLConfig(kl_log_ratio_clip=0.0).validate()

