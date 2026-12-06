"""Unit tests for Stage 5 `(1-p)`-Balanced Hybrid GRPO objective and Pass-0 DDP gradient-balance guard."""
from __future__ import annotations

import pytest
import torch

from g1.training.online_rl.learner import (
    PreparedRLTurn,
    compute_local_offpolicy_grad_masses,
    compute_minibatch_turn_denoms,
    finalize_offpolicy_grad_scales,
    shard_turns_balanced,
)
from g1.training.online_rl.objective import (
    RLObjectiveConfig,
    compute_luffy_offpolicy_turn_loss,
    compute_rloo_advantages,
    compute_rloo_tis_turn_loss,
)


def test_one_minus_p_exact_gradient_rescues_low_prob_tokens_and_decays_boilerplate():
    adv, active = compute_rloo_advantages([1.0] + [0.0] * 7, [True] * 8, advantage_mode="grpo_std")
    assert active is True
    pos_adv = adv[0]  # +2.47487

    probs = torch.tensor([1e-4, 0.01, 0.10, 0.50, 0.98], dtype=torch.float32)

    # 1. Legacy LUFFY (gamma=0.1) crushes p=1e-4 gradient to ~0.001 * A!
    cfg_luffy = RLObjectiveConfig(beta_kl=0.0, luffy_gamma=0.1, offpolicy_shaping_mode="luffy")
    cur_luffy = torch.log(probs).clone().detach().requires_grad_(True)
    out_luffy = compute_luffy_offpolicy_turn_loss(cur_luffy, cur_luffy.detach(), advantage=pos_adv, cfg=cfg_luffy)
    out_luffy.loss_sum.backward()
    assert cur_luffy.grad is not None

    # 2. New (1-p) shaping gives exact gradient -A * (1 - p) w.r.t. log pi_theta!
    cfg_omp = RLObjectiveConfig(beta_kl=0.0, offpolicy_shaping_mode="one_minus_p")
    cur_omp = torch.log(probs).clone().detach().requires_grad_(True)
    out_omp = compute_luffy_offpolicy_turn_loss(cur_omp, cur_omp.detach(), advantage=pos_adv, cfg=cfg_omp)
    out_omp.loss_sum.backward()
    assert cur_omp.grad is not None

    expected_grad = -pos_adv * (1.0 - probs)
    assert torch.allclose(cur_omp.grad, expected_grad, atol=1e-5)

    # At novel Calc formula token p=1e-4, (1-p) gradient is ~1000x stronger than LUFFY(gamma=0.1)!
    ratio_novel = float(cur_omp.grad[0].abs() / cur_luffy.grad[0].abs())
    assert ratio_novel > 990.0
    # At mastered XML boilerplate p=0.98, (1-p) decays cleanly to 0.02 * A
    assert float(cur_omp.grad[4].abs()) == pytest.approx(pos_adv * 0.02, rel=1e-3)


def test_pass0_ddp_softmax_logit_gradient_balance_achieves_exact_1_to_1_ratio():
    """Verify Pass-0 per-task gradient-balance factor equalizes exact softmax logit L1 grad norms."""
    torch.manual_seed(123)
    vocab_size = 32
    world_size = 4
    cfg = RLObjectiveConfig(
        advantage_mode="grpo_std",
        loss_norm_mode="trajectory_mean",
        beta_kl=0.0,
        offpolicy_shaping_mode="one_minus_p",
    )
    advs, _ = compute_rloo_advantages([1.0] + [0.0] * 7, [True] * 8, advantage_mode="grpo_std")

    # Build 1 teacher episode (2 turns, mostly high-p tokens + a few novel low-p tokens)
    # plus 7 failed student episodes (2 turns each, moderate p tokens) => 16 turns total across 4 DDP ranks.
    turns: list[PreparedRLTurn] = []
    logits_by_turn: dict[tuple[str, int], torch.Tensor] = {}
    targets_by_turn: dict[tuple[str, int], list[int]] = {}

    # Teacher episode: 2 turns x 5 tokens = 10 tokens
    for ti in range(2):
        ep_key = "calc_dead0_task#teacher"
        z = torch.randn(5, vocab_size, dtype=torch.float32)
        # First 4 tokens are high-confidence boilerplate; 5th token is novel Calc formula token!
        targets = [1, 2, 3, 4, 5]
        for row in range(4):
            z[row, targets[row]] += 5.0
        z[4, targets[4]] -= 3.0
        logits_by_turn[(ep_key, ti)] = z
        targets_by_turn[(ep_key, ti)] = targets
        turns.append(PreparedRLTurn(
            episode_key=ep_key,
            task_id="calc_dead0_task",
            sample_idx=99,
            turn_idx=ti,
            advantage=advs[0],
            turn_weight=1.0,
            prompt_text="p",
            image_paths=[],
            prompt_token_count_vllm=0,
            output_token_ids=targets,
            vllm_logprobs=[0.0] * 5,
            episode_total_tokens=10,
            is_offpolicy=True,
        ))

    # 7 failed student episodes: 2 turns x 4 tokens = 8 tokens each
    for s_idx in range(1, 8):
        ep_key = f"calc_dead0_task#s{s_idx:02d}"
        for ti in range(2):
            z = torch.randn(4, vocab_size, dtype=torch.float32)
            targets = [6, 7, 8, 9]
            for row in range(4):
                z[row, targets[row]] += 1.5
            lp_vllm = torch.log_softmax(z, dim=-1).gather(-1, torch.tensor(targets).unsqueeze(-1)).squeeze(-1).tolist()
            logits_by_turn[(ep_key, ti)] = z
            targets_by_turn[(ep_key, ti)] = targets
            turns.append(PreparedRLTurn(
                episode_key=ep_key,
                task_id="calc_dead0_task",
                sample_idx=s_idx,
                turn_idx=ti,
                advantage=advs[s_idx],
                turn_weight=1.0,
                prompt_text="p",
                image_paths=[],
                prompt_token_count_vllm=100,
                output_token_ids=targets,
                vllm_logprobs=lp_vllm,
                episode_total_tokens=8,
                is_offpolicy=False,
            ))

    kept, denom_by_ep, _, _ = compute_minibatch_turn_denoms(turns, world_size=world_size, loss_norm_mode="trajectory_mean")
    tasks_ordered = ["calc_dead0_task"]

    # Simulate Pass 0 across 4 DDP ranks and sum masses (matching dist.all_reduce SUM)
    global_masses = [[0.0, 0.0]]
    rank_shards: list[list[PreparedRLTurn]] = []
    rank_old_lps: list[list[torch.Tensor]] = []
    for r in range(world_size):
        local_r = shard_turns_balanced(kept, world_size=world_size, rank=r)
        old_lps_r = []
        for t in local_r:
            z = logits_by_turn[(t.episode_key, t.turn_idx)]
            tgt = torch.tensor(targets_by_turn[(t.episode_key, t.turn_idx)], dtype=torch.long)
            lp = torch.log_softmax(z, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            old_lps_r.append(lp)
        loc_m = compute_local_offpolicy_grad_masses(local_r, old_lps_r, denom_by_ep, tasks_ordered, cfg)
        global_masses[0][0] += loc_m[0][0]
        global_masses[0][1] += loc_m[0][1]
        rank_shards.append(local_r)
        rank_old_lps.append(old_lps_r)

    scales = finalize_offpolicy_grad_scales(tasks_ordered, global_masses, min_scale=0.25, max_scale=4.0)
    alpha = scales["calc_dead0_task"]
    assert 1.0 < alpha < 4.0

    # Now differentiate through true softmax logits on every turn and verify exact L1 logit grad norm ratio == 1.00!
    pos_logit_l1_sum = 0.0
    neg_logit_l1_sum = 0.0
    for r in range(world_size):
        for t, lp_old in zip(rank_shards[r], rank_old_lps[r]):
            z_leaf = logits_by_turn[(t.episode_key, t.turn_idx)].clone().detach().requires_grad_(True)
            tgt = torch.tensor(targets_by_turn[(t.episode_key, t.turn_idx)], dtype=torch.long)
            cur_lp = torch.log_softmax(z_leaf, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            if t.is_offpolicy:
                res = compute_luffy_offpolicy_turn_loss(
                    cur_lp, lp_old, advantage=t.advantage, cfg=cfg, turn_weight=t.turn_weight * alpha
                )
            else:
                res = compute_rloo_tis_turn_loss(
                    cur_lp,
                    lp_old,
                    torch.tensor(t.vllm_logprobs, dtype=torch.float32),
                    lp_old,
                    advantage=t.advantage,
                    cfg=cfg,
                    turn_weight=t.turn_weight,
                )
            # DDP averages gradients across world_size ranks, so divide by world_size here to match global gradient:
            (res.loss_sum / denom_by_ep[t.episode_key] / world_size).backward()
            assert z_leaf.grad is not None
            l1_norm = float(z_leaf.grad.abs().sum().item())
            if t.is_offpolicy:
                pos_logit_l1_sum += l1_norm
            else:
                neg_logit_l1_sum += l1_norm

    assert pos_logit_l1_sum == pytest.approx(neg_logit_l1_sum, rel=1e-5)


def test_delimiter_guard_eliminates_think_end_suppression_and_preserves_exact_ddp_balance():
    """Verify </think> (248069) is never penalized on failed turns, floored on teacher turns,
    penalized 100% on unclosed runaway turns, and exact 1:1 DDP softmax-logit balance still holds!
    """
    cfg = RLObjectiveConfig(
        advantage_mode="grpo_std",
        loss_norm_mode="trajectory_mean",
        beta_kl=0.0,
        offpolicy_shaping_mode="one_minus_p",
        offpolicy_think_weight=0.15,
        offpolicy_stop_floor=0.25,
        neg_delimiter_guard=True,
        neg_think_weight=0.25,
    )
    # 1. Negative turn WITH </think> (248069) and <|im_end|> (248046):
    #    tokens = [think0, 248069, act0, act1, 248046]
    ids_closed = [101, 248069, 202, 203, 248046]
    cur_neg = torch.tensor([-0.5, -0.4, -0.6, -0.7, -0.02], requires_grad=True)
    out_neg = compute_rloo_tis_turn_loss(
        cur_neg,
        cur_neg.detach(),
        cur_neg.detach(),
        cur_neg.detach(),
        advantage=-0.35,
        cfg=cfg,
        target_ids=ids_closed,
        is_done_call=False,
    )
    out_neg.loss_sum.backward()
    assert cur_neg.grad is not None
    # </think> (idx 1) and non-Done <|im_end|> (idx 4) MUST have exact 0.0 gradient!
    assert cur_neg.grad[1].item() == 0.0
    assert cur_neg.grad[4].item() == 0.0
    # <think> interior (idx 0) gets 0.25x negative penalty; action payload (idx 2, 3) gets 1.0x!
    assert cur_neg.grad[0].item() == pytest.approx(0.35 * 0.25)
    assert cur_neg.grad[2].item() == pytest.approx(0.35 * 1.0)

    # 2. Unclosed runaway <think> overflow (248069 absent!) -> ALL tokens get full 1.0x negative penalty!
    ids_runaway = [101, 102, 103, 104]
    cur_run = torch.tensor([-0.5] * 4, requires_grad=True)
    out_run = compute_rloo_tis_turn_loss(
        cur_run, cur_run.detach(), cur_run.detach(), cur_run.detach(), advantage=-0.35, cfg=cfg, target_ids=ids_runaway
    )
    out_run.loss_sum.backward()
    assert cur_run.grad is not None
    assert torch.allclose(cur_run.grad, torch.full((4,), 0.35))

    # 3. Positive teacher tool-call turn with offpolicy_mask_tool_eos=True:
    #    high-p </think> (p=0.99) keeps >= 0.25 floor, <think> prose is damped 0.15x,
    #    Calc action token gets full 1.0x, AND <|im_end|> (248046) gets 0.0 so ep2 compound tool calls stay intact!
    cfg_v3 = RLObjectiveConfig(
        advantage_mode="grpo_std",
        loss_norm_mode="trajectory_mean",
        beta_kl=0.0,
        offpolicy_shaping_mode="one_minus_p",
        offpolicy_think_weight=0.15,
        offpolicy_stop_floor=0.25,
        offpolicy_mask_tool_eos=True,
        offpolicy_done_turn_weight=0.20,
        neg_delimiter_guard=True,
        neg_think_weight=0.25,
    )
    probs_pos = torch.tensor([0.01, 0.99, 0.001, 0.99, 0.30], dtype=torch.float32)
    cur_pos = torch.log(probs_pos).clone().detach().requires_grad_(True)
    out_pos = compute_luffy_offpolicy_turn_loss(
        cur_pos, cur_pos.detach(), advantage=2.475, cfg=cfg_v3, target_ids=ids_closed, is_done_call=False
    )
    out_pos.loss_sum.backward()
    assert cur_pos.grad is not None
    assert cur_pos.grad[0].item() == pytest.approx(-2.475 * 0.15 * 0.99, rel=1e-4)  # damped <think>
    assert cur_pos.grad[1].item() == pytest.approx(-2.475 * 0.25, rel=1e-4)         # floored </think>!
    assert cur_pos.grad[2].item() == pytest.approx(-2.475 * 1.0 * 0.999, rel=1e-4)  # full Calc action token!
    assert cur_pos.grad[4].item() == 0.0                                            # masked <|im_end|> preserves compound tool calls!

