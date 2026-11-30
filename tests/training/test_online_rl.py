"""Unit tests for Stage 3 Online RL (RLOO-N, Neutral Masking, TIS, Dual-Clip, Schulman k3 KL, sharding)."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from g1.training.online_rl.learner import (
    PreparedRLTurn,
    compute_minibatch_turn_denoms,
    gather_response_logprobs,
    load_optimizer_state,
    partition_task_minibatches,
    prepare_active_rl_turns,
    save_optimizer_state,
    shard_turns_balanced,
)
from g1.training.online_rl.objective import (
    RLObjectiveConfig,
    compute_luffy_offpolicy_turn_loss,
    compute_rloo_advantages,
    compute_rloo_tis_turn_loss,
)


def test_rloo_advantages_unbiased_neutral_masking_and_dynamic_sampling():
    # 1/4 active group: RLOO gives [+1.0, -1/3, -1/3, -1/3], zero sum, NO 1/std(r) blowup!
    adv, active = compute_rloo_advantages([1.0, 0.0, 0.0, 0.0], [True, True, True, True], advantage_mode="rloo")
    assert active is True
    assert adv == pytest.approx([1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0])
    assert sum(adv) == pytest.approx(0.0)

    # Exact Bessel-corrected GRPO (correction=1, matching CUA-Lite grpo.py):
    # 1/4 group -> max|adv| = 1.50; 2/4 group -> 0.8660
    adv_g1, _ = compute_rloo_advantages([1.0, 0.0, 0.0, 0.0], [True] * 4, advantage_mode="grpo_std")
    adv_g2, _ = compute_rloo_advantages([1.0, 1.0, 0.0, 0.0], [True] * 4, advantage_mode="grpo_std")
    assert adv_g1[0] == pytest.approx(1.5, abs=1e-4)
    assert adv_g2[0] == pytest.approx(0.866025, abs=1e-4)
    assert sum(adv_g1) == pytest.approx(0.0, abs=1e-6)

    # Compare vs grpo_std on tiny partial-MER jitter [0, 0, 0, 0.05]
    adv_rloo, _ = compute_rloo_advantages([0.0, 0.0, 0.0, 0.05], [True] * 4, advantage_mode="rloo")
    adv_grpo, _ = compute_rloo_advantages([0.0, 0.0, 0.0, 0.05], [True] * 4, advantage_mode="grpo_std")
    assert adv_rloo[3] == pytest.approx(0.05)
    assert adv_grpo[3] == pytest.approx(1.5, abs=1e-3)

    # Neutral infra masking: 1 container flakes (valid=False) -> remaining 3 still active (1/3)!
    adv_mask, active_mask = compute_rloo_advantages([1.0, 0.0, 0.0, None], [True, True, True, False], advantage_mode="rloo")
    assert active_mask is True
    assert adv_mask[3] == 0.0
    assert adv_mask[:3] == pytest.approx([1.0, -0.5, -0.5])

    # Dynamic sampling drops 0/4 dead and 4/4 saturated groups
    adv_dead, active_dead = compute_rloo_advantages([0.0] * 4, [True] * 4)
    assert active_dead is False and adv_dead == [0.0] * 4
    adv_sat, active_sat = compute_rloo_advantages([1.0] * 4, [True] * 4)
    assert active_sat is False and adv_sat == [0.0] * 4

    # Fewer than min_valid_group=2 valid rollouts -> dropped
    adv_low, active_low = compute_rloo_advantages([1.0, None, None, None], [True, False, False, False])
    assert active_low is False and adv_low == [0.0] * 4


def test_tis_cap_dual_clip_and_schulman_k3_kl():
    cfg = RLObjectiveConfig(eps_low=0.20, eps_high=0.28, tis_cap=2.0, dual_clip_c=3.0, beta_kl=0.02)

    # Verify TIS caps huge vLLM-vs-PEFT mismatch (exp(3.0) = 20.1 -> capped at C = 2.0) on negative advantage!
    cur = torch.tensor([-1.0, -1.0], requires_grad=True)
    old_tr = torch.tensor([-1.0, -1.0])
    vllm_lp = torch.tensor([-4.0, -1.0])  # token 0 has huge +3.0 engine logp mismatch!
    ref_lp = torch.tensor([-1.0, -1.0])

    out = compute_rloo_tis_turn_loss(cur, old_tr, vllm_lp, ref_lp, advantage=-1.0, cfg=cfg)
    assert out.tis_clipped_tokens == 1
    assert out.mean_tis_weight == pytest.approx(1.5)  # (2.0 + 1.0) / 2
    assert out.kl_sum == pytest.approx(0.0, abs=1e-6)  # cur == ref -> zero k3 KL
    assert out.pg_loss_sum == pytest.approx(3.0, abs=1e-5)  # - (2.0*(-1) + 1.0*(-1)) = +3.0

    # Gradient must push cur_logp DOWN for negative advantage (dLoss/dcur > 0)
    out.loss_sum.backward()
    assert cur.grad is not None
    assert (cur.grad > 0).all()

    # Verify Dual-Clip bounds negative advantage when cur drifts far ABOVE old_tr (ratio = exp(2.0) = 7.39 > 3.0)
    cur2 = torch.tensor([1.0], requires_grad=True)
    out2 = compute_rloo_tis_turn_loss(
        cur2,
        torch.tensor([-1.0]),
        torch.tensor([-1.0]),
        torch.tensor([1.0]),
        advantage=-1.0,
        cfg=cfg,
    )
    assert out2.pg_loss_sum == pytest.approx(3.0, abs=1e-5)  # bounded at dual_clip_c * |A| = 3.0, not 7.39!

    # Verify Schulman k3 KL is strictly > 0 when cur != ref
    cur3 = torch.tensor([-0.5, -2.0], requires_grad=True)
    out3 = compute_rloo_tis_turn_loss(
        cur3, cur3.detach(), cur3.detach(), torch.tensor([-1.0, -1.0]), advantage=0.0, cfg=cfg
    )
    assert out3.kl_sum > 0.0


def test_gather_response_logprobs_causal_shift_exact():
    # Vocab size 5, prompt_len=3, response_len=2
    logits = torch.zeros((1, 5, 5), dtype=torch.bfloat16)
    # Position 2 predicts token at index 3 (target=4); position 3 predicts token at index 4 (target=1)
    logits[0, 2, 4] = 4.0
    logits[0, 3, 1] = 2.0
    full_ids = torch.tensor([[0, 1, 2, 4, 1]], dtype=torch.long)
    lps = gather_response_logprobs(logits, full_ids, prompt_len=3, response_len=2)
    # Sliced logits (logits_to_keep = response_len + 1 = 3 -> last 3 positions [2, 3, 4]) must match bit-identically!
    sliced_logits = logits[:, -(2 + 1):, :]
    lps_sliced = gather_response_logprobs(sliced_logits, full_ids, prompt_len=3, response_len=2)
    expected_0 = torch.log_softmax(logits[0, 2].float(), dim=-1)[4]
    expected_1 = torch.log_softmax(logits[0, 3].float(), dim=-1)[1]
    assert lps.shape == (2,)
    assert lps[0].item() == pytest.approx(expected_0.item(), abs=1e-5)
    assert lps[1].item() == pytest.approx(expected_1.item(), abs=1e-5)
    assert torch.equal(lps, lps_sliced)


def test_prepare_active_rl_turns_and_balanced_ddp_sharding(tmp_path: Path):
    cfg = RLObjectiveConfig(advantage_mode="rloo", terminal_done_neg_weight=1.5)
    episodes = [
        # Active task: 1 win, 1 premature-Done loss
        {
            "task_id": "osworld_multi_apps_1111",
            "sample_idx": 0,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": 1.0,
            "premature_done": False,
            "turns": [
                {"turn_idx": 0, "prompt_text": "p0", "image_sha256s": ["a"], "prompt_token_ids": [1] * 100, "output_token_ids": [10, 11], "output_logprobs": [-0.1, -0.2], "is_done_call": True},
            ],
        },
        {
            "task_id": "osworld_multi_apps_1111",
            "sample_idx": 1,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": 0.0,
            "premature_done": True,
            "turns": [
                {"turn_idx": 0, "prompt_text": "p1", "image_sha256s": ["a"], "prompt_token_ids": [1] * 120, "output_token_ids": [10, 11, 12], "output_logprobs": [-0.1, -0.2, -0.3], "is_done_call": False},
                {"turn_idx": 1, "prompt_text": "p2", "image_sha256s": ["b"], "prompt_token_ids": [1] * 150, "output_token_ids": [13, 14], "output_logprobs": [-0.1, -0.2], "is_done_call": True},
            ],
        },
        # Dead task (0/2): dropped
        {
            "task_id": "osworld_gimp_2222",
            "sample_idx": 0,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": 0.0,
            "turns": [{"turn_idx": 0, "prompt_text": "p3", "image_sha256s": [], "prompt_token_ids": [1] * 80, "output_token_ids": [5], "output_logprobs": [-0.1], "is_done_call": True}],
        },
        {
            "task_id": "osworld_gimp_2222",
            "sample_idx": 1,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": 0.0,
            "turns": [{"turn_idx": 0, "prompt_text": "p4", "image_sha256s": [], "prompt_token_ids": [1] * 80, "output_token_ids": [5], "output_logprobs": [-0.1], "is_done_call": True}],
        },
    ]

    turns, stats = prepare_active_rl_turns(episodes, tmp_path, cfg)
    assert stats["n_tasks_active"] == 1
    assert stats["n_tasks_dropped_zero_var"] == 1
    assert len(turns) == 3
    # Terminal premature-Done turn receives 1.5x weight; non-terminal negative turn receives 1.0x
    by_key = {(t.episode_key, t.turn_idx): t for t in turns}
    assert by_key[("osworld_multi_apps_1111#s00", 0)].advantage == pytest.approx(1.0)
    assert by_key[("osworld_multi_apps_1111#s01", 0)].turn_weight == 1.0
    assert by_key[("osworld_multi_apps_1111#s01", 1)].turn_weight == 1.5

    # Snake DDP sharding gives equal counts per rank with zero overlap
    fake_turns = [
        PreparedRLTurn("e", "t", 0, i, 1.0, 1.0, "p", [], 100 + i * 10, [1, 2], [-0.1, -0.2])
        for i in range(10)
    ]
    r0 = shard_turns_balanced(fake_turns, world_size=4, rank=0)
    r1 = shard_turns_balanced(fake_turns, world_size=4, rank=1)
    r2 = shard_turns_balanced(fake_turns, world_size=4, rank=2)
    r3 = shard_turns_balanced(fake_turns, world_size=4, rank=3)
    assert len(r0) == len(r1) == len(r2) == len(r3) == 2
    all_idx = [t.turn_idx for t in (r0 + r1 + r2 + r3)]
    assert len(set(all_idx)) == 8


def test_exact_svd_lora_merge_eliminates_cross_terms_and_respects_mlp_only():
    from g1.training.online_rl.svd_merge import merge_lora_state_dicts_exact

    torch.manual_seed(7)
    r, alpha_lora = 4, 8.0
    scale = alpha_lora / r
    # 1 attention module (q_proj) + 1 MLP module (gate_proj)
    sd0 = {
        "base.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, 16),
        "base.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, r),
        "base.layers.0.mlp.gate_proj.lora_A.weight": torch.randn(r, 16),
        "base.layers.0.mlp.gate_proj.lora_B.weight": torch.randn(16, r),
    }
    sd1 = {k: torch.randn_like(v) for k, v in sd0.items()}

    # 1. Exact linear weight-space merge beats naive factor-space interpolation
    merged_lin, stats_lin = merge_lora_state_dicts_exact(sd0, sd1, rank=r, lora_alpha=alpha_lora, mode="linear", alpha=0.5)
    assert stats_lin["num_modules_merged"] == 2
    dw0 = scale * (sd0["base.layers.0.mlp.gate_proj.lora_B.weight"] @ sd0["base.layers.0.mlp.gate_proj.lora_A.weight"])
    dw1 = scale * (sd1["base.layers.0.mlp.gate_proj.lora_B.weight"] @ sd1["base.layers.0.mlp.gate_proj.lora_A.weight"])
    dw_true = 0.5 * dw0 + 0.5 * dw1
    dw_svd = scale * (merged_lin["base.layers.0.mlp.gate_proj.lora_B.weight"] @ merged_lin["base.layers.0.mlp.gate_proj.lora_A.weight"])
    naive_a = 0.5 * sd0["base.layers.0.mlp.gate_proj.lora_A.weight"] + 0.5 * sd1["base.layers.0.mlp.gate_proj.lora_A.weight"]
    naive_b = 0.5 * sd0["base.layers.0.mlp.gate_proj.lora_B.weight"] + 0.5 * sd1["base.layers.0.mlp.gate_proj.lora_B.weight"]
    dw_naive = scale * (naive_b @ naive_a)
    assert torch.linalg.norm(dw_true - dw_svd) < torch.linalg.norm(dw_true - dw_naive)

    # 2. MLP-only DARE-TIES keeps attention q_proj bit-identical to ep2 while updating gate_proj
    merged_mlp, stats_mlp = merge_lora_state_dicts_exact(
        sd0, sd1, rank=r, lora_alpha=alpha_lora, mode="dare_ties", alpha=0.75, drop_rate=0.2, mlp_only_delta=True
    )
    assert stats_mlp["num_modules_kept_ep2_exact"] == 1
    assert stats_mlp["num_modules_merged"] == 1
    assert torch.equal(
        merged_mlp["base.layers.0.self_attn.q_proj.lora_A.weight"],
        sd0["base.layers.0.self_attn.q_proj.lora_A.weight"],
    )
    assert not torch.equal(
        merged_mlp["base.layers.0.mlp.gate_proj.lora_A.weight"],
        sd0["base.layers.0.mlp.gate_proj.lora_A.weight"],
    )


def test_trajectory_mean_exact_length_invariance_vs_token_mean():
    # A 1-turn solve (2 tokens, A=+1.0) vs a 5-turn failure (20 tokens, A=-1.0):
    # Under trajectory_mean (CUA-Lite sum_of_sample_mean), net per-token weighted advantage MUST be exact 0.0!
    short_win = [
        PreparedRLTurn("t1#s00", "t1", 0, 0, +1.0, 1.0, "p", [], 100, [1, 2], [-0.1, -0.2], 2),
    ]
    long_fail = [
        PreparedRLTurn("t1#s01", "t1", 1, i, -1.0, 1.0, "p", [], 100 + i, [1, 2, 3, 4], [-0.1] * 4, 20)
        for i in range(5)
    ]
    mb = short_win + long_fail

    kept, denoms_traj, gtok, gep = compute_minibatch_turn_denoms(mb, world_size=2, loss_norm_mode="trajectory_mean")
    assert gtok == 22 and gep == 2
    # Weighted sum of advantages across all kept tokens (scaled by 1/W for DDP average):
    net_traj = sum((t.advantage * len(t.output_token_ids)) / denoms_traj[t.episode_key] for t in kept) / 2.0
    assert net_traj == pytest.approx(0.0, abs=1e-6)

    # By contrast, token_mean exhibits the exact negative length bias (-18 / 22 = -0.818)!
    kept_tok, denoms_tok, _, _ = compute_minibatch_turn_denoms(mb, world_size=2, loss_norm_mode="token_mean")
    net_tok = sum((t.advantage * len(t.output_token_ids)) / denoms_tok[t.episode_key] for t in kept_tok) / 2.0
    assert net_tok == pytest.approx(-18.0 / 22.0, abs=1e-6)


def test_task_contiguous_minibatches_and_persistent_adamw(tmp_path: Path):
    # 5 distinct tasks, 2 rollouts each (+1, -1) -> tasks_per_step=2 yields 3 minibatches (2, 2, 1) with ZERO split groups!
    turns = []
    for ti in range(5):
        tid = f"synth_calc_{ti}"
        turns.append(PreparedRLTurn(f"{tid}#s00", tid, 0, 0, +1.0, 1.0, "p", [], 100, [1, 2], [-0.1, -0.1], 2))
        turns.append(PreparedRLTurn(f"{tid}#s01", tid, 1, 0, -1.0, 1.0, "p", [], 100, [1, 2], [-0.1, -0.1], 2))
    mbs = partition_task_minibatches(turns, tasks_per_step=2, seed=42)
    assert len(mbs) == 3
    seen_tasks = set()
    for mb in mbs:
        mb_tasks = {t.task_id for t in mb}
        assert not (seen_tasks & mb_tasks), "Task group split across minibatches!"
        seen_tasks |= mb_tasks
        assert sum(t.advantage for t in mb) == pytest.approx(0.0)
    assert len(seen_tasks) == 5

    # Persistent AdamW save + reload carries momentum & step counter across waves and honors new LR!
    w = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    opt1 = torch.optim.AdamW([w], lr=1e-3, betas=(0.9, 0.98), weight_decay=0.01)
    (w * w).sum().backward()
    opt1.step()
    opt_path = tmp_path / "optimizer_step_1.pt"
    save_optimizer_state(opt1, opt_path)

    opt2 = torch.optim.AdamW([w], lr=5e-5, betas=(0.9, 0.95), weight_decay=0.0)
    loaded = load_optimizer_state(opt2, opt_path, device=torch.device("cpu"), lr=2e-5, weight_decay=0.01, adam_beta2=0.98)
    assert loaded is True
    assert opt2.param_groups[0]["lr"] == pytest.approx(2e-5)
    assert opt2.param_groups[0]["betas"] == (0.9, 0.98)
    assert opt2.state[w]["step"].item() == 1
    assert torch.allclose(opt2.state[w]["exp_avg"], opt1.state[w]["exp_avg"])


def test_prepare_libreoffice_waves_zero_overlap_and_balanced(tmp_path: Path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/eval/stage3_rl"))
    from prepare_libreoffice_waves import build_libreoffice_waves

    data_root = Path(__file__).resolve().parents[2] / "artifacts/lite-scalecua-overfit-five-preflight/pinned-cua/devs/exps/train/desktop/data"
    splits_json = Path(__file__).resolve().parents[2] / "configs/eval/osworld-stage3-splits.json"
    if not (data_root / "libreoffice.synth814.parquet").is_file():
        pytest.skip("pinned CUA-Lite libreoffice.synth814.parquet not present")
    manifest = build_libreoffice_waves(
        data_root / "libreoffice.synth814.parquet",
        data_root / "osworld.eval115.libreoffice.parquet",
        tmp_path,
        wave_size=16,
        seed=42,
        verify_eval_splits=splits_json if splits_json.is_file() else None,
    )
    assert manifest["synth814_rows"] == 814
    assert manifest["num_full_waves"] == 50
    assert manifest["zero_overlap_eval115"] is True
    assert manifest["zero_overlap_eval328_checked"] is True
    # Every single wave must include all 3 LibreOffice apps (impress, calc, writer)!
    for w in manifest["waves"]:
        dc = w["domain_counts"]
        assert set(dc.keys()) == {"libreoffice_calc", "libreoffice_impress", "libreoffice_writer"}
        assert sum(dc.values()) == 16
        assert min(dc.values()) >= 4


def test_luffy_offpolicy_policy_shaping_exact_gradient_and_1plus7_group():
    # 1 off-policy verified win + 7 on-policy failures under Bessel grpo_std -> +2.4749 / -0.3536
    adv, active = compute_rloo_advantages([1.0] + [0.0] * 7, [True] * 8, advantage_mode="grpo_std")
    assert active is True
    assert adv[0] == pytest.approx(2.4748737, abs=1e-4)
    assert adv[1] == pytest.approx(-0.3535534, abs=1e-4)
    assert sum(adv) == pytest.approx(0.0, abs=1e-6)

    # Exact differentiable gradient of L = -(p / (p + gamma)) * A w.r.t. log p:
    # dL / d(log p) = -A * gamma * p / (p + gamma)^2, peaking at p = gamma = 0.1
    gamma = 0.1
    cfg = RLObjectiveConfig(beta_kl=0.0, luffy_gamma=gamma)
    probs = torch.tensor([0.01, 0.10, 0.50, 0.90], dtype=torch.float32)
    cur = torch.log(probs).clone().detach().requires_grad_(True)
    ref = cur.detach().clone()
    out = compute_luffy_offpolicy_turn_loss(cur, ref, advantage=adv[0], cfg=cfg)
    out.loss_sum.backward()
    expected_grad = -adv[0] * (gamma * probs) / ((probs + gamma) ** 2)
    assert torch.allclose(cur.grad, expected_grad, atol=1e-5)
    # Positive advantage pushes logp UP (negative gradient), with peak magnitude at p == gamma
    assert (cur.grad < 0).all()
    assert cur.grad.abs().argmax().item() == 1

    # Non-zero beta_kl adds strictly positive Schulman k3 KL when cur != ref
    cfg_kl = RLObjectiveConfig(beta_kl=0.01, luffy_gamma=gamma)
    cur2 = torch.log(probs).clone().detach().requires_grad_(True)
    out_kl = compute_luffy_offpolicy_turn_loss(cur2, torch.full_like(probs, -1.0), advantage=adv[0], cfg=cfg_kl)
    assert out_kl.kl_sum > 0.0


def test_prepare_active_rl_turns_luffy_dead0_injection_and_auto_anneal(tmp_path: Path):
    cfg = RLObjectiveConfig(advantage_mode="grpo_std", luffy_gamma=0.1)
    # Task 1: dead0 (0/4 on-policy) -> LUFFY injects 1 verified teacher trace (replaces last fail -> 1+3=4)
    # Task 2: already solved on-policy (1/4) -> luffy_anneal_solves=1 skips teacher injection!
    def _ep(tid: str, sidx: int, ret: float):
        return {
            "task_id": tid,
            "sample_idx": sidx,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": ret,
            "turns": [
                {
                    "turn_idx": 0,
                    "prompt_text": f"p_{tid}_{sidx}",
                    "image_sha256s": ["a"],
                    "prompt_token_ids": [1] * 50,
                    "output_token_ids": [10, 11],
                    "output_logprobs": [-0.2, -0.3],
                }
            ],
        }

    episodes = [
        *[_ep("calc_dead0", i, 0.0) for i in range(4)],
        _ep("calc_active", 0, 1.0),
        *[_ep("calc_active", i, 0.0) for i in range(1, 4)],
    ]
    teacher_bank = {
        "calc_dead0": {
            "task_id": "calc_dead0",
            "episode_return": 1.0,
            "turns": [
                {
                    "turn_idx": 0,
                    "prompt_text": "standard_unhinted_prompt",
                    "image_sha256s": ["t_img"],
                    "output_token_ids": [20, 21, 22],
                }
            ],
        },
        "calc_active": {
            "task_id": "calc_active",
            "episode_return": 1.0,
            "turns": [
                {
                    "turn_idx": 0,
                    "prompt_text": "should_not_be_injected",
                    "image_sha256s": ["t_img2"],
                    "output_token_ids": [30, 31],
                }
            ],
        },
    }
    t_dir = tmp_path / "teacher_imgs"
    turns, stats = prepare_active_rl_turns(
        episodes,
        tmp_path / "wave_imgs",
        cfg,
        teacher_bank_by_task=teacher_bank,
        teacher_images_dir=t_dir,
        luffy_anneal_solves=1,
    )
    assert stats["n_tasks_active"] == 2
    assert stats["n_tasks_luffy_injected"] == 1
    assert stats["n_luffy_offpolicy_turns"] == 1
    assert stats["luffy_offpolicy_tokens"] == 3

    dead0_turns = [t for t in turns if t.task_id == "calc_dead0"]
    active_turns = [t for t in turns if t.task_id == "calc_active"]
    assert len(dead0_turns) == 4  # 1 teacher + 3 student failures
    off_turns = [t for t in dead0_turns if t.is_offpolicy]
    assert len(off_turns) == 1
    assert off_turns[0].advantage == pytest.approx(1.5, abs=1e-4)
    assert off_turns[0].image_paths == [str(t_dir / "t_img.png")]
    assert off_turns[0].prompt_token_count_vllm == 0
    # Active task had 1 on-policy solve -> auto-annealed off (0 off-policy turns)
    assert all(not t.is_offpolicy for t in active_turns)


def test_multi_lora_exact_svd_merge_three_way_and_ties_sign():
    from g1.training.online_rl.svd_merge import merge_multi_lora_state_dicts_exact

    torch.manual_seed(11)
    r, alpha_lora = 4, 8.0
    scale = alpha_lora / r
    sd_ep2 = {
        "base.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, 16),
        "base.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, r),
        "base.layers.0.mlp.gate_proj.lora_A.weight": torch.randn(r, 16),
        "base.layers.0.mlp.gate_proj.lora_B.weight": torch.randn(16, r),
    }
    # Two specialists with opposing small/large deltas on gate_proj
    sd_lo = {k: v + 0.2 * torch.randn_like(v) for k, v in sd_ep2.items()}
    sd_calc = {k: v + 0.2 * torch.randn_like(v) for k, v in sd_ep2.items()}

    merged_ties, stats_ties = merge_multi_lora_state_dicts_exact(
        sd_ep2, [sd_lo, sd_calc], [0.8, 0.8], rank=r, lora_alpha=alpha_lora, ties_sign_elect=True, mlp_only_delta=True
    )
    assert stats_ties["num_specialists"] == 2
    assert stats_ties["num_modules_kept_ep2_exact"] == 1
    assert stats_ties["num_modules_merged"] == 1
    assert 0.0 <= stats_ties["mean_sign_conflict_frac"] <= 1.0
    assert torch.equal(
        merged_ties["base.layers.0.self_attn.q_proj.lora_A.weight"],
        sd_ep2["base.layers.0.self_attn.q_proj.lora_A.weight"],
    )

    # Full linear 3-way task-vector merge without sign drop matches dense sum closely
    merged_lin, stats_lin = merge_multi_lora_state_dicts_exact(
        sd_ep2, [sd_lo, sd_calc], [0.5, 0.5], rank=r, lora_alpha=alpha_lora, ties_sign_elect=False
    )
    assert stats_lin["num_modules_merged"] == 2
    dw0 = scale * (sd_ep2["base.layers.0.mlp.gate_proj.lora_B.weight"] @ sd_ep2["base.layers.0.mlp.gate_proj.lora_A.weight"])
    dw1 = scale * (sd_lo["base.layers.0.mlp.gate_proj.lora_B.weight"] @ sd_lo["base.layers.0.mlp.gate_proj.lora_A.weight"])
    dw2 = scale * (sd_calc["base.layers.0.mlp.gate_proj.lora_B.weight"] @ sd_calc["base.layers.0.mlp.gate_proj.lora_A.weight"])
    dw_true = dw0 + 0.5 * (dw1 - dw0) + 0.5 * (dw2 - dw0)
    dw_rec = scale * (merged_lin["base.layers.0.mlp.gate_proj.lora_B.weight"] @ merged_lin["base.layers.0.mlp.gate_proj.lora_A.weight"])
    assert torch.linalg.norm(dw_true - dw_rec) / torch.linalg.norm(dw_true) <= stats_lin["max_svd_rel_err"] + 1e-5



