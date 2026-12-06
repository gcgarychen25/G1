"""Unit tests for Stage 5 Task 2 Same-Base Multi-Teacher On-Policy Distillation (MOPD)."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from g1.training.opd.mopd_learner import (
    TEACHER_ANCHOR,
    TEACHER_CALC,
    TEACHER_IW,
    blend_calc_poe_logits,
    compute_mopd_turn_weights,
    compute_pairwise_grad_cosines,
    effective_calc_poe_alpha,
    partition_mopd_minibatches,
    prepare_mopd_turns,
    route_domain_to_teacher,
    shard_mopd_turns_snake,
)


def test_route_domain_to_teacher_strict_isolation():
    # Impress & Writer strictly -> teacher_iw; Calc strictly -> teacher_calc; General/Multi-App -> teacher_anchor
    assert route_domain_to_teacher("synth_impress_01", "libreoffice_impress") == TEACHER_IW
    assert route_domain_to_teacher("synth_writer_02", "libreoffice_writer") == TEACHER_IW
    assert route_domain_to_teacher("synth_calc_03", "libreoffice_calc") == TEACHER_CALC
    assert route_domain_to_teacher("synth_calc_04", "") == TEACHER_CALC
    assert route_domain_to_teacher("g1_calc_bridge_b1_0001", "") == TEACHER_CALC
    assert route_domain_to_teacher("g1_calc_bridge_b7_0002", "libreoffice_calc") == TEACHER_CALC
    assert route_domain_to_teacher("osworld_multi_apps_calc_05", "multi_apps") == TEACHER_ANCHOR
    assert route_domain_to_teacher("osworld_multi_apps_calc_05", "") == TEACHER_ANCHOR
    assert route_domain_to_teacher("synth_apps_calc_writer_01", "") == TEACHER_ANCHOR
    assert route_domain_to_teacher("osworld_chrome_01", "chrome") == TEACHER_ANCHOR
    assert route_domain_to_teacher("osworld_gimp_02", "gimp") == TEACHER_ANCHOR


def test_prepare_mopd_turns_interleaving_episode_weights_and_grad_cosines(tmp_path: Path):
    def _ep(tid: str, dom: str, n_turns: int, ret: float = 0.0):
        return {
            "task_id": tid,
            "domain": dom,
            "sample_idx": 0,
            "valid": True,
            "all_turns_matched": True,
            "episode_return": ret,
            "turns": [
                {
                    "turn_idx": i,
                    "prompt_text": f"p_{tid}_{i}",
                    "image_sha256s": ["sha1"],
                    "prompt_token_ids": [1] * (100 + i * 10),
                    "output_token_ids": [10, 11, 12],
                }
                for i in range(n_turns)
            ],
        }

    # Include failed episodes (r=0.0): MOPD MUST train on ALL valid student states, not just wins!
    eps = [
        _ep("calc_1", "libreoffice_calc", 2, ret=0.0),
        _ep("calc_2", "libreoffice_calc", 4, ret=1.0),
        _ep("imp_1", "libreoffice_impress", 2, ret=0.0),
        _ep("wri_1", "libreoffice_writer", 2, ret=1.0),
        _ep("chr_1", "chrome", 2, ret=0.0),
        _ep("ma_1", "multi_apps", 4, ret=0.0),
    ]
    turns, stats = prepare_mopd_turns(eps, tmp_path)
    assert stats["n_episodes_valid"] == 6
    assert stats["episodes_by_teacher"] == {TEACHER_ANCHOR: 2, TEACHER_CALC: 2, TEACHER_IW: 2}
    assert stats["n_turns_total"] == 16

    # Balanced minibatch interleaving (3 episodes/step -> each minibatch has 1 IW + 1 Calc + 1 Anchor!)
    mbs = partition_mopd_minibatches(turns, episodes_per_step=3, seed=42)
    assert len(mbs) == 2
    for mb in mbs:
        assert {t.teacher_adapter for t in mb} == {TEACHER_ANCHOR, TEACHER_CALC, TEACHER_IW}

    # Exact episode-then-turn weighting across 4 DDP ranks: sum_turns (scale / world_size) == 1.0!
    kept, scale_by_ep, n_eps = compute_mopd_turn_weights(turns, world_size=4)
    assert len(kept) == 16 and n_eps == 6
    total_ep_weight = sum(scale_by_ep[t.episode_key] for t in kept) / 4.0
    assert total_ep_weight == pytest.approx(1.0, abs=1e-6)

    shards = [shard_mopd_turns_snake(kept, world_size=4, rank=r) for r in range(4)]
    assert [len(s) for s in shards] == [4, 4, 4, 4]
    assert len({(t.episode_key, t.turn_idx) for s in shards for t in s}) == 16

    # Cross-domain gradient cosine similarity sanity
    cos = compute_pairwise_grad_cosines({
        TEACHER_IW: torch.tensor([1.0, 0.0]),
        TEACHER_CALC: torch.tensor([0.0, 1.0]),
        TEACHER_ANCHOR: torch.tensor([-1.0, 0.0]),
    })
    assert cos[f"{TEACHER_ANCHOR}__vs__{TEACHER_IW}"] == pytest.approx(-1.0)
    assert cos[f"{TEACHER_CALC}__vs__{TEACHER_IW}"] == pytest.approx(0.0)


def test_blend_calc_poe_logits_exact_and_bounds():
    z_calc = torch.tensor([[2.0, -2.0, 0.0]])
    z_anc = torch.tensor([[0.0, 2.0, 4.0]])
    mixed = blend_calc_poe_logits(z_calc, z_anc, calc_poe_alpha=0.55)
    expected = 0.45 * z_anc + 0.55 * z_calc
    assert torch.allclose(mixed, expected, atol=1e-6)
    with pytest.raises(ValueError):
        blend_calc_poe_logits(z_calc, z_anc, calc_poe_alpha=1.5)


def test_effective_calc_poe_alpha_verifier_and_done_gate():
    # Without gate: always returns base_alpha
    assert effective_calc_poe_alpha(0.30, verifier_gate=False, episode_return=1.0, is_done_call=True) == pytest.approx(0.30)
    # With gate: solved Calc episode -> 0.0 (100% ep2 anchor!)
    assert effective_calc_poe_alpha(0.30, verifier_gate=True, episode_return=1.0, is_done_call=False) == 0.0
    # With gate: failed Calc episode, Done turn -> 0.0 (100% ep2 anchor!)
    assert effective_calc_poe_alpha(0.30, verifier_gate=True, episode_return=0.0, is_done_call=True) == 0.0
    # With gate: failed Calc episode, active tool-call turn -> 0.30 (injects dead0 specialist!)
    assert effective_calc_poe_alpha(0.30, verifier_gate=True, episode_return=0.0, is_done_call=False) == pytest.approx(0.30)
