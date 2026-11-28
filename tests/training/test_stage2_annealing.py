"""Unit tests for Stage 2 3-phase smooth domain annealing & config contracts."""
from collections import Counter
from pathlib import Path

import pytest

from g1.contracts import ContractError, load_config
from g1.training.acceptance import SAFE8_TARGETS
from g1.training.config import resume_identity, validate_config
from g1.training.trajectory import (
    TOKEN_LOSS_OBJECTIVE,
    DomainAnnealingTrajectorySampler,
    group_trajectories,
)


def _slora_cfg():
    base = load_config(Path(__file__).parents[2] / "configs/sft/real_cua_pilot.json")
    return {
        **base,
        "stage": "slora",
        "expected_trajectories": 1280,
        "num_train_epochs": 2,
        "max_steps": -1,
        "microbatch_size": 1,
        "gradient_accumulation_steps": 8,
        "trajectory_grouping": "length",
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_target_modules": sorted(SAFE8_TARGETS),
        "loss_objective": TOKEN_LOSS_OBJECTIVE,
        "init_adapter_path": "results/stage1/adapter",
        "domain_annealing": {
            "target_domains": ["libreoffice_calc", "libreoffice_impress", "libreoffice_writer"],
            "phases": [
                {"end_fraction": 0.25, "target_ratio": 0.50},
                {"end_fraction": 0.75, "target_ratio": 0.75},
                {"end_fraction": 1.00, "target_ratio": 0.875},
            ],
        },
    }


def _make_trajs(n_target: int, n_replay: int):
    rows = []
    office = ("libreoffice_calc", "libreoffice_impress", "libreoffice_writer")
    others = ("chrome", "os", "vlc", "vs_code", "multi_apps")
    for i in range(n_target):
        turns = (i % 14) + 2
        dom = office[i % len(office)]
        for s in range(turns):
            rows.append({
                "trajectory_id": f"t_{i}",
                "domain": dom,
                "trajectory_step_index": s,
                "trajectory_step_count": turns,
                "supervised_tokens": 50 + (i % 10),
                "prompt_tokens": 2000 + s * 100,
                "image_paths": ["img.png"],
                "sample_id": f"t_{i}:{s}",
            })
    for i in range(n_replay):
        turns = (i % 10) + 1
        dom = others[i % len(others)]
        for s in range(turns):
            rows.append({
                "trajectory_id": f"r_{i}",
                "domain": dom,
                "trajectory_step_index": s,
                "trajectory_step_count": turns,
                "supervised_tokens": 40 + (i % 10),
                "prompt_tokens": 1800 + s * 80,
                "image_paths": ["img.png"],
                "sample_id": f"r_{i}:{s}",
            })
    return group_trajectories(rows)


def test_domain_annealing_config_validation_and_resume_identity():
    cfg = _slora_cfg()
    validated = validate_config(cfg)
    assert validated["domain_annealing"]["phases"][-1]["target_ratio"] == 0.875

    no_anneal = {k: v for k, v in cfg.items() if k != "domain_annealing"}
    assert resume_identity(validated, "h") != resume_identity(no_anneal, "h")

    # Non-slora or non-length grouping must fail closed
    with pytest.raises(ContractError):
        validate_config({**cfg, "trajectory_grouping": "random"})
    # Final phase must end at 1.0
    bad_end = {**cfg, "domain_annealing": {**cfg["domain_annealing"], "phases": [{"end_fraction": 0.8, "target_ratio": 0.5}]}}
    with pytest.raises(ContractError):
        validate_config(bad_end)
    # Non-increasing end_fraction rejected
    bad_order = {
        **cfg,
        "domain_annealing": {
            "target_domains": ["multi_apps"],
            "phases": [
                {"end_fraction": 0.6, "target_ratio": 0.5},
                {"end_fraction": 0.5, "target_ratio": 0.75},
                {"end_fraction": 1.0, "target_ratio": 0.875},
            ],
        },
    }
    with pytest.raises(ContractError):
        validate_config(bad_order)


def test_three_phase_annealing_exact_ratios_visits_and_ddp_superblocks():
    from torch.utils.data import BatchSampler
    from accelerate.data_loader import BatchSamplerShard

    trajs = _make_trajs(920, 360)
    target_set = {"libreoffice_calc", "libreoffice_impress", "libreoffice_writer"}
    phases = [
        {"end_fraction": 0.25, "target_ratio": 0.50},
        {"end_fraction": 0.75, "target_ratio": 0.75},
        {"end_fraction": 1.00, "target_ratio": 0.875},
    ]
    sampler = DomainAnnealingTrajectorySampler(
        trajs,
        batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        seed=42,
        target_domains=sorted(target_set),
        phases=phases,
        rank=0,
        world_size=4,
    )
    assert len(sampler) == 1280

    # Simulate Accelerate BatchSamplerShard across all 4 ranks for 2 full epochs
    all_visits = Counter()
    step_target_counts = []
    for ep in range(2):
        sampler.set_epoch(ep)
        per_rank_batches = []
        for r in range(4):
            bs = BatchSampler(sampler, batch_size=1, drop_last=False)
            shard = BatchSamplerShard(bs, num_processes=4, process_index=r, split_batches=False, even_batches=True)
            batches = list(shard)
            assert len(batches) == 320  # 1280 / 4 ranks = 320 microbatches per rank = 40 steps * GA=8
            per_rank_batches.append(batches)

        # Verify each optimizer step (8 microbatches * 4 ranks = 32 trajs)
        for local_step in range(40):
            step_indices = []
            for mb in range(8):
                mb_idx = local_step * 8 + mb
                # All 4 ranks' simultaneous trajectories form a single length-matched super-block
                simultaneous = [per_rank_batches[r][mb_idx][0] for r in range(4)]
                is_target_flags = [trajs[i]["domain"] in target_set for i in simultaneous]
                assert len(set(is_target_flags)) == 1, "Each super-block must be pure target or pure replay"
                turns = [len(trajs[i]["steps"]) for i in simultaneous]
                assert max(turns) - min(turns) <= 1, f"Cross-rank turn straggler in super-block: {turns}"
                step_indices.extend(simultaneous)
            assert len(step_indices) == 32
            all_visits.update(step_indices)
            step_target_counts.append(sum(1 for i in step_indices if trajs[i]["domain"] in target_set))

    # Exact 3-phase ratio verification across all 80 global optimizer steps
    assert len(step_target_counts) == 80
    assert step_target_counts[:20] == [16] * 20, "Phase 1 (steps 1-20) must be exact 16/32 (50%)"
    assert step_target_counts[20:60] == [24] * 40, "Phase 2 (steps 21-60) must be exact 24/32 (75%)"
    assert step_target_counts[60:80] == [28] * 20, "Phase 3 (steps 61-80) must be exact 28/32 (87.5%)"

    # Exact 2-epoch coverage: EVERY SINGLE ONE of the 1,280 trajectories visited EXACTLY 2 times!
    assert len(all_visits) == 1280
    assert set(all_visits.values()) == {2}

    summary = sampler.schedule_summary()
    assert summary["visit_count_histogram"] == {"2": 1280}
    assert summary["total_steps"] == 80


def test_annealing_sampler_single_gpu_and_misaligned_fail_closed():
    trajs = _make_trajs(920, 360)
    phases = [
        {"end_fraction": 0.25, "target_ratio": 0.50},
        {"end_fraction": 0.75, "target_ratio": 0.75},
        {"end_fraction": 1.00, "target_ratio": 0.875},
    ]
    sampler = DomainAnnealingTrajectorySampler(
        trajs,
        batch_size=1,
        gradient_accumulation_steps=32,
        num_train_epochs=2,
        seed=7,
        target_domains=["libreoffice_calc", "libreoffice_impress", "libreoffice_writer"],
        phases=phases,
        rank=0,
        world_size=1,
    )
    assert len(sampler) == 1280
    assert sampler.schedule_summary()["visit_count_histogram"] == {"2": 1280}

    # Misaligned target/replay count vs unit=4 must fail closed
    bad_trajs = _make_trajs(919, 361)
    with pytest.raises(ContractError):
        DomainAnnealingTrajectorySampler(
            bad_trajs,
            batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=2,
            seed=7,
            target_domains=["libreoffice_calc", "libreoffice_impress", "libreoffice_writer"],
            phases=phases,
            rank=0,
            world_size=4,
        )
