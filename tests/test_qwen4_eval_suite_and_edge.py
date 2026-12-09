"""Fast CPU unit tests for Stage 7C / Stage 8 / Stage 9 eval suite & Stage 9B W4A16 edge export."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import pytest
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN4_DIR = REPO_ROOT / "scripts" / "eval" / "qwen4_moe"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(QWEN4_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN4_DIR))

from g1.training.qad.edge_export import (  # noqa: E402
    build_llama_cpp_conversion_recipe,
    build_mlx_4bit_edge_config,
    export_edge_bundle,
    generate_edge_deployment_bundle,
    main as edge_export_cli_main,
    verify_qad_export_manifest,
    verify_w4a16_export_bundle,
)
from g1.training.qad.qad_trainer import (  # noqa: E402
    export_mixed_precision_w4a16_checkpoint,
    export_streaming_vllm_w4a16_checkpoint,
    pack_int4_to_int32,
    quantize_expert_tensor_for_vllm,
)
from g1.training.qad.quant_grid import (  # noqa: E402
    MixedPrecisionGridConfig,
    pack_w4a16_affine,
)
from run_qwen4_eval_suite import (  # noqa: E402
    DEFAULT_GCP_PROJECT,
    DEFAULT_GCP_VM,
    DEFAULT_GCP_ZONE,
    aggregate_multi_run_scoreboard,
    build_perlmutter_serve_sbatch,
    compute_dataset_pass_at_k,
    compute_pass_at_k,
    compute_retention_report,
    main as eval_suite_cli_main,
    mcnemar_exact,
    parse_arm_specs,
    render_eval_suite_markdown,
    select_entropy_audit_winner,
    summarize_turns_loop_metrics,
)


# ---------------------------------------------------------------------------
# 1. Arm Spec Parsing & Serving Group Allocation
# ---------------------------------------------------------------------------


def test_parse_arm_specs_all_modes_and_serving_groups() -> None:
    arms = parse_arm_specs(
        [
            "base",
            "ep0.25=/pscratch/sft/ep0.25",
            "lora:sft_ep1=/pscratch/sft/ep1.00",
            "bf16_champion:lora=/pscratch/rl/champ:runs=3",
            "m2_fp8:/pscratch/models/Qwen4-35B-A3B-FP8",
            "naive_ptq:w4a16=/pscratch/qad/ptq_g64:runs=1",
            "qad_4bit:w4a16=/pscratch/qad/qad_g64:runs=2",
        ]
    )
    assert len(arms) == 7
    by_name = {a.name: a for a in arms}

    assert by_name["base"].kind == "base"
    assert by_name["base"].adapter_path is None
    assert by_name["base"].runs == 1
    assert by_name["base"].active_adapter_directive() == "base"

    assert by_name["ep0.25"].kind == "lora"
    assert by_name["ep0.25"].adapter_path == "/pscratch/sft/ep0.25"
    assert by_name["ep0.25"].active_adapter_directive() == "ep0.25=/pscratch/sft/ep0.25"

    assert by_name["sft_ep1"].kind == "lora"
    assert by_name["sft_ep1"].adapter_path == "/pscratch/sft/ep1.00"

    assert by_name["bf16_champion"].kind == "lora"
    assert by_name["bf16_champion"].runs == 3

    # All base + lora arms sharing the default BF16 model share ONE M1 serving group (0s hot-swap).
    m1_groups = {
        by_name[k].serving_group for k in ("base", "ep0.25", "sft_ep1", "bf16_champion")
    }
    assert len(m1_groups) == 1
    assert by_name["base"].serving_kind == "m1_bf16_lora"

    # M2 FP8 and distinct W4A16 model paths get distinct serving groups.
    assert by_name["m2_fp8"].kind == "m2_fp8"
    assert by_name["m2_fp8"].serving_kind == "m2_fp8"
    assert by_name["naive_ptq"].kind == "w4a16"
    assert by_name["qad_4bit"].kind == "w4a16"
    assert by_name["qad_4bit"].runs == 2
    assert by_name["naive_ptq"].serving_group != by_name["qad_4bit"].serving_group
    assert by_name["m2_fp8"].serving_group not in m1_groups


@pytest.mark.parametrize(
    "bad_specs",
    [
        [],
        [""],
        ["base", "base"],
        ["lora:missing_eq"],
        ["lora:base=/path"],
        ["a:lora="],
        ["a:unknown=/path"],
        ["a:lora=/path:runs=0"],
        ["a:lora=/path:runs=-1"],
        ["a:lora=/path:runs=abc"],
        ["m2_fp8:"],
        ["w4a16:"],
        ["bad name:lora=/path"],
    ],
)
def test_parse_arm_specs_rejects_invalid_inputs(bad_specs: list[str]) -> None:
    with pytest.raises(ValueError):
        parse_arm_specs(bad_specs)


# ---------------------------------------------------------------------------
# 2. Exact Unbiased pass@k Estimator
# ---------------------------------------------------------------------------


def test_compute_pass_at_k_exact_unbiased_values() -> None:
    assert compute_pass_at_k(4, 0, 1) == 0.0
    assert compute_pass_at_k(4, 0, 4) == 0.0
    assert compute_pass_at_k(4, 4, 1) == 1.0
    assert compute_pass_at_k(4, 4, 4) == 1.0
    assert compute_pass_at_k(4, 1, 1) == pytest.approx(0.25)
    assert compute_pass_at_k(4, 1, 4) == 1.0
    assert compute_pass_at_k(4, 2, 2) == pytest.approx(1.0 - math.comb(2, 2) / math.comb(4, 2))
    assert compute_pass_at_k(8, 2, 4) == pytest.approx(1.0 - math.comb(6, 4) / math.comb(8, 4))
    assert compute_pass_at_k(10, 3, 4) == pytest.approx(1.0 - math.comb(7, 4) / math.comb(10, 4))

    ds = compute_dataset_pass_at_k(
        [
            {"task_id": "t1", "valid": 4, "solved": 0},
            {"task_id": "t2", "valid": 4, "solved": 1},
            {"task_id": "t3", "valid": 4, "solved": 2},
            {"task_id": "t4", "valid": 4, "solved": 4},
        ],
        k=4,
    )
    assert ds["evaluated_tasks"] == 4
    assert ds["pass_at_k_pct"] == 75.0

    ds_k1 = compute_dataset_pass_at_k(
        [
            {"task_id": "t1", "valid": 4, "solved": 0},
            {"task_id": "t2", "valid": 4, "solved": 1},
            {"task_id": "t3", "valid": 4, "solved": 2},
            {"task_id": "t4", "valid": 4, "solved": 4},
        ],
        k=1,
    )
    # Mean of (0, 0.25, 0.5, 1.0) = 0.4375 -> 43.75%
    assert ds_k1["pass_at_k_pct"] == 43.75


@pytest.mark.parametrize(
    "args",
    [
        (0, 0, 1),
        (4, -1, 1),
        (4, 5, 1),
        (4, 1, 0),
        (4, 1, 5),
        (True, 1, 1),
    ],
)
def test_compute_pass_at_k_validation(args: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        compute_pass_at_k(*args)


# ---------------------------------------------------------------------------
# 3. Stage 7C Entropy Audit Checkpoint Selection
# ---------------------------------------------------------------------------


def test_select_entropy_audit_winner_skips_collapsed_2ep_and_picks_peak_headroom() -> None:
    candidates = [
        {
            "name": "ep0.25",
            "checkpoint_path": "/pscratch/sft/ep0.25",
            "epoch_fraction": 0.25,
            "eval64_pass_at_1_pct": 39.06,
            "pass_at_4_pct": 56.25,
            "mean_entropy_nats": 0.85,
            "premature_done_pct": 14.0,
            "parse_valid_pct": 98.5,
            "loop_collapse_rate_pct": 1.0,
        },
        {
            "name": "ep0.50",
            "checkpoint_path": "/pscratch/sft/ep0.50",
            "epoch_fraction": 0.50,
            "eval64_pass_at_1_pct": 43.75,
            "pass_at_4_pct": 68.75,
            "mean_entropy_nats": 0.64,
            "premature_done_pct": 12.5,
            "parse_valid_pct": 99.1,
            "loop_collapse_rate_pct": 1.5,
        },
        {
            "name": "ep1.00",
            "checkpoint_path": "/pscratch/sft/ep1.00",
            "epoch_fraction": 1.00,
            "eval64_pass_at_1_pct": 45.31,
            "pass_at_4_pct": 56.25,
            "mean_entropy_nats": 0.36,
            "premature_done_pct": 18.0,
            "parse_valid_pct": 98.0,
            "loop_collapse_rate_pct": 2.5,
        },
        {
            # Overtrained 2.0 ep checkpoint: highest greedy eval64, but collapsed entropy!
            "name": "ep2.00",
            "checkpoint_path": "/pscratch/sft/ep2.00",
            "epoch_fraction": 2.00,
            "eval64_pass_at_1_pct": 46.88,
            "pass_at_4_pct": 50.00,
            "mean_entropy_nats": 0.11,
            "collapse_warning": True,
            "premature_done_pct": 22.0,
            "parse_valid_pct": 97.0,
            "loop_collapse_rate_pct": 4.0,
        },
    ]

    rec = select_entropy_audit_winner(candidates, entropy_collapse_threshold_nats=0.25)
    assert rec["status"] == "RECOMMENDED"
    assert rec["recommended_checkpoint"] == "ep0.50"
    assert rec["recommended_path"] == "/pscratch/sft/ep0.50"
    assert rec["winner"]["headroom_pp"] == pytest.approx(25.0)
    assert rec["winner"]["eligible"] is True

    by_name = {c["name"]: c for c in rec["ranked_candidates"]}
    assert by_name["ep2.00"]["entropy_collapsed"] is True
    assert by_name["ep2.00"]["eligible"] is False
    assert "ep2.00" in rec["rationale"]


def test_select_entropy_audit_winner_guardrails_and_all_collapsed_fallback() -> None:
    # Disqualify a candidate with loop collapse / parse error spikes even if pass@4 is high.
    rec = select_entropy_audit_winner(
        [
            {
                "name": "ep0.50_healthy",
                "eval64_pass_at_1_pct": 42.0,
                "pass_at_4_pct": 62.0,
                "mean_entropy_nats": 0.55,
                "parse_valid_pct": 98.0,
                "loop_collapse_rate_pct": 2.0,
            },
            {
                "name": "ep1.00_broken_parser",
                "eval64_pass_at_1_pct": 45.0,
                "pass_at_4_pct": 75.0,
                "mean_entropy_nats": 0.50,
                "parse_valid_pct": 80.0,  # < 90% threshold -> disqualified
                "loop_collapse_rate_pct": 25.0,  # > 15% threshold -> disqualified
            },
        ]
    )
    assert rec["status"] == "RECOMMENDED"
    assert rec["recommended_checkpoint"] == "ep0.50_healthy"

    # All collapsed -> explicit WARNING_ALL_COLLAPSED status.
    rec_all_bad = select_entropy_audit_winner(
        [
            {"name": "ep1.50", "eval64_pass_at_1_pct": 44.0, "pass_at_4_pct": 52.0, "mean_entropy_nats": 0.19},
            {"name": "ep2.00", "eval64_pass_at_1_pct": 45.0, "pass_at_4_pct": 48.0, "mean_entropy_nats": 0.08},
        ]
    )
    assert rec_all_bad["status"] == "WARNING_ALL_COLLAPSED"
    assert rec_all_bad["recommended_checkpoint"] == "ep1.50"


# ---------------------------------------------------------------------------
# 4. Retention Gate, Multi-Run 3x328 Scoreboard, McNemar & <think> Loop Metrics
# ---------------------------------------------------------------------------


def test_compute_retention_report_boundary_and_mcnemar() -> None:
    # Exact 95.0% boundary PASS (57.0 / 60.0 == 0.95).
    rep_exact = compute_retention_report(
        {"name": "bf16_champion", "pass_at_1_pct": 60.0},
        {"name": "qad_4bit", "pass_at_1_pct": 57.0},
        retention_threshold=0.95,
    )
    assert rep_exact["passed"] is True
    assert rep_exact["verdict"] == "PASS"
    assert rep_exact["retention_pct"] == 95.0
    assert rep_exact["delta_pp"] == -3.0

    # Just below 95.0% boundary FAIL (56.99 / 60.0 == 94.98%).
    rep_fail = compute_retention_report(
        {"name": "bf16_champion", "pass_at_1_pct": 60.0},
        {"name": "naive_ptq", "pass_at_1_pct": 56.99},
        retention_threshold=0.95,
    )
    assert rep_fail["passed"] is False
    assert rep_fail["verdict"] == "FAIL"

    # Fail-closed when reference baseline is 0%.
    rep_zero = compute_retention_report(
        {"name": "bf16_zero", "pass_at_1_pct": 0.0},
        {"name": "qad_4bit", "pass_at_1_pct": 0.0},
        retention_threshold=0.95,
    )
    assert rep_zero["passed"] is False

    # McNemar exact p-value check.
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(8, 0) == pytest.approx(2.0 / 256.0)


def test_aggregate_multi_run_scoreboard_3x328_and_loop_metrics() -> None:
    clean_turn = {
        "output_token_ids": list(range(100, 140)) + [248069] + list(range(200, 215)),
    }
    loop_collapse_turn = {
        # Repeats the exact 8-token cycle 10 times inside <think> without closing.
        "output_token_ids": [10, 11, 12, 13, 14, 15, 16, 17] * 10,
    }
    lm_clean = summarize_turns_loop_metrics([clean_turn, clean_turn])
    lm_bad = summarize_turns_loop_metrics([clean_turn, loop_collapse_turn])
    assert lm_clean["loop_collapse_rate_pct"] == 0.0
    assert lm_clean["unclosed_think_rate_pct"] == 0.0
    assert lm_bad["loop_collapse_rate_pct"] == 50.0
    assert lm_bad["unclosed_think_rate_pct"] == 50.0

    def _make_run(run_idx: int, seed: int, solved_ids: set[str], turns: list[dict]) -> dict:
        tasks = [
            {"task_id": f"osworld_chrome_{i}", "domain": "chrome", "solved": 1 if f"osworld_chrome_{i}" in solved_ids else 0, "valid": 1}
            for i in range(5)
        ] + [
            {"task_id": f"osworld_calc_{i}", "domain": "libreoffice_calc", "solved": 1 if f"osworld_calc_{i}" in solved_ids else 0, "valid": 1}
            for i in range(5)
        ]
        return {
            "run_idx": run_idx,
            "seed": seed,
            "n_tasks": 10,
            "per_task": tasks,
            "behavioral_canaries": {
                "parse_error_rate_pct": 1.0,
                "premature_done_of_failures_pct": 10.0,
            },
            "turns": turns,
            "wall_seconds": 120.0,
        }

    # bf16_champion has 3 runs: 80%, 70%, 90% -> mean 80.0%, std 10.0%.
    bf16_runs = [
        _make_run(0, 42, {f"osworld_chrome_{i}" for i in range(4)} | {f"osworld_calc_{i}" for i in range(4)}, [clean_turn]),
        _make_run(1, 43, {f"osworld_chrome_{i}" for i in range(4)} | {f"osworld_calc_{i}" for i in range(3)}, [clean_turn]),
        _make_run(2, 44, {f"osworld_chrome_{i}" for i in range(5)} | {f"osworld_calc_{i}" for i in range(4)}, [clean_turn]),
    ]
    # qad_4bit: 80% -> 100.0% retention -> PASS, 0% loop collapse.
    qad_runs = [
        _make_run(0, 42, {f"osworld_chrome_{i}" for i in range(4)} | {f"osworld_calc_{i}" for i in range(4)}, [clean_turn]),
    ]
    # naive_ptq: 60% -> 75.0% retention -> FAIL, 50% loop collapse.
    ptq_runs = [
        _make_run(0, 42, {f"osworld_chrome_{i}" for i in range(3)} | {f"osworld_calc_{i}" for i in range(3)}, [clean_turn, loop_collapse_turn]),
    ]

    board = aggregate_multi_run_scoreboard(
        {
            "bf16_champion": bf16_runs,
            "qad_4bit": qad_runs,
            "naive_ptq": ptq_runs,
        },
        retention_threshold=0.95,
    )
    assert board["reference_arm"] == "bf16_champion"
    champ = board["arms"]["bf16_champion"]
    assert champ["num_runs"] == 3
    assert champ["mean_pass_at_1_pct"] == 80.0
    assert champ["std_pass_at_1_pct"] == pytest.approx(round(statistics.stdev([80.0, 70.0, 90.0]), 2))
    assert champ["parse_valid_pct"] == 99.0
    assert champ["loop_metrics"]["loop_collapse_rate_pct"] == 0.0

    assert board["retention_reports"]["qad_4bit"]["passed"] is True
    assert board["retention_reports"]["qad_4bit"]["retention_pct"] == 100.0
    assert board["retention_reports"]["naive_ptq"]["passed"] is False
    assert board["retention_reports"]["naive_ptq"]["retention_pct"] == 75.0
    assert board["arms"]["naive_ptq"]["loop_metrics"]["loop_collapse_rate_pct"] == 50.0
    assert "naive_ptq" in board["paired_comparisons"]
    assert board["paired_comparisons"]["naive_ptq"]["shared_tasks"] == 10

    md = render_eval_suite_markdown({**board, "mode": "osworld-328"})
    assert "## Scoreboard" in md
    assert "80.00% ± 10.00%" in md
    assert "`qad_4bit`" in md and "`PASS`" in md
    assert "`naive_ptq`" in md and "`FAIL`" in md
    assert "## Per-App Domain Breakdown" in md


# ---------------------------------------------------------------------------
# 5. Dry-Run CLI for All 3 Modes & Perlmutter Slurm Invariants
# ---------------------------------------------------------------------------


def _assert_sbatch_invariants(sbatch_path: Path, *, expect_lora: bool) -> None:
    text = sbatch_path.read_text(encoding="utf-8")
    # Valid bash syntax check via `bash -n`.
    res = subprocess.run(["bash", "-n", str(sbatch_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed for {sbatch_path}: {res.stderr}"

    assert "#SBATCH -A YOUR_NERSC_GPU_ACCOUNT" in text
    assert '#SBATCH -C "gpu&hbm80g"' in text
    assert '--entrypoint ""' in text
    assert "--kv-cache-dtype auto" in text
    assert "--engram-cpu-offload" in text
    assert "TORCHINDUCTOR_CACHE_DIR=" in text
    assert "/tmp/vllm-qwen4-eval-" in text
    assert "nvfp4" not in text.lower()
    if expect_lora:
        assert "--enable-lora" in text
        assert "--active-adapter-file" in text


def test_build_perlmutter_serve_sbatch_rejects_nvfp4() -> None:
    with pytest.raises(ValueError, match="nvfp4"):
        build_perlmutter_serve_sbatch(
            group_id="bad_nvfp4",
            serving_kind="m1_bf16_lora",
            model_path="/pscratch/model",
            nersc_work_dir="/pscratch/work",
            kv_cache_dtype="nvfp4",
        )


def test_eval_suite_dry_run_all_three_modes_and_resume(tmp_path: Path) -> None:
    # Mode 1: entropy-audit-eval64 (4 LoRA checkpoints sharing 1 M1 server + pass@4 on 16 tasks)
    ea_dir = tmp_path / "mode_entropy_audit"
    audit_jsonl = tmp_path / "entropy-audit.jsonl"
    audit_jsonl.write_text(
        json.dumps({"epoch_fraction": 0.5, "mean_entropy_nats": 0.61, "checkpoint_dir": "/pscratch/sft/ep0.50"}) + "\n"
        + json.dumps({"epoch_fraction": 2.0, "mean_entropy_nats": 0.12, "collapse_warning": True, "checkpoint_dir": "/pscratch/sft/ep2.00"}) + "\n",
        encoding="utf-8",
    )
    rc1 = eval_suite_cli_main(
        [
            "--mode", "entropy-audit-eval64",
            "--run-dir", str(ea_dir),
            "--checkpoint", "ep0.25=/pscratch/sft/ep0.25",
            "--checkpoint", "ep0.50=/pscratch/sft/ep0.50",
            "--checkpoint", "ep1.00=/pscratch/sft/ep1.00",
            "--checkpoint", "ep2.00=/pscratch/sft/ep2.00",
            "--pass-at-k", "4",
            "--pass-at-k-temp", "0.6",
            "--pass-at-k-tasks", "16",
            "--entropy-audit-jsonl", str(audit_jsonl),
            "--dry-run",
        ]
    )
    assert rc1 == 0
    plan1 = json.loads((ea_dir / "eval-suite-dry-run-plan.json").read_text(encoding="utf-8"))
    assert plan1["mode"] == "entropy-audit-eval64"
    assert plan1["totals"]["num_arms"] == 4
    assert plan1["totals"]["num_serving_groups"] == 1  # ONE M1 allocation with 0s hot-swap!
    assert plan1["perlmutter"]["serving_groups"][0]["zero_restart_hotswap"] is True
    assert plan1["splits"]["tasks_per_run"] == 64
    assert plan1["splits"]["pass_at_k_tasks"] == 16
    assert plan1["totals"]["total_scheduled_episodes"] == 4 * (64 + 16 * 4)
    assert plan1["totals"]["entropy_audit_jsonl_rows"] == 2
    assert plan1["gcp"]["project"] == DEFAULT_GCP_PROJECT
    assert plan1["gcp"]["zone"] == DEFAULT_GCP_ZONE
    assert plan1["gcp"]["vm"] == DEFAULT_GCP_VM
    assert "--machine-type=n2-standard-32" in " ".join(plan1["gcp"]["commands"]["resize_for_rollout"])
    assert "--machine-type=n2-standard-4" in " ".join(plan1["gcp"]["commands"]["restore_idle_machine"])
    _assert_sbatch_invariants(Path(plan1["perlmutter"]["serving_groups"][0]["sbatch_path"]), expect_lora=True)

    # Mode 2: eval64-arms (base + lora on M1, m2_fp8 on M2, w4a16 on Marlin)
    arms_dir = tmp_path / "mode_eval64_arms"
    rc2 = eval_suite_cli_main(
        [
            "--mode", "eval64-arms",
            "--run-dir", str(arms_dir),
            "--arm", "base",
            "--arm", "lora:rl_champ=/pscratch/rl/champ",
            "--arm", "m2_fp8:/pscratch/models/Qwen4-35B-A3B-FP8",
            "--arm", "w4a16:/pscratch/qad/qad_g64",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    plan2 = json.loads((arms_dir / "eval-suite-dry-run-plan.json").read_text(encoding="utf-8"))
    assert plan2["totals"]["num_arms"] == 4
    assert plan2["totals"]["num_serving_groups"] == 3  # M1(base+lora), M2(fp8), W4A16
    assert plan2["splits"]["tasks_per_run"] == 64
    for grp in plan2["perlmutter"]["serving_groups"]:
        _assert_sbatch_invariants(
            Path(grp["sbatch_path"]),
            expect_lora=(grp["serving_kind"] == "m1_bf16_lora"),
        )

    # Mode 3: osworld-328 with 3x328 multi-run + chunked resume skip
    s328_dir = tmp_path / "mode_osworld_328"
    # Pre-populate slice 0 of bf16_champion run 0 as completed to verify chunked resume!
    pre_slice = s328_dir / "arms" / "bf16_champion" / "run_0" / "slice_0" / "wave-summary.json"
    pre_slice.parent.mkdir(parents=True, exist_ok=True)
    pre_slice.write_text(
        json.dumps(
            {
                "n_tasks": 55,
                "valid_rate_pct": 100.0,
                "per_task": [
                    {"task_id": f"osworld_os_{i}", "domain": "os", "solved": 1, "valid": 1}
                    for i in range(55)
                ],
            }
        ),
        encoding="utf-8",
    )
    rc3 = eval_suite_cli_main(
        [
            "--mode", "osworld-328",
            "--run-dir", str(s328_dir),
            "--arm", "bf16_champion:lora=/pscratch/rl/champ:runs=3",
            "--arm", "base:base:runs=1",
            "--arm", "naive_ptq:w4a16=/pscratch/qad/ptq_g64:runs=1",
            "--arm", "qad_4bit:w4a16=/pscratch/qad/qad_g64:runs=1",
            "--dry-run",
        ]
    )
    assert rc3 == 0
    plan3 = json.loads((s328_dir / "eval-suite-dry-run-plan.json").read_text(encoding="utf-8"))
    assert plan3["splits"]["tasks_per_run"] == 328
    assert plan3["splits"]["slice_counts"] == [55, 55, 55, 55, 54, 54]
    assert plan3["totals"]["resumed_skipped_slices"] == 1
    # Total runs across arms: 3 + 1 + 1 + 1 = 6 runs * 328 = 1968 episodes minus 55 resumed = 1913.
    assert plan3["totals"]["total_scheduled_episodes"] == 6 * 328 - 55
    for grp in plan3["perlmutter"]["serving_groups"]:
        _assert_sbatch_invariants(
            Path(grp["sbatch_path"]),
            expect_lora=(grp["serving_kind"] == "m1_bf16_lora"),
        )


# ---------------------------------------------------------------------------
# 6. Stage 9B Edge Export Verification, Tamper Detection & MLX / llama.cpp Bundle
# ---------------------------------------------------------------------------


class _SyntheticQwen4EdgeModel(nn.Module):
    """Compact synthetic model covering every Qwen4-35B-A3B BF16 & W4A16 layer family."""

    def __init__(self, d: int = 128, vocab: int = 64) -> None:
        super().__init__()
        torch.manual_seed(17)
        self.visual = nn.ModuleDict({"patch_embed": nn.Linear(d, d, bias=False)})
        layer0 = nn.ModuleDict(
            {
                "self_attn": nn.ModuleDict({"q_proj": nn.Linear(d, d, bias=False)}),
                "linear_attn": nn.ModuleDict({"out_proj": nn.Linear(d, d, bias=False)}),
                "mlp": nn.ModuleDict(
                    {
                        "gate": nn.Linear(d, 4, bias=False),
                        "shared_expert": nn.ModuleDict({"gate_proj": nn.Linear(d, d, bias=False)}),
                        "experts": nn.ModuleList(
                            [
                                nn.ModuleDict(
                                    {
                                        "gate_proj": nn.Linear(d, d, bias=False),
                                        "down_proj": nn.Linear(d, d, bias=False),
                                    }
                                )
                                for _ in range(2)
                            ]
                        ),
                    }
                ),
            }
        )
        self.language_model = nn.ModuleDict(
            {
                "layers": nn.ModuleList([layer0]),
                "engram": nn.ModuleDict({"table": nn.Embedding(32, d)}),
            }
        )
        self.lm_head = nn.Linear(d, vocab, bias=False)


@pytest.mark.parametrize("group_size", [64, 128])
def test_edge_export_verify_and_generate_bundle_end_to_end(group_size: int, tmp_path: Path) -> None:
    model = _SyntheticQwen4EdgeModel(d=128, vocab=64)
    grid_cfg = MixedPrecisionGridConfig(bits=4, group_size=group_size, symmetric=False)
    exp_dir = tmp_path / f"w4a16_g{group_size}"
    export_mixed_precision_w4a16_checkpoint(
        model,
        exp_dir,
        grid_cfg,
        target_formats=("vllm_marlin", "mlx_4bit"),
    )

    vrep = verify_w4a16_export_bundle(exp_dir)
    assert vrep["passed"] is True, vrep["errors"]
    assert vrep["grid"]["bits"] == 4
    assert vrep["grid"]["group_size"] == group_size
    assert vrep["grid"]["mode"] == "affine"
    assert vrep["counts"]["routed_expert_triplets"] == 4  # 2 experts x (gate_proj, down_proj)
    assert vrep["counts"]["ple_table_triplets"] == 1
    assert vrep["counts"]["bf16_sensitive_quantized_violations"] == 0
    for cat in ("visual", "router_gate", "linear_attn", "self_attn", "shared_expert", "lm_head"):
        assert vrep["sensitive_layer_audit"][cat]["quantized_violations"] == 0
        assert vrep["sensitive_layer_audit"][cat]["dtype_violations"] == 0
        assert vrep["sensitive_layer_audit"][cat]["bf16_preserved_tensors"] >= 1

    # Full-scale Qwen4 footprint matches ~23-25 GiB GPU + ~10-11 GiB CPU PLE RAM.
    full_fp = vrep["qwen4_full_scale_footprint"]
    assert 23.0 <= full_fp["w4_gpu_gib"] <= 25.5
    assert 9.5 <= full_fp["w4_ram_gib"] <= 11.5
    assert vrep["hardware_targets"]["apple_silicon_48gb_unified"]["fits"] is True
    assert vrep["hardware_targets"]["apple_silicon_64gb_unified"]["fits"] is True

    # Generate complete MLX + llama.cpp edge deployment bundle via CLI (including --smoke-local-mlx).
    bundle_dir = tmp_path / f"edge_bundle_g{group_size}"
    rc = edge_export_cli_main(
        [
            "--export-dir", str(exp_dir),
            "--out-dir", str(bundle_dir),
            "--smoke-local-mlx",
        ]
    )
    assert rc == 0

    mlx_cfg_path = bundle_dir / "mlx_edge_config.json"
    llama_path = bundle_dir / "llama_cpp_conversion_recipe.json"
    report_path = bundle_dir / "edge_deployment_report.json"
    guide_path = bundle_dir / "edge_deployment_guide.md"
    for p in (mlx_cfg_path, llama_path, report_path, guide_path):
        assert p.is_file()

    mlx_cfg = json.loads(mlx_cfg_path.read_text(encoding="utf-8"))
    assert mlx_cfg["quantization"]["bits"] == 4
    assert mlx_cfg["quantization"]["group_size"] == group_size
    assert mlx_cfg["quantization"]["mode"] == "affine"
    assert mlx_cfg["quantization"]["bias_conversion"] == "biases = -zeros * scales"
    assert mlx_cfg["qwen4_decode_invariants"]["skip_special_tokens"] is False
    assert "mlx_lm.generate" in mlx_cfg["cli_commands"]["mlx_generate_smoke"]

    llama_rec = json.loads(llama_path.read_text(encoding="utf-8"))
    assert llama_rec["recommended_gguf_quant"] == "Q4_K_M"
    assert any("--tensor-type" in step["command"] for step in llama_rec["conversion_steps"])

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert report["local_mlx_smoke"]["status"] in {"PASS", "SKIPPED"}

    guide_txt = guide_path.read_text(encoding="utf-8")
    assert "mlx_lm.generate" in guide_txt
    assert "llama-quantize" in guide_txt
    assert "skip_special_tokens=False" in guide_txt


def test_edge_export_verify_catches_tampered_bf16_layers_and_corrupt_tensors(tmp_path: Path) -> None:
    model = _SyntheticQwen4EdgeModel(d=128, vocab=64)
    grid_cfg = MixedPrecisionGridConfig(bits=4, group_size=64, symmetric=False)
    base_dir = tmp_path / "clean_export"
    export_mixed_precision_w4a16_checkpoint(model, base_dir, grid_cfg)

    def _clone_export(name: str) -> tuple[Path, dict[str, torch.Tensor], dict]:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        tensors = safetensors_load_file(str(base_dir / "model.safetensors"))
        manifest = json.loads((base_dir / "quant_manifest.json").read_text(encoding="utf-8"))
        return d, dict(tensors), manifest

    # Tamper 1: Quantize MoE router gate (`mlp.gate`) -> MUST FAIL-CLOSED!
    d1, t1, m1 = _clone_export("tamper_router_quantized")
    fake_w = torch.randn(4, 128)
    q_int, sc, zr = pack_w4a16_affine(fake_w, group_size=64, symmetric=False)
    t1.pop("language_model.layers.0.mlp.gate.weight")
    t1["language_model.layers.0.mlp.gate.qweight"] = pack_int4_to_int32(q_int, symmetric=False)
    t1["language_model.layers.0.mlp.gate.scales"] = sc
    t1["language_model.layers.0.mlp.gate.zeros"] = zr
    safetensors_save_file(t1, str(d1 / "model.safetensors"))
    (d1 / "quant_manifest.json").write_text(json.dumps(m1), encoding="utf-8")
    rep1 = verify_w4a16_export_bundle(d1)
    assert rep1["passed"] is False
    assert rep1["counts"]["bf16_sensitive_quantized_violations"] >= 1
    assert any("mlp.gate" in e for e in rep1["errors"])
    with pytest.raises(ValueError, match="verification FAILED"):
        generate_edge_deployment_bundle(d1, tmp_path / "should_fail_1")

    # Tamper 2: Quantize Vision encoder (`visual.patch_embed`) -> MUST FAIL-CLOSED!
    d2, t2, m2 = _clone_export("tamper_vision_quantized")
    q_v, sc_v, zr_v = pack_w4a16_affine(torch.randn(128, 128), group_size=64, symmetric=False)
    t2["visual.patch_embed.qweight"] = pack_int4_to_int32(q_v, symmetric=False)
    t2["visual.patch_embed.scales"] = sc_v
    t2["visual.patch_embed.zeros"] = zr_v
    safetensors_save_file(t2, str(d2 / "model.safetensors"))
    (d2 / "quant_manifest.json").write_text(json.dumps(m2), encoding="utf-8")
    rep2 = verify_w4a16_export_bundle(d2)
    assert rep2["passed"] is False
    assert rep2["sensitive_layer_audit"]["visual"]["quantized_violations"] >= 1

    # Tamper 3: Cast `lm_head.weight` from BF16 to int8 -> MUST FAIL-CLOSED!
    d3, t3, m3 = _clone_export("tamper_lm_head_int8")
    t3["lm_head.weight"] = torch.zeros((64, 128), dtype=torch.int8)
    safetensors_save_file(t3, str(d3 / "model.safetensors"))
    (d3 / "quant_manifest.json").write_text(json.dumps(m3), encoding="utf-8")
    rep3 = verify_w4a16_export_bundle(d3)
    assert rep3["passed"] is False
    assert rep3["sensitive_layer_audit"]["lm_head"]["dtype_violations"] >= 1

    # Tamper 4: Inject NaN into routed expert scales -> MUST FAIL-CLOSED!
    d4, t4, m4 = _clone_export("tamper_nan_scales")
    sc_key = "language_model.layers.0.mlp.experts.0.gate_proj.scales"
    bad_sc = t4[sc_key].clone()
    bad_sc[0, 0] = float("nan")
    t4[sc_key] = bad_sc
    safetensors_save_file(t4, str(d4 / "model.safetensors"))
    (d4 / "quant_manifest.json").write_text(json.dumps(m4), encoding="utf-8")
    rep4 = verify_w4a16_export_bundle(d4)
    assert rep4["passed"] is False
    assert any("non-finite" in e for e in rep4["errors"])

    # Tamper 5: Drop `.zeros` from quantized expert triplet -> MUST FAIL-CLOSED!
    d5, t5, m5 = _clone_export("tamper_missing_zeros")
    t5.pop("language_model.layers.0.mlp.experts.0.down_proj.zeros")
    safetensors_save_file(t5, str(d5 / "model.safetensors"))
    (d5 / "quant_manifest.json").write_text(json.dumps(m5), encoding="utf-8")
    rep5 = verify_w4a16_export_bundle(d5)
    assert rep5["passed"] is False
    assert any("Incomplete W4A16 triplet" in e for e in rep5["errors"])

    # Tamper 6: Flip manifest `preserve_vision_bf16` to False -> MUST FAIL-CLOSED!
    d6, t6, m6 = _clone_export("tamper_manifest_invariant")
    m6["invariants"]["preserve_vision_bf16"] = False
    safetensors_save_file(t6, str(d6 / "model.safetensors"))
    (d6 / "quant_manifest.json").write_text(json.dumps(m6), encoding="utf-8")
    rep6 = verify_w4a16_export_bundle(d6)
    assert rep6["passed"] is False
    assert any("preserve_vision_bf16" in e for e in rep6["errors"])

    # Also verify direct MLX & llama.cpp helpers reject tampered bundles fail-closed.
    with pytest.raises(ValueError, match="invalid W4A16"):
        build_mlx_4bit_edge_config(d1, tmp_path / "mlx_fail")
    with pytest.raises(ValueError, match="invalid W4A16"):
        build_llama_cpp_conversion_recipe(d1, tmp_path / "llama_fail")


def _create_synthetic_sharded_bf16_qwen4_dir(base_dir: Path, *, d: int = 128, num_experts: int = 2) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(29)
    s1 = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.randn(32, d, dtype=torch.bfloat16),
    }
    s2 = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(num_experts, 2 * d, d, dtype=torch.bfloat16) * 0.2,
        "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(num_experts, d, d, dtype=torch.bfloat16) * 0.2,
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(num_experts, d, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": torch.randn(1, d, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": torch.randn(4, 4, dtype=torch.bfloat16),
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": torch.tensor([1, 2, 3], dtype=torch.int64),
    }
    s3 = {
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(3 * d, d, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.3.self_attn.q_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.1,
        "lm_head.weight": torch.randn(64, d, dtype=torch.bfloat16) * 0.1,
    }
    safetensors_save_file(s1, str(base_dir / "model-00001-of-00003.safetensors"))
    safetensors_save_file(s2, str(base_dir / "model-00002-of-00003.safetensors"))
    safetensors_save_file(s3, str(base_dir / "model-00003-of-00003.safetensors"))
    wm = {
        **{k: "model-00001-of-00003.safetensors" for k in s1},
        **{k: "model-00002-of-00003.safetensors" for k in s2},
        **{k: "model-00003-of-00003.safetensors" for k in s3},
    }
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1000}, "weight_map": wm}, indent=2),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"hidden_size": d, "moe_intermediate_size": d, "num_experts": num_experts},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("group_size", [64, 128])
def test_edge_export_verify_and_generate_bundle_sharded_vllm_compressed_tensors(
    group_size: int,
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / f"base_sharded_g{group_size}"
    _create_synthetic_sharded_bf16_qwen4_dir(base_dir, d=128, num_experts=2)

    exp_dir = tmp_path / f"vllm_w4a16_g{group_size}"
    grid_cfg = MixedPrecisionGridConfig(
        bits=4,
        group_size=group_size,
        symmetric=False,
        integer_zero_point=True,
    )
    export_streaming_vllm_w4a16_checkpoint(
        base_dir,
        exp_dir,
        grid_cfg,
        target_formats=("vllm_marlin", "mlx_4bit"),
    )

    vrep = verify_qad_export_manifest(exp_dir)
    assert vrep["passed"] is True, vrep["errors"]
    assert vrep["checkpoint_format"] == "vllm_compressed_tensors_sharded"
    assert vrep["vllm_config_verified"] is True
    assert vrep["grid"]["bits"] == 4
    assert vrep["grid"]["group_size"] == group_size
    assert vrep["grid"]["mode"] == "affine"
    assert vrep["counts"]["routed_expert_triplets"] == 6  # 2 experts x (gate_proj, up_proj, down_proj)
    assert vrep["counts"]["bf16_sensitive_quantized_violations"] == 0
    for cat in ("visual", "router_gate", "linear_attn", "self_attn", "shared_expert", "lm_head"):
        assert vrep["sensitive_layer_audit"][cat]["quantized_violations"] == 0
        assert vrep["sensitive_layer_audit"][cat]["dtype_violations"] == 0
        assert vrep["sensitive_layer_audit"][cat]["bf16_preserved_tensors"] >= 1

    bundle_dir = tmp_path / f"sharded_edge_bundle_g{group_size}"
    bundle_rep = export_edge_bundle(exp_dir, bundle_dir, smoke_local_mlx=False)
    assert bundle_rep["report"]["status"] == "PASS"
    assert (bundle_dir / "mlx_edge_config.json").is_file()
    assert (bundle_dir / "llama_cpp_conversion_recipe.json").is_file()
    assert (bundle_dir / "edge_deployment_guide.md").is_file()


def test_edge_export_sharded_vllm_catches_tampered_config_and_shards(tmp_path: Path) -> None:
    base_dir = tmp_path / "base_sharded_tamper"
    _create_synthetic_sharded_bf16_qwen4_dir(base_dir, d=128, num_experts=2)
    clean_dir = tmp_path / "clean_vllm_w4a16"
    grid_cfg = MixedPrecisionGridConfig(bits=4, group_size=64, symmetric=False, integer_zero_point=True)
    export_streaming_vllm_w4a16_checkpoint(base_dir, clean_dir, grid_cfg)

    def _clone_sharded(name: str) -> Path:
        dst = tmp_path / name
        dst.mkdir(parents=True, exist_ok=True)
        for p in clean_dir.iterdir():
            if p.suffix == ".safetensors":
                safetensors_save_file(safetensors_load_file(str(p)), str(dst / p.name))
            else:
                (dst / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    # Tamper 1: config.json globally targets "Linear" -> MUST FAIL-CLOSED!
    d1 = _clone_sharded("sharded_tamper_linear_target")
    c1 = json.loads((d1 / "config.json").read_text(encoding="utf-8"))
    c1["quantization_config"]["config_groups"]["group_0"]["targets"] = ["Linear"]
    (d1 / "config.json").write_text(json.dumps(c1, indent=2), encoding="utf-8")
    rep1 = verify_w4a16_export_bundle(d1)
    assert rep1["passed"] is False
    assert any("Linear" in e for e in rep1["errors"])

    # Tamper 2: Quantize MoE router gate (`mlp.gate`) inside shard 2 -> MUST FAIL-CLOSED!
    d2 = _clone_sharded("sharded_tamper_router_gate")
    s2_path = d2 / "model-00002-of-00003.safetensors"
    s2 = dict(safetensors_load_file(str(s2_path)))
    wp, ws, wz = quantize_expert_tensor_for_vllm(torch.randn(16, 128, dtype=torch.bfloat16), group_size=64, symmetric=False)
    s2.pop("model.language_model.layers.0.mlp.gate.weight")
    s2["model.language_model.layers.0.mlp.gate.weight_packed"] = wp
    s2["model.language_model.layers.0.mlp.gate.weight_scale"] = ws
    assert wz is not None
    s2["model.language_model.layers.0.mlp.gate.weight_zero_point"] = wz
    s2["model.language_model.layers.0.mlp.gate.weight_shape"] = torch.tensor([16, 128], dtype=torch.int64)
    safetensors_save_file(s2, str(s2_path))
    idx2 = json.loads((d2 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    idx2["weight_map"].pop("model.language_model.layers.0.mlp.gate.weight")
    for suffix in ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape"):
        idx2["weight_map"][f"model.language_model.layers.0.mlp.gate.{suffix}"] = s2_path.name
    (d2 / "model.safetensors.index.json").write_text(json.dumps(idx2, indent=2), encoding="utf-8")
    rep2 = verify_w4a16_export_bundle(d2)
    assert rep2["passed"] is False
    assert rep2["counts"]["bf16_sensitive_quantized_violations"] >= 1
    assert rep2["sensitive_layer_audit"]["router_gate"]["quantized_violations"] >= 1

    # Tamper 3: Drop `.weight_zero_point` from routed expert -> MUST FAIL-CLOSED!
    d3 = _clone_sharded("sharded_tamper_missing_zp")
    s3_path = d3 / "model-00002-of-00003.safetensors"
    s3 = dict(safetensors_load_file(str(s3_path)))
    drop_key = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_zero_point"
    s3.pop(drop_key)
    safetensors_save_file(s3, str(s3_path))
    idx3 = json.loads((d3 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    idx3["weight_map"].pop(drop_key)
    (d3 / "model.safetensors.index.json").write_text(json.dumps(idx3, indent=2), encoding="utf-8")
    rep3 = verify_w4a16_export_bundle(d3)
    assert rep3["passed"] is False
    assert any("weight_zero_point" in e for e in rep3["errors"])

    # Tamper 4: Inject NaN into `.weight_scale` -> MUST FAIL-CLOSED!
    d4 = _clone_sharded("sharded_tamper_nan_scale")
    s4_path = d4 / "model-00002-of-00003.safetensors"
    s4 = dict(safetensors_load_file(str(s4_path)))
    sc_key = "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale"
    bad_sc = s4[sc_key].clone()
    bad_sc[0, 0] = float("nan")
    s4[sc_key] = bad_sc
    safetensors_save_file(s4, str(s4_path))
    rep4 = verify_w4a16_export_bundle(d4)
    assert rep4["passed"] is False
    assert any("non-finite" in e for e in rep4["errors"])

    # Tamper 5: Cast `lm_head.weight` in shard 3 from BF16 to int8 -> MUST FAIL-CLOSED!
    d5 = _clone_sharded("sharded_tamper_lm_head_i8")
    s5_path = d5 / "model-00003-of-00003.safetensors"
    s5 = dict(safetensors_load_file(str(s5_path)))
    s5["lm_head.weight"] = torch.zeros((64, 128), dtype=torch.int8)
    safetensors_save_file(s5, str(s5_path))
    rep5 = verify_w4a16_export_bundle(d5)
    assert rep5["passed"] is False
    assert rep5["sensitive_layer_audit"]["lm_head"]["dtype_violations"] >= 1
