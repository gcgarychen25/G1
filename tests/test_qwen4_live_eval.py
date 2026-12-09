"""Fast CPU unit tests for Qwen4-35B-A3B R1-R3 live eval64 server, splitter, and orchestrator."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN4_DIR = REPO_ROOT / "scripts" / "eval" / "qwen4_moe"
sys.path.insert(0, str(QWEN4_DIR))

from prepare_eval64_halves import DEFAULT_SPLITS_JSON, DOMAIN_PRIORITY, build_eval64_halves, split_eval64_rows  # noqa: E402
from run_qwen4_live_eval64 import aggregate_live_eval64_summary  # noqa: E402
from serve_qwen4_vllm import (  # noqa: E402
    build_engine_kwargs,
    normalize_qwen4_prompt,
    strip_qwen4_eos_tokens,
)


def test_prepare_eval64_halves_stratified_and_disjoint(tmp_path: Path) -> None:
    manifest = build_eval64_halves(DEFAULT_SPLITS_JSON, tmp_path)
    assert manifest["total_tasks"] == 64
    assert manifest["half_a"]["count"] == 32
    assert manifest["half_b"]["count"] == 32
    assert manifest["disjoint_verified"] is True

    # Every domain differs by at most 1 task between Half A and Half B
    ca = manifest["half_a"]["domain_counts"]
    cb = manifest["half_b"]["domain_counts"]
    assert set(ca) == set(cb)
    for dom in ca:
        assert abs(ca[dom] - cb[dom]) <= 1, f"Domain {dom} unbalanced: A={ca[dom]} vs B={cb[dom]}"

    # Heavy domains appear first in both halves
    data = json.loads(DEFAULT_SPLITS_JSON.read_text(encoding="utf-8"))
    half_a, half_b = split_eval64_rows(data["eval64"])
    for half in (half_a, half_b):
        prios = [DOMAIN_PRIORITY[r["domain"]] for r in half]
        assert prios == sorted(prios)

    # Parquet files exist and contain exact row counts
    import pyarrow.parquet as pq

    ta = pq.read_table(manifest["half_a"]["parquet"])
    tb = pq.read_table(manifest["half_b"]["parquet"])
    assert ta.num_rows == 32
    assert tb.num_rows == 32
    keys_a = {row["env_key"] for row in ta.to_pydict()["metadata"]}
    keys_b = {row["env_key"] for row in tb.to_pydict()["metadata"]}
    assert len(keys_a) == 32 and len(keys_b) == 32 and not (keys_a & keys_b)


def test_strip_qwen4_eos_tokens_preserves_think_and_tool_call() -> None:
    raw = (
        "Let me inspect the cell.\n</think>\n"
        "Action: Click cell A1.\n"
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n"
        "</function>\n</tool_call><|im_end|><|endoftext|>"
    )
    cleaned = strip_qwen4_eos_tokens(raw)
    assert "</think>" in cleaned
    assert "<tool_call>" in cleaned and "</tool_call>" in cleaned
    assert "<|im_end|>" not in cleaned
    assert "<|endoftext|>" not in cleaned
    assert cleaned.endswith("</tool_call>")


def test_normalize_qwen4_prompt_idempotent() -> None:
    src = (
        "<|im_start|>system\nYou are a desktop agent.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Open Calc.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    once = normalize_qwen4_prompt(src, "high")
    twice = normalize_qwen4_prompt(once, "high")
    assert once == twice
    assert once.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
    assert once.endswith("<|im_start|>assistant\n<think>")
    assert not once.endswith("<think>\n")


def test_build_engine_kwargs_enforces_sm80_and_qwen4_invariants() -> None:
    ns = argparse.Namespace(
        model="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B",
        dtype="bfloat16",
        kv_cache_dtype="auto",
        tp=4,
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        max_num_seqs=48,
        max_num_batched_tokens=0,
        limit_mm_image=1,
        enable_prefix_caching=True,
        enable_expert_parallel=True,
        moe_backend="auto",
        engram_cpu_offload=True,
        mtp_tokens=3,
        speculative_config="",
        enable_lora=False,
        disable_custom_all_reduce=True,
        enforce_eager=False,
    )
    kw = build_engine_kwargs(ns)
    assert kw["trust_remote_code"] is True
    assert kw["kv_cache_dtype"] == "auto"
    assert kw["enable_expert_parallel"] is True
    assert kw["engram_config"] == {"cpu_offload": True}
    assert kw["speculative_config"] == {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "index_share_for_mtp_iteration": True,
    }
    assert "moe_backend" not in kw

    bad = argparse.Namespace(**{**vars(ns), "kv_cache_dtype": "nvfp4"})
    with pytest.raises(ValueError, match="nvfp4"):
        build_engine_kwargs(bad)


def test_aggregate_live_eval64_summary_combines_halves_and_pairs_fp8() -> None:
    r1 = {
        "n_tasks": 2, "pass_at_1_pct": 50.0, "mer_pct": 50.0, "valid_rate_pct": 100.0, "wall_seconds": 100.0,
        "per_task": [
            {"task_id": "t1", "domain": "os", "solved": 1, "valid": 1, "mer": 1.0},
            {"task_id": "t2", "domain": "chrome", "solved": 0, "valid": 1, "mer": 0.0},
        ],
    }
    r2 = {
        "n_tasks": 2, "pass_at_1_pct": 100.0, "mer_pct": 100.0, "valid_rate_pct": 100.0, "wall_seconds": 80.0,
        "per_task": [
            {"task_id": "t3", "domain": "os", "solved": 1, "valid": 1, "mer": 1.0},
            {"task_id": "t4", "domain": "chrome", "solved": 1, "valid": 1, "mer": 1.0},
        ],
    }
    r3 = {
        "n_tasks": 2, "pass_at_1_pct": 50.0, "mer_pct": 50.0, "valid_rate_pct": 100.0, "wall_seconds": 75.0,
        "per_task": [
            {"task_id": "t1", "domain": "os", "solved": 1, "valid": 1, "mer": 1.0},
            {"task_id": "t2", "domain": "chrome", "solved": 0, "valid": 1, "mer": 0.0},
        ],
    }
    out = aggregate_live_eval64_summary(r1, r2, r3, ref_4b_by_task={"ep2": {"t1": 0, "t2": 0, "t3": 1, "t4": 0}})
    comb = out["bf16_combined_eval64"]
    assert comb["n_tasks"] == 4
    assert comb["solves"] == 3
    assert comb["pass_at_1_pct"] == 75.0
    assert comb["vs_qwen35_4b"]["ep2"]["wins"] == 2
    assert comb["vs_qwen35_4b"]["ep2"]["losses"] == 0

    paired = out["paired_half_a_bf16_vs_fp8"]
    assert paired["shared_tasks"] == 2
    assert paired["delta_fp8_minus_bf16_pp"] == 0.0
    assert paired["live_wall_speedup_fp8_vs_bf16"] == round(100.0 / 75.0, 3)


def test_serve_node_qwen4_bash_syntax_and_entrypoint() -> None:
    sh = QWEN4_DIR / "serve_node_qwen4.sh"
    res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    txt = sh.read_text(encoding="utf-8")
    assert '--entrypoint ""' in txt
    assert "nvfp4" not in txt
