"""Fast CPU unit tests for Stage 7B.3 & Stage 7C Qwen4-35B-A3B Online MoE RL Orchestrator."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN4_DIR = REPO_ROOT / "scripts" / "eval" / "qwen4_moe"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(QWEN4_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN4_DIR))

from g1.training.qwen4_moe.rl_learner import Qwen4MoERLConfig, prepare_moe_rl_turns  # noqa: E402
import run_qwen4_online_rl as orch  # noqa: E402
from serve_qwen4_vllm import normalize_qwen4_prompt  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_parquet(path: Path, task_ids: list[str], split: str = "train") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.Table.from_pydict(
        {
            "problem": [f"Complete the task: {t}" for t in task_ids],
            "metadata": [{"env_key": f"lite.osworld@{t}", "split": split} for t in task_ids],
        }
    )
    pq.write_table(tbl, path)
    return path


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _make_tar_from_files(tar_path: Path, files: dict[str, bytes]) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel, data in files.items():
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return tar_path


def _make_capture_record(
    *,
    request_id: str,
    raw_prompt: str,
    response_text: str,
    prompt_token_ids: list[int],
    output_token_ids: list[int],
    output_logprobs: list[float],
    adapter: str = "base",
    adapter_path: str | None = None,
    image_sha256s: list[str] | None = None,
    reasoning_effort: str = "high",
    routed_experts: dict[str, Any] | None = None,
    ts: float = 1000.0,
) -> dict[str, Any]:
    norm_prompt = normalize_qwen4_prompt(raw_prompt, reasoning_effort) if reasoning_effort else raw_prompt
    rec: dict[str, Any] = {
        "ts": ts,
        "served_name": "qwen4-m1_mtp-rep0",
        "request_id": request_id,
        "adapter": adapter,
        "adapter_path": adapter_path,
        "adapter_int_id": None if adapter == "base" else 1,
        "prompt_sha256": orch.sha256_text(norm_prompt),
        "raw_prompt_sha256": orch.sha256_text(raw_prompt),
        "response_sha256": orch.sha256_text(response_text),
        "image_sha256s": list(image_sha256s or ["deadbeef0001"]),
        "prompt_text": norm_prompt,
        "response_text": response_text,
        "prompt_token_ids": list(prompt_token_ids),
        "output_token_ids": list(output_token_ids),
        "output_logprobs": list(output_logprobs),
        "finish_reason": "stop",
    }
    if routed_experts is not None:
        rec["routed_experts"] = routed_experts
    return rec


def _make_orchestrator_args(tmp_path: Path, **overrides: Any) -> argparse.Namespace:
    parser = orch.build_arg_parser()
    defaults = vars(parser.parse_args([]))
    defaults.update(
        {
            "run_dir": str(tmp_path / "run"),
            "nersc_work": "g1-qwen4/test-online-rl",
            "gcp_run": "qwen4-test-online-rl",
            "tasks_per_wave": 4,
            "num_waves": 2,
            "group_size": 4,
            "eval_every": 2,
            "min_active_tasks": 1,
            "seed": 42,
        }
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# 1. Unified Zero-Overlap RL Task Catalog & Frontier Sampling Progression
# ---------------------------------------------------------------------------


def test_unified_catalog_loads_parquet_jsonl_manifest_and_blocks_eval_overlap(tmp_path: Path) -> None:
    pq_synth = _write_parquet(
        tmp_path / "libreoffice.synth814.parquet",
        ["synth_impress_01", "synth_calc_01", "synth_writer_01"],
    )
    jsonl_ma = _write_jsonl(
        tmp_path / "g1_multiapp_bridge.jsonl",
        [
            {"task_id": "g1_ma_bridge_01", "instruction": "Transfer CSV to Writer"},
            {"task_id": "g1_ma_bridge_02", "instruction": "Open Chrome and Calc"},
        ],
    )
    manifest_calc = tmp_path / "calc_bridge_manifest.json"
    manifest_calc.write_text(
        json.dumps(
            {
                "waves": [
                    {"wave_idx": 1, "task_ids": ["g1_calc_bridge_01", "g1_calc_bridge_02", "synth_calc_01"]}
                ]
            }
        ),
        encoding="utf-8",
    )

    splits_json = tmp_path / "splits.json"
    splits_json.write_text(
        json.dumps(
            {
                "eval64": [{"task_id": "osworld_calc_eval_01", "domain": "libreoffice_calc"}],
                "test100": [{"task_id": "osworld_os_test_01", "domain": "os"}],
                "rl_train164": [],
            }
        ),
        encoding="utf-8",
    )
    exclude_ids = orch.load_eval_exclude_ids(splits_json)
    assert exclude_ids == {"osworld_calc_eval_01", "osworld_os_test_01"}

    catalog = orch.load_unified_task_catalog(
        [pq_synth, jsonl_ma, manifest_calc],
        eval_exclude_ids=exclude_ids,
        fail_on_overlap=True,
    )
    # Deduplicated across all 3 sources (synth_calc_01 counted once)
    assert list(catalog.keys()) == [
        "synth_impress_01",
        "synth_calc_01",
        "synth_writer_01",
        "g1_ma_bridge_01",
        "g1_ma_bridge_02",
        "g1_calc_bridge_01",
        "g1_calc_bridge_02",
    ]
    assert catalog["synth_impress_01"]["domain"] == "libreoffice_impress"
    assert catalog["g1_ma_bridge_01"]["domain"] == "multi_apps"
    assert catalog["g1_calc_bridge_01"]["domain"] == "libreoffice_calc"

    # Wave parquet export round-trip
    out_pq = orch.write_wave_parquet(["synth_impress_01", "g1_calc_bridge_01"], catalog, tmp_path / "w1.parquet")
    tbl = pq.read_table(out_pq)
    assert tbl.num_rows == 2
    assert [m["env_key"] for m in tbl.to_pydict()["metadata"]] == [
        "lite.osworld@synth_impress_01",
        "lite.osworld@g1_calc_bridge_01",
    ]

    # Fail-closed on eval contamination
    leaked_pq = _write_parquet(tmp_path / "leaked.parquet", ["synth_calc_01", "osworld_calc_eval_01"])
    with pytest.raises(ValueError, match="Eval contamination detected"):
        orch.load_unified_task_catalog([leaked_pq], eval_exclude_ids=exclude_ids, fail_on_overlap=True)


def test_real_repo_unified_catalog_zero_overlap_when_present() -> None:
    if not (
        orch.DEFAULT_SYNTH814_PARQUET.is_file()
        and orch.DEFAULT_MULTIAPP_BRIDGE_JSONL.is_file()
        and orch.DEFAULT_CALC_BRIDGE_PARQUET.is_file()
        and orch.DEFAULT_SPLITS_JSON.is_file()
    ):
        pytest.skip("Workspace catalog fixtures not present")

    exclude = orch.load_eval_exclude_ids(
        orch.DEFAULT_SPLITS_JSON,
        [orch.DEFAULT_EVAL115_PARQUET] if orch.DEFAULT_EVAL115_PARQUET.is_file() else (),
    )
    catalog = orch.load_unified_task_catalog(
        [
            orch.DEFAULT_SYNTH814_PARQUET,
            orch.DEFAULT_MULTIAPP_BRIDGE_JSONL,
            orch.DEFAULT_CALC_BRIDGE_PARQUET,
        ],
        eval_exclude_ids=exclude,
        fail_on_overlap=True,
    )
    assert len(catalog) == 814 + 80 + 96
    assert not (set(catalog.keys()) & exclude)


def test_frontier_sampling_wave_progression_and_resumable_task_history(tmp_path: Path) -> None:
    candidates = [f"synth_calc_{i:02d}" for i in range(1, 13)]
    hist_path = tmp_path / "task-history.json"
    history: dict[str, list[float]] = orch.load_task_history(hist_path)
    assert history == {}

    # Wave 1: all unseen -> deterministic budget=4
    w1_a = orch.select_wave_frontier_tasks(history, candidates, tasks_per_wave=4, wave_idx=1, seed=42)
    w1_b = orch.select_wave_frontier_tasks(history, candidates, tasks_per_wave=4, wave_idx=1, seed=42)
    assert w1_a == w1_b
    assert len(w1_a) == 4 and len(set(w1_a)) == 4

    # Simulate wave 1 outcomes: 2 frontier (0.5, 0.25), 1 saturated (1.0), 1 dead (0.0)
    t_front_1, t_front_2, t_sat, t_dead = w1_a
    orch.update_task_history(
        history,
        {
            "per_task": [
                {"task_id": t_front_1, "valid": 4, "solved": 2},
                {"task_id": t_front_2, "valid": 4, "solved": 1},
                {"task_id": t_sat, "valid": 4, "solved": 4},
                {"task_id": t_dead, "valid": 4, "solved": 0},
            ]
        },
        rolling_window=3,
    )
    # Mark t_dead as failed 3 consecutive waves (reaches dead_patience=3 -> demoted to saturated_or_dead)
    history[t_dead] = [0.0, 0.0, 0.0]
    orch.save_task_history(hist_path, history, metadata={"last_wave": "wave_01"})

    # Resume from disk
    resumed = orch.load_task_history(hist_path)
    assert resumed[t_front_1] == [0.5]
    assert resumed[t_front_2] == [0.25]
    assert resumed[t_sat] == [1.0]
    assert resumed[t_dead] == [0.0, 0.0, 0.0]

    # Wave 2: both frontier tasks MUST be selected, plus unseen tasks; saturated & dead excluded
    w2 = orch.select_wave_frontier_tasks(resumed, candidates, tasks_per_wave=4, wave_idx=2, seed=42, dead_patience=3)
    assert len(w2) == 4
    assert t_front_1 in w2 and t_front_2 in w2
    assert t_sat not in w2
    assert t_dead not in w2

    # Rolling window graduation: 3 consecutive 1.0 waves graduate t_front_1 to saturated (1.0)
    for _ in range(3):
        orch.update_task_history(
            resumed,
            {"per_task": [{"task_id": t_front_1, "valid": 4, "solved": 4}]},
            rolling_window=3,
        )
    assert resumed[t_front_1] == [1.0, 1.0, 1.0]
    w3 = orch.select_wave_frontier_tasks(resumed, candidates, tasks_per_wave=4, wave_idx=3, seed=42, dead_patience=3)
    assert t_front_1 not in w3
    assert t_front_2 in w3


# ---------------------------------------------------------------------------
# 2. Exact Rollout Capture Join (`join_qwen4_wave_rollouts`)
# ---------------------------------------------------------------------------


def test_join_qwen4_wave_rollouts_exact_tokens_format_reward_r3_and_unmatched_masking(tmp_path: Path) -> None:
    p_t0 = (
        "<|im_start|>system\nYou are a GUI agent.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Click A1.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    p_t1 = (
        "<|im_start|>system\nYou are a GUI agent.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Finish task.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    resp_good_tool = (
        "Clicking cell A1 now.\n</think>\n"
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n"
        "<parameter=coordinate>\n[100, 200]\n</parameter>\n</function>\n</tool_call>"
    )
    resp_good_done = (
        "The spreadsheet looks complete.\n</think>\n"
        "<tool_call>\n<function=response>\n<parameter=text>\nDone.\n</parameter>\n</function>\n</tool_call>"
    )
    resp_broken_xml = "Oops broken XML.\n</think>\n<tool_call><function=computer_use><parameter=action>click"
    resp_no_think_tool = (
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n"
        "</function>\n</tool_call>"
    )

    # Build a CUA-Lite tar archive with 2 tasks x 2 samples = 4 rollouts:
    # - task_active sample_00: solved (1.0), 2 clean turns -> ALL MATCHED
    # - task_active sample_01: failed (0.0), terminated=True, ends with response tool (premature_done!)
    #   + turn 0 is broken XML (parse_failure, format_reward=0.0) -> ALL MATCHED
    # - task_masked sample_00: failed (0.0), 2 turns, turn 1 MISSING from capture -> MASKED (all_turns_matched=False)
    # - task_masked sample_01: solved (1.0), 1 turn missing </think> (format_reward=0.5) -> ALL MATCHED
    files: dict[str, bytes] = {
        "rollout/train/synth_calc_active/sample_00/summary.json": json.dumps(
            {"episode_return": 1.0, "n_turns": 2, "terminated": True, "truncated": False}
        ).encode(),
        "rollout/train/synth_calc_active/sample_00/turn_0000/01_prompt.txt": p_t0.encode(),
        "rollout/train/synth_calc_active/sample_00/turn_0000/02_response.txt": resp_good_tool.encode(),
        "rollout/train/synth_calc_active/sample_00/turn_0000/03_actions.json": json.dumps(
            {"executed_actions": [{"name": "computer_use"}]}
        ).encode(),
        "rollout/train/synth_calc_active/sample_00/turn_0001/01_prompt.txt": p_t1.encode(),
        "rollout/train/synth_calc_active/sample_00/turn_0001/02_response.txt": resp_good_done.encode(),
        "rollout/train/synth_calc_active/sample_00/turn_0001/03_actions.json": json.dumps(
            {"executed_actions": [{"name": "response"}]}
        ).encode(),
        # sample_01: failed premature done + parse failure on turn 0
        "rollout/train/synth_calc_active/sample_01/summary.json": json.dumps(
            {"episode_return": 0.0, "n_turns": 2, "terminated": True, "truncated": False}
        ).encode(),
        "rollout/train/synth_calc_active/sample_01/turn_0000/01_prompt.txt": p_t0.encode(),
        "rollout/train/synth_calc_active/sample_01/turn_0000/02_response.txt": resp_broken_xml.encode(),
        "rollout/train/synth_calc_active/sample_01/turn_0001/01_prompt.txt": p_t1.encode(),
        "rollout/train/synth_calc_active/sample_01/turn_0001/02_response.txt": resp_good_done.encode(),
        "rollout/train/synth_calc_active/sample_01/turn_0001/03_actions.json": json.dumps(
            {"executed_actions": [{"name": "response"}]}
        ).encode(),
        # task_masked sample_00: turn 1 intentionally missing from capture
        "rollout/train/synth_calc_masked/sample_00/summary.json": json.dumps(
            {"episode_return": 0.0, "n_turns": 2, "terminated": False, "truncated": True}
        ).encode(),
        "rollout/train/synth_calc_masked/sample_00/turn_0000/01_prompt.txt": p_t0.encode(),
        "rollout/train/synth_calc_masked/sample_00/turn_0000/02_response.txt": resp_good_tool.encode(),
        "rollout/train/synth_calc_masked/sample_00/turn_0001/01_prompt.txt": p_t1.encode(),
        "rollout/train/synth_calc_masked/sample_00/turn_0001/02_response.txt": (
            "Unmatched turn.\n</think>\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n</function>\n</tool_call>"
        ).encode(),
        # task_masked sample_01: partial format reward (0.5, missing </think>)
        "rollout/train/synth_calc_masked/sample_01/summary.json": json.dumps(
            {"episode_return": 1.0, "n_turns": 1, "terminated": True, "truncated": False}
        ).encode(),
        "rollout/train/synth_calc_masked/sample_01/turn_0000/01_prompt.txt": p_t0.encode(),
        "rollout/train/synth_calc_masked/sample_01/turn_0000/02_response.txt": resp_no_think_tool.encode(),
    }
    tar_path = _make_tar_from_files(tmp_path / "traces-text.tar.gz", files)

    r3_summary = {
        "shape": [16, 40, 8],
        "dtype": "int32",
        "num_tokens": 16,
        "num_layers": 40,
        "top_k": 8,
        "path": "/pscratch/routed_experts/req-1.npy",
        "sha256": "abc123",
        "size_bytes": 20480,
    }
    cap_dir = tmp_path / "capture"
    _write_jsonl(
        cap_dir / "turns-rep0.jsonl",
        [
            _make_capture_record(
                request_id="req-1",
                raw_prompt=p_t0,
                response_text=resp_good_tool,
                prompt_token_ids=[10, 20, 30, 248068],
                output_token_ids=[101, 102, 103],
                output_logprobs=[-0.1, -0.2, -0.3],
                adapter="rl_step_1",
                image_sha256s=["img_sha_01"],
                routed_experts=r3_summary,
                ts=1001.0,
            ),
            _make_capture_record(
                request_id="req-2",
                raw_prompt=p_t1,
                response_text=resp_good_done,
                prompt_token_ids=[11, 21, 31, 248068],
                output_token_ids=[201, 202],
                output_logprobs=[-0.05, -0.15],
                adapter="rl_step_1",
                image_sha256s=["img_sha_02"],
                routed_experts=r3_summary,
                ts=1002.0,
            ),
            _make_capture_record(
                request_id="req-3",
                raw_prompt=p_t0,
                response_text=resp_broken_xml,
                prompt_token_ids=[10, 20, 30, 248068],
                output_token_ids=[301, 302],
                output_logprobs=[-1.1, -1.2],
                adapter="rl_step_1",
                image_sha256s=["img_sha_03"],
                routed_experts=r3_summary,
                ts=1003.0,
            ),
            _make_capture_record(
                request_id="req-4",
                raw_prompt=p_t1,
                response_text=resp_good_done,
                prompt_token_ids=[11, 21, 31, 248068],
                output_token_ids=[401, 402],
                output_logprobs=[-0.4, -0.5],
                adapter="rl_step_1",
                image_sha256s=["img_sha_04"],
                routed_experts=r3_summary,
                ts=1004.0,
            ),
            _make_capture_record(
                request_id="req-5",
                raw_prompt=p_t0,
                response_text=resp_good_tool,
                prompt_token_ids=[10, 20, 30, 248068],
                output_token_ids=[501, 502],
                output_logprobs=[-0.2, -0.3],
                adapter="rl_step_1",
                image_sha256s=["img_sha_05"],
                routed_experts=r3_summary,
                ts=1005.0,
            ),
            _make_capture_record(
                request_id="req-6",
                raw_prompt=p_t0,
                response_text=resp_no_think_tool,
                prompt_token_ids=[10, 20, 30, 248068],
                output_token_ids=[601, 602, 603],
                output_logprobs=[-0.3, -0.4, -0.5],
                adapter="rl_step_1",
                image_sha256s=["img_sha_06"],
                routed_experts=r3_summary,
                ts=1006.0,
            ),
        ],
    )

    out_jsonl = tmp_path / "joined.jsonl"
    out_summary = tmp_path / "join-summary.json"
    joined, report = orch.join_qwen4_wave_rollouts(
        tar_path,
        cap_dir,
        wave_tag="wave_01_r3",
        expected_adapter="rl_step_1",
        reasoning_effort="high",
        require_think_format=True,
        require_routed_experts=True,
        out_joined_jsonl=out_jsonl,
        out_summary_json=out_summary,
    )

    assert out_jsonl.is_file() and out_summary.is_file()
    by_ep = {(e["task_id"], e["sample_idx"]): e for e in joined}

    # Verbatim token-ID, logprob, image_sha256s, routed_experts_summary, and format_reward preservation
    ep_s0 = by_ep[("synth_calc_active", 0)]
    assert ep_s0["all_turns_matched"] is True
    assert ep_s0["masked_for_rl"] is False
    assert len(ep_s0["turns"]) == 2
    t0 = ep_s0["turns"][0]
    assert t0["prompt_token_ids"] == [10, 20, 30, 248068]
    assert t0["output_token_ids"] == [101, 102, 103]
    assert t0["output_logprobs"] == [-0.1, -0.2, -0.3]
    assert t0["response_text"] == resp_good_tool
    assert t0["image_sha256s"] == ["img_sha_01"]
    assert t0["routed_experts_summary"] == r3_summary
    assert t0["format_reward"] == 1.0

    # Broken XML turn -> format_reward == 0.0, parse_failure == True, episode premature_done == True
    ep_s1 = by_ep[("synth_calc_active", 1)]
    assert ep_s1["all_turns_matched"] is True
    assert ep_s1["premature_done"] is True
    assert ep_s1["turns"][0]["format_reward"] == 0.0
    assert ep_s1["turns"][0]["parse_failure"] is True
    assert ep_s1["turns"][1]["format_reward"] == 1.0
    assert ep_s1["turns"][1]["is_done_call"] is True

    # Unmatched turn -> fail-closed episode masking (all_turns_matched=False, turns=[])
    ep_m0 = by_ep[("synth_calc_masked", 0)]
    assert ep_m0["all_turns_matched"] is False
    assert ep_m0["masked_for_rl"] is True
    assert ep_m0["mask_reason"] == "unmatched_turns"
    assert ep_m0["unmatched_turn_indices"] == [1]
    assert ep_m0["turns"] == []

    # Missing </think> with valid XML tool call -> partial format_reward == 0.5
    ep_m1 = by_ep[("synth_calc_masked", 1)]
    assert ep_m1["all_turns_matched"] is True
    assert ep_m1["turns"][0]["format_reward"] == 0.5

    # Wave telemetry checks
    cj = report["capture_join"]
    assert cj["matched_turns"] == 6
    assert cj["missing_turns"] == 1
    assert cj["match_rate_pct"] == round(100.0 * 6 / 7, 3)
    assert cj["episodes_all_turns_matched"] == 3
    assert cj["episodes_masked_unmatched"] == 1
    assert cj["routed_experts_matched_turns"] == 6
    assert cj["zero_stale_policy_mixing"] is True

    assert report["n_tasks"] == 2
    assert report["n_rollouts_valid"] == 4
    assert report["pass_at_1_pct"] == 50.0  # 2/4 solved
    assert report["pass_at_g_pct"] == 100.0  # both tasks have >=1 solve
    assert report["active_task_count"] == 2  # both tasks have 0 < solves < 2
    bc = report["behavioral_canaries"]
    assert bc["premature_done_count"] == 1
    assert bc["premature_done_rate_pct"] == 50.0  # 1 of 2 failed episodes
    assert bc["parse_failure_turns"] == 1
    assert bc["parse_failure_rate_pct"] == round(100.0 * 1 / 7, 3)

    # End-to-end handoff into `rl_learner.prepare_moe_rl_turns`:
    # - `synth_calc_active` has 2 matched valid episodes with opposite returns -> kept!
    # - `synth_calc_masked` has sample_00 masked (`all_turns_matched=False`) -> only 1 valid -> dropped!
    learner_cfg = Qwen4MoERLConfig(
        model_path="/fake/model",
        joined_jsonl=str(out_jsonl),
        images_dir=str(tmp_path / "images"),
        output_adapter_dir=str(tmp_path / "out_adapter"),
        format_reward_weight=0.1,
    )
    prepared, prep_stats = prepare_moe_rl_turns(joined, tmp_path / "images", learner_cfg)
    assert prep_stats["n_tasks_active"] == 1
    assert prep_stats["n_episodes_unmatched_skipped"] == 1
    assert len(prepared) == 4  # 2 turns from sample_00 + 2 turns from sample_01 of synth_calc_active
    assert prepared[0].prompt_token_ids == [10, 20, 30, 248068]
    assert prepared[0].output_token_ids == [101, 102, 103]


def test_join_results_json_corrupt_capture_and_stale_adapter_detection(tmp_path: Path) -> None:
    resp_ok = (
        "Checking screen.\n</think>\n"
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n</function>\n</tool_call>"
    )
    results_json = tmp_path / "results.json"
    results_json.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "task_id": "g1_ma_bridge_01",
                        "sample_idx": 0,
                        "episode_return": 1.0,
                        "terminated": True,
                        "turns": [{"turn_idx": 0, "request_id": "req-good", "prompt_text": "P0", "response_text": resp_ok}],
                    },
                    {
                        "task_id": "g1_ma_bridge_01",
                        "sample_idx": 1,
                        "episode_return": 0.0,
                        "terminated": True,
                        "turns": [{"turn_idx": 0, "request_id": "req-bad-lp", "prompt_text": "P1", "response_text": resp_ok}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    cap_file = _write_jsonl(
        tmp_path / "turns-0.jsonl",
        [
            # Wrong adapter -> triggers stale adapter mixing flag
            _make_capture_record(
                request_id="req-good",
                raw_prompt="P0",
                response_text=resp_ok,
                prompt_token_ids=[1, 2, 3],
                output_token_ids=[4, 5],
                output_logprobs=[-0.1, -0.2],
                adapter="rl_step_0",
                reasoning_effort="",
            ),
            # Corrupted logprobs length mismatch -> rejected & episode masked
            _make_capture_record(
                request_id="req-bad-lp",
                raw_prompt="P1",
                response_text=resp_ok,
                prompt_token_ids=[1, 2, 3],
                output_token_ids=[4, 5, 6],
                output_logprobs=[-0.1],
                adapter="rl_step_1",
                reasoning_effort="",
            ),
        ],
    )

    joined, report = orch.join_qwen4_wave_rollouts(
        results_json,
        [cap_file],
        expected_adapter="rl_step_1",
        reasoning_effort="",
    )
    assert report["capture_join"]["corrupt_capture_turns"] == 1
    assert report["capture_join"]["stale_adapter_turns"] == 1
    assert report["capture_join"]["zero_stale_policy_mixing"] is False
    assert joined[0]["all_turns_matched"] is True
    assert joined[1]["all_turns_matched"] is False
    assert joined[1]["turns"] == []


def test_join_only_cli_submode(tmp_path: Path) -> None:
    resp = (
        "All done.\n</think>\n"
        "<tool_call>\n<function=response>\n<parameter=text>\nComplete\n</parameter>\n</function>\n</tool_call>"
    )
    results_json = tmp_path / "results.json"
    results_json.write_text(
        json.dumps(
            [
                {
                    "task_id": "synth_writer_01",
                    "sample_idx": 0,
                    "episode_return": 1.0,
                    "terminated": True,
                    "turns": [{"turn_idx": 0, "request_id": "req-cli", "prompt_text": "P", "response_text": resp}],
                }
            ]
        ),
        encoding="utf-8",
    )
    cap_dir = tmp_path / "cap"
    _write_jsonl(
        cap_dir / "turns-rep0.jsonl",
        [
            _make_capture_record(
                request_id="req-cli",
                raw_prompt="P",
                response_text=resp,
                prompt_token_ids=[7, 8, 9],
                output_token_ids=[10, 11],
                output_logprobs=[-0.2, -0.3],
                adapter="base",
                reasoning_effort="",
            )
        ],
    )
    out_j = tmp_path / "out.jsonl"
    out_s = tmp_path / "out-summary.json"
    rc = orch.main(
        [
            "--join-only",
            "--join-traces",
            str(results_json),
            "--join-capture-dir",
            str(cap_dir),
            "--join-expected-adapter",
            "base",
            "--reasoning-effort",
            "",
            "--join-out-jsonl",
            str(out_j),
            "--join-out-summary",
            str(out_s),
        ]
    )
    assert rc == 0
    assert out_j.is_file() and out_s.is_file()
    saved_summary = json.loads(out_s.read_text(encoding="utf-8"))
    assert saved_summary["capture_join"]["match_rate_pct"] == 100.0


# ---------------------------------------------------------------------------
# 3. Serving Modes (`m1_mtp` / `m1_r3`) & `sbatch` Env Generation
# ---------------------------------------------------------------------------


def test_serve_mode_resolution_and_m1_bash_scripts_syntax(tmp_path: Path) -> None:
    assert orch.resolve_serve_mode("gspo", None) == "m1_mtp"
    assert orch.resolve_serve_mode("cispo", None) == "m1_mtp"
    assert orch.resolve_serve_mode("r3", None) == "m1_r3"
    assert orch.resolve_serve_mode("gspo", "m1_r3") == "m1_r3"

    with pytest.raises(ValueError, match="requires serve_mode='m1_r3'"):
        orch.resolve_serve_mode("r3", "m1_mtp")

    script_mtp = orch.build_m1_serve_node_script(serve_mode="m1_mtp", mtp_tokens=3)
    script_r3 = orch.build_m1_serve_node_script(serve_mode="m1_r3", mtp_tokens=3)

    for label, txt in (("m1_mtp", script_mtp), ("m1_r3", script_r3)):
        p = tmp_path / f"serve_{label}.sh"
        p.write_text(txt, encoding="utf-8")
        res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        assert res.returncode == 0, f"{label} bash -n failed: {res.stderr}"
        assert '--entrypoint ""' in txt
        assert "--tp 2" in txt
        assert "--dtype bfloat16" in txt
        assert "--kv-cache-dtype auto" in txt
        assert "nvfp4" not in txt
        assert "--engram-cpu-offload" in txt
        assert "--enable-lora" in txt
        assert "--active-adapter-file" in txt
        assert "dp_router.py" in txt

    assert "--mtp-tokens 3" in script_mtp
    assert "--enable-return-routed-experts" not in script_mtp

    assert "--enable-return-routed-experts" in script_r3
    assert "--mtp-tokens" not in script_r3


def test_sbatch_env_generation_for_gspo_cispo_r3_and_zero_rl_vs_sft_rl() -> None:
    # 1. GSPO + Score Centering + Direct Zero-RL
    zero_reg = orch.resolve_training_regime(init_adapter="", ref_adapter="", format_reward_weight=None)
    assert zero_reg["regime"] == "direct_zero_rl"
    assert zero_reg["init_adapter"] == ""
    assert zero_reg["ref_adapter"] == ""
    assert zero_reg["format_reward_weight"] > 0.0

    env_gspo = orch.build_rl_wave_sbatch_env(
        wave_tag="7b3_gspo_w1",
        joined_jsonl="/pscratch/joined.jsonl",
        images_dir="/pscratch/images",
        out_adapter_dir="/pscratch/adapters/rl_step_1",
        out_summary="/pscratch/waves/w1/learner-summary.json",
        rl_algo="gspo",
        score_centering=True,
        init_adapter=zero_reg["init_adapter"],
        ref_adapter=zero_reg["ref_adapter"],
        init_optimizer="",
        out_optimizer="/pscratch/optim/optimizer_step_1.pt",
        active_adapter_file="/pscratch/active-adapter.txt",
        format_reward_weight=zero_reg["format_reward_weight"],
    )
    assert env_gspo["RL_ALGO"] == "gspo"
    assert env_gspo["POLICY_LOSS_MODE"] == "gspo"
    assert env_gspo["SCORE_CENTERING"] == "1"
    assert env_gspo["ENABLE_R3_ROUTING_REPLAY"] == "0"
    assert env_gspo["TIM_CORRECTION_MODE"] == "score_centering"
    assert env_gspo["USE_EXACT_PROMPT_TOKEN_IDS"] == "1"
    assert env_gspo["INIT_ADAPTER"] == ""
    assert env_gspo["REF_ADAPTER"] == ""
    assert float(env_gspo["FORMAT_REWARD_WEIGHT"]) > 0.0
    assert env_gspo["OUT_OPTIM"].endswith("optimizer_step_1.pt")

    # 2. CISPO + Score Centering + SFT -> RL
    sft_reg = orch.resolve_training_regime(
        init_adapter="/pscratch/sft/adapter",
        ref_adapter="",
        format_reward_weight=None,
    )
    assert sft_reg["regime"] == "sft_to_rl"
    assert sft_reg["init_adapter"] == "/pscratch/sft/adapter"
    assert sft_reg["ref_adapter"] == "/pscratch/sft/adapter"
    assert sft_reg["format_reward_weight"] == 0.0

    env_cispo = orch.build_rl_wave_sbatch_env(
        wave_tag="7b3_cispo_w2",
        joined_jsonl="/pscratch/joined-w2.jsonl",
        images_dir="/pscratch/images",
        out_adapter_dir="/pscratch/adapters/rl_step_2",
        out_summary="/pscratch/waves/w2/learner-summary.json",
        rl_algo="cispo",
        score_centering=True,
        init_adapter="/pscratch/adapters/rl_step_1",
        ref_adapter=sft_reg["ref_adapter"],
        init_optimizer="/pscratch/optim/optimizer_step_1.pt",
        out_optimizer="/pscratch/optim/optimizer_step_2.pt",
        format_reward_weight=sft_reg["format_reward_weight"],
    )
    assert env_cispo["RL_ALGO"] == "cispo"
    assert env_cispo["POLICY_LOSS_MODE"] == "cispo"
    assert env_cispo["SCORE_CENTERING"] == "1"
    assert env_cispo["ENABLE_R3_ROUTING_REPLAY"] == "0"
    assert env_cispo["TIM_CORRECTION_MODE"] == "score_centering"
    assert env_cispo["INIT_ADAPTER"] == "/pscratch/adapters/rl_step_1"
    assert env_cispo["REF_ADAPTER"] == "/pscratch/sft/adapter"
    assert env_cispo["INIT_OPTIM"] == "/pscratch/optim/optimizer_step_1.pt"
    assert env_cispo["OUT_OPTIM"] == "/pscratch/optim/optimizer_step_2.pt"

    # 3. R3 ablation arm
    env_r3 = orch.build_rl_wave_sbatch_env(
        wave_tag="7b3_r3_w1",
        joined_jsonl="/pscratch/joined-r3.jsonl",
        images_dir="/pscratch/images",
        out_adapter_dir="/pscratch/adapters/rl_step_1",
        out_summary="/pscratch/waves/w1/learner-summary.json",
        rl_algo="r3",
        score_centering=True,  # R3 explicitly disables score_centering and sets TIM_CORRECTION_MODE=r3
        init_adapter="/pscratch/sft/adapter",
        ref_adapter="/pscratch/sft/adapter",
    )
    assert env_r3["RL_ALGO"] == "r3"
    assert env_r3["POLICY_LOSS_MODE"] == "gspo"
    assert env_r3["SCORE_CENTERING"] == "0"
    assert env_r3["ENABLE_R3_ROUTING_REPLAY"] == "1"
    assert env_r3["TIM_CORRECTION_MODE"] == "r3"

    # Reject Direct Zero-RL with non-empty ref_adapter
    with pytest.raises(ValueError, match="Direct Zero-RL"):
        orch.resolve_training_regime(init_adapter="", ref_adapter="/pscratch/sft/adapter")

    cmd = orch.build_rl_wave_sbatch_cmd(
        "/pscratch/G1/scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch",
        env_r3,
        qos="regular",
        wall="01:30:00",
        job_name="g1-q4-rl-r3",
    )
    assert "sbatch --parsable" in cmd
    assert "--export=ALL" in cmd
    assert "RL_ALGO=r3" in cmd
    assert "ENABLE_R3_ROUTING_REPLAY=1" in cmd
    assert "run_qwen4_rl_wave.sbatch" in cmd


# ---------------------------------------------------------------------------
# 4. Zero-Idle Lifecycle Ordering, Eval64, Teardown & Dry-Run via Mock Backend
# ---------------------------------------------------------------------------


class RecordingMockBackend:
    """In-memory mock ClusterBackend recording exact lifecycle event sequence & invariants."""

    def __init__(
        self,
        *,
        fail_on_rollout_call: int | None = None,
        fail_on_learner_call: int | None = None,
    ) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.sbatch_envs: list[dict[str, str]] = []
        self.serve_script_text: str = ""
        self.m1_alive: bool = False
        self.gcp_running: bool = False
        self.tunnel_alive: bool = False
        self._job_seq = 70000
        self._rollout_calls = 0
        self._learner_calls = 0
        self.fail_on_rollout_call = fail_on_rollout_call
        self.fail_on_learner_call = fail_on_learner_call

    def sync_perlmutter(self, serve_script_text: str) -> None:
        self.serve_script_text = serve_script_text
        self.events.append(("sync_perlmutter", {}))

    def start_m1_serving(
        self,
        *,
        wave_tag: str,
        serve_mode: str,
        active_adapter_spec: str,
        wall: str,
    ) -> tuple[str, str, int]:
        assert not self.m1_alive, "Previous M1 job must be torn down before starting a new one!"
        self._job_seq += 1
        jid = str(self._job_seq)
        self.m1_alive = True
        self.events.append(
            (
                "start_m1_serving",
                {"wave_tag": wave_tag, "serve_mode": serve_mode, "adapter_spec": active_adapter_spec, "jid": jid},
            )
        )
        return jid, "nid001234", 18186

    def stop_m1_serving(self, job_id: str | None) -> None:
        self.m1_alive = False
        self.events.append(("stop_m1_serving", {"jid": job_id}))

    def start_tunnel_and_relay(self, *, compute_node: str, remote_port: int, wave_tag: str) -> None:
        assert self.m1_alive, "M1 must be READY before starting tunnel & relay!"
        self.tunnel_alive = True
        self.events.append(
            ("start_tunnel_and_relay", {"node": compute_node, "port": remote_port, "wave_tag": wave_tag})
        )

    def stop_tunnel_and_relay(self) -> None:
        self.tunnel_alive = False
        self.events.append(("stop_tunnel_and_relay", {}))

    def start_gcp_vm(self, *, machine_type: str, extra_catalog_paths: Any) -> None:
        assert self.m1_alive and self.tunnel_alive, "Zero-idle violation: GCP started before M1 + tunnel READY!"
        self.gcp_running = True
        self.events.append(
            ("start_gcp_vm", {"machine_type": machine_type, "extra_count": len(extra_catalog_paths)})
        )

    def stop_gcp_vm_to_idle(self, *, idle_machine_type: str) -> None:
        self.gcp_running = False
        self.events.append(("stop_gcp_vm_to_idle", {"idle_machine_type": idle_machine_type}))

    def run_gcp_rollout(
        self,
        *,
        wave_tag: str,
        local_parquet: Path,
        expected_adapter_name: str,
        group_size: int,
        temp: float,
        top_p: float,
        concurrency: int,
        boot_par: int,
        max_new_tokens: int,
        seed: int,
        rollout_timeout: int,
    ) -> tuple[int, Path]:
        assert self.gcp_running and self.m1_alive and self.tunnel_alive
        self._rollout_calls += 1
        self.events.append(
            (
                "run_gcp_rollout",
                {
                    "wave_tag": wave_tag,
                    "adapter": expected_adapter_name,
                    "group_size": group_size,
                    "temp": temp,
                },
            )
        )
        if self.fail_on_rollout_call == self._rollout_calls:
            raise RuntimeError(f"Simulated GCP rollout crash on call {self._rollout_calls}")
        # Read task IDs from parquet so join report matches exact selected frontier tasks
        tbl = pq.read_table(local_parquet)
        tids = [m["env_key"].split("@", 1)[1] for m in tbl.to_pydict()["metadata"]]
        marker = local_parquet.parent / f"{wave_tag}-mock-traces.json"
        marker.write_text(json.dumps({"task_ids": tids, "group_size": group_size}), encoding="utf-8")
        return 0, marker

    def join_wave_rollouts(
        self,
        *,
        wave_tag: str,
        traces_path: Path,
        expected_adapter_name: str,
        require_routed_experts: bool,
        reasoning_effort: str,
        require_think_format: bool,
    ) -> tuple[str, str, dict[str, Any]]:
        assert not self.gcp_running, "Zero-idle violation: GCP still running during capture join!"
        assert not self.m1_alive, "Zero-RAM-overlap violation: M1 still alive during capture join!"
        self.events.append(
            (
                "join_wave_rollouts",
                {
                    "wave_tag": wave_tag,
                    "expected_adapter": expected_adapter_name,
                    "require_routed_experts": require_routed_experts,
                },
            )
        )
        meta = json.loads(traces_path.read_text(encoding="utf-8"))
        tids = meta["task_ids"]
        g = int(meta["group_size"])
        per_task = []
        for idx, tid in enumerate(tids):
            solved = max(1, g // 2) if (g > 1 and idx % 2 == 0) else (1 if (g == 1 and idx % 2 == 0) else 0)
            per_task.append(
                {
                    "task_id": tid,
                    "domain": orch.infer_task_domain(tid),
                    "group_total": g,
                    "valid": g,
                    "solved": solved,
                    "pass_rate": round(solved / max(1, g), 6),
                    "status": "active" if (0 < solved < g) else ("dead_0" if solved == 0 else "all_solved"),
                }
            )
        active_cnt = sum(1 for row in per_task if row["valid"] >= 2 and 0 < row["solved"] < row["valid"])
        total_v = sum(row["valid"] for row in per_task)
        total_s = sum(row["solved"] for row in per_task)
        report = {
            "wave_tag": wave_tag,
            "n_tasks": len(per_task),
            "n_rollouts_total": total_v,
            "n_rollouts_valid": total_v,
            "valid_rate_pct": 100.0,
            "pass_at_1_pct": round(100.0 * total_s / max(1, total_v), 2),
            "pass_at_g_pct": 50.0,
            "active_task_count": active_cnt,
            "mean_format_reward": 0.95,
            "behavioral_canaries": {
                "premature_done_rate_pct": 12.5,
                "parse_failure_rate_pct": 0.5,
                "mean_think_chars": 240.0,
            },
            "capture_join": {
                "match_rate_pct": 100.0,
                "zero_stale_policy_mixing": True,
                "matched_turns": total_v * 3,
                "missing_turns": 0,
            },
            "per_task": per_task,
        }
        return (
            f"/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/test-online-rl/waves/{wave_tag}/joined-episodes.jsonl",
            f"/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/test-online-rl/capture/{wave_tag}/images",
            report,
        )

    def submit_and_wait_learner(
        self,
        *,
        wave_tag: str,
        sbatch_env: dict[str, str],
        qos: str,
        wall: str,
    ) -> tuple[str, dict[str, Any]]:
        # CRITICAL ZERO-IDLE & ZERO-RAM-OVERLAP ASSERTIONS
        assert not self.gcp_running, "ZERO-IDLE VIOLATION: GCP VM was NOT stopped before learner sbatch!"
        assert not self.m1_alive, "HOST-RAM OVERLAP VIOLATION: M1 job was NOT torn down before FSDP2 learner!"
        assert not self.tunnel_alive, "Tunnel/relay was NOT stopped before learner sbatch!"

        self._learner_calls += 1
        self._job_seq += 1
        jid = str(self._job_seq)
        self.sbatch_envs.append(dict(sbatch_env))
        self.events.append(("submit_and_wait_learner", {"wave_tag": wave_tag, "jid": jid, "rl_algo": sbatch_env["RL_ALGO"]}))
        if self.fail_on_learner_call == self._learner_calls:
            raise RuntimeError(f"Simulated learner OOM on call {self._learner_calls}")
        return jid, {
            "status": "PASS",
            "wall_seconds": 142.5,
            "total_optimizer_steps": 4,
            "optimizer_loaded": bool(sbatch_env["INIT_OPTIM"]),
            "epochs": [{"ppo_epoch": 1, "max_grad_norm": 0.42}],
        }

    def cancel_slurm_jobs(self, job_ids: Any) -> None:
        self.events.append(("cancel_slurm_jobs", {"job_ids": list(job_ids)}))


def test_zero_idle_lifecycle_ordering_persistent_optim_and_eval64(tmp_path: Path) -> None:
    pool_pq = _write_parquet(
        tmp_path / "pool.parquet",
        [f"synth_calc_task_{i:02d}" for i in range(1, 17)],
    )
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(
        json.dumps(
            {
                "eval64": [
                    {"task_id": f"osworld_os_eval_{i:02d}", "domain": "os"} for i in range(64)
                ],
                "test100": [],
                "rl_train164": [],
            }
        ),
        encoding="utf-8",
    )

    backend = RecordingMockBackend()
    args = _make_orchestrator_args(
        tmp_path,
        task_sources=[str(pool_pq)],
        splits_json=str(splits_json),
        rl_algo="gspo",
        init_adapter="",  # Direct Zero-RL!
        num_waves=2,
        tasks_per_wave=4,
        group_size=4,
        eval_every=2,
    )
    session = orch.Qwen4OnlineRLSession(args, backend=backend)
    try:
        result = session.run()
    finally:
        session.teardown()

    assert result["regime"] == "direct_zero_rl"
    assert result["serve_mode"] == "m1_mtp"
    assert len(result["waves"]) == 2
    assert len(result["evals"]) == 1  # Periodic eval64 triggered after Wave 2!
    assert result["evals"][0]["eval_tag"] == "eval64_rl_step_2"

    # Verify exact zero-idle lifecycle sequence for Wave 1:
    names = [ev[0] for ev in backend.events]
    w1_slice = names[1:10]
    assert w1_slice == [
        "start_m1_serving",
        "start_tunnel_and_relay",
        "start_gcp_vm",
        "run_gcp_rollout",
        "stop_tunnel_and_relay",
        "stop_gcp_vm_to_idle",
        "stop_m1_serving",
        "join_wave_rollouts",
        "submit_and_wait_learner",
    ]
    # Verify GCP VM stops to n2-standard-4 ($0/hr)
    gcp_stops = [payload for name, payload in backend.events if name == "stop_gcp_vm_to_idle"]
    assert len(gcp_stops) >= 3  # wave 1 + wave 2 + eval64 (+ final teardown)
    assert all(p["idle_machine_type"] == "n2-standard-4" for p in gcp_stops)

    # Verify Direct Zero-RL adapter & persistent optimizer.pt handoff across Wave 1 -> Wave 2
    assert len(backend.sbatch_envs) == 2
    env1, env2 = backend.sbatch_envs
    assert env1["INIT_ADAPTER"] == ""
    assert env1["REF_ADAPTER"] == ""
    assert float(env1["FORMAT_REWARD_WEIGHT"]) == pytest.approx(0.1)
    assert env1["INIT_OPTIM"] == ""
    assert env1["OUT_OPTIM"].endswith("optimizer_step_1.pt")

    assert env2["INIT_ADAPTER"] == env1["OUT_ADAPTER_DIR"]
    assert env2["REF_ADAPTER"] == ""  # Frozen base reference preserved in Direct Zero-RL
    assert env2["INIT_OPTIM"] == env1["OUT_OPTIM"]
    assert env2["OUT_OPTIM"].endswith("optimizer_step_2.pt")

    # Verify resumable task-history.json and online-rl-summary.json persisted
    assert (session.run_dir / "task-history.json").is_file()
    assert (session.run_dir / "online-rl-summary.json").is_file()
    persisted_hist = orch.load_task_history(session.run_dir / "task-history.json")
    assert len(persisted_hist) >= 4


def test_guaranteed_zero_dollar_teardown_on_mid_wave_failure(tmp_path: Path) -> None:
    pool_pq = _write_parquet(tmp_path / "pool.parquet", [f"synth_calc_{i:02d}" for i in range(1, 9)])
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps({"eval64": [], "test100": [], "rl_train164": []}), encoding="utf-8")

    backend = RecordingMockBackend(fail_on_rollout_call=1)
    args = _make_orchestrator_args(
        tmp_path,
        task_sources=[str(pool_pq)],
        splits_json=str(splits_json),
        rl_algo="r3",
        init_adapter="/pscratch/sft/adapter",
        num_waves=2,
        eval_every=0,
    )
    session = orch.Qwen4OnlineRLSession(args, backend=backend)
    assert session.serve_mode == "m1_r3"
    assert session.regime == "sft_to_rl"
    assert session.ref_adapter == "/pscratch/sft/adapter"

    with pytest.raises(RuntimeError, match="Simulated GCP rollout crash"):
        try:
            session.run()
        finally:
            session.teardown()

    # Even after mid-rollout crash: tunnel stopped, GCP VM stopped to n2-standard-4, M1 stopped, Slurm cancelled
    assert not backend.gcp_running
    assert not backend.m1_alive
    assert not backend.tunnel_alive
    event_names = [ev[0] for ev in backend.events]
    assert "stop_tunnel_and_relay" in event_names
    assert "stop_gcp_vm_to_idle" in event_names
    assert "stop_m1_serving" in event_names
    assert "cancel_slurm_jobs" in event_names
    assert "submit_and_wait_learner" not in event_names


def test_live_backend_gcp_and_slurm_zero_idle_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_p = tmp_path / "endpoint-token"
    token_p.write_text("tok123\n", encoding="utf-8")
    live = orch.LiveClusterBackend(
        run_dir=tmp_path,
        nersc_work="g1-qwen4/live-test",
        gcp_run="qwen4-live-test",
        token_path=token_p,
    )

    recorded_cmds: list[list[str]] = []
    recorded_nersc: list[str] = []

    def fake_run_cmd(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        recorded_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"TERMINATED n2-standard-4\n")

    def fake_nersc_exec(remote_cmd: str, **kwargs: Any) -> str:
        recorded_nersc.append(remote_cmd)
        return ""

    monkeypatch.setattr(orch, "run_cmd", fake_run_cmd)
    monkeypatch.setattr(orch, "nersc_exec", fake_nersc_exec)

    live.stop_gcp_vm_to_idle(idle_machine_type="n2-standard-4")
    live.stop_m1_serving("999123")

    # Verify exact GCP project/zone/vm and $0/hr n2-standard-4 teardown sequence
    assert recorded_cmds[0][:5] == ["gcloud", "compute", "instances", "stop", "g1-harbor-cpu"]
    assert f"--project={orch.DEFAULT_GCP_PROJECT}" in recorded_cmds[0]
    assert f"--zone={orch.DEFAULT_GCP_ZONE}" in recorded_cmds[0]

    assert recorded_cmds[1][:5] == ["gcloud", "compute", "instances", "set-machine-type", "g1-harbor-cpu"]
    assert "--machine-type=n2-standard-4" in recorded_cmds[1]

    # Verify M1 stop touches STOP, scancels exact job ID, and polls squeue until gone
    assert any("STOP" in c and "scancel 999123" in c for c in recorded_nersc)
    assert any("squeue -h -j 999123" in c for c in recorded_nersc)


def test_dry_run_mode_plans_waves_without_cluster_calls(tmp_path: Path) -> None:
    pool_pq = _write_parquet(tmp_path / "pool.parquet", [f"synth_impress_{i:02d}" for i in range(1, 13)])
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps({"eval64": [], "test100": [], "rl_train164": []}), encoding="utf-8")

    backend = RecordingMockBackend()
    args = _make_orchestrator_args(
        tmp_path,
        task_sources=[str(pool_pq)],
        splits_json=str(splits_json),
        rl_algo="cispo",
        init_adapter="/pscratch/sft/adapter",
        num_waves=2,
        tasks_per_wave=4,
        eval_every=2,
        dry_run=True,
    )
    session = orch.Qwen4OnlineRLSession(args, backend=backend)
    plan = session.run()
    session.teardown()

    # ZERO SSH/Slurm/GCP calls made in --dry-run mode
    assert backend.events == []
    assert plan["mode"] == "dry_run"
    assert plan["regime"] == "sft_to_rl"
    assert plan["rl_algo"] == "cispo"
    assert plan["serve_mode"] == "m1_mtp"
    assert len(plan["waves"]) == 2
    assert (session.run_dir / "dry-run-plan.json").is_file()
    for w in plan["waves"]:
        assert Path(w["wave_parquet"]).is_file()
        assert w["sbatch_env"]["RL_ALGO"] == "cispo"
        assert w["sbatch_env"]["REF_ADAPTER"] == "/pscratch/sft/adapter"
    assert plan["waves"][1]["eval64_after_wave"] is True


def test_join_requires_routed_experts_in_r3_mode(tmp_path: Path) -> None:
    resp_ok = (
        "Clicking button.\n</think>\n"
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n</function>\n</tool_call>"
    )
    results_json = tmp_path / "results.json"
    results_json.write_text(
        json.dumps(
            [
                {
                    "task_id": "synth_calc_r3_01",
                    "sample_idx": 0,
                    "episode_return": 1.0,
                    "terminated": True,
                    "turns": [{"turn_idx": 0, "request_id": "req-no-re", "prompt_text": "P0", "response_text": resp_ok}],
                }
            ]
        ),
        encoding="utf-8",
    )
    cap = _write_jsonl(
        tmp_path / "turns-0.jsonl",
        [
            _make_capture_record(
                request_id="req-no-re",
                raw_prompt="P0",
                response_text=resp_ok,
                prompt_token_ids=[1, 2, 3],
                output_token_ids=[4, 5],
                output_logprobs=[-0.1, -0.2],
                adapter="sft_init",
                reasoning_effort="",
                routed_experts=None,
            )
        ],
    )

    # Without require_routed_experts: matches cleanly
    j_ok, r_ok = orch.join_qwen4_wave_rollouts(
        results_json, [cap], expected_adapter="sft_init", reasoning_effort="", require_routed_experts=False
    )
    assert j_ok[0]["all_turns_matched"] is True
    assert r_ok["capture_join"]["match_rate_pct"] == 100.0

    # With require_routed_experts=True (R3 arm): rejects capture missing routed_experts and masks episode
    j_r3, r_r3 = orch.join_qwen4_wave_rollouts(
        results_json, [cap], expected_adapter="sft_init", reasoning_effort="", require_routed_experts=True
    )
    assert j_r3[0]["all_turns_matched"] is False
    assert j_r3[0]["masked_for_rl"] is True
    assert j_r3[0]["turns"] == []
    assert r_r3["capture_join"]["missing_routed_experts_turns"] == 1
    assert r_r3["capture_join"]["match_rate_pct"] == 0.0


def test_r3_sft_to_rl_multiwave_keeps_frozen_sft_ref_and_m1_r3_mode(tmp_path: Path) -> None:
    pool_pq = _write_parquet(tmp_path / "pool.parquet", [f"g1_calc_bridge_{i:02d}" for i in range(1, 13)])
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps({"eval64": [], "test100": [], "rl_train164": []}), encoding="utf-8")

    backend = RecordingMockBackend()
    args = _make_orchestrator_args(
        tmp_path,
        task_sources=[str(pool_pq)],
        splits_json=str(splits_json),
        rl_algo="r3",
        init_adapter="/pscratch/sft/qwen4_sft_adapter",
        num_waves=2,
        tasks_per_wave=4,
        group_size=4,
        eval_every=0,
    )
    session = orch.Qwen4OnlineRLSession(args, backend=backend)
    try:
        res = session.run()
    finally:
        session.teardown()

    assert res["serve_mode"] == "m1_r3"
    assert res["regime"] == "sft_to_rl"
    assert "--enable-return-routed-experts" in backend.serve_script_text
    assert "--mtp-tokens" not in backend.serve_script_text

    # Every start_m1_serving call used m1_r3 and every join_wave_rollouts required routed_experts
    m1_starts = [p for n, p in backend.events if n == "start_m1_serving"]
    assert [p["serve_mode"] for p in m1_starts] == ["m1_r3", "m1_r3"]
    assert m1_starts[0]["adapter_spec"] == "sft_init=/pscratch/sft/qwen4_sft_adapter"
    assert m1_starts[1]["adapter_spec"].startswith("rl_step_1=")

    joins = [p for n, p in backend.events if n == "join_wave_rollouts"]
    assert [p["require_routed_experts"] for p in joins] == [True, True]

    # SFT ref adapter stays pinned across Wave 1 and Wave 2 while INIT_ADAPTER & INIT_OPTIM advance
    assert len(backend.sbatch_envs) == 2
    env1, env2 = backend.sbatch_envs
    assert env1["RL_ALGO"] == "r3" and env1["ENABLE_R3_ROUTING_REPLAY"] == "1" and env1["SCORE_CENTERING"] == "0"
    assert env1["INIT_ADAPTER"] == "/pscratch/sft/qwen4_sft_adapter"
    assert env1["REF_ADAPTER"] == "/pscratch/sft/qwen4_sft_adapter"
    assert env2["INIT_ADAPTER"] == env1["OUT_ADAPTER_DIR"]
    assert env2["REF_ADAPTER"] == "/pscratch/sft/qwen4_sft_adapter"
    assert env2["INIT_OPTIM"] == env1["OUT_OPTIM"]


def test_canary_halt_skips_learner_and_tears_down_cleanly(tmp_path: Path) -> None:
    pool_pq = _write_parquet(tmp_path / "pool.parquet", [f"synth_writer_{i:02d}" for i in range(1, 9)])
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps({"eval64": [], "test100": [], "rl_train164": []}), encoding="utf-8")

    class LowMatchBackend(RecordingMockBackend):
        def join_wave_rollouts(self, **kwargs: Any) -> tuple[str, str, dict[str, Any]]:
            joined_p, img_p, rep = super().join_wave_rollouts(**kwargs)
            rep["capture_join"]["match_rate_pct"] = 85.0  # Below 98% canary threshold!
            return joined_p, img_p, rep

    backend = LowMatchBackend()
    args = _make_orchestrator_args(
        tmp_path,
        task_sources=[str(pool_pq)],
        splits_json=str(splits_json),
        rl_algo="gspo",
        num_waves=2,
        eval_every=0,
    )
    session = orch.Qwen4OnlineRLSession(args, backend=backend)
    try:
        res = session.run()
    finally:
        session.teardown()

    assert res["halt_reason"] is not None
    assert "match_rate_pct" in res["halt_reason"]
    assert backend.sbatch_envs == []
    assert not backend.gcp_running and not backend.m1_alive


def test_domain_balanced_frontier_sampling_covers_all_10_osworld_domains() -> None:
    # Simulate real LibreOffice-skewed catalog (72% LibreOffice, 10 domains)
    counts = {
        "libreoffice_calc": 239,
        "libreoffice_impress": 160,
        "libreoffice_writer": 96,
        "multi_apps": 52,
        "os": 53,
        "chrome": 35,
        "gimp": 19,
        "vs_code": 16,
        "thunderbird": 11,
        "vlc": 6,
    }
    quotas = orch.compute_domain_wave_quotas(counts, 16)
    assert sum(quotas.values()) == 16
    assert set(quotas.keys()) == set(counts.keys())
    assert quotas["multi_apps"] == 4
    assert quotas["chrome"] == 2
    assert quotas["libreoffice_calc"] + quotas["libreoffice_impress"] + quotas["libreoffice_writer"] <= 6
    assert all(q >= 1 for q in quotas.values())

    candidates: list[str] = []
    domain_by_task: dict[str, str] = {}
    for dom, n in counts.items():
        for i in range(n):
            tid = f"osworld_{dom}_{i:03d}"
            candidates.append(tid)
            domain_by_task[tid] = dom

    # Mark one task in chrome and one in multi_apps as active frontier (0.5 pass rate)
    history = {
        "osworld_chrome_005": [0.5],
        "osworld_multi_apps_007": [0.25],
        "osworld_vlc_000": [0.0, 0.0, 0.0],  # dead task
    }
    picked = orch.select_wave_frontier_tasks(
        history,
        candidates,
        tasks_per_wave=16,
        wave_idx=1,
        seed=42,
        dead_patience=3,
        domain_by_task=domain_by_task,
    )
    assert len(picked) == 16
    assert len(set(picked)) == 16
    assert "osworld_chrome_005" in picked
    assert "osworld_multi_apps_007" in picked
    assert "osworld_vlc_000" not in picked
    picked_doms = {domain_by_task[t] for t in picked}
    assert picked_doms == set(counts.keys())


