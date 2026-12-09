"""Fast CPU unit tests for the Qwen4-35B-A3B R4-R5 Offline MoE Roofline & Parity Suite."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MOD_DIR = REPO_ROOT / "scripts" / "eval" / "qwen4_moe"
if str(MOD_DIR) not in sys.path:
    sys.path.insert(0, str(MOD_DIR))

import bench_qwen4_roofline as bench
import build_replay_fixture as builder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_png(path: Path, width: int = 1920, height: int = 1080, variant: int = 0) -> str:
    builder.make_synthetic_png(path, variant=variant, width=width, height=height)
    return builder.sha256_bytes(path.read_bytes())


def _write_fake_capture_tree(root: Path) -> Path:
    """Create a realistic multi-arm Perlmutter capture directory with edge cases."""
    arm_a = root / "r1_bf16_half_a"
    arm_b = root / "r2_bf16_mtp_half_b"
    (arm_a / "images").mkdir(parents=True)
    (arm_b / "images").mkdir(parents=True)

    # Create 4 valid 1920x1080 PNGs per arm + 1 wrong-resolution PNG + 1 corrupt PNG
    shas_a = []
    for i in range(4):
        tmp = arm_a / "images" / f"tmp_{i}.png"
        sha = _make_png(tmp, 1920, 1080, variant=i)
        tmp.rename(arm_a / "images" / f"{sha}.png")
        shas_a.append(sha)

    shas_b = []
    for i in range(4):
        tmp = arm_b / "images" / f"tmp_{i}.png"
        sha = _make_png(tmp, 1920, 1080, variant=i + 10)
        tmp.rename(arm_b / "images" / f"{sha}.png")
        shas_b.append(sha)

    bad_res_tmp = arm_a / "images" / "wrong_res.png"
    bad_res_sha = _make_png(bad_res_tmp, 640, 480, variant=99)
    bad_res_tmp.rename(arm_a / "images" / f"{bad_res_sha}.png")

    corrupt_sha = "deadbeef" * 8
    (arm_a / "images" / f"{corrupt_sha}.png").write_bytes(b"NOT_A_PNG")

    def _turn_record(idx: int, arm: str, sha: str, p_tokens: int, resp: str, out_ids: list[int]) -> dict:
        prompt = (
            f"<|im_start|>system\nYou are a GUI agent.<|im_end|>\n"
            f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            f"Arm={arm} Turn={idx} TokenTarget={p_tokens}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return {
            "ts": 1733500000.0 + idx,
            "served_name": arm,
            "request_id": f"{arm}-req-{idx:03d}",
            "finish_reason": "stop",
            "prompt_sha256": builder.sha256_text(prompt),
            "image_sha256s": [sha],
            "prompt_text": prompt,
            "response_text": resp,
            "prompt_tokens": p_tokens,
            "output_token_ids": out_ids,
            "output_logprobs": [-0.25] * len(out_ids),
        }

    # 45 valid turns in arm_a + 45 valid turns in arm_b spanning prompt lengths 1800 -> 19600
    rows_a = []
    for i in range(45):
        p_tok = 1800 + i * 400
        # Make some turns lack response_text or output_token_ids to test parity filtering
        resp = "" if i % 7 == 0 else f"<think>Step {i}</think>\n<tool_call>click({i}, {i})</tool_call>"
        out_ids = [] if i % 5 == 0 else [100 + t for t in range(12 + (i % 5))]
        rows_a.append(_turn_record(i, "r1_bf16_half_a", shas_a[i % len(shas_a)], p_tok, resp, out_ids))

    # Add edge-case bad records that MUST be filtered out:
    # 1. Missing PNG on disk
    rows_a.append(_turn_record(901, "r1_bf16_half_a", "0" * 64, 3000, "ok", [1, 2, 3]))
    # 2. Wrong resolution PNG (640x480)
    rows_a.append(_turn_record(902, "r1_bf16_half_a", bad_res_sha, 3100, "ok", [1, 2, 3]))
    # 3. Corrupt PNG bytes
    rows_a.append(_turn_record(903, "r1_bf16_half_a", corrupt_sha, 3200, "ok", [1, 2, 3]))
    # 4. Exact duplicate of turn 1
    rows_a.append(dict(rows_a[1]))

    rows_b = []
    for i in range(45):
        p_tok = 1900 + i * 400
        resp = f"<think>MTP step {i}</think>\n<tool_call>click({i + 50}, {i + 20})</tool_call>"
        out_ids = [500 + t for t in range(16)]
        rows_b.append(_turn_record(i, "r2_bf16_mtp_half_b", shas_b[i % len(shas_b)], p_tok, resp, out_ids))

    (arm_a / "turns-gpu0.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8"
    )
    (arm_b / "turns-gpu0.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8"
    )
    return root


# ---------------------------------------------------------------------------
# 1. build_replay_fixture.py Tests
# ---------------------------------------------------------------------------

def test_build_replay_fixture_stratification_filtering_and_determinism(tmp_path: Path):
    capture_root = _write_fake_capture_tree(tmp_path / "capture")
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    replay1, parity1 = builder.build_fixtures(
        capture_dirs=[capture_root],
        output_dir=out1,
        replay_count=64,
        parity_count=16,
    )
    replay2, parity2 = builder.build_fixtures(
        capture_dirs=[capture_root],
        output_dir=out2,
        replay_count=64,
        parity_count=16,
    )

    # Exact counts & source
    assert replay1["source"] == "captured"
    assert replay1["count"] == 64
    assert len(replay1["turns"]) == 64
    assert parity1["count"] == 16
    assert len(parity1["turns"]) == 16

    # Missing, wrong-res, corrupt, and duplicate records filtered cleanly
    stats = replay1["scan_stats"]
    assert stats["dropped_missing_png"] == 1
    assert stats["dropped_non_1920x1080"] == 1
    assert stats["dropped_corrupt_png"] == 1
    assert stats["dropped_duplicate"] == 1
    assert stats["valid_unique_turns"] == 90

    # Stratified across short, medium, long (22 / 21 / 21) and both arms represented
    assert replay1["bucket_counts"] == {"short": 22, "medium": 21, "long": 21}
    assert set(replay1["arm_counts"].keys()) == {"r1_bf16_half_a", "r2_bf16_mtp_half_b"}
    assert replay1["arm_counts"]["r1_bf16_half_a"] >= 28
    assert replay1["arm_counts"]["r2_bf16_mtp_half_b"] >= 28

    # Verify prompt lengths span Turn 0 (short) through late turns (long) & every PNG exists
    p_lens = [t["prompt_tokens"] for t in replay1["turns"]]
    assert min(p_lens) <= 2000
    assert max(p_lens) >= 19000
    for t in replay1["turns"]:
        assert len(t["image_paths"]) == 1
        assert Path(t["image_paths"][0]).is_file()
        assert t["image_dimensions"] == [[1920, 1080]]

    # Parity fixture MUST have non-empty response_text and non-empty output_token_ids
    assert parity1["bucket_counts"] == {"short": 6, "medium": 5, "long": 5}
    for pt in parity1["turns"]:
        assert pt["response_text"].strip()
        assert isinstance(pt["output_token_ids"], list) and len(pt["output_token_ids"]) > 0
        assert Path(pt["image_paths"][0]).is_file()

    # Byte-identical deterministic turn selection across independent runs
    assert replay1["turns"] == replay2["turns"]
    assert parity1["turns"] == parity2["turns"]
    assert (out1 / "replay-fixture-64.json").is_file()
    assert (out1 / "parity-fixture-16.json").is_file()


def test_build_replay_fixture_synthetic_fallback(tmp_path: Path):
    out_dir = tmp_path / "synth_out"
    replay, parity = builder.build_fixtures(
        capture_dirs=[tmp_path / "nonexistent_capture"],
        output_dir=out_dir,
        replay_count=64,
        parity_count=16,
        synthetic_fallback=True,
    )
    assert replay["source"] == "synthetic"
    assert replay["count"] == 64
    assert parity["count"] == 16
    assert sum(replay["bucket_counts"].values()) == 64
    assert all(21 <= c <= 22 for c in replay["bucket_counts"].values())
    assert parity["bucket_counts"] == {"short": 6, "medium": 5, "long": 5}
    for t in replay["turns"][:5]:
        p = Path(t["image_paths"][0])
        assert p.is_file()
        assert builder.read_png_dimensions(p) == (1920, 1080)
    for pt in parity["turns"]:
        assert pt["response_text"].strip()
        assert len(pt["output_token_ids"]) >= 24


def test_build_replay_fixture_fails_without_fallback_on_empty(tmp_path: Path):
    with pytest.raises(RuntimeError, match="No valid captured turns found"):
        builder.build_fixtures(
            capture_dirs=[tmp_path / "empty"],
            output_dir=tmp_path / "out",
            synthetic_fallback=False,
        )


# ---------------------------------------------------------------------------
# 2. Streaming Metrics, SSE Parsing, Load Balancing & Winner Selection
# ---------------------------------------------------------------------------

def test_sse_parsing_and_streaming_aggregation():
    # Standard content + reasoning_content + tool_calls + [DONE]
    assert bench.parse_sse_chunk_payload("data: [DONE]") is None
    assert bench.parse_sse_chunk_payload(": keep-alive") is None
    c1 = bench.parse_sse_chunk_payload('data: {"choices":[{"delta":{"reasoning_content":"think "}}]}')
    assert bench.chunk_has_output_delta(c1) == (True, "think ", None)
    c2 = bench.parse_sse_chunk_payload('data: {"choices":[{"delta":{"content":"click"},"finish_reason":"stop"}]}')
    assert bench.chunk_has_output_delta(c2) == (True, "click", "stop")

    # 4 requests: 3 ok (with 256 completion tokens each), 1 failed
    reqs = [
        bench.StreamRequestResult(
            request_idx=0, turn_id="r-0", bucket="short", replica_url="http://127.0.0.1:18400",
            ok=True, t_start=10.0, t_first_token=10.2, t_end=12.75,
            prompt_tokens=2000, completion_tokens=256, stream_chunks=90,  # MTP multi-token chunks!
        ),
        bench.StreamRequestResult(
            request_idx=1, turn_id="r-1", bucket="medium", replica_url="http://127.0.0.1:18400",
            ok=True, t_start=10.0, t_first_token=10.4, t_end=15.5,
            prompt_tokens=4000, completion_tokens=256, stream_chunks=256,
        ),
        bench.StreamRequestResult(
            request_idx=2, turn_id="r-2", bucket="long", replica_url="http://127.0.0.1:18400",
            ok=True, t_start=10.0, t_first_token=10.6, t_end=18.25,
            prompt_tokens=8000, completion_tokens=256, stream_chunks=256,
        ),
        bench.StreamRequestResult(
            request_idx=3, turn_id="r-3", bucket="long", replica_url="http://127.0.0.1:18400",
            ok=False, t_start=10.0, t_first_token=None, t_end=11.0,
            prompt_tokens=0, completion_tokens=0, error="HTTP 500",
        ),
    ]
    # Check exact per-request TTFT / TPOT
    assert math.isclose(reqs[0].ttft_ms, 200.0, rel_tol=1e-6)
    assert math.isclose(reqs[0].tpot_ms, (2.55 / 255) * 1000.0, rel_tol=1e-6)  # 10.0 ms/tok
    assert math.isclose(reqs[1].tpot_ms, (5.10 / 255) * 1000.0, rel_tol=1e-6)  # 20.0 ms/tok
    assert math.isclose(reqs[2].tpot_ms, (7.65 / 255) * 1000.0, rel_tol=1e-6)  # 30.0 ms/tok

    agg = bench.aggregate_sweep_metrics(reqs, wall_s=10.0)
    assert agg["num_requests"] == 4
    assert agg["num_succeeded"] == 3
    assert agg["num_failed"] == 1
    assert agg["total_completion_tokens"] == 768
    assert agg["node_output_tok_per_s"] == 76.8
    assert agg["turns_per_min"] == 18.0
    assert agg["ttft_ms"]["p50"] == 400.0
    assert agg["tpot_ms"]["p50"] == 20.0
    assert agg["tpot_ms"]["p95"] == 29.0
    assert agg["sample_errors"] == ["HTTP 500"]


def test_least_inflight_balancer_and_winner_selection():
    bal = bench.LeastInflightBalancer(["http://r0", "http://r1", "http://r2"])
    e0 = bal.acquire()
    e1 = bal.acquire()
    e2 = bal.acquire()
    assert [e0.url, e1.url, e2.url] == ["http://r0", "http://r1", "http://r2"]
    bal.release(e1)
    e3 = bal.acquire()
    assert e3.url == "http://r1"

    config_results = {
        "C1": {"status": "ok", "sweeps": {"32": {"num_succeeded": 64, "node_output_tok_per_s": 510.0}}},
        "C2": {"status": "ok", "sweeps": {"32": {"num_succeeded": 64, "node_output_tok_per_s": 740.0}}},
        "C3": {"status": "ok", "sweeps": {"32": {"num_succeeded": 64, "node_output_tok_per_s": 820.5}}},
        "C4": {"status": "error", "error": "OOM", "sweeps": {}},
        "C5": {"status": "ok", "sweeps": {"32": {"num_succeeded": 64, "node_output_tok_per_s": 1280.0}}},
    }
    bf16_w, _ = bench.select_topology_winner(config_results, ["C1", "C2", "C3"], target_batch=32)
    fp8_w, _ = bench.select_topology_winner(config_results, ["C4", "C5"], target_batch=32)
    override_w, _ = bench.select_topology_winner(config_results, ["C1", "C2", "C3"], target_batch=32, override="C2")
    fallback_w, _ = bench.select_topology_winner({"C4": {"status": "error"}}, ["C4", "C5"], fallback="C5")

    assert bf16_w == "C3"
    assert fp8_w == "C5"
    assert override_w == "C2"
    assert fallback_w == "C5"


# ---------------------------------------------------------------------------
# 3. Prometheus `/metrics` Parser & Multi-Replica Delta Aggregator
# ---------------------------------------------------------------------------

def test_prometheus_metrics_parser_and_multi_replica_delta():
    rep0_pre = """
# HELP vllm:kv_cache_usage_perc KV-cache usage
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="qwen4"} 0.05
vllm:prefix_cache_hits_total{engine="0"} 1000
vllm:prefix_cache_queries_total{engine="0"} 2000
vllm:spec_decode_num_drafts_total{engine="0"} 100
vllm:spec_decode_num_draft_tokens_total{engine="0"} 300
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 150
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 80
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 50
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="2"} 20
"""
    rep0_post = """
vllm:kv_cache_usage_perc{engine="0",model_name="qwen4"} 0.12
vllm:prefix_cache_hits_total{engine="0"} 4000
vllm:prefix_cache_queries_total{engine="0"} 7000
vllm:spec_decode_num_drafts_total{engine="0"} 600
vllm:spec_decode_num_draft_tokens_total{engine="0"} 1.8e+03
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 1050
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 480
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 350
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="2"} 220
"""
    # Second DP replica
    rep1_pre = """
vllm:kv_cache_usage_perc{engine="0"} 0.04
vllm:prefix_cache_hits_total{engine="0"} 500
vllm:prefix_cache_queries_total{engine="0"} 1000
vllm:spec_decode_num_drafts_total{engine="0"} 50
vllm:spec_decode_num_draft_tokens_total{engine="0"} 150
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 75
"""
    rep1_post = """
vllm:kv_cache_usage_perc{engine="0"} 0.16
vllm:prefix_cache_hits_total{engine="0"} 3500
vllm:prefix_cache_queries_total{engine="0"} 6000
vllm:spec_decode_num_drafts_total{engine="0"} 550
vllm:spec_decode_num_draft_tokens_total{engine="0"} 1650
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 975
"""
    delta = bench.compute_prometheus_delta(
        pre_replicas=[bench.parse_prometheus_metrics(rep0_pre), bench.parse_prometheus_metrics(rep1_pre)],
        post_replicas=[bench.parse_prometheus_metrics(rep0_post), bench.parse_prometheus_metrics(rep1_post)],
        during_kv_samples=[0.28, 0.34],
        num_speculative_tokens=3,
    )
    # KV peak should reflect 0.34 -> 34.0% and post average (12 + 16) / 2 = 14.0%
    assert delta["kv_cache_usage_pct_peak"] == 34.0
    assert delta["kv_cache_usage_pct_post"] == 14.0
    # Prefix hits delta: (3000 + 3000) / (5000 + 5000) = 0.60
    assert delta["prefix_cache_hits_delta"] == 6000.0
    assert delta["prefix_cache_queries_delta"] == 10000.0
    assert delta["prefix_cache_hit_rate"] == 0.6
    # MTP: accepted delta = 900 + 900 = 1800, drafts delta = 500 + 500 = 1000, draft_tok = 3000
    assert delta["spec_decode_num_drafts_delta"] == 1000.0
    assert delta["spec_decode_num_draft_tokens_delta"] == 3000.0
    assert delta["spec_decode_num_accepted_tokens_delta"] == 1800.0
    assert delta["mtp_acceptance_rate"] == 0.6
    assert delta["mtp_mean_acceptance_length_tau"] == 2.8  # 1 + 1800 / 1000

    # Fallback when num_drafts metric is omitted (compute tau from draft_tokens / k)
    no_drafts_pre = "vllm:spec_decode_num_draft_tokens_total 0\nvllm:spec_decode_num_accepted_tokens_total 0\n"
    no_drafts_post = "vllm:spec_decode_num_draft_tokens_total 600\nvllm:spec_decode_num_accepted_tokens_total 300\n"
    delta_fb = bench.compute_prometheus_delta(
        [bench.parse_prometheus_metrics(no_drafts_pre)],
        [bench.parse_prometheus_metrics(no_drafts_post)],
        num_speculative_tokens=3,
    )
    assert delta_fb["mtp_acceptance_rate"] == 0.5
    assert delta_fb["mtp_mean_acceptance_length_tau"] == 2.5  # 1 + 3 * 0.5


# ---------------------------------------------------------------------------
# 4. ChatML Conversion & Prompt Logprob Extraction
# ---------------------------------------------------------------------------

def test_chatml_conversion_and_prompt_logprob_extraction():
    turn = {
        "prompt_text": (
            "<|im_start|>system\nSystem prompt.<|im_end|>\n"
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Click OK.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        ),
        "response_text": "Clicking OK.</think>\n<tool_call>click(10,20)</tool_call>",
    }
    msgs = bench.turn_to_chat_messages(turn, ["data:image/png;base64,AAA"])
    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": "System prompt."}
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"][0]["type"] == "image_url"
    assert msgs[1]["content"][1] == {"type": "text", "text": "Click OK."}

    msgs_r5 = bench.turn_to_chat_messages(
        turn, ["data:image/png;base64,AAA"], append_assistant_response=turn["response_text"]
    )
    assert len(msgs_r5) == 3
    assert msgs_r5[2]["role"] == "assistant"
    assert msgs_r5[2]["content"].startswith("<think>\nClicking OK.")

    # Verify prompt_logprobs=1 extraction when rank=1 (1 key) vs rank>1 (2 keys)
    plp = [
        None,  # BOS
        {"11": {"logprob": -0.5, "rank": 1}},  # prefix token
        {"999": {"logprob": -0.1, "rank": 1}, "101": {"logprob": -1.2, "rank": 5}},  # resp tok 101 (rank 5)
        {"102": {"logprob": -0.05, "rank": 1}},  # resp tok 102 (rank 1)
        {"888": {"logprob": -0.2, "rank": 1}, "103": {"logprob": -2.4, "rank": 14}},  # resp tok 103 (rank 14)
    ]
    # output_token_ids includes trailing <|im_end|> (248046) which isn't in decoded response_text
    tids, lps = bench.extract_response_prompt_logprobs(plp, output_token_ids=[101, 102, 103, 248046])
    assert tids == [101, 102, 103]
    assert lps == [-1.2, -0.05, -2.4]


# ---------------------------------------------------------------------------
# 5. R5 Logprob Parity & TIS Weight Math
# ---------------------------------------------------------------------------

def test_compute_logprob_parity_stats_and_tis():
    # Construct 10 tokens with exact known deltas:
    # 8 small diffs (0.01..0.08), 1 large positive diff (+1.0 -> exp(1.0)=2.718 > cap 2.0),
    # 1 large negative diff (-1.0 -> exp(-1.0)=0.368 < 1/cap=0.5)
    deltas = [0.01, -0.02, 0.03, -0.04, 0.05, -0.06, 0.07, -0.08, 1.0, -1.0]
    ref = [-1.0] * len(deltas)
    cand = [r - d for r, d in zip(ref, deltas)]

    st = bench.compute_logprob_parity_stats(ref, cand, tis_cap=2.0)
    assert st["num_tokens"] == 10
    expected_abs = sorted(abs(d) for d in deltas)
    assert math.isclose(st["mean_abs_diff"], sum(expected_abs) / 10.0, rel_tol=1e-5)
    assert math.isclose(st["median_abs_diff"], 0.055, rel_tol=1e-5)
    assert math.isclose(st["max_abs_diff"], 1.0, rel_tol=1e-5)
    assert st["tis_clipped_high_frac"] == 0.1  # 1/10 exceeds 2.0
    assert st["tis_clipped_low_frac"] == 0.1  # 1/10 below 0.5
    assert st["tis_outside_band_frac"] == 0.2
    assert st["tis_weight_max"] == round(math.exp(1.0), 6)
    assert st["verdict"] == "HIGH_DRIFT_REVIEW"

    # Tight parity case
    tight = bench.compute_logprob_parity_stats([-0.5, -1.2, -0.8, -0.3], [-0.51, -1.19, -0.82, -0.31], tis_cap=2.0)
    assert tight["verdict"] == "PASS_TIGHT"
    assert tight["tis_clipped_high_frac"] == 0.0

    # Turn-map pooling check
    pooled = bench.compare_turn_logprob_maps(
        {"p-0": {"token_ids": [1, 2], "logprobs": [-0.5, -1.0]}, "p-1": {"token_ids": [3, 4], "logprobs": [-0.2, -0.4]}},
        {"p-0": {"token_ids": [1, 2], "logprobs": [-0.52, -1.01]}, "p-1": {"token_ids": [3, 4], "logprobs": [-0.21, -0.42]}},
    )
    assert pooled["turns_compared"] == 2
    assert pooled["token_id_match_rate"] == 1.0
    assert pooled["aggregate"]["num_tokens"] == 4
    assert pooled["aggregate"]["verdict"] == "PASS_TIGHT"


# ---------------------------------------------------------------------------
# 6. Perlmutter sm_80 Server Flags & Env Isolation
# ---------------------------------------------------------------------------

def test_vllm_server_cmd_and_env_invariants(tmp_path: Path):
    c3 = bench.BASE_CONFIGS["C3"]
    cmd_c3 = bench.build_vllm_server_cmd(
        python_exe="/usr/bin/python3",
        model_path="/models/bf16",
        served_name="qwen4-c3",
        port=18400,
        cfg=c3,
        enable_kernel_config_no_flashinfer_autotune=True,
    )
    cmd_str = " ".join(cmd_c3)
    assert "--kv-cache-dtype auto" in cmd_str
    assert "nvfp4" not in cmd_str
    assert "--disable-flashinfer-autotune" not in cmd_c3  # Never raw flag; use --kernel-config!
    assert "--kernel-config" in cmd_c3
    assert "--engram-config" in cmd_c3
    assert '{"cpu_offload":true}' in cmd_c3
    assert "--enable-expert-parallel" in cmd_c3
    assert "--enable-prefix-caching" in cmd_c3
    assert "--trust-remote-code" in cmd_c3

    # MTP config
    m1 = bench.make_mtp_config("M1", c3, num_speculative_tokens=3)
    cmd_m1 = bench.build_vllm_server_cmd("/usr/bin/python3", "/models/bf16", "qwen4-m1", 18400, m1)
    spec_idx = cmd_m1.index("--speculative-config")
    assert json.loads(cmd_m1[spec_idx + 1]) == {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "index_share_for_mtp_iteration": True,
    }

    # LoRA smoke config
    lora_cfg = bench.make_lora_smoke_config(c3, max_lora_rank=64, max_loras=2)
    cmd_lora = bench.build_vllm_server_cmd("/usr/bin/python3", "/models/bf16", "qwen4-lora", 18400, lora_cfg)
    assert "--enable-lora" in cmd_lora
    assert "--max-lora-rank" in cmd_lora and "64" in cmd_lora
    assert "--max-loras" in cmd_lora and "2" in cmd_lora

    # Per-replica cache env isolation
    env = bench.build_replica_env({"PATH": "/usr/bin"}, "0,1", tmp_path / "c1-rep0")
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    for k in ("HOME", "XDG_CACHE_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
        assert str(tmp_path / "c1-rep0") in env[k]
    assert env["HF_HUB_OFFLINE"] == "1"


# ---------------------------------------------------------------------------
# 7. Hypothesis Evaluation & Markdown Report Rendering
# ---------------------------------------------------------------------------

def test_hypotheses_evaluation_and_markdown_report():
    def _cfg_block(cfg_obj: bench.RooflineConfig, tps_map: dict[int, float], tpot_map: dict[int, float], tau: float | None = None):
        sweeps = {}
        for b, tps in tps_map.items():
            sweeps[str(b)] = {
                "num_requests": 64 if b >= 32 else 16,
                "num_succeeded": 64 if b >= 32 else 16,
                "num_failed": 0,
                "wall_s": 10.0,
                "node_output_tok_per_s": tps,
                "turns_per_min": 300.0,
                "ttft_ms": {"p50": 420.0, "p95": 650.0},
                "tpot_ms": {"p50": tpot_map[b], "p95": tpot_map[b] * 1.15},
                "telemetry": {"hbm_used_peak_mib": 48000.0, "gpu_util_mean_pct": 88.0},
                "prometheus": {
                    "kv_cache_usage_pct_peak": 22.5,
                    "prefix_cache_hit_rate": 0.45,
                    "mtp_mean_acceptance_length_tau": tau,
                    "mtp_acceptance_rate": 0.65 if tau else None,
                },
            }
        return {
            "config": cfg_obj.to_dict(),
            "status": "ok",
            "boot_time_s": 110.5,
            "post_warmup_ram": {"replica_rss_gb": 43.2 if cfg_obj.precision == "bf16" else 22.1},
            "sweeps": sweeps,
            "natural_gui": {
                "node_output_tok_per_s": tps_map[32] * 0.8,
                "prometheus": {"mtp_mean_acceptance_length_tau": tau, "mtp_acceptance_rate": 0.68 if tau else None},
            },
        }

    m1_cfg = bench.make_mtp_config("M1", bench.BASE_CONFIGS["C3"])
    m2_cfg = bench.make_mtp_config("M2", bench.BASE_CONFIGS["C5"])

    results = {
        "meta": {
            "created_at_utc": "2026-12-06T20:00:00Z",
            "hostname": "nid001234",
            "gpu_summary": "4x NVIDIA A100-SXM4-80GB, 81920 MiB",
            "replay_fixture_count": 64,
            "replay_fixture_source": "captured",
        },
        "configs": {
            "C1": _cfg_block(bench.BASE_CONFIGS["C1"], {1: 42.0, 8: 220.0, 32: 480.0, 64: 610.0}, {1: 24.0, 8: 36.0, 32: 65.0, 64: 102.0}),
            "C2": _cfg_block(bench.BASE_CONFIGS["C2"], {1: 55.0, 8: 290.0, 32: 720.0, 64: 910.0}, {1: 18.0, 8: 27.0, 32: 44.0, 64: 69.0}),
            "C3": _cfg_block(bench.BASE_CONFIGS["C3"], {1: 58.0, 8: 310.0, 32: 810.0, 64: 1040.0}, {1: 17.0, 8: 25.0, 32: 39.0, 64: 61.0}),
            "C4": _cfg_block(bench.BASE_CONFIGS["C4"], {1: 60.0, 8: 340.0, 32: 760.0, 64: 960.0}, {1: 16.5, 8: 23.0, 32: 41.0, 64: 65.0}),
            "C5": _cfg_block(bench.BASE_CONFIGS["C5"], {1: 82.0, 8: 460.0, 32: 1240.0, 64: 1580.0}, {1: 12.0, 8: 17.0, 32: 25.0, 64: 40.0}),
            "M1": _cfg_block(m1_cfg, {1: 68.0, 8: 465.0, 32: 1540.0, 64: 2050.0}, {1: 14.5, 8: 17.0, 32: 20.5, 64: 31.0}, tau=2.95),
            "M2": _cfg_block(m2_cfg, {1: 95.0, 8: 680.0, 32: 2320.0, 64: 3080.0}, {1: 10.5, 8: 11.7, 32: 13.7, 64: 20.6}, tau=2.92),
        },
        "winners": {"bf16": "C3", "bf16_reason": "highest B=32", "fp8": "C5", "fp8_reason": "highest B=32"},
        "r5": {
            "bf16_parity_config": "C3",
            "fp8_parity_config": "C5",
            "vllm_bf16_vs_fp8": {
                "aggregate": bench.compute_logprob_parity_stats([-0.5, -1.0, -0.3], [-0.52, -1.01, -0.29], tis_cap=2.0),
            },
            "pytorch_bf16_ref": {"status": "skipped", "transformers_version": "5.24.1", "reason": "transformers < 5.26.0"},
            "lora_smoke": {"status": "PASS", "base_config_id": "C3", "boot_time_s": 118.4, "requests_ok": 2, "requests_total": 2},
        },
    }

    hyps = bench.evaluate_hypotheses(results)
    assert hyps["H1"]["verdict"] == "CONFIRMED"
    assert hyps["H2"]["verdict"] == "CONFIRMED"
    assert hyps["H3"]["verdict"] == "CONFIRMED"
    assert hyps["H4"]["verdict"] == "CONFIRMED"

    results["hypotheses"] = hyps
    md = bench.render_roofline_report(results)
    assert "# Qwen4-35B-A3B Offline MoE Roofline" in md
    assert "**H1**" in md and "**CONFIRMED**" in md
    assert "**H2**" in md and "**H3**" in md and "**H4**" in md
    assert "**M1**" in md and "**M2**" in md
    assert "C3 vs C5" in md
    assert "`--enable-lora` S-LoRA Smoke" in md and "**`PASS`**" in md


# ---------------------------------------------------------------------------
# 8. Slurm Script Static & Syntax Validation
# ---------------------------------------------------------------------------

def test_sbatch_script_syntax_and_invariants():
    sbatch = MOD_DIR / "run_r4_r5_offline.sbatch"
    txt = sbatch.read_text(encoding="utf-8")
    assert "#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT" in txt
    assert "#SBATCH --constraint=gpu&hbm80g" in txt
    assert "#SBATCH --qos=regular" in txt
    assert "#SBATCH --gpus-per-node=4" in txt
    assert "#SBATCH --time=01:30:00" in txt
    assert "docker.io/vllm/vllm-openai:qwen4" in txt
    # Every non-comment podman-hpc run MUST override ENTRYPOINT ["vllm"]
    code_only = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
    assert code_only.count("podman-hpc run") == 2
    assert code_only.count("podman-hpc run") == code_only.count('--entrypoint ""')
    # Verify valid bash syntax locally
    res = subprocess.run(["bash", "-n", str(sbatch)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_sglang_server_cmd_and_tail_logprob_alignment():
    m1 = bench.make_mtp_config("M1", bench.BASE_CONFIGS["C3"], num_speculative_tokens=3)
    cmd = bench.build_sglang_server_cmd(
        python_exe="/usr/bin/python3",
        serve_script="/repo/serve_qwen4_vllm.py",
        model_path="/models/Qwen4-35B-A3B",
        served_name="qwen4-m1",
        port=18400,
        cfg=m1,
        disable_custom_all_reduce=True,
    )
    assert cmd[:2] == ["/usr/bin/python3", "/repo/serve_qwen4_vllm.py"]
    assert "--enable-expert-parallel" in cmd
    assert "--mtp-tokens" in cmd and cmd[cmd.index("--mtp-tokens") + 1] == "3"
    assert "--engram-cpu-offload" in cmd
    assert "--reasoning-effort" in cmd and cmd[cmd.index("--reasoning-effort") + 1] == "none"
    assert "--disable-custom-all-reduce" in cmd

    lora_cfg = bench.make_lora_smoke_config(bench.BASE_CONFIGS["C3"])
    cmd_lora = bench.build_sglang_server_cmd(
        python_exe="/usr/bin/python3",
        serve_script="/repo/serve_qwen4_vllm.py",
        model_path="/models/Qwen4-35B-A3B",
        served_name="qwen4-lora",
        port=18400,
        cfg=lora_cfg,
    )
    assert "--enable-lora" in cmd_lora
    assert "--max-lora-rank" in cmd_lora and cmd_lora[cmd_lora.index("--max-lora-rank") + 1] == "64"

    # Exact suffix alignment including trailing EOS token 248046
    tids, lps = bench.extract_sglang_tail_logprobs(
        [10, 11, 101, 102, 103, 248046],
        [None, -0.5, -1.2, -0.05, -2.4, -0.01],
        output_token_ids=[101, 102, 103, 248046],
    )
    assert tids == [101, 102, 103, 248046]
    assert lps == [-1.2, -0.05, -2.4, -0.01]

    # Exact suffix alignment without trailing EOS token
    tids2, lps2 = bench.extract_sglang_tail_logprobs(
        [10, 11, 101, 102, 103],
        [-0.3, -0.5, -1.2, -0.05, -2.4],
        output_token_ids=[101, 102, 103, 248046],
    )
    assert tids2 == [101, 102, 103]
    assert lps2 == [-1.2, -0.05, -2.4]

