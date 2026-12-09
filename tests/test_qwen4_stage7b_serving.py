"""Fast CPU unit & ASGI integration tests for Stage 7B Qwen4 serving, exact token-ID scoring, and R5 diagnostics."""
from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN4_DIR = REPO_ROOT / "scripts" / "eval" / "qwen4_moe"
if str(QWEN4_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN4_DIR))

import bench_qwen4_roofline as bench  # noqa: E402
import diagnose_r5_drift_and_parity as diag  # noqa: E402
import serve_qwen4_vllm as srv  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Fake AsyncLLM Engine
# ---------------------------------------------------------------------------

def _make_adapter_dir(root: Path, name: str, payload: bytes = b"fake-safetensors-v1") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(payload)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8")
    return d


def _make_png_b64(width: int = 32, height: int = 32, color: tuple[int, int, int] = (40, 80, 120)) -> str:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_server_args(
    *,
    capture_dir: str = "",
    enable_lora: bool = False,
    lora_module: list[str] | None = None,
    active_adapter_file: str = "",
    enable_return_routed_experts: bool = False,
    mtp_tokens: int = 0,
    speculative_config: str = "",
    token_file: str = "",
) -> argparse.Namespace:
    return argparse.Namespace(
        model="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B",
        served_name="qwen4-m1-stage7b",
        host="127.0.0.1",
        port=18186,
        tp=2,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        max_num_seqs=48,
        max_num_batched_tokens=0,
        limit_mm_image=1,
        enable_prefix_caching=True,
        enable_expert_parallel=False,
        moe_backend="auto",
        engram_cpu_offload=True,
        mtp_tokens=mtp_tokens,
        speculative_config=speculative_config,
        enable_lora=enable_lora,
        max_lora_rank=64,
        max_loras=4,
        lora_module=list(lora_module or []),
        active_adapter_file=active_adapter_file,
        enable_return_routed_experts=enable_return_routed_experts,
        disable_custom_all_reduce=True,
        enforce_eager=False,
        reasoning_effort="high",
        token_file=token_file,
        capture_dir=capture_dir,
        capture_logprobs=True,
    )


@dataclass
class _FakeLogprob:
    logprob: float
    rank: int = 1


@dataclass
class _FakeComp:
    text: str
    token_ids: list[int]
    logprobs: list[dict[int, _FakeLogprob]] | None
    finish_reason: str = "stop"
    routed_experts: Any = None


@dataclass
class _FakeRequestOutput:
    prompt_token_ids: list[int]
    outputs: list[_FakeComp]
    prompt_logprobs: list[dict[int, _FakeLogprob] | None] | None = None
    routed_experts: Any = None


class FakeAsyncEngine:
    """In-memory mock of vLLM AsyncLLM recording every call's prompt payload & LoRA request."""

    def __init__(
        self,
        *,
        adapter_lp_offsets: dict[str, float] | None = None,
        emit_routed_experts: bool = False,
        base_lp_by_tid: dict[int, float] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.adapter_lp_offsets = dict(adapter_lp_offsets or {})
        self.emit_routed_experts = emit_routed_experts
        self.base_lp_by_tid = dict(base_lp_by_tid or {})

    async def reset_prefix_cache(self) -> bool:
        return True

    async def reset_mm_cache(self) -> bool:
        return True

    async def generate(self, prompt_payload: Any, sampling_params: Any, *, request_id: str, lora_request: Any = None):
        self.calls.append({
            "prompt_payload": prompt_payload,
            "sampling_params": sampling_params,
            "request_id": request_id,
            "lora_request": lora_request,
        })
        adapter_name = "base"
        if isinstance(lora_request, dict):
            adapter_name = str(lora_request.get("lora_name", "base"))
        elif lora_request is not None:
            adapter_name = str(getattr(lora_request, "lora_name", "base"))
        offset = float(self.adapter_lp_offsets.get(adapter_name, 0.0))

        if isinstance(prompt_payload, dict) and "prompt_token_ids" in prompt_payload:
            p_ids = [int(x) for x in prompt_payload["prompt_token_ids"]]
        else:
            text = prompt_payload["prompt"] if isinstance(prompt_payload, dict) else str(prompt_payload)
            p_ids = [100 + (ord(ch) % 50) for ch in text[:12]]

        routed = [[[1, 3, 5, 7], [2, 4, 6, 8]] for _ in range(min(len(p_ids), 6))] if self.emit_routed_experts else None

        if isinstance(sampling_params, dict) and sampling_params.get("prompt_logprobs"):
            plps: list[dict[int, _FakeLogprob] | None] = [None]
            for tid in p_ids[1:]:
                base_lp = self.base_lp_by_tid.get(tid, -0.15)
                plps.append({tid: _FakeLogprob(logprob=base_lp + offset)})
            yield _FakeRequestOutput(
                prompt_token_ids=p_ids,
                outputs=[_FakeComp(text="", token_ids=[248046], logprobs=None)],
                prompt_logprobs=plps,
                routed_experts=routed,
            )
            return

        out_ids = [501, 502, 248069, 248058, 503, 248059, 248046]
        out_lps = [{tid: _FakeLogprob(logprob=-0.10 + offset)} for tid in out_ids]
        yield _FakeRequestOutput(
            prompt_token_ids=p_ids,
            outputs=[
                _FakeComp(
                    text="Done.</think><tool_call>click</tool_call><|im_end|>",
                    token_ids=out_ids,
                    logprobs=out_lps,
                    finish_reason="stop",
                )
            ],
            routed_experts=routed,
        )


# ---------------------------------------------------------------------------
# 1. DynamicAdapterRegistry & 0s LoRA Hot-Swap Tests
# ---------------------------------------------------------------------------

def test_dynamic_adapter_registry_static_hotswap_and_thread_safety(tmp_path: Path) -> None:
    ad_a = _make_adapter_dir(tmp_path, "sft_sb", b"sb-v1")
    ad_b = _make_adapter_dir(tmp_path, "sft_moe", b"moe-v1")
    ad_c = _make_adapter_dir(tmp_path, "rl_step_1", b"rl-v1")

    # Backward-compatible mode: active_file=None still resolves 'base' & per-request hot-swap
    reg_no_file = srv.DynamicAdapterRegistry(initial_specs=[f"sb={ad_a}"], active_file=None)
    assert reg_no_file.resolve().name == "base"
    assert reg_no_file.resolve().lora_request is None
    assert reg_no_file.resolve("sb").lora_int_id == 1
    assert reg_no_file.resolve(f"moe={ad_b}").lora_int_id == 2
    assert set(reg_no_file.list_names()) == {"base", "sb", "moe"}

    # Active-adapter-file 0s hot-swap mode
    active_file = tmp_path / "active-adapter.txt"
    reg = srv.DynamicAdapterRegistry(initial_specs=[], active_file=active_file)
    # Missing file falls back cleanly to base
    assert reg.resolve().name == "base"
    assert reg.resolve().lora_request is None

    # Hot-swap via active_adapter_file
    active_file.write_text(f"rl_step_1={ad_c}\n", encoding="utf-8")
    r1 = reg.resolve()
    assert r1.name == "rl_step_1"
    assert r1.lora_int_id == 1
    assert r1.path == str(ad_c.resolve())
    # Re-resolving unchanged weights reuses lora_int_id
    assert reg.resolve().lora_int_id == 1

    # Updating adapter_model.safetensors mtime allocates a fresh monotonic lora_int_id!
    weights_path = ad_c / "adapter_model.safetensors"
    weights_path.write_bytes(b"rl-v2-updated-weights")
    st = weights_path.stat()
    os.utime(weights_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    r2 = reg.resolve()
    assert r2.lora_int_id == 2
    # Bare name resolution also reflects the refreshed adapter
    assert reg.resolve("rl_step_1").lora_int_id == 2

    # Pointing same adapter name to a new path allocates a fresh monotonic lora_int_id
    active_file.write_text(f"rl_step_1={ad_b}\n", encoding="utf-8")
    r3 = reg.resolve()
    assert r3.lora_int_id == 3
    assert r3.path == str(ad_b.resolve())

    # Switching back to base disables LoRA
    active_file.write_text("base\n", encoding="utf-8")
    assert reg.resolve().name == "base"
    assert reg.resolve().lora_request is None

    # Error handling (fail-closed)
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        reg.resolve(f"broken={tmp_path / 'nonexistent'}")
    with pytest.raises(KeyError, match="Unknown adapter"):
        reg.resolve("does_not_exist")
    with pytest.raises(ValueError, match="Invalid adapter name"):
        reg.resolve(f"base={ad_a}")
    with pytest.raises(ValueError, match="--lora-module name=path"):
        srv.DynamicAdapterRegistry(initial_specs=["missing_equals"], active_file=None)

    # Thread-safety check under concurrent hot-swaps
    def _worker(i: int) -> int | None:
        if i % 2 == 0:
            return reg.resolve(f"sb={ad_a}").lora_int_id
        return reg.resolve(f"moe={ad_b}").lora_int_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(_worker, range(32)))
    assert len(set(ids)) == 2


# ---------------------------------------------------------------------------
# 2. build_engine_kwargs R3 Routed-Experts Fail-Closed Guard & Prompt Payload
# ---------------------------------------------------------------------------

def test_build_engine_kwargs_r3_fail_closed_with_mtp_and_lora_expansion() -> None:
    # R3 routed experts allowed when MTP=0 and speculative_config=""
    ns_r3 = _make_server_args(enable_return_routed_experts=True, mtp_tokens=0, speculative_config="")
    kw = srv.build_engine_kwargs(ns_r3)
    assert kw["enable_return_routed_experts"] is True
    assert "speculative_config" not in kw

    # Fail-closed when MTP > 0
    ns_bad_mtp = _make_server_args(enable_return_routed_experts=True, mtp_tokens=3)
    with pytest.raises(ValueError, match="incompatible with MTP"):
        srv.build_engine_kwargs(ns_bad_mtp)

    # Fail-closed when explicit speculative_config JSON is set
    ns_bad_spec = _make_server_args(
        enable_return_routed_experts=True,
        mtp_tokens=0,
        speculative_config='{"method":"mtp","num_speculative_tokens":2}',
    )
    with pytest.raises(ValueError, match="incompatible with MTP"):
        srv.build_engine_kwargs(ns_bad_spec)

    # LoRA max_loras expands if more --lora-module specs are passed than --max-loras
    ns_lora = _make_server_args(enable_lora=True, lora_module=["a=/p1", "b=/p2", "c=/p3", "d=/p4", "e=/p5"])
    kw_lora = srv.build_engine_kwargs(ns_lora)
    assert kw_lora["enable_lora"] is True
    assert kw_lora["max_loras"] == 5


def test_build_prompt_payload_exact_token_ids_multimodal_and_validation() -> None:
    img = Image.new("RGB", (16, 16), (0, 128, 255))

    # Exact token IDs without images
    _, _, payload_no_img, used = srv.build_prompt_payload({"prompt_token_ids": [10, 20, 30]})
    assert used is True
    assert payload_no_img == {"prompt_token_ids": [10, 20, 30]}

    # Exact token IDs with image
    _, _, payload_img, used2 = srv.build_prompt_payload(
        {"prompt_token_ids": [10, 20, 30]},
        pil_images=[img],
    )
    assert used2 is True
    assert payload_img["prompt_token_ids"] == [10, 20, 30]
    assert payload_img["multi_modal_data"]["image"] is img

    # Text fallback when prompt_token_ids is empty
    _, norm, payload_txt, used3 = srv.build_prompt_payload(
        {"text": "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n", "prompt_token_ids": []},
        reasoning_effort="high",
        normalize=True,
    )
    assert used3 is False
    assert isinstance(payload_txt, str)
    assert norm.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
    assert norm.endswith("<think>")

    # Invalid inputs rejected cleanly
    with pytest.raises(ValueError, match="Missing 'text' or non-empty 'prompt_token_ids'"):
        srv.build_prompt_payload({})
    with pytest.raises(ValueError, match="must be a list of integers"):
        srv.build_prompt_payload({"prompt_token_ids": "1,2,3"})
    with pytest.raises(ValueError, match="must be an int"):
        srv.build_prompt_payload({"prompt_token_ids": [1, True, 3]})


# ---------------------------------------------------------------------------
# 3. Full FastAPI build_app Integration (LoRA Hot-Swap, Exact Token IDs, R3)
# ---------------------------------------------------------------------------

def test_serve_qwen4_app_lora_hotswap_exact_token_ids_and_r3_capture(tmp_path: Path) -> None:
    ad_sb = _make_adapter_dir(tmp_path, "shared_backbone", b"sb-weights")
    ad_moe = _make_adapter_dir(tmp_path, "all_linear_moe", b"moe-weights")
    active_file = tmp_path / "active-adapter.txt"
    capture_dir = tmp_path / "capture"

    fake_engine = FakeAsyncEngine(
        adapter_lp_offsets={"base": 0.0, "shared_backbone": -0.05, "all_linear_moe": -0.12},
        emit_routed_experts=True,
    )
    args = _make_server_args(
        capture_dir=str(capture_dir),
        enable_lora=True,
        lora_module=[f"shared_backbone={ad_sb}"],
        active_adapter_file=str(active_file),
        enable_return_routed_experts=True,
        mtp_tokens=0,
    )
    app = srv.build_app(args, engine=fake_engine)
    client = TestClient(app)

    # Initial /health and /v1/models default to 'base' while preserving served_name in data
    h0 = client.get("/health").json()
    assert h0["status"] == "ok"
    assert h0["enable_lora"] is True
    assert h0["enable_return_routed_experts"] is True
    assert h0["active_adapter"] == "base"
    assert h0["active_adapter_int_id"] is None
    assert set(h0["registered_adapters"]) == {"base", "shared_backbone"}

    m0 = client.get("/v1/models").json()
    assert m0["active_adapter"] == "base"
    assert m0["data"][0]["id"] == "qwen4-m1-stage7b"

    # 0s hot-swap via active-adapter.txt -> reflected immediately on /health & /v1/models & /generate
    active_file.write_text("shared_backbone\n", encoding="utf-8")
    h1 = client.get("/health").json()
    assert h1["active_adapter"] == "shared_backbone"
    assert h1["active_adapter_int_id"] == 1
    assert client.get("/v1/models").json()["active_adapter"] == "shared_backbone"

    img_b64 = _make_png_b64()
    gen_resp = client.post(
        "/generate",
        json={
            "text": "<|im_start|>user\nClick OK<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "image_data": [img_b64],
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 32},
        },
    )
    assert gen_resp.status_code == 200
    gen_data = gen_resp.json()
    assert "<|im_end|>" not in gen_data["text"]
    assert "</think>" in gen_data["text"] and "<tool_call>" in gen_data["text"]
    meta = gen_data["meta_info"]
    assert meta["adapter"] == "shared_backbone"
    assert meta["adapter_int_id"] == 1
    assert meta["has_routed_experts"] is True
    assert meta["routed_experts"]["shape"][1:] == [2, 4]
    assert Path(meta["routed_experts"]["path"]).is_file()
    assert fake_engine.calls[-1]["lora_request"]["lora_name"] == "shared_backbone"

    # Verify turn JSONL recorded adapter + routed_experts summary
    turns_files = list(capture_dir.glob("turns-*.jsonl"))
    assert len(turns_files) == 1
    rec = json.loads(turns_files[0].read_text(encoding="utf-8").splitlines()[0])
    assert rec["adapter"] == "shared_backbone"
    assert rec["adapter_int_id"] == 1
    assert rec["routed_experts"]["path"] == meta["routed_experts"]["path"]

    # /prompt_logprobs with exact prompt_token_ids + per-request 0s hot-swap to all_linear_moe
    exact_ids = [10, 11, 12, 501, 502, 248069, 248046]
    plp_resp = client.post(
        "/prompt_logprobs",
        json={
            "prompt_token_ids": exact_ids,
            "image_data": [img_b64],
            "adapter": f"all_linear_moe={ad_moe}",
            "prompt_logprobs": 1,
            "tail_tokens": 4,
        },
    )
    assert plp_resp.status_code == 200
    plp_data = plp_resp.json()
    assert plp_data["ok"] is True
    assert plp_data["used_prompt_token_ids"] is True
    assert plp_data["adapter"] == "all_linear_moe"
    assert plp_data["adapter_int_id"] == 2
    assert plp_data["tail_token_ids"] == [501, 502, 248069, 248046]
    assert all(pytest.approx(x, abs=1e-6) == -0.27 for x in plp_data["tail_logprobs"])
    assert plp_data["routed_experts"]["shape"] == [6, 2, 4]

    last_call = fake_engine.calls[-1]
    assert last_call["prompt_payload"]["prompt_token_ids"] == exact_ids
    assert "prompt" not in last_call["prompt_payload"]
    assert "image" in last_call["prompt_payload"]["multi_modal_data"]
    assert last_call["lora_request"]["lora_name"] == "all_linear_moe"

    # Non-LoRA server rejects non-base adapter request cleanly with HTTP 400
    app_no_lora = srv.build_app(_make_server_args(enable_lora=False), engine=FakeAsyncEngine())
    c_no_lora = TestClient(app_no_lora)
    bad = c_no_lora.post("/prompt_logprobs", json={"prompt_token_ids": [1, 2, 3], "adapter": "sft"})
    assert bad.status_code == 400


# ---------------------------------------------------------------------------
# 4. bench_qwen4_roofline.py Exact prompt_token_ids & Diagnostics Tests
# ---------------------------------------------------------------------------

def test_bench_roofline_exact_prompt_token_ids_and_tail_diagnostics() -> None:
    # Default 2-tuple backward compatibility
    tids, lps = bench.extract_sglang_tail_logprobs(
        [10, 11, 101, 102, 103, 248046],
        [None, -0.5, -1.2, -0.05, -2.4, -0.01],
        output_token_ids=[101, 102, 103, 248046],
    )
    assert tids == [101, 102, 103, 248046]
    assert lps == [-1.2, -0.05, -2.4, -0.01]

    # Exact diagnostics
    tids_d, lps_d, d_exact = bench.extract_sglang_tail_logprobs(
        [10, 11, 101, 102, 103, 248046],
        [None, -0.5, -1.2, -0.05, -2.4, -0.01],
        output_token_ids=[101, 102, 103, 248046],
        return_diagnostics=True,
    )
    assert tids_d == [101, 102, 103, 248046]
    assert d_exact["alignment_mode"] == "exact_suffix"
    assert d_exact["exact_suffix_matched"] is True
    assert d_exact["token_id_match_rate"] == 1.0

    # Shifted / spurious-space tail triggers diagnostic warning (never hides!)
    # True output_token_ids = [101, 102, 103, 104, 248059, 248046],
    # Re-tokenized tail injected spurious 220 before 248059, shifting earlier tokens by 1!
    _, _, d_shift = bench.extract_sglang_tail_logprobs(
        [10, 101, 102, 103, 104, 220, 248059, 248046],
        [-0.1, -0.2, -0.3, -0.4, -0.5, -25.0, -0.1, -0.0],
        output_token_ids=[101, 102, 103, 104, 248059, 248046],
        return_diagnostics=True,
    )
    assert d_shift["alignment_mode"] == "tail_fallback"
    assert d_shift["exact_suffix_matched"] is False
    assert d_shift["token_id_match_rate"] < 0.5
    assert d_shift["best_shift_offset"] == -1

    # collect_vllm_parity_logprobs sends exact prompt_token_ids when present, else falls back to text
    class _FakePool:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []

        async def post_json(self, url: str, payload: dict[str, Any], timeout_s: float = 240.0):
            self.requests.append({"url": url, "payload": payload})
            if "prompt_token_ids" in payload:
                ids = payload["prompt_token_ids"]
                return 200, {
                    "ok": True,
                    "prompt_tokens": len(ids),
                    "tail_token_ids": ids[-payload["tail_tokens"] :],
                    "tail_logprobs": [-0.1] * len(ids[-payload["tail_tokens"] :]),
                }
            # Fallback text request
            return 200, {
                "ok": True,
                "prompt_tokens": 5,
                "tail_token_ids": [10, 11, 201, 202, 248046],
                "tail_logprobs": [None, -0.1, -0.2, -0.3, -0.01],
            }

    pool = _FakePool()
    turns = [
        {
            "id": "turn-exact",
            "prompt_text": "prompt",
            "response_text": "resp",
            "prompt_token_ids": [1, 2, 3],
            "output_token_ids": [101, 102, 248046],
            "image_paths": ["img.png"],
        },
        {
            "id": "turn-fallback",
            "prompt_text": "prompt ",
            "response_text": "resp",
            "output_token_ids": [201, 202, 248046],
            "image_paths": ["img.png"],
        },
    ]
    res = asyncio.run(
        bench.collect_vllm_parity_logprobs(
            http_pool=pool,  # type: ignore[arg-type]
            replica_url="http://127.0.0.1:18400",
            served_name="qwen4-c1",
            parity_turns=turns,
            image_url_cache={"img.png": "data:image/png;base64,AAA"},
            server_mode="sglang",
        )
    )
    assert pool.requests[0]["payload"]["prompt_token_ids"] == [1, 2, 3, 101, 102, 248046]
    assert "text" not in pool.requests[0]["payload"]
    assert res["turn-exact"]["scoring_mode"] == "exact_prompt_token_ids"
    assert res["turn-exact"]["token_id_match_rate"] == 1.0
    assert res["turn-exact"]["token_ids"] == [101, 102, 248046]

    assert "text" in pool.requests[1]["payload"]
    assert "prompt_token_ids" not in pool.requests[1]["payload"]
    assert res["turn-fallback"]["scoring_mode"] == "text_retokenized_fallback"
    assert res["turn-fallback"]["token_id_match_rate"] == 1.0


# ---------------------------------------------------------------------------
# 5. diagnose_r5_drift_and_parity.py Offline Audit & Regime Classification Tests
# ---------------------------------------------------------------------------

def test_diagnose_r5_offline_audit_real_stage7a_and_synthetic_regimes(tmp_path: Path) -> None:
    real_results = REPO_ROOT / "output" / "qwen4-moe-eval64" / "r4-r5-20261206" / "roofline-results.json"
    if real_results.is_file():
        report = diag.analyze_r5_results(real_results)
        assert report["summary"]["root_cause_classification"] == "TOKENIZATION_SHIFT_ARTIFACT"
        assert report["summary"]["is_tokenization_shift_artifact"] is True
        assert report["summary"]["is_genuine_numerical_drift"] is False
        assert report["live_prefill_vs_decode"]["turns_compared"] == 16
        assert report["live_prefill_vs_decode"]["turns_below_95pct_match"] == 16
        assert report["live_prefill_vs_decode"]["token_id_match_rate"] < 0.05
        assert report["r5_logprobs_forensics"]["available"] is True
        assert report["r5_logprobs_forensics"]["cross_config_token_id_identical"] is True
        sp = report["r5_logprobs_forensics"]["spurious_space_before_special_tokens"]
        assert sp["turns_affected"] == 16
        assert sp["total_spurious_positions"] >= 16
        clean = report["r5_logprobs_forensics"]["clean_cross_config_parity_excluding_spurious_spaces"]
        assert clean["bf16_C1_vs_C3"]["mean_abs_diff"] < 0.05
        assert clean["bf16_C1_vs_C3"]["verdict"] == "PASS_TIGHT"
        md = diag.render_offline_audit_markdown(report)
        assert "TOKENIZATION_SHIFT_ARTIFACT" in md
        assert "Spurious Space (`220`)" in md

    # Synthetic genuine numerical/routing drift (token_id_match_rate == 1.0, mean |Δlogp| = 0.32) + R1 vs R2 split
    genuine_path = tmp_path / "genuine-drift.json"
    genuine_path.write_text(
        json.dumps({
            "r5": {
                "bf16_parity_config": "M1",
                "fp8_parity_config": "M2",
                "vllm_bf16_vs_fp8": {"turns_compared": 2, "token_id_match_rate": 1.0, "aggregate": {"num_tokens": 200, "mean_abs_diff": 0.06}},
                "vllm_bf16_prefill_vs_live_decode": {
                    "turns_compared": 2,
                    "token_id_match_rate": 1.0,
                    "aggregate": {
                        "num_tokens": 200,
                        "mean_abs_diff": 0.32,
                        "median_abs_diff": 0.15,
                        "p95_abs_diff": 0.90,
                        "max_abs_diff": 2.4,
                        "tis_clipped_high_frac": 0.08,
                        "verdict": "HIGH_DRIFT_REVIEW",
                    },
                    "per_turn": [
                        {"turn_id": "p-0", "arm": "r1_bf16_half_a", "num_tokens": 100, "token_id_match_rate": 1.0, "mean_abs_diff": 0.04, "max_abs_diff": 0.2, "tis_clipped_high_frac": 0.0},
                        {"turn_id": "p-1", "arm": "r2_bf16_mtp_half_b", "num_tokens": 100, "token_id_match_rate": 1.0, "mean_abs_diff": 0.60, "max_abs_diff": 2.4, "tis_clipped_high_frac": 0.16},
                    ],
                },
            }
        }),
        encoding="utf-8",
    )
    rep_gen = diag.analyze_r5_results(genuine_path)
    assert rep_gen["summary"]["root_cause_classification"] == "GENUINE_NUMERICAL_OR_ROUTING_DRIFT"
    assert rep_gen["summary"]["is_tokenization_shift_artifact"] is False
    assert rep_gen["summary"]["is_genuine_numerical_drift"] is True
    assert rep_gen["by_arm_breakdown"]["available"] is True
    assert rep_gen["by_arm_breakdown"]["groups"]["R1"]["weighted_mean_abs_diff"] == 0.04
    assert rep_gen["by_arm_breakdown"]["groups"]["R2"]["weighted_mean_abs_diff"] == 0.60

    # Synthetic clean PASS_TIGHT_OR_TIS_READY regime
    pass_path = tmp_path / "pass-tight.json"
    pass_path.write_text(
        json.dumps({
            "r5": {
                "bf16_parity_config": "M1",
                "vllm_bf16_prefill_vs_live_decode": {
                    "turns_compared": 2,
                    "token_id_match_rate": 1.0,
                    "aggregate": {
                        "num_tokens": 200,
                        "mean_abs_diff": 0.025,
                        "median_abs_diff": 0.001,
                        "p95_abs_diff": 0.09,
                        "max_abs_diff": 0.4,
                        "tis_clipped_high_frac": 0.005,
                        "verdict": "PASS_TIGHT",
                    },
                    "per_turn": [
                        {"turn_id": "p-0", "num_tokens": 100, "token_id_match_rate": 1.0, "mean_abs_diff": 0.02, "max_abs_diff": 0.3, "tis_clipped_high_frac": 0.0},
                        {"turn_id": "p-1", "num_tokens": 100, "token_id_match_rate": 1.0, "mean_abs_diff": 0.03, "max_abs_diff": 0.4, "tis_clipped_high_frac": 0.01},
                    ],
                },
            }
        }),
        encoding="utf-8",
    )
    rep_pass = diag.analyze_r5_results(pass_path)
    assert rep_pass["summary"]["root_cause_classification"] == "PASS_TIGHT_OR_TIS_READY"
    assert rep_pass["summary"]["is_tokenization_shift_artifact"] is False
    assert rep_pass["summary"]["is_genuine_numerical_drift"] is False


# ---------------------------------------------------------------------------
# 6. End-to-End Live Parity Gate (Gate 7B.1 + Gate 7B.2 LoRA Hot-Swap)
# ---------------------------------------------------------------------------

def test_live_parity_gate_7b1_and_7b2_lora_hotswap_end_to_end(tmp_path: Path) -> None:
    ad_sb = _make_adapter_dir(tmp_path, "shared_backbone", b"sb-weights")
    ad_moe = _make_adapter_dir(tmp_path, "all_linear_moe", b"moe-weights")
    png_path = tmp_path / "shot.png"
    Image.new("RGB", (64, 36), (10, 20, 30)).save(png_path, format="PNG")

    fixture_path = tmp_path / "parity-fixture.json"
    fixture_path.write_text(
        json.dumps({
            "turns": [
                {
                    "id": "parity-r1",
                    "arm": "r1_bf16_half_a",
                    "prompt_text": "prompt r1",
                    "response_text": "resp r1",
                    "image_paths": [str(png_path)],
                    "prompt_token_ids": [10, 11, 12],
                    "output_token_ids": [101, 102, 248069, 248046],
                    "output_logprobs": [-0.14, -0.16, -0.15, -0.14],
                },
                {
                    "id": "parity-r2",
                    "arm": "r2_bf16_mtp_half_b",
                    "prompt_text": "prompt r2",
                    "response_text": "resp r2",
                    "image_paths": [str(png_path)],
                    "prompt_token_ids": [20, 21, 22, 23],
                    "output_token_ids": [201, 202, 248058, 248059, 248046],
                    "output_logprobs": [-0.15, -0.15, -0.16, -0.14, -0.15],
                },
            ]
        }),
        encoding="utf-8",
    )

    fake_engine = FakeAsyncEngine(
        adapter_lp_offsets={"base": 0.0, "shared_backbone": -0.04, "all_linear_moe": -0.09},
        emit_routed_experts=True,
    )
    app = srv.build_app(
        _make_server_args(enable_lora=True, enable_return_routed_experts=True, mtp_tokens=0),
        engine=fake_engine,
    )

    async def _run_pass() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await diag.run_live_parity_gate(
                endpoint_url="http://testserver",
                parity_fixture_path=fixture_path,
                max_turns=16,
                max_mean_abs_diff=0.10,
                lora_adapters=diag.parse_lora_adapter_specs([
                    f"shared_backbone={ad_sb}",
                    f"all_linear_moe={ad_moe}",
                ]),
                check_routed_experts=True,
                http_client=client,
            )

    res = asyncio.run(_run_pass())
    assert res["overall_status"] == "PASS"
    g1 = res["gate_7b1_prefill_vs_live_decode"]["gate"]
    assert g1["passed"] is True
    assert g1["metrics"]["token_id_match_rate"] == 1.0
    assert g1["metrics"]["mean_abs_diff"] < 0.02
    assert set(res["gate_7b1_prefill_vs_live_decode"]["by_arm_breakdown"]["groups"].keys()) == {"R1", "R2"}
    assert res["routed_experts_r3_check"]["passed"] is True

    g2 = res["gate_7b2_lora_parity"]
    assert pytest.approx(
        g2["adapters"]["shared_backbone"]["vllm_adapter_vs_vllm_base"]["aggregate"]["mean_abs_diff"], abs=1e-5
    ) == 0.04
    assert pytest.approx(
        g2["adapters"]["all_linear_moe"]["vllm_adapter_vs_vllm_base"]["aggregate"]["mean_abs_diff"], abs=1e-5
    ) == 0.09
    assert g2["shared_backbone_vs_all_linear_moe"] is not None
    assert pytest.approx(
        g2["shared_backbone_vs_all_linear_moe"]["vllm_direct_diff"]["mean_abs_diff"], abs=1e-5
    ) == 0.05

    md = diag.render_live_parity_markdown(res)
    assert "Gate 7B.1" in md and "Gate 7B.2" in md and "**`PASS`**" in md

    # Verify Gate 7B.1 fails cleanly if drift exceeds threshold or token_id_match_rate < 1.0
    fail_eval = diag.evaluate_live_parity_gate(
        {
            "turns_compared": 2,
            "token_id_match_rate": 0.5,
            "aggregate": {"num_tokens": 20, "mean_abs_diff": 0.45, "tis_clipped_high_frac": 0.1},
        },
        max_mean_abs_diff=0.10,
    )
    assert fail_eval["passed"] is False
    assert fail_eval["status"] == "FAIL"
    assert len(fail_eval["reasons"]) == 3


def test_hydrate_prompt_token_ids_from_stage7a_source_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "turns-r1.jsonl"
    rows = [
        {"request_id": "req-1", "prompt_token_ids": [1, 2, 3, 4], "output_token_ids": [10, 11], "output_logprobs": [-0.1, -0.2]},
        {"request_id": "req-2", "prompt_token_ids": [5, 6, 7], "output_token_ids": [20, 21], "output_logprobs": [-0.3, -0.4]},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    fixture = tmp_path / "parity-fixture-16.json"
    fixture.write_text(
        json.dumps({
            "turns": [
                {
                    "id": "parity-000",
                    "request_id": "req-2",
                    "source_file": str(jsonl),
                    "source_line": 2,
                    "output_token_ids": [20, 21],
                    "output_logprobs": [-0.3, -0.4],
                }
            ]
        }),
        encoding="utf-8",
    )
    loaded = diag.load_parity_turns(fixture)
    assert len(loaded) == 1
    assert loaded[0]["prompt_token_ids"] == [5, 6, 7]

    # Direct directory loading also works
    loaded_dir = diag.load_parity_turns(tmp_path, max_turns=10)
    assert len(loaded_dir) == 2
    assert [t["prompt_token_ids"] for t in loaded_dir] == [[1, 2, 3, 4], [5, 6, 7]]

