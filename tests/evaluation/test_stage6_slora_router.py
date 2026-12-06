"""Unit tests for Stage 6 Multi-Tenant S-LoRA Router, 10-App Parser, and Telemetry Recorder."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts/eval/stage3_rl"))
sys.path.insert(0, str(REPO_ROOT / "scripts/eval/stage5_eval328"))

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from serve_rl_vllm import RLTurnRecorder
from dp_router_stage6 import (
    build_stage6_router_app,
    choose_replica_with_affinity,
    compute_episode_key,
    extract_task_instruction,
)
from scripts.nersc.train_stage6_router10_lora import (
    DOMAIN_TO_EXPERT,
    build_router10_prompt_str,
    parse_router10_label,
)


def test_parse_router10_and_expert_map():
    assert parse_router10_label("libreoffice_writer") == "libreoffice_writer"
    assert DOMAIN_TO_EXPERT["libreoffice_writer"] == "mopd_step_8"
    assert parse_router10_label("<think>\n</think>\nlibreoffice_calc.") == "libreoffice_calc"
    assert DOMAIN_TO_EXPERT["libreoffice_calc"] == "ep2"
    assert DOMAIN_TO_EXPERT["chrome"] == "ep2"
    assert DOMAIN_TO_EXPERT["gimp"] == "ep2"
    assert parse_router10_label("multi_apps") == "multi_apps"
    assert DOMAIN_TO_EXPERT["multi_apps"] == "lo_rl_step_12"
    assert DOMAIN_TO_EXPERT["libreoffice_impress"] == "lo_rl_step_12"
    assert DOMAIN_TO_EXPERT["vs_code"] == "lo_rl_step_12"


def test_extract_instruction_and_affinity():
    p = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "Instruction: Create a pivot table in Calc.\n\nPrevious actions:\nstep 1<|im_end|>"
    )
    assert extract_task_instruction(p) == "Create a pivot table in Calc."
    assert compute_episode_key("p1", "arm3_slora", "A") != compute_episode_key("p2", "arm3_slora", "A")
    # Sticky replica kept within slack<=6, switches when overloaded >6
    assert choose_replica_with_affinity(1, [0, 5], [10, 10], max_slack=6) == 1
    assert choose_replica_with_affinity(1, [0, 8], [10, 10], max_slack=6) == 0


def test_turn_recorder_writes_both_turn_and_telemetry(tmp_path: Path):
    rec = RLTurnRecorder(tmp_path, replica_tag="gpu0")
    rec.record_turn(
        {"request_id": "r1", "adapter": "ep2", "ttft_ms": 112.5, "tpot_ms": 14.2},
        {"request_id": "r1", "adapter": "ep2", "ttft_ms": 112.5, "tpot_ms": 14.2, "peak_distinct_adapters": 3},
    )
    turns = [json.loads(x) for x in (tmp_path / "turns-gpu0.jsonl").read_text().splitlines()]
    tel = [json.loads(x) for x in (tmp_path / "slora-telemetry-gpu0.jsonl").read_text().splitlines()]
    assert len(turns) == 1 and len(tel) == 1
    assert tel[0]["peak_distinct_adapters"] == 3


def test_stage6_router_end_to_end_sticky_turn0_routing(tmp_path: Path, monkeypatch):
    import httpx

    calls: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        if url.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "ep2"}, {"id": "lo_rl_step_12"}, {"id": "mopd_step_8"}, {"id": "router10"}]})
        body = json.loads(request.content.decode("utf-8"))
        calls.append((url, body))
        if body.get("is_router_call"):
            return httpx.Response(200, json={
                "text": "libreoffice_writer",
                "meta_info": {"adapter": "router10", "ttft_ms": 95.0, "tpot_ms": 8.0, "prompt_tokens": 900, "completion_tokens": 3},
            })
        return httpx.Response(200, json={
            "text": "<think>ok</think><tool_call>Done</tool_call>",
            "meta_info": {
                "adapter": body["adapter"],
                "ttft_ms": 140.0,
                "tpot_ms": 13.5,
                "decode_tok_per_s": 74.1,
                "prompt_tokens": 1100,
                "completion_tokens": 25,
                "peak_inflight_reqs": 8,
                "peak_distinct_adapters": 3,
            },
        })

    mock_transport = httpx.MockTransport(handler)
    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: orig_async_client(transport=mock_transport))

    req_log = tmp_path / "dp-requests.jsonl"
    rt_log = tmp_path / "routing-decisions.jsonl"
    wfile = tmp_path / "wave.txt"
    wfile.write_text("pass1_seed42\n")

    app = build_stage6_router_app(
        backends=["http://rep0:18190", "http://rep1:18191"],
        token="secret",
        requests_log=req_log,
        routing_log=rt_log,
        wave_tag_file=wfile,
    )
    auth = {"Authorization": "Bearer secret"}
    prompt = "<|im_start|>user\nInstruction: Format Writer document headings.\n\nPrevious actions:\nNone<|im_end|>"

    with TestClient(app) as client:
        # Arm 1 -> ep2
        r1 = client.post("/arm1_ep2/generate", json={"text": prompt, "image_data": ["aW1n"]}, headers=auth)
        assert r1.status_code == 200 and r1.json()["meta_info"]["adapter"] == "ep2"

        # Arm 2 -> lo_rl_step_12
        r2 = client.post("/arm2_lo_s12/generate", json={"text": prompt, "image_data": ["aW1n"]}, headers=auth)
        assert r2.status_code == 200 and r2.json()["meta_info"]["adapter"] == "lo_rl_step_12"

        # Arm 3 Turn 0 -> calls router10 ONCE, then mopd_step_8 on SAME replica!
        n_before = len(calls)
        r3_t0 = client.post("/arm3_slora/generate", json={"text": prompt, "image_data": ["aW1n"]}, headers=auth)
        assert r3_t0.status_code == 200 and r3_t0.json()["meta_info"]["adapter"] == "mopd_step_8"
        assert len(calls) == n_before + 2
        assert calls[-2][1]["adapter"] == "router10" and calls[-2][1]["is_router_call"] is True
        assert calls[-1][1]["adapter"] == "mopd_step_8" and calls[-1][1]["is_router_call"] is False
        # Sticky replica check: router call and expert call hit the EXACT SAME GPU replica!
        assert calls[-2][0] == calls[-1][0]

        # Arm 3 Turn 1 -> hits episode route cache -> 0 extra router calls!
        r3_t1 = client.post("/arm3_slora/generate", json={"text": prompt, "image_data": ["aW1n2"]}, headers=auth)
        assert r3_t1.status_code == 200 and r3_t1.json()["meta_info"]["adapter"] == "mopd_step_8"
        assert len(calls) == n_before + 3

        # Pass 2 (`pass2_seed43`) -> fresh live routing decision for new pass!
        wfile.write_text("pass2_seed43\n")
        r3_p2 = client.post("/arm3_slora/generate", json={"text": prompt, "image_data": ["aW1n"]}, headers=auth)
        assert r3_p2.status_code == 200 and len(calls) == n_before + 5

    rt_rows = [json.loads(l) for l in rt_log.read_text().splitlines()]
    assert len(rt_rows) == 2
    assert rt_rows[0]["predicted_domain"] == "libreoffice_writer"
    assert rt_rows[0]["chosen_adapter"] == "mopd_step_8"


def test_build_stage6_slice_parquets_and_report(tmp_path: Path):
    import pyarrow.parquet as pq
    from run_eval328_concurrent_3arm import build_stage6_slice_parquets
    from analyze_stage6_slora import generate_stage6_report

    splits_json = REPO_ROOT / "configs/eval/osworld-stage3-splits.json"
    out_splits = tmp_path / "splits"
    manifest = build_stage6_slice_parquets(splits_json, out_splits, n_slices=6)
    assert manifest["total_tasks"] == 328
    assert manifest["slice_counts"] == [55, 55, 55, 55, 54, 54]

    all_keys = set()
    for fname in manifest["slice_files"]:
        tbl = pq.read_table(out_splits / fname).to_pydict()
        for m in tbl["metadata"]:
            assert m["env_key"].startswith("lite.osworld@osworld_")
            assert m["split"] == "eval"
            all_keys.add(m["env_key"])
    assert len(all_keys) == 328

    rep = generate_stage6_report(tmp_path, seeds=[42, 43, 44], splits_json=splits_json, out_file=tmp_path / "summary.json")
    assert rep["schema_version"] == 1
    assert (tmp_path / "summary.json").is_file()

