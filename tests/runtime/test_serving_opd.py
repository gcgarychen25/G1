"""Tests for SGLangClient OPD extensions (lora_path, return_logprob, output_ids, adapter APIs)."""
import asyncio
import json

from PIL import Image

from g1.runtime.serving import SGLangClient


def test_sglang_client_forwards_opd_decoding_lora_and_extracts_logprobs(tmp_path, monkeypatch):
    seen = []

    def fake_request(self, route, data=None):
        seen.append((route, data))
        if route == "/load_lora_adapter":
            return {"status": "ok", "lora_name": data["lora_name"]}
        if route == "/unload_lora_adapter":
            return {"status": "ok"}
        return {
            "text": "<think>ok</think>\n<tool_call>...</tool_call>",
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 120,
                "completion_tokens": 3,
                "output_token_logprobs": [
                    [-0.1, 101, "<think>"],
                    [-0.25, 202, "ok"],
                    [-0.05, 303, "</think>"],
                ],
            },
        }

    monkeypatch.setattr(SGLangClient, "_request", fake_request)
    cfg = {
        "url": "http://127.0.0.1:30000",
        "request_timeout_seconds": 30,
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "max_new_tokens": 2048,
        "return_logprob": True,
    }
    client = SGLangClient(cfg, tmp_path, seed=42)
    res_load = asyncio.run(client.load_lora_adapter("chrome_v1", "/work/adapters/v1"))
    assert res_load["status"] == "ok"

    img = Image.new("RGB", (16, 16), color=(10, 20, 30))
    out = asyncio.run(client(prompt="hello", images=[img], lora_path="chrome_v1"))
    assert out["output_ids"] == [101, 202, 303]
    assert out["behavior_logprobs"] == [-0.1, -0.25, -0.05]
    assert out["finish_reason"] == "stop"
    assert client.turn_records[0]["gen_wall_seconds"] > 0

    res_unload = asyncio.run(client.unload_lora_adapter("chrome_v1"))
    assert res_unload["status"] == "ok"

    gen_route, gen_payload = seen[1]
    assert gen_route == "/generate"
    assert gen_payload["lora_path"] == "chrome_v1"
    assert gen_payload["return_logprob"] is True
    assert gen_payload["sampling_params"]["top_p"] == 0.95
    assert gen_payload["sampling_params"]["top_k"] == 20
    assert gen_payload["sampling_params"]["presence_penalty"] == 0.0
    saved_req = json.loads((tmp_path / "requests/0000/request.json").read_text())
    assert saved_req["lora_path"] == "chrome_v1"
    assert saved_req["return_logprob"] is True
