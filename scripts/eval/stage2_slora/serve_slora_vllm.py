#!/usr/bin/env python3
"""Single-GPU vLLM 0.34.0 S-LoRA server exposing CUA-Lite's exact /generate endpoint.

Loads Qwen3.5-4B once with --enable-lora and serves base + multiple rank-64 LoRA
adapters concurrently with zero restart between evaluation arms.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image
import uvicorn
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.lora.request import LoRARequest
from vllm.v1.engine.async_llm import AsyncLLM

STOP_TOKEN_IDS = [248046, 248044]  # <|im_end|>, <|endoftext|>


def decode_image(item: str) -> Image.Image:
    s = item.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    raw = base64.b64decode(s)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def build_app(args: argparse.Namespace) -> FastAPI:
    adapters: dict[str, LoRARequest | None] = {"base": None}
    for idx, spec in enumerate(args.lora_module, start=1):
        name, path = spec.split("=", 1)
        p = Path(path)
        if not (p / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"Missing adapter_model.safetensors in {p}")
        adapters[name] = LoRARequest(name, idx, str(p))

    active_file = Path(args.active_adapter_file)
    token = Path(args.token_file).read_text().strip() if args.token_file else ""

    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        enable_lora=True,
        max_loras=max(4, len(adapters)),
        max_lora_rank=args.max_lora_rank,
        enforce_eager=False,
        disable_log_stats=False,
    )
    engine = AsyncLLM.from_engine_args(engine_args)

    app = FastAPI()
    inflight = {"count": 0, "total_reqs": 0, "total_prompt_tok": 0, "total_gen_tok": 0}

    def check_auth(req: Request) -> None:
        if not token:
            return
        auth = req.headers.get("authorization", "")
        if auth != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    def resolve_adapter(explicit: str | None = None) -> tuple[str, LoRARequest | None]:
        name = explicit
        if not name:
            try:
                name = active_file.read_text().strip()
            except OSError:
                name = "base"
        if not name:
            name = "base"
        if name == "routed" and not explicit:
            return "routed", None
        if name not in adapters:
            raise HTTPException(status_code=400, detail=f"Unknown adapter '{name}', available: {sorted(adapters)}")
        return name, adapters[name]

    @app.get("/health")
    async def health():
        name, _ = resolve_adapter()
        return {"status": "ok", "active_adapter": name, "inflight": inflight["count"]}

    @app.get("/v1/models")
    async def models(req: Request):
        check_auth(req)
        active_name, _ = resolve_adapter()
        data = [{"id": f"slora-{active_name}", "object": "model", "active": True}]
        for k in sorted(adapters):
            data.append({"id": k, "object": "model", "active": k == active_name})
        return {"object": "list", "active_adapter": active_name, "data": data}

    @app.get("/stats")
    async def stats():
        active_name, _ = resolve_adapter()
        return {**inflight, "active_adapter": active_name, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?")}

    @app.post("/generate")
    async def generate(req: Request):
        check_auth(req)
        body = await req.json()
        prompt_text = body.get("text")
        if not isinstance(prompt_text, str):
            raise HTTPException(status_code=400, detail="Missing 'text' field")

        raw_imgs = body.get("image_data") or []
        if isinstance(raw_imgs, str):
            raw_imgs = [raw_imgs]
        pil_images = []
        if raw_imgs:
            pil_images = await asyncio.gather(*[asyncio.to_thread(decode_image, x) for x in raw_imgs])

        sp_in = body.get("sampling_params") or {}
        temperature = float(sp_in.get("temperature", 0.0))
        top_p = float(sp_in.get("top_p", 1.0)) if temperature > 0.0 else 1.0
        max_tokens = int(sp_in.get("max_new_tokens", sp_in.get("max_tokens", 2048)))
        seed = sp_in.get("sampling_seed", sp_in.get("seed"))
        stop_strs = sp_in.get("stop")

        sp = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop_strs,
            stop_token_ids=STOP_TOKEN_IDS,
            skip_special_tokens=True,
            seed=int(seed) if seed is not None else None,
        )

        adapter_name, lora_req = resolve_adapter(body.get("adapter"))
        if pil_images:
            prompt_payload = {
                "prompt": prompt_text,
                "multi_modal_data": {"image": pil_images if len(pil_images) > 1 else pil_images[0]},
            }
        else:
            prompt_payload = prompt_text

        request_id = f"req-{uuid.uuid4().hex}"
        t0 = time.monotonic()
        inflight["count"] += 1
        try:
            final_out = None
            async for out in engine.generate(
                prompt_payload,
                sp,
                request_id=request_id,
                lora_request=lora_req,
            ):
                final_out = out
        finally:
            inflight["count"] -= 1

        if final_out is None or not final_out.outputs:
            raise HTTPException(status_code=500, detail="Empty generation output")

        comp = final_out.outputs[0]
        fr_raw = (comp.finish_reason or "stop").lower()
        fr_type = "length" if "length" in fr_raw else "stop"
        ptok = len(final_out.prompt_token_ids or [])
        gtok = len(comp.token_ids or [])
        inflight["total_reqs"] += 1
        inflight["total_prompt_tok"] += ptok
        inflight["total_gen_tok"] += gtok

        return JSONResponse(
            {
                "text": comp.text,
                "meta_info": {
                    "finish_reason": {"type": fr_type},
                    "prompt_tokens": ptok,
                    "completion_tokens": gtok,
                    "adapter": adapter_name,
                    "latency_s": round(time.monotonic() - t0, 3),
                },
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-lora-rank", type=int, default=64)
    parser.add_argument("--lora-module", action="append", default=[])
    parser.add_argument("--active-adapter-file", required=True)
    parser.add_argument("--token-file", default="")
    args = parser.parse_args()

    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
