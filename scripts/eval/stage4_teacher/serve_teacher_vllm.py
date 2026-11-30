#!/usr/bin/env python3
"""Stage 4 Teacher vLLM 0.34.0 server (SGLang /generate compatible) with full trace capture
and a /prompt_logprobs white-box OPD readiness probe.

Supports both:
  - Dense teachers (e.g., Qwen/Qwen3.8-27B, TP=1 in DP=4 behind dp_router.py)
  - MoE teachers (e.g., Qwen/Qwen3.8-Flash-Next-FP8, TP=4 + EP=4 + Marlin + CPU Engram offload)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover
    FastAPI = Any  # type: ignore[misc, assignment]
    HTTPException = Exception  # type: ignore[misc, assignment]
    Request = Any  # type: ignore[misc, assignment]
    JSONResponse = Any  # type: ignore[misc, assignment]

STOP_TOKEN_IDS = [248046, 248044]  # <|im_end|>, <|endoftext|>


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_image_bytes(item: str) -> bytes:
    s = item.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def extract_token_logprobs(token_ids: list[int], raw_logprobs: Any) -> list[float]:
    if not token_ids or not raw_logprobs:
        return []
    if len(raw_logprobs) != len(token_ids):
        return []
    out: list[float] = []
    for tid, step_lp in zip(token_ids, raw_logprobs):
        if step_lp is None:
            return []
        if isinstance(step_lp, (int, float)):
            out.append(float(step_lp))
            continue
        entry = step_lp.get(tid)
        if entry is None:
            entry = step_lp.get(str(tid))
        if entry is None:
            return []
        out.append(float(getattr(entry, "logprob", entry)))
    return out


class TeacherTurnRecorder:
    """Append-only JSONL turn recorder + content-addressed PNG store on $PSCRATCH."""

    def __init__(self, capture_dir: Path, replica_tag: str = "gpu0") -> None:
        self.capture_dir = capture_dir
        self.images_dir = capture_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.turns_path = capture_dir / f"turns-{replica_tag}.jsonl"
        self._lock = threading.Lock()
        self._seen_images: set[str] = set()

    def store_images(self, raw_image_bytes: list[bytes]) -> list[str]:
        shas: list[str] = []
        for raw in raw_image_bytes:
            h = sha256_bytes(raw)
            shas.append(h)
            if h in self._seen_images:
                continue
            dst = self.images_dir / f"{h}.png"
            if not dst.exists():
                tmp = self.images_dir / f".{h}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
                tmp.write_bytes(raw)
                os.replace(tmp, dst)
            self._seen_images.add(h)
        return shas

    def record_turn(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with self.turns_path.open("a", encoding="utf-8") as f:
                f.write(line)


def build_engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": args.dtype,
        "tensor_parallel_size": int(args.tp),
        "max_model_len": int(args.max_model_len),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "max_num_seqs": int(args.max_num_seqs),
        "enable_prefix_caching": bool(args.enable_prefix_caching),
        "enforce_eager": bool(args.enforce_eager),
        "disable_log_stats": False,
        "limit_mm_per_prompt": {"image": int(args.limit_mm_image), "video": 0},
    }
    if args.max_num_batched_tokens > 0:
        kwargs["max_num_batched_tokens"] = int(args.max_num_batched_tokens)
    if args.enable_expert_parallel:
        kwargs["enable_expert_parallel"] = True
    if args.moe_backend and args.moe_backend != "auto":
        kwargs["moe_backend"] = args.moe_backend
    if args.disable_custom_all_reduce:
        kwargs["disable_custom_all_reduce"] = True
    if args.engram_cpu_offload:
        from vllm.config.engram import EngramConfig

        kwargs["engram_config"] = EngramConfig(cpu_offload=True)
    return kwargs


def build_app(args: argparse.Namespace):
    from PIL import Image
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    token = Path(args.token_file).read_text(encoding="utf-8").strip() if args.token_file else ""
    recorder: TeacherTurnRecorder | None = None
    if args.capture_dir:
        tag = f"{args.served_name}-gpu{os.environ.get('CUDA_VISIBLE_DEVICES', 'all').replace(',', '_')}-p{args.port}"
        recorder = TeacherTurnRecorder(Path(args.capture_dir), replica_tag=tag)

    engine_args = AsyncEngineArgs(**build_engine_kwargs(args))
    engine = AsyncLLM.from_engine_args(engine_args)

    app = FastAPI()
    inflight = {"count": 0, "total_reqs": 0, "total_prompt_tok": 0, "total_gen_tok": 0, "recorded_turns": 0}

    def check_auth(req: Request) -> None:
        if not token:
            return
        if req.headers.get("authorization", "") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "served_name": args.served_name,
            "model": args.model,
            "tp": args.tp,
            "inflight": inflight["count"],
        }

    @app.get("/v1/models")
    async def models(req: Request):
        check_auth(req)
        return {
            "object": "list",
            "active_adapter": args.served_name,
            "data": [{"id": args.served_name, "object": "model", "active": True}],
        }

    @app.get("/stats")
    async def stats():
        return {
            **inflight,
            "served_name": args.served_name,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        }

    async def _prep_prompt(body: dict[str, Any]) -> tuple[str, list[bytes], Any]:
        prompt_text = body.get("text")
        if not isinstance(prompt_text, str):
            raise HTTPException(status_code=400, detail="Missing 'text' field")
        raw_imgs = body.get("image_data") or []
        if isinstance(raw_imgs, str):
            raw_imgs = [raw_imgs]
        raw_img_bytes: list[bytes] = []
        pil_images = []
        if raw_imgs:
            raw_img_bytes = await asyncio.gather(*[asyncio.to_thread(decode_image_bytes, x) for x in raw_imgs])
            pil_images = await asyncio.gather(
                *[asyncio.to_thread(lambda b: Image.open(io.BytesIO(b)).convert("RGB"), b) for b in raw_img_bytes]
            )
        if pil_images:
            payload: Any = {
                "prompt": prompt_text,
                "multi_modal_data": {"image": pil_images if len(pil_images) > 1 else pil_images[0]},
            }
        else:
            payload = prompt_text
        return prompt_text, raw_img_bytes, payload

    @app.post("/generate")
    async def generate(req: Request):
        check_auth(req)
        body = await req.json()
        prompt_text, raw_img_bytes, prompt_payload = await _prep_prompt(body)

        sp_in = body.get("sampling_params") or {}
        temperature = float(sp_in.get("temperature", 0.0))
        top_p = float(sp_in.get("top_p", 1.0)) if temperature > 0.0 else 1.0
        max_tokens = int(sp_in.get("max_new_tokens", sp_in.get("max_tokens", 2048)))
        seed = sp_in.get("sampling_seed", sp_in.get("seed"))
        stop_strs = sp_in.get("stop")
        want_logprobs = bool(args.capture_logprobs or body.get("return_logprob"))

        sp = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop_strs,
            stop_token_ids=STOP_TOKEN_IDS,
            skip_special_tokens=True,
            seed=int(seed) if seed is not None else None,
            logprobs=1 if want_logprobs else None,
        )

        request_id = f"req-{uuid.uuid4().hex}"
        t0 = time.monotonic()
        inflight["count"] += 1
        try:
            final_out = None
            async for out in engine.generate(prompt_payload, sp, request_id=request_id):
                final_out = out
        finally:
            inflight["count"] -= 1

        if final_out is None or not final_out.outputs:
            raise HTTPException(status_code=500, detail="Empty generation output")

        comp = final_out.outputs[0]
        fr_raw = (comp.finish_reason or "stop").lower()
        fr_type = "length" if "length" in fr_raw else "stop"
        prompt_token_ids = list(final_out.prompt_token_ids or [])
        output_token_ids = list(comp.token_ids or [])
        output_logprobs = extract_token_logprobs(output_token_ids, comp.logprobs) if want_logprobs else []
        latency_s = round(time.monotonic() - t0, 3)

        inflight["total_reqs"] += 1
        inflight["total_prompt_tok"] += len(prompt_token_ids)
        inflight["total_gen_tok"] += len(output_token_ids)

        if recorder is not None:
            image_shas = await asyncio.to_thread(recorder.store_images, raw_img_bytes) if raw_img_bytes else []
            turn_rec = {
                "ts": time.time(),
                "served_name": args.served_name,
                "request_id": request_id,
                "temperature": temperature,
                "top_p": top_p,
                "sampling_seed": int(seed) if seed is not None else None,
                "finish_reason": fr_type,
                "latency_s": latency_s,
                "prompt_sha256": sha256_text(prompt_text),
                "response_sha256": sha256_text(comp.text),
                "image_sha256s": image_shas,
                "prompt_text": prompt_text,
                "response_text": comp.text,
                "prompt_token_ids": prompt_token_ids,
                "output_token_ids": output_token_ids,
                "output_logprobs": output_logprobs,
            }
            await asyncio.to_thread(recorder.record_turn, turn_rec)
            inflight["recorded_turns"] += 1

        meta_info: dict[str, Any] = {
            "request_id": request_id,
            "finish_reason": {"type": fr_type},
            "prompt_tokens": len(prompt_token_ids),
            "completion_tokens": len(output_token_ids),
            "served_name": args.served_name,
            "latency_s": latency_s,
            "has_logprobs": bool(output_logprobs),
        }
        return JSONResponse({"text": comp.text, "meta_info": meta_info})

    @app.post("/prompt_logprobs")
    async def prompt_logprobs(req: Request):
        """White-box OPD teacher-scoring probe: single prefill pass returning top-K prompt logprobs."""
        check_auth(req)
        body = await req.json()
        _, _, prompt_payload = await _prep_prompt(body)
        k = int(body.get("prompt_logprobs", 20))
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            prompt_logprobs=k,
            skip_special_tokens=True,
        )
        request_id = f"plp-{uuid.uuid4().hex}"
        t0 = time.monotonic()
        final_out = None
        async for out in engine.generate(prompt_payload, sp, request_id=request_id):
            final_out = out
        dt = round(time.monotonic() - t0, 3)
        if final_out is None:
            raise HTTPException(status_code=500, detail="Empty prompt_logprobs output")
        p_ids = list(final_out.prompt_token_ids or [])
        plps = final_out.prompt_logprobs or []
        non_none = [x for x in plps if x is not None]
        sample_k = len(non_none[-1]) if non_none else 0
        return JSONResponse({
            "ok": bool(non_none),
            "served_name": args.served_name,
            "prompt_tokens": len(p_ids),
            "scored_positions": len(non_none),
            "requested_k": k,
            "returned_k_last_pos": sample_k,
            "latency_s": dt,
            "prefill_tok_per_s": round(len(p_ids) / max(dt, 1e-3), 1),
        })

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Stage 4 Teacher vLLM 0.34.0 SGLang-compat server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-num-batched-tokens", type=int, default=0)
    parser.add_argument("--limit-mm-image", type=int, default=1)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--moe-backend", default="auto")
    parser.add_argument("--engram-cpu-offload", action="store_true")
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--token-file", default="")
    parser.add_argument("--capture-dir", default="")
    parser.add_argument("--capture-logprobs", action="store_true")
    args = parser.parse_args()

    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
