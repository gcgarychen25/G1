#!/usr/bin/env python3
"""Stage 3 Online RL vLLM 0.34.0 S-LoRA server with:
  1. Dynamic 0-second LoRA hot-swapping via active-adapter.txt ("name" or "name=/path/to/adapter").
  2. Exact serving token-ID + logprob capture (logprobs=1) for Truncated Importance Sampling (TIS).
  3. Content-addressed PNG deduplication on Perlmutter $PSCRATCH (zero image transfer back from GCP).

Cleanly separates pure-Python registry/recorder helpers so unit tests run locally without vLLM/GPU.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass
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
except ImportError:  # pragma: no cover - local unit-test environments without fastapi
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
    """Extract exact sampled-token float logprobs across vLLM V1 Logprob objects or dicts."""
    if not token_ids:
        return []
    if not raw_logprobs:
        return []
    if len(raw_logprobs) != len(token_ids):
        raise ValueError(f"logprobs length mismatch: {len(raw_logprobs)} != {len(token_ids)}")

    out: list[float] = []
    for tid, step_lp in zip(token_ids, raw_logprobs):
        if step_lp is None:
            raise ValueError(f"Missing logprob dict for token_id={tid}")
        if isinstance(step_lp, (int, float)):
            out.append(float(step_lp))
            continue
        entry = step_lp.get(tid)
        if entry is None:
            entry = step_lp.get(str(tid))
        if entry is None:
            raise KeyError(f"Sampled token_id={tid} absent from step logprobs keys={list(step_lp.keys())[:5]}")
        lp_val = getattr(entry, "logprob", entry)
        out.append(float(lp_val))
    return out


@dataclass(frozen=True)
class ResolvedAdapter:
    name: str
    path: str | None
    lora_int_id: int | None
    lora_request: Any | None  # vllm.lora.request.LoRARequest | None


class DynamicAdapterRegistry:
    """Thread-safe LoRA adapter registry supporting static names and live 0s hot-swap directives.

    Directive formats supported in ``active_adapter_file`` or request ``adapter`` field:
      - ``base``                         -> frozen base model (lora_request=None)
      - ``ep2``                          -> pre-registered adapter
      - ``rl_step_1=/abs/path/adapter``  -> dynamically loads / hot-swaps a new safe8 LoRA
                                            (allocates a fresh monotonic lora_int_id whenever
                                            the path or safetensors mtime changes)
    """

    def __init__(
        self,
        initial_specs: list[str],
        active_file: Path,
        *,
        lora_request_factory: Any = None,
    ) -> None:
        self._active_file = active_file
        self._factory = lora_request_factory
        self._lock = threading.Lock()
        self._next_id = 1
        self._by_name: dict[str, ResolvedAdapter] = {
            "base": ResolvedAdapter(name="base", path=None, lora_int_id=None, lora_request=None),
        }
        self._mtime_by_name: dict[str, int] = {}

        for spec in initial_specs:
            if "=" not in spec:
                raise ValueError(f"Expected --lora-module name=path, got {spec!r}")
            name, path_str = spec.split("=", 1)
            self._register_locked(name.strip(), path_str.strip())

    def _validate_adapter_dir(self, path_str: str) -> tuple[str, int]:
        p = Path(path_str).expanduser().resolve()
        weights = p / "adapter_model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing adapter_model.safetensors in {p}")
        return str(p), weights.stat().st_mtime_ns

    def _register_locked(self, name: str, path_str: str) -> ResolvedAdapter:
        if not name or name == "base":
            raise ValueError(f"Invalid adapter name {name!r}")
        resolved_path, mtime_ns = self._validate_adapter_dir(path_str)
        existing = self._by_name.get(name)
        if existing is not None and existing.path == resolved_path and self._mtime_by_name.get(name) == mtime_ns:
            return existing

        int_id = self._next_id
        self._next_id += 1
        req = self._factory(name, int_id, resolved_path) if self._factory is not None else {
            "lora_name": name,
            "lora_int_id": int_id,
            "lora_path": resolved_path,
        }
        entry = ResolvedAdapter(name=name, path=resolved_path, lora_int_id=int_id, lora_request=req)
        self._by_name[name] = entry
        self._mtime_by_name[name] = mtime_ns
        return entry

    def resolve(self, explicit: str | None = None) -> ResolvedAdapter:
        directive = (explicit or "").strip()
        if not directive:
            try:
                directive = self._active_file.read_text(encoding="utf-8").strip()
            except OSError:
                directive = "base"
        if not directive:
            directive = "base"

        with self._lock:
            if "=" in directive:
                name, path_str = directive.split("=", 1)
                return self._register_locked(name.strip(), path_str.strip())
            if directive not in self._by_name:
                raise KeyError(
                    f"Unknown adapter {directive!r}; registered={sorted(self._by_name)}. "
                    "Pass 'name=/path/to/adapter' for live hot-swap."
                )
            return self._by_name[directive]

    def list_names(self) -> list[str]:
        with self._lock:
            return sorted(self._by_name)


class RLTurnRecorder:
    """Append-only JSONL turn recorder + lightweight S-LoRA telemetry + dedup PNG store."""

    def __init__(self, capture_dir: Path, replica_tag: str = "gpu0") -> None:
        self.capture_dir = capture_dir
        self.images_dir = capture_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.turns_path = capture_dir / f"turns-{replica_tag}.jsonl"
        self.telemetry_path = capture_dir / f"slora-telemetry-{replica_tag}.jsonl"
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

    def record_turn(self, record: dict[str, Any], telemetry: dict[str, Any] | None = None) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        tline = (json.dumps(telemetry, ensure_ascii=False) + "\n") if telemetry is not None else ""
        with self._lock:
            with self.turns_path.open("a", encoding="utf-8") as f:
                f.write(line)
            if tline:
                with self.telemetry_path.open("a", encoding="utf-8") as tf:
                    tf.write(tline)


def build_app(args: argparse.Namespace):
    from PIL import Image
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.lora.request import LoRARequest
    from vllm.v1.engine.async_llm import AsyncLLM

    registry = DynamicAdapterRegistry(
        args.lora_module,
        Path(args.active_adapter_file),
        lora_request_factory=LoRARequest,
    )
    token = Path(args.token_file).read_text(encoding="utf-8").strip() if args.token_file else ""
    wave_tag_file = Path(args.wave_tag_file) if args.wave_tag_file else None
    recorder: RLTurnRecorder | None = None
    if args.capture_dir:
        tag = f"gpu{os.environ.get('CUDA_VISIBLE_DEVICES', '0').replace(',', '_')}-p{args.port}"
        recorder = RLTurnRecorder(Path(args.capture_dir), replica_tag=tag)

    def current_wave_tag() -> str:
        if wave_tag_file is None:
            return ""
        try:
            return wave_tag_file.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        enable_lora=True,
        max_loras=max(args.max_loras, len(registry.list_names())),
        max_lora_rank=args.max_lora_rank,
        enable_prefix_caching=True,
        enforce_eager=False,
        disable_log_stats=False,
    )
    engine = AsyncLLM.from_engine_args(engine_args)

    app = FastAPI()
    inflight = {"count": 0, "total_reqs": 0, "total_prompt_tok": 0, "total_gen_tok": 0, "recorded_turns": 0}
    inflight_by_adapter: dict[str, int] = {}

    def check_auth(req: Request) -> None:
        if not token:
            return
        if req.headers.get("authorization", "") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    def resolve_or_400(explicit: str | None = None) -> ResolvedAdapter:
        try:
            return registry.resolve(explicit)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/health")
    async def health():
        ad = resolve_or_400()
        return {
            "status": "ok",
            "active_adapter": ad.name,
            "active_adapter_path": ad.path,
            "active_adapter_int_id": ad.lora_int_id,
            "inflight": inflight["count"],
        }

    @app.get("/v1/models")
    async def models(req: Request):
        check_auth(req)
        ad = resolve_or_400()
        data = [{
            "id": f"slora-{ad.name}",
            "object": "model",
            "active": True,
            "adapter_path": ad.path,
            "adapter_int_id": ad.lora_int_id,
        }]
        for k in registry.list_names():
            data.append({"id": k, "object": "model", "active": k == ad.name})
        return {"object": "list", "active_adapter": ad.name, "active_adapter_path": ad.path, "data": data}

    @app.get("/stats")
    async def stats():
        ad = resolve_or_400()
        active_ad_map = {k: v for k, v in inflight_by_adapter.items() if v > 0}
        return {
            **inflight,
            "inflight_by_adapter": active_ad_map,
            "distinct_inflight_adapters": len(active_ad_map),
            "registered_adapters": registry.list_names(),
            "active_adapter": ad.name,
            "active_adapter_int_id": ad.lora_int_id,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
        }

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
        raw_img_bytes: list[bytes] = []
        pil_images = []
        if raw_imgs:
            raw_img_bytes = await asyncio.gather(*[asyncio.to_thread(decode_image_bytes, x) for x in raw_imgs])
            pil_images = await asyncio.gather(
                *[asyncio.to_thread(lambda b: Image.open(io.BytesIO(b)).convert("RGB"), b) for b in raw_img_bytes]
            )

        sp_in = body.get("sampling_params") or {}
        temperature = float(sp_in.get("temperature", 0.0))
        top_p = float(sp_in.get("top_p", 1.0)) if temperature > 0.0 else 1.0
        max_tokens = int(sp_in.get("max_new_tokens", sp_in.get("max_tokens", 2048)))
        seed = sp_in.get("sampling_seed", sp_in.get("seed"))
        stop_strs = sp_in.get("stop")
        want_logprobs = bool(args.capture_logprobs or body.get("return_logprob") or recorder is not None)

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

        ad = resolve_or_400(body.get("adapter"))
        if pil_images:
            prompt_payload: Any = {
                "prompt": prompt_text,
                "multi_modal_data": {"image": pil_images if len(pil_images) > 1 else pil_images[0]},
            }
        else:
            prompt_payload = prompt_text

        request_id = f"req-{uuid.uuid4().hex}"
        arm_tag = str(body.get("arm") or "")
        is_router_call = bool(body.get("is_router_call", False))
        t0 = time.monotonic()
        t_first: float | None = None
        inflight["count"] += 1
        inflight_by_adapter[ad.name] = inflight_by_adapter.get(ad.name, 0) + 1
        peak_inflight_reqs = inflight["count"]
        peak_distinct_adapters = sum(1 for v in inflight_by_adapter.values() if v > 0)
        co_adapters_set: set[str] = {k for k, v in inflight_by_adapter.items() if v > 0}
        try:
            final_out = None
            async for out in engine.generate(
                prompt_payload,
                sp,
                request_id=request_id,
                lora_request=ad.lora_request,
            ):
                if t_first is None and out.outputs and len(out.outputs[0].token_ids) >= 1:
                    t_first = time.monotonic()
                if inflight["count"] > peak_inflight_reqs:
                    peak_inflight_reqs = inflight["count"]
                cur_k = sum(1 for v in inflight_by_adapter.values() if v > 0)
                if cur_k > peak_distinct_adapters:
                    peak_distinct_adapters = cur_k
                for k_ad, v_cnt in inflight_by_adapter.items():
                    if v_cnt > 0:
                        co_adapters_set.add(k_ad)
                final_out = out
        finally:
            inflight["count"] -= 1
            inflight_by_adapter[ad.name] = max(0, inflight_by_adapter.get(ad.name, 1) - 1)

        if final_out is None or not final_out.outputs:
            raise HTTPException(status_code=500, detail="Empty generation output")

        t_end = time.monotonic()
        comp = final_out.outputs[0]
        fr_raw = (comp.finish_reason or "stop").lower()
        fr_type = "length" if "length" in fr_raw else "stop"
        prompt_token_ids = list(final_out.prompt_token_ids or [])
        output_token_ids = list(comp.token_ids or [])
        output_logprobs = extract_token_logprobs(output_token_ids, comp.logprobs) if want_logprobs else []
        latency_s = round(t_end - t0, 4)
        ttft_ms = round(((t_first if t_first is not None else t_end) - t0) * 1000.0, 2)
        n_out = len(output_token_ids)
        if n_out >= 2 and t_first is not None and t_end > t_first:
            tpot_ms = round(((t_end - t_first) * 1000.0) / (n_out - 1), 2)
            decode_tok_per_s = round((n_out - 1) / (t_end - t_first), 2)
        else:
            tpot_ms = 0.0
            decode_tok_per_s = 0.0

        inflight["total_reqs"] += 1
        inflight["total_prompt_tok"] += len(prompt_token_ids)
        inflight["total_gen_tok"] += n_out

        wtag = str(body.get("wave_tag") or current_wave_tag())
        co_adapters_sorted = sorted(co_adapters_set)
        telemetry_rec = {
            "ts": round(time.time(), 3),
            "wave_tag": wtag,
            "arm": arm_tag,
            "is_router_call": is_router_call,
            "request_id": request_id,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "adapter": ad.name,
            "adapter_int_id": ad.lora_int_id,
            "has_image": bool(raw_img_bytes),
            "n_images": len(raw_img_bytes),
            "prompt_tokens": len(prompt_token_ids),
            "completion_tokens": n_out,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "decode_tok_per_s": decode_tok_per_s,
            "latency_s": latency_s,
            "peak_inflight_reqs": peak_inflight_reqs,
            "peak_distinct_adapters": peak_distinct_adapters,
            "co_executing_adapters": co_adapters_sorted,
            "finish_reason": fr_type,
        }

        if recorder is not None:
            image_shas = await asyncio.to_thread(recorder.store_images, raw_img_bytes) if raw_img_bytes else []
            turn_rec = {
                "ts": telemetry_rec["ts"],
                "wave_tag": wtag,
                "arm": arm_tag,
                "is_router_call": is_router_call,
                "request_id": request_id,
                "adapter": ad.name,
                "adapter_path": ad.path,
                "adapter_int_id": ad.lora_int_id,
                "temperature": temperature,
                "top_p": top_p,
                "sampling_seed": int(seed) if seed is not None else None,
                "finish_reason": fr_type,
                "latency_s": latency_s,
                "ttft_ms": ttft_ms,
                "tpot_ms": tpot_ms,
                "decode_tok_per_s": decode_tok_per_s,
                "peak_inflight_reqs": peak_inflight_reqs,
                "peak_distinct_adapters": peak_distinct_adapters,
                "co_executing_adapters": co_adapters_sorted,
                "prompt_sha256": sha256_text(prompt_text),
                "response_sha256": sha256_text(comp.text),
                "image_sha256s": image_shas,
                "prompt_text": prompt_text,
                "response_text": comp.text,
                "prompt_token_ids": prompt_token_ids,
                "output_token_ids": output_token_ids,
                "output_logprobs": output_logprobs,
            }
            await asyncio.to_thread(recorder.record_turn, turn_rec, telemetry_rec)
            inflight["recorded_turns"] += 1

        meta_info: dict[str, Any] = {
            "request_id": request_id,
            "finish_reason": {"type": fr_type},
            "prompt_tokens": len(prompt_token_ids),
            "completion_tokens": n_out,
            "adapter": ad.name,
            "adapter_int_id": ad.lora_int_id,
            "latency_s": latency_s,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "decode_tok_per_s": decode_tok_per_s,
            "peak_inflight_reqs": peak_inflight_reqs,
            "peak_distinct_adapters": peak_distinct_adapters,
            "has_logprobs": bool(output_logprobs),
        }
        if body.get("return_logprob"):
            meta_info["output_token_logprobs"] = [
                [lp, tid] for lp, tid in zip(output_logprobs, output_token_ids)
            ]

        return JSONResponse({"text": comp.text, "meta_info": meta_info})

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Stage 3 Online RL vLLM 0.34.0 S-LoRA server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-lora-rank", type=int, default=64)
    parser.add_argument("--max-loras", type=int, default=8)
    parser.add_argument("--lora-module", action="append", default=[])
    parser.add_argument("--active-adapter-file", required=True)
    parser.add_argument("--wave-tag-file", default="", help="Optional file naming the active RL wave/arm")
    parser.add_argument("--token-file", default="")
    parser.add_argument("--capture-dir", default="", help="Perlmutter dir to save exact RL turns, logprobs & dedup PNGs")
    parser.add_argument("--capture-logprobs", action="store_true", help="Always request logprobs=1 from vLLM")
    args = parser.parse_args()

    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
