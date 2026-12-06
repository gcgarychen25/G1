#!/usr/bin/env python3
"""Stage 6 Multi-Tenant S-LoRA Load Balancer + Live 10-App Turn-0 Multimodal Router.

Co-serves ALL THREE evaluation arms concurrently over ONE shared `Qwen3.5-4B` base (`vLLM --enable-lora`)
hosting 4 `safe8 r=64` LoRA adapters (`ep2`, `lo_rl_step_12`, `mopd_step_8`, `router10`):

  - `/arm1_ep2/*`       -> Unrouted Stage 1 Generalist LoRA SFT (`adapter="ep2"`)
  - `/arm2_lo_s12/*`    -> Unrouted Stage 3B Single RL LoRA Champion (`adapter="lo_rl_step_12"`)
  - `/arm3_slora/*`     -> Live 3-Expert S-LoRA System:
                             Turn 0 calls `adapter="router10"` (`enable_thinking=False, max_tokens=16, T=0.0`)
                             on `(Turn-0 1920x1080 screenshot + task instruction)`, maps the predicted
                             10-way domain to `{ep2, lo_rl_step_12, mopd_step_8}`, caches the decision for
                             Turns `0..T` of that episode, and pins both Turn-0 router + expert requests
                             to the SAME GPU replica so vLLM reuses its ViT image-embedding & KV caches.
  - `/baseline_1lora/*` -> Controlled single-adapter (`lo_rl_step_12` only) reference endpoint for
                             measuring pure `k=1` vs `k=4` continuous-batching kernel overhead.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.nersc.train_stage6_router10_lora import (
    DOMAIN_TO_EXPERT,
    build_router10_prompt_str,
    extract_clean_instruction,
    parse_router10_label,
)
import re

try:
    from fastapi import FastAPI, HTTPException, Request, Response
    import httpx
except ImportError:  # pragma: no cover - allow unit-testing pure routing helpers locally
    FastAPI = HTTPException = Request = Response = httpx = None  # type: ignore[assignment]


ARM_STATIC_ADAPTER = {
    "arm1_ep2": "ep2",
    "arm2_lo_s12": "lo_rl_step_12",
    "baseline_1lora": "lo_rl_step_12",
}

VALID_ARMS = ("arm1_ep2", "arm2_lo_s12", "arm3_slora", "baseline_1lora")


def extract_task_instruction(prompt_text: str) -> str:
    """Extract the turn-invariant OSWorld task instruction from Qwen3.5 CUA-Lite prompt."""
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt_text, flags=re.DOTALL)
    block = m.group(1) if m else prompt_text
    return extract_clean_instruction(block)


def compute_episode_key(wave_tag: str, arm: str, instruction: str) -> str:
    raw = f"{wave_tag}|{arm}|{instruction.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def preferred_replica_for_key(ep_key: str, n_backends: int) -> int:
    if n_backends <= 1:
        return 0
    return int(ep_key[:8], 16) % n_backends


def choose_replica_with_affinity(preferred_idx: int, inflight: list[int], totals: list[int], max_slack: int = 6) -> int:
    """Pin episode turns to `preferred_idx` (ViT + KV prefix cache reuse) unless imbalanced > `max_slack`."""
    if len(inflight) <= 1:
        return 0
    min_inf = min(inflight)
    if inflight[preferred_idx] - min_inf <= max_slack:
        return preferred_idx
    return min(range(len(inflight)), key=lambda i: (inflight[i], totals[i]))


def build_stage6_router_app(
    backends: list[str],
    token: str,
    requests_log: Path,
    routing_log: Path,
    wave_tag_file: Path | None = None,
    router_adapter: str = "router10",
    domain_to_expert: dict[str, str] | None = None,
):
    if FastAPI is None or httpx is None:
        raise RuntimeError("fastapi and httpx are required to run dp_router_stage6")

    expert_map = dict(domain_to_expert or DOMAIN_TO_EXPERT)
    inflight = [0] * len(backends)
    totals = [0] * len(backends)
    client_box: dict[str, httpx.AsyncClient] = {}

    # Keyed by `ep_key` (`sha256(wave_tag|arm3_slora|instruction)[:16]`)
    route_cache: dict[str, dict[str, Any]] = {}
    key_locks: dict[str, asyncio.Lock] = {}
    cache_guard = asyncio.Lock()
    file_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        client_box["client"] = httpx.AsyncClient(
            timeout=httpx.Timeout(420.0, connect=15.0),
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=512),
        )
        try:
            yield
        finally:
            await client_box["client"].aclose()

    app = FastAPI(lifespan=lifespan)

    def check_auth(req: Request) -> None:
        if not token:
            return
        if req.headers.get("authorization", "") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    def headers_out() -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if token:
            h["Authorization"] = f"Bearer {token}"
        return h

    def current_wave_tag() -> str:
        if wave_tag_file is None:
            return "default"
        try:
            return wave_tag_file.read_text(encoding="utf-8").strip() or "default"
        except OSError:
            return "default"

    async def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        async with file_lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line)

    async def dispatch_to_replica(preferred_idx: int, payload_bytes: bytes) -> tuple[int, httpx.Response, float]:
        idx = choose_replica_with_affinity(preferred_idx, inflight, totals, max_slack=6)
        inflight[idx] += 1
        totals[idx] += 1
        t0 = time.monotonic()
        try:
            c = client_box["client"]
            r = await c.post(f"{backends[idx]}/generate", content=payload_bytes, headers=headers_out())
            return idx, r, time.monotonic() - t0
        finally:
            inflight[idx] -= 1

    async def resolve_arm3_route(body: dict[str, Any], wtag: str, instruction: str, ep_key: str) -> tuple[dict[str, Any], bool]:
        """Return `(routing_decision, was_turn0_miss)` for `arm3_slora`."""
        cached = route_cache.get(ep_key)
        if cached is not None:
            return cached, False

        async with cache_guard:
            lk = key_locks.setdefault(ep_key, asyncio.Lock())

        async with lk:
            cached = route_cache.get(ep_key)
            if cached is not None:
                return cached, False

            pref_idx = preferred_replica_for_key(ep_key, len(backends))
            raw_imgs = body.get("image_data") or []
            if isinstance(raw_imgs, str):
                raw_imgs = [raw_imgs]
            first_img = [raw_imgs[0]] if raw_imgs else []
            router_prompt = build_router10_prompt_str(instruction, has_image=bool(first_img))
            router_req = {
                "text": router_prompt,
                "image_data": first_img,
                "adapter": router_adapter,
                "arm": "arm3_slora",
                "wave_tag": wtag,
                "is_router_call": True,
                "sampling_params": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_new_tokens": 16,
                },
            }
            used_idx, r_resp, r_dt = await dispatch_to_replica(pref_idx, json.dumps(router_req).encode("utf-8"))
            r_ttft_ms = 0.0
            if r_resp.status_code != 200:
                raw_out = f"HTTP_{r_resp.status_code}"
                pred_domain = "multi_apps"
            else:
                rj = r_resp.json()
                raw_out = str(rj.get("text") or "")
                pred_domain = parse_router10_label(raw_out)
                r_ttft_ms = float((rj.get("meta_info") or {}).get("ttft_ms") or 0.0)

            chosen_adapter = expert_map.get(pred_domain, "lo_rl_step_12")
            decision = {
                "ts": round(time.time(), 3),
                "wave_tag": wtag,
                "episode_key": ep_key,
                "instruction_sha16": hashlib.sha256(instruction.strip().encode("utf-8")).hexdigest()[:16],
                "replica_idx": used_idx,
                "predicted_domain": pred_domain,
                "chosen_adapter": chosen_adapter,
                "router_adapter": router_adapter,
                "raw_out": raw_out.strip(),
                "router_e2e_ms": round(r_dt * 1000.0, 2),
                "router_ttft_ms": r_ttft_ms,
                "instruction": instruction,
            }
            route_cache[ep_key] = decision
            await append_jsonl(routing_log, decision)
            return decision, True

    @app.get("/health")
    async def health():
        c = client_box["client"]
        res = []
        for url in backends:
            r = await c.get(f"{url}/health", timeout=5.0)
            res.append(r.json())
        return {
            "status": "ok",
            "wave_tag": current_wave_tag(),
            "replicas": len(backends),
            "inflight": inflight,
            "totals": totals,
            "cached_routes": len(route_cache),
            "backends": res,
        }

    @app.get("/stats")
    async def stats():
        c = client_box["client"]
        per_rep = []
        for url in backends:
            r = await c.get(f"{url}/stats", timeout=5.0)
            per_rep.append(r.json())
        return {
            "wave_tag": current_wave_tag(),
            "inflight": inflight,
            "totals": totals,
            "cached_routes": len(route_cache),
            "replicas": per_rep,
        }

    @app.get("/v1/models")
    async def root_models(req: Request):
        check_auth(req)
        c = client_box["client"]
        r = await c.get(f"{backends[0]}/v1/models", headers=headers_out(), timeout=5.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    @app.get("/{arm}/v1/models")
    async def arm_models(arm: str, req: Request):
        check_auth(req)
        if arm not in VALID_ARMS:
            raise HTTPException(status_code=404, detail=f"Unknown arm {arm}")
        c = client_box["client"]
        r = await c.get(f"{backends[0]}/v1/models", headers=headers_out(), timeout=5.0)
        model_id = f"slora-{arm}"
        data = [{"id": model_id, "object": "model", "active": True}]
        if r.status_code == 200:
            data.extend(r.json().get("data", []))
        return {"object": "list", "arm": arm, "active_adapter": model_id, "data": data}

    @app.get("/{arm}/health")
    async def arm_health(arm: str):
        if arm not in VALID_ARMS:
            raise HTTPException(status_code=404, detail=f"Unknown arm {arm}")
        return await health()

    @app.post("/{arm}/generate")
    async def arm_generate(arm: str, req: Request):
        check_auth(req)
        if arm not in VALID_ARMS:
            raise HTTPException(status_code=404, detail=f"Unknown arm {arm}")

        raw_bytes = await req.body()
        body = json.loads(raw_bytes)
        wtag = str(req.headers.get("x-g1-wave-tag") or body.get("wave_tag") or current_wave_tag())
        prompt_text = str(body.get("text") or "")
        instruction = extract_task_instruction(prompt_text)
        ep_key = compute_episode_key(wtag, arm, instruction)

        router_e2e_ms = 0.0
        was_turn0_routed = False
        pred_domain = ""

        if arm == "arm3_slora":
            decision, was_turn0_routed = await resolve_arm3_route(body, wtag, instruction, ep_key)
            chosen_adapter = decision["chosen_adapter"]
            pref_idx = int(decision["replica_idx"])
            pred_domain = str(decision["predicted_domain"])
            if was_turn0_routed:
                router_e2e_ms = float(decision["router_e2e_ms"])
        else:
            chosen_adapter = ARM_STATIC_ADAPTER[arm]
            pref_idx = preferred_replica_for_key(ep_key, len(backends))

        body["adapter"] = chosen_adapter
        body["arm"] = arm
        body["wave_tag"] = wtag
        body["is_router_call"] = False

        used_idx, resp, dt = await dispatch_to_replica(pref_idx, json.dumps(body).encode("utf-8"))
        meta: dict[str, Any] = {}
        if resp.status_code == 200:
            try:
                meta = resp.json().get("meta_info") or {}
            except Exception:
                meta = {}

        log_rec = {
            "ts": round(time.time(), 3),
            "wave_tag": wtag,
            "arm": arm,
            "episode_key": ep_key,
            "instruction_sha16": hashlib.sha256(instruction.strip().encode("utf-8")).hexdigest()[:16],
            "was_turn0_routed": was_turn0_routed,
            "predicted_domain": pred_domain,
            "adapter": chosen_adapter,
            "preferred_replica": pref_idx,
            "used_replica": used_idx,
            "sticky_hit": used_idx == pref_idx,
            "status": resp.status_code,
            "expert_e2e_ms": round(dt * 1000.0, 2),
            "router_e2e_ms": router_e2e_ms,
            "total_turn_ms": round(dt * 1000.0 + router_e2e_ms, 2),
            "ttft_ms": meta.get("ttft_ms"),
            "tpot_ms": meta.get("tpot_ms"),
            "decode_tok_per_s": meta.get("decode_tok_per_s"),
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": meta.get("completion_tokens"),
            "peak_inflight_reqs": meta.get("peak_inflight_reqs"),
            "peak_distinct_adapters": meta.get("peak_distinct_adapters"),
        }
        await append_jsonl(requests_log, log_rec)
        return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")

    return app


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18186)
    p.add_argument("--backend", action="append", required=True)
    p.add_argument("--token-file", required=True)
    p.add_argument("--requests-log", required=True)
    p.add_argument("--routing-log", required=True)
    p.add_argument("--wave-tag-file", default="")
    p.add_argument("--router-adapter", default="router10")
    args = p.parse_args()

    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    req_log = Path(args.requests_log)
    rt_log = Path(args.routing_log)
    req_log.parent.mkdir(parents=True, exist_ok=True)
    rt_log.parent.mkdir(parents=True, exist_ok=True)

    app = build_stage6_router_app(
        backends=args.backend,
        token=token,
        requests_log=req_log,
        routing_log=rt_log,
        wave_tag_file=Path(args.wave_tag_file) if args.wave_tag_file else None,
        router_adapter=args.router_adapter,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
