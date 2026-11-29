#!/usr/bin/env python3
"""Least-inflight DP load balancer + live Step-0 Zero-Shot S-LoRA Semantic Router.

Supports both:
  1. Unrouted single-adapter arms (`active-adapter.txt` = `base`, `ep2`, `specialist_office`,
     `specialist_multiapp`, `general_matched_ctrl`) — 0-second switching across arms.
  2. Live Concurrent Multi-Adapter Routed S-LoRA (`active-adapter.txt` = `routed`):
     - Extracts the deterministic OSWorld task instruction from the first user turn
       (invariant across turns 0..29 even under `image_max=1`).
     - On Turn 0 (cache miss), issues a 1-shot classification call to the frozen
       `Qwen3.5-4B` base (`adapter="base"`, `enable_thinking=False`, `max_new_tokens=16`,
       `temperature=0.0`, 0 extra VRAM) with `(instruction + Turn-0 1920x1080 screenshot)`.
     - Maps `{"office" -> "specialist_office", "multi_apps" -> "specialist_multiapp",
       "general" -> "ep2"}`, caches the route per episode across all DP replicas,
       injects `"adapter": chosen_adapter` on every turn, and logs every routing decision
       to `routing-decisions.jsonl`.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import re
import time

try:
    from fastapi import FastAPI, HTTPException, Request, Response
    import httpx
except ImportError:  # Allow importing pure parsing helpers on hosts without FastAPI
    FastAPI = HTTPException = Request = Response = httpx = None  # type: ignore[assignment]

ROUTER_PROMPT_TEMPLATE = (
    "You are a desktop task router. Given the user's task instruction and the initial desktop screenshot, "
    "classify the task into EXACTLY ONE category:\n"
    "- office: The task is completed purely inside LibreOffice applications "
    "(LibreOffice Calc spreadsheets, LibreOffice Impress presentations/slides, or LibreOffice Writer documents).\n"
    "- multi_apps: The task requires coordinating across TWO OR MORE distinct applications "
    "(for example, browser + LibreOffice, email + document/spreadsheet, VS Code + browser/terminal, "
    "GIMP + LibreOffice, or transferring/combining data across different desktop apps).\n"
    "- general: The task is completed within a single non-LibreOffice application "
    "(such as Chrome browser only, VS Code only, GIMP only, VLC only, Thunderbird only, or OS/terminal/file manager only).\n\n"
    "Task instruction: {instruction}\n\n"
    "Respond with ONLY ONE label: office, multi_apps, or general."
)

ROUTE_TO_ADAPTER_DEFAULT = {
    "office": "specialist_office",
    "multi_apps": "specialist_multiapp",
    "general": "ep2",
}


def extract_task_instruction(prompt_text: str) -> str:
    """Extract the turn-invariant OSWorld task instruction from Qwen3.5 CUA-Lite prompt."""
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt_text, flags=re.DOTALL)
    block = m.group(1) if m else prompt_text
    block = re.sub(r"<\|vision_start\|>.*?<\|vision_end\|>", "", block, flags=re.DOTALL).strip()
    m2 = re.search(r"Instruction:\s*(.*?)(?:\n\nPrevious actions:|\Z)", block, flags=re.DOTALL)
    return m2.group(1).strip() if m2 else block


def parse_router_label(raw_text: str) -> str:
    txt = raw_text.strip().lower()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    first = re.split(r"[\s,.:;!?\n]+", txt)[0] if txt else ""
    if first in {"office", "multi_apps", "general"}:
        return first
    if "multi_apps" in txt or "multi-app" in txt or "multiapp" in txt or "multi app" in txt:
        return "multi_apps"
    if "office" in txt or "libreoffice" in txt:
        return "office"
    return "general"


def build_router_prompt(instruction: str, has_image: bool) -> str:
    """Build Qwen3.5 `enable_thinking=False` chat prompt for zero-shot Step-0 routing."""
    vision_prefix = "<|vision_start|><|image_pad|><|vision_end|>" if has_image else ""
    user_content = f"{vision_prefix}{ROUTER_PROMPT_TEMPLATE.format(instruction=instruction)}"
    # Matches Qwen3.5 chat_template.jinja with enable_thinking=False (<think>\n\n</think>\n\n)
    return (
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def build_router(
    backends: list[str],
    token: str,
    stats_log: Path,
    active_adapter_file: Path | None = None,
    routing_log: Path | None = None,
    route_to_adapter: dict[str, str] | None = None,
    router_adapter: str = "base",
):
    if FastAPI is None or httpx is None:
        raise RuntimeError("fastapi and httpx are required to run dp_router")

    inflight = [0] * len(backends)
    totals = [0] * len(backends)
    client_box: dict[str, httpx.AsyncClient] = {}
    route_map = dict(route_to_adapter or ROUTE_TO_ADAPTER_DEFAULT)

    # Episode-level Step-0 route cache: episode_key -> {route, adapter, raw_out, router_ms}
    route_cache: dict[str, dict] = {}
    key_locks: dict[str, asyncio.Lock] = {}
    cache_guard = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        client_box["client"] = httpx.AsyncClient(
            timeout=httpx.Timeout(300.0, connect=10.0),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=256),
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

    def current_mode() -> str:
        if active_adapter_file is None:
            return ""
        try:
            return active_adapter_file.read_text().strip()
        except OSError:
            return ""

    async def dispatch_to_replica(payload_bytes: bytes) -> tuple[int, httpx.Response, float]:
        idx = min(range(len(backends)), key=lambda i: (inflight[i], totals[i]))
        inflight[idx] += 1
        totals[idx] += 1
        t0 = time.monotonic()
        try:
            c = client_box["client"]
            r = await c.post(f"{backends[idx]}/generate", content=payload_bytes, headers=headers_out())
            return idx, r, time.monotonic() - t0
        finally:
            inflight[idx] -= 1

    async def resolve_step0_route(body: dict) -> dict:
        prompt_text = body.get("text", "")
        instruction = extract_task_instruction(prompt_text)
        ep_key = hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:16]

        cached = route_cache.get(ep_key)
        if cached is not None:
            return cached

        async with cache_guard:
            lock = key_locks.setdefault(ep_key, asyncio.Lock())

        async with lock:
            cached = route_cache.get(ep_key)
            if cached is not None:
                return cached

            raw_imgs = body.get("image_data") or []
            if isinstance(raw_imgs, str):
                raw_imgs = [raw_imgs]
            first_img = [raw_imgs[0]] if raw_imgs else []
            router_prompt = build_router_prompt(instruction, has_image=bool(first_img))
            router_req = {
                "text": router_prompt,
                "image_data": first_img,
                "adapter": router_adapter,
                "sampling_params": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_new_tokens": 16,
                },
            }
            _, r_resp, r_dt = await dispatch_to_replica(json.dumps(router_req).encode("utf-8"))
            if r_resp.status_code != 200:
                raw_out = f"HTTP_{r_resp.status_code}"
                pred_route = "general"
            else:
                raw_out = r_resp.json().get("text", "")
                pred_route = parse_router_label(raw_out)

            chosen_adapter = route_map.get(pred_route, route_map["general"])
            decision = {
                "ts": round(time.time(), 3),
                "episode_key": ep_key,
                "predicted_route": pred_route,
                "chosen_adapter": chosen_adapter,
                "router_adapter": router_adapter,
                "raw_out": raw_out.strip(),
                "router_ms": round(r_dt * 1000.0, 1),
                "instruction_preview": instruction[:200],
            }
            route_cache[ep_key] = decision
            if routing_log is not None:
                with routing_log.open("a", encoding="utf-8") as rf:
                    rf.write(json.dumps(decision) + "\n")
            return decision

    @app.get("/health")
    async def health():
        c = client_box["client"]
        res = []
        for url in backends:
            r = await c.get(f"{url}/health", timeout=5.0)
            res.append(r.json())
        return {
            "status": "ok",
            "mode": current_mode() or "passthrough",
            "replicas": len(backends),
            "inflight": inflight,
            "cached_routes": len(route_cache),
            "backends": res,
        }

    @app.get("/v1/models")
    async def models(req: Request):
        check_auth(req)
        mode = current_mode()
        c = client_box["client"]
        r = await c.get(f"{backends[0]}/v1/models", headers=headers_out(), timeout=5.0)
        if mode == "routed" and r.status_code == 200:
            payload = r.json()
            payload["active_adapter"] = "routed"
            payload["data"] = [
                {"id": "slora-routed", "object": "model", "active": True},
                *[d for d in payload.get("data", []) if not d.get("id", "").startswith("slora-")],
            ]
            return Response(content=json.dumps(payload), status_code=200, media_type="application/json")
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    @app.get("/stats")
    async def stats():
        c = client_box["client"]
        per_rep = []
        for url in backends:
            r = await c.get(f"{url}/stats", timeout=5.0)
            per_rep.append(r.json())
        return {
            "mode": current_mode() or "passthrough",
            "inflight": inflight,
            "totals": totals,
            "cached_routes": len(route_cache),
            "replicas": per_rep,
        }

    @app.post("/reset_route_cache")
    async def reset_route_cache(req: Request):
        check_auth(req)
        n = len(route_cache)
        route_cache.clear()
        return {"cleared": n}

    @app.post("/generate")
    async def generate(req: Request):
        check_auth(req)
        raw = await req.body()
        mode = current_mode()
        chosen_adapter = mode or "passthrough"

        if mode == "routed":
            body = json.loads(raw)
            if not body.get("adapter"):
                decision = await resolve_step0_route(body)
                chosen_adapter = decision["chosen_adapter"]
                body["adapter"] = chosen_adapter
                raw = json.dumps(body).encode("utf-8")
            else:
                chosen_adapter = body["adapter"]

        idx, r, dt = await dispatch_to_replica(raw)
        with stats_log.open("a", encoding="utf-8") as f:
            f.write(
                f"{time.time():.3f}\treplica={idx}\tadapter={chosen_adapter}"
                f"\tstatus={r.status_code}\tinflight={sum(inflight)}\tdt={dt:.3f}\n"
            )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18186)
    parser.add_argument("--backends", required=True, help="Comma-separated backend URLs")
    parser.add_argument("--token-file", default="")
    parser.add_argument("--stats-log", required=True)
    parser.add_argument("--active-adapter-file", default="")
    parser.add_argument("--routing-log", default="")
    parser.add_argument("--router-adapter", default="base")
    args = parser.parse_args()

    token = Path(args.token_file).read_text().strip() if args.token_file else ""
    backends = [b.strip().rstrip("/") for b in args.backends.split(",") if b.strip()]
    active_file = Path(args.active_adapter_file) if args.active_adapter_file else None
    routing_log = Path(args.routing_log) if args.routing_log else None
    app = build_router(
        backends,
        token,
        Path(args.stats_log),
        active_adapter_file=active_file,
        routing_log=routing_log,
        router_adapter=args.router_adapter,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
