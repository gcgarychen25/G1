#!/usr/bin/env python3
"""Least-inflight asyncio load balancer across N Perlmutter vLLM S-LoRA replicas."""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException, Request, Response
import httpx
import uvicorn


def build_router(backends: list[str], token: str, stats_log: Path) -> FastAPI:
    inflight = [0] * len(backends)
    totals = [0] * len(backends)
    client_box: dict[str, httpx.AsyncClient] = {}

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

    @app.get("/health")
    async def health():
        c = client_box["client"]
        res = []
        for url in backends:
            r = await c.get(f"{url}/health", timeout=5.0)
            res.append(r.json())
        return {"status": "ok", "replicas": len(backends), "inflight": inflight, "backends": res}

    @app.get("/v1/models")
    async def models(req: Request):
        check_auth(req)
        c = client_box["client"]
        r = await c.get(f"{backends[0]}/v1/models", headers=headers_out(), timeout=5.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    @app.get("/stats")
    async def stats():
        c = client_box["client"]
        per_rep = []
        for url in backends:
            r = await c.get(f"{url}/stats", timeout=5.0)
            per_rep.append(r.json())
        return {"inflight": inflight, "totals": totals, "replicas": per_rep}

    @app.post("/generate")
    async def generate(req: Request):
        check_auth(req)
        raw = await req.body()
        # Pick replica with fewest inflight requests (tie-break by lowest total)
        idx = min(range(len(backends)), key=lambda i: (inflight[i], totals[i]))
        inflight[idx] += 1
        totals[idx] += 1
        t0 = time.monotonic()
        try:
            c = client_box["client"]
            r = await c.post(f"{backends[idx]}/generate", content=raw, headers=headers_out())
            dt = time.monotonic() - t0
            with stats_log.open("a") as f:
                f.write(f"{time.time():.3f}\treplica={idx}\tstatus={r.status_code}\tinflight={sum(inflight)}\tdt={dt:.3f}\n")
            return Response(content=r.content, status_code=r.status_code, media_type="application/json")
        finally:
            inflight[idx] -= 1

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18186)
    parser.add_argument("--backends", required=True, help="Comma-separated backend URLs")
    parser.add_argument("--token-file", default="")
    parser.add_argument("--stats-log", required=True)
    args = parser.parse_args()

    token = Path(args.token_file).read_text().strip() if args.token_file else ""
    backends = [b.strip().rstrip("/") for b in args.backends.split(",") if b.strip()]
    app = build_router(backends, token, Path(args.stats_log))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
