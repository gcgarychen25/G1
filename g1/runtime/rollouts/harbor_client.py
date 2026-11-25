"""Multi-URL HTTPS client for GCP Harbor OSWorld warm-worker pools."""
from __future__ import annotations

import asyncio
import base64
import itertools
import os
from pathlib import Path
from typing import Any

import requests


class HarborPoolError(RuntimeError):
    """Raised on Harbor pool transport or protocol failures."""


class HarborSessionHandle:
    """One active remote OSWorld desktop session bound to a specific pool URL."""

    def __init__(self, client: "HarborPoolClient", base_url: str, init_payload: dict[str, Any]):
        self.client = client
        self.base_url = base_url
        self.session_id: str = init_payload["session_id"]
        self.container_id: str = init_payload.get("container_id", "")
        self.application: str = init_payload["application"]
        self.task_id: str = init_payload["task_id"]
        self.instruction: str = init_payload["instruction"]
        self.initial_screenshot_bytes: bytes = base64.b64decode(init_payload["screenshot_b64"])
        self.initial_screenshot_sha256: str = init_payload["screenshot_sha256"]
        self.wait_standby_seconds: float = float(init_payload.get("wait_standby_seconds", 0.0))
        self.reset_seconds: float = float(init_payload.get("reset_seconds", 0.0))
        self.closed = False

    async def step(self, commands: list[str], pause: float = 0.5) -> dict[str, Any]:
        if self.closed:
            raise HarborPoolError("Cannot step a closed Harbor session")
        data = await self.client._request_async(
            "POST",
            self.base_url,
            f"/sessions/{self.session_id}/step",
            {"commands": commands, "pause": pause},
            timeout=150.0,
        )
        data["screenshot_bytes_raw"] = base64.b64decode(data["screenshot_b64"])
        return data

    async def verify_and_close(self) -> dict[str, Any]:
        if self.closed:
            raise HarborPoolError("Session already closed")
        self.closed = True
        return await self.client._request_async(
            "POST",
            self.base_url,
            f"/sessions/{self.session_id}/verify",
            {},
            timeout=240.0,
        )

    async def abort(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            await self.client._request_async(
                "DELETE", self.base_url, f"/sessions/{self.session_id}", None, timeout=30.0
            )
        except Exception:
            pass


class HarborPoolClient:
    """Round-robin multi-URL client supporting 1..N GCP Harbor pool VMs."""

    def __init__(
        self,
        pool_urls: list[str],
        auth_token: str | None = None,
        auth_token_env: str = "G1_POOL_AUTH_TOKEN",
        ca_cert_path: str | Path | None = None,
        session_factory=None,
    ):
        if not pool_urls:
            raise ValueError("At least one Harbor pool URL is required")
        self.pool_urls = [u.rstrip("/") for u in pool_urls]
        self._rr = itertools.cycle(self.pool_urls)
        self.auth_token = auth_token or os.environ.get(auth_token_env, "")
        if not self.auth_token:
            raise HarborPoolError(f"Missing Harbor pool auth token ({auth_token_env})")
        self.verify: str | bool = str(ca_cert_path) if ca_cert_path else True
        self._session = session_factory() if session_factory else requests.Session()
        self._headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "Content-Type": "application/json",
            "Connection": "close",
        }

    def _request_sync(
        self,
        method: str,
        base_url: str,
        route: str,
        payload: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        url = base_url + route
        try:
            resp = self._session.request(
                method,
                url,
                json=payload,
                headers=self._headers,
                timeout=timeout,
                verify=self.verify,
            )
        except requests.RequestException as exc:
            raise HarborPoolError(f"Harbor pool transport failure on {route}: {type(exc).__name__}: {exc}") from exc
        if resp.status_code >= 400:
            raise HarborPoolError(f"Harbor pool HTTP {resp.status_code} on {route}: {resp.text[:400]}")
        return resp.json()

    async def _request_async(
        self,
        method: str,
        base_url: str,
        route: str,
        payload: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._request_sync, method, base_url, route, payload, timeout)

    async def health(self) -> list[dict[str, Any]]:
        out = []
        for url in self.pool_urls:
            h = await self._request_async("GET", url, "/health", None, timeout=15.0)
            out.append({"url": url, **h})
        return out

    async def create_session(
        self,
        application: str,
        task_id: str,
        timeout_sec: float = 240.0,
    ) -> HarborSessionHandle:
        base_url = next(self._rr)
        data = await self._request_async(
            "POST",
            base_url,
            "/sessions",
            {"application": application, "task_id": task_id, "timeout_sec": timeout_sec},
            timeout=timeout_sec + 30.0,
        )
        return HarborSessionHandle(self, base_url, data)
