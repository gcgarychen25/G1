"""Contract tests for HarborPool FastAPI service and multi-URL HarborPoolClient."""
import asyncio
import base64
import hashlib

from fastapi.testclient import TestClient
import pytest

from g1.runtime.rollouts import harbor_pool
from g1.runtime.rollouts.harbor_client import HarborPoolClient, HarborPoolError


class _FakePool:
    def __init__(self):
        self.sessions = {}

    async def create_session(self, application, task_id, timeout_sec=240.0):
        raw = b"\x89PNG\r\n\x1a\nfake"
        sid = f"sess-{len(self.sessions) + 1}"
        self.sessions[sid] = []
        return {
            "session_id": sid,
            "container_id": "abc123456789",
            "application": application,
            "task_id": task_id,
            "instruction": f"Solve {application}/{task_id}",
            "screenshot_b64": base64.b64encode(raw).decode("ascii"),
            "screenshot_sha256": hashlib.sha256(raw).hexdigest(),
            "screenshot_bytes": len(raw),
            "wait_standby_seconds": 0.01,
            "reset_seconds": 4.2,
        }

    async def step_session(self, session_id, commands, pause=0.5):
        self.sessions[session_id].extend(commands)
        raw = b"\x89PNG\r\n\x1a\nafter"
        return {
            "screenshot_b64": base64.b64encode(raw).decode("ascii"),
            "screenshot_sha256": hashlib.sha256(raw).hexdigest(),
            "screenshot_bytes": len(raw),
            "terminated": "DONE" in commands,
            "terminal_action": "DONE" if "DONE" in commands else None,
            "action_results": [{"command": c} for c in commands],
            "step_seconds": 0.4,
        }

    async def verify_and_close(self, session_id):
        self.sessions.pop(session_id)
        return {"reward": 1.0, "reward_json": {"reward": 1.0}, "verify_seconds": 1.1}

    async def destroy_session(self, session_id):
        return self.sessions.pop(session_id, None) is not None

    def health(self):
        return {"status": "ok", "ready_standby": 4, "active_sessions": len(self.sessions)}


def test_harbor_pool_auth_and_client_roundtrip(monkeypatch):
    fake = _FakePool()
    monkeypatch.setattr(harbor_pool, "pool", fake)
    monkeypatch.setenv("G1_POOL_AUTH_TOKEN", "secret-test-token")

    # Skip container lifecycle in unit test.
    async def noop(*_a, **_kw):
        return None
    monkeypatch.setattr(fake, "start", noop, raising=False)
    monkeypatch.setattr(fake, "stop", noop, raising=False)

    with TestClient(harbor_pool.app) as tc:
        assert tc.get("/health").status_code == 401
        assert tc.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 403
        assert tc.get("/health", headers={"Authorization": "Bearer secret-test-token"}).status_code == 200

        class _Adapter:
            def request(self, method, url, json=None, headers=None, timeout=None, verify=None):
                path = "/" + url.split("://", 1)[1].split("/", 1)[1]
                return tc.request(method, path, json=json, headers=headers)

        client = HarborPoolClient(
            pool_urls=["https://10.0.0.1", "https://10.0.0.2"],
            auth_token="secret-test-token",
            session_factory=_Adapter,
        )

        async def run_flow():
            healths = await client.health()
            assert len(healths) == 2
            s1 = await client.create_session("chrome", "task-1")
            s2 = await client.create_session("chrome", "task-2")
            assert s1.base_url == "https://10.0.0.1"
            assert s2.base_url == "https://10.0.0.2"
            step = await s1.step(["pyautogui.click(10, 20)"])
            assert step["terminated"] is False
            assert step["screenshot_bytes_raw"].startswith(b"\x89PNG")
            ver = await s1.verify_and_close()
            assert ver["reward"] == 1.0
            await s2.abort()
            assert fake.sessions == {}

        asyncio.run(run_flow())

        bad_client = HarborPoolClient(
            pool_urls=["https://10.0.0.1"],
            auth_token="wrong-token",
            session_factory=_Adapter,
        )
        with pytest.raises(HarborPoolError, match="HTTP 403"):
            asyncio.run(bad_client.health())
