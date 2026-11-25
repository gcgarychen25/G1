"""FastAPI pre-warmed Harbor OSWorld desktop pool daemon (runs on GCP KVM host).

Maintains a background standby queue of pre-booted, guaranteed-pristine OSWorld
Docker/QEMU containers (each mounting the shared read-only base QCOW2 volume).
Each episode pops a fresh container (0s QEMU boot wait), runs Harbor's exact
`OSWorldSession.run_initial_setup()`, executes pyautogui steps, runs Harbor's
exact `verifier.py`, and immediately destroys the container while refilling the
standby queue in the background.
"""
from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("g1.harbor_pool")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

HARBOR_ROOT = Path(os.environ.get("G1_HARBOR_ROOT", "/opt/g1-harbor"))
TASKS_DIR = Path(os.environ.get("G1_HARBOR_TASKS_DIR", str(HARBOR_ROOT / "tasks")))
HARBOR_SRC_DIR = Path(os.environ.get("G1_HARBOR_SRC_DIR", str(HARBOR_ROOT / "harbor/adapters/osworld/src")))
DOWNLOAD_CACHE_DIR = Path(os.environ.get("G1_HARBOR_DOWNLOAD_CACHE", str(HARBOR_ROOT / "download-cache")))
DOCKER_IMAGE = os.environ.get("G1_HARBOR_IMAGE", "g1-harbor-osworld:39c2219a")
CACHE_VOLUME = os.environ.get("G1_HARBOR_CACHE_VOLUME", "harbor-osworld-cache")
MAX_ACTIVE = int(os.environ.get("G1_POOL_MAX_ACTIVE", "8"))
STANDBY_TARGET = int(os.environ.get("G1_POOL_STANDBY", "4"))
VM_CPU_CORES = os.environ.get("G1_VM_CPU_CORES", "4")
VM_RAM_SIZE = os.environ.get("G1_VM_RAM_SIZE", "4G")
AUTH_TOKEN = os.environ.get("G1_POOL_AUTH_TOKEN", "")
SESSION_IDLE_TTL = int(os.environ.get("G1_SESSION_IDLE_TTL", "900"))

_IN_CONTAINER_SETUP_PY = r"""
import asyncio, base64, hashlib, json, sys, time
from pathlib import Path
from osworld.session import OSWorldSession

task_dir = Path(sys.argv[1])
t0 = time.monotonic()

async def main():
    Path("/logs/agent").mkdir(parents=True, exist_ok=True)
    session = await OSWorldSession.from_local_vm(task_dir=task_dir, logs_dir=Path("/logs/agent"))
    try:
        await session.wait_ready(attempts=30, interval=2.0)
        await session.run_initial_setup()
        obs = await session.observe()
        raw = obs["screenshot"]
        if isinstance(raw, str):
            raw_bytes = base64.b64decode(raw)
            b64 = raw
        else:
            raw_bytes = bytes(raw)
            b64 = base64.b64encode(raw_bytes).decode("ascii")
        task_json = json.loads((task_dir / "tests/osworld_task.json").read_text(encoding="utf-8"))
        out = {
            "instruction": task_json.get("instruction", ""),
            "screenshot_b64": b64,
            "screenshot_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "screenshot_bytes": len(raw_bytes),
            "setup_seconds": round(time.monotonic() - t0, 3),
        }
        print("G1_JSON:" + json.dumps(out))
    finally:
        await session.close()

asyncio.run(main())
"""

_IN_CONTAINER_STEP_PY = r"""
import base64, hashlib, json, sys, time
from osworld.session import build_sync_client, local_vm_base_url

payload = json.loads(sys.argv[1])
commands = payload["commands"]
pause = float(payload.get("pause", 0.5))
t0 = time.monotonic()
client = build_sync_client(local_vm_base_url())
results = []
terminated = False
terminal_action = None
try:
    for cmd in commands:
        norm = str(cmd).strip()
        if norm in {"DONE", "FAIL"}:
            terminated = True
            terminal_action = norm
            results.append({"command": norm, "status": "terminal"})
            break
        if norm == "WAIT":
            time.sleep(max(pause, 1.0))
            results.append({"command": norm, "status": "waited"})
            continue
        res = client.execute_python(norm)
        results.append({"command": norm, "result": res})
        if pause > 0:
            time.sleep(pause)
    shot = client.screenshot()
    out = {
        "screenshot_b64": base64.b64encode(shot).decode("ascii"),
        "screenshot_sha256": hashlib.sha256(shot).hexdigest(),
        "screenshot_bytes": len(shot),
        "terminated": terminated,
        "terminal_action": terminal_action,
        "action_results": results,
        "step_seconds": round(time.monotonic() - t0, 3),
    }
    print("G1_JSON:" + json.dumps(out))
finally:
    client.close()
"""

_IN_CONTAINER_VERIFY_PY = r"""
import json, subprocess, sys, time
from pathlib import Path

task_dir = Path(sys.argv[1])
history = json.loads(sys.argv[2])
terminal_action = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None

Path("/logs/agent").mkdir(parents=True, exist_ok=True)
Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
traj = {"action_history": history, "terminal_action": terminal_action}
Path("/logs/agent/trajectory.json").write_text(json.dumps(traj), encoding="utf-8")
Path("/logs/agent/osworld_result.json").write_text(json.dumps(traj), encoding="utf-8")

t0 = time.monotonic()
cmd = [
    "/opt/osworld-verifier/bin/python",
    str(task_dir / "tests/verifier.py"),
    "--task-json", str(task_dir / "tests/osworld_task.json"),
    "--trajectory", "/logs/agent/trajectory.json",
    "--reward-path", "/logs/verifier/reward.txt",
    "--reward-json-path", "/logs/verifier/reward.json",
    "--vm-ip", "172.30.0.2",
    "--server-port", "5000",
    "--chromium-port", "9222",
    "--vlc-port", "8080",
]
proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
reward_txt = Path("/logs/verifier/reward.txt")
reward_json_path = Path("/logs/verifier/reward.json")
reward = float(reward_txt.read_text().strip()) if reward_txt.is_file() else 0.0
reward_json = json.loads(reward_json_path.read_text()) if reward_json_path.is_file() else {}
out = {
    "reward": reward,
    "reward_json": reward_json,
    "returncode": proc.returncode,
    "stdout_tail": proc.stdout[-1000:],
    "stderr_tail": proc.stderr[-1000:],
    "verify_seconds": round(time.monotonic() - t0, 3),
}
print("G1_JSON:" + json.dumps(out))
"""


def _extract_g1_json(stdout: str, stderr: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith("G1_JSON:"):
            return json.loads(line[len("G1_JSON:"):])
    raise RuntimeError(f"Container helper did not emit G1_JSON.\nstdout: {stdout[-800:]}\nstderr: {stderr[-800:]}")


async def _run_cmd(cmd: list[str], timeout: float = 180.0) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        raise TimeoutError(f"Command timed out after {timeout}s: {' '.join(cmd[:6])}")
    return proc.returncode or 0, out_b.decode("utf-8", errors="replace"), err_b.decode("utf-8", errors="replace")


@dataclass
class SessionState:
    session_id: str
    container_id: str
    application: str
    task_id: str
    container_task_dir: str
    created_at: float
    last_activity: float
    action_history: list[str] = field(default_factory=list)
    terminal_action: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ContainerPool:
    def __init__(self, max_active: int = MAX_ACTIVE, standby_target: int = STANDBY_TARGET):
        self.max_active = max_active
        self.standby_target = standby_target
        self.ready: asyncio.Queue[str] = asyncio.Queue()
        self.sessions: dict[str, SessionState] = {}
        self.slot_sem = asyncio.Semaphore(max_active)
        self.booting_count = 0
        self.started_at = time.monotonic()
        self._stop = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._refill_lock = asyncio.Lock()

    async def start(self) -> None:
        DOWNLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        await self._cleanup_orphans()
        refiller = asyncio.create_task(self._refill_loop())
        reaper = asyncio.create_task(self._reaper_loop())
        self._tasks.update({refiller, reaper})

    async def stop(self) -> None:
        self._stop.set()
        for t in list(self._tasks):
            t.cancel()
        for sid in list(self.sessions):
            await self.destroy_session(sid)
        while not self.ready.empty():
            cid = self.ready.get_nowait()
            await self._rm_container(cid)
        await self._cleanup_orphans()

    async def _cleanup_orphans(self) -> None:
        rc, out, _ = await _run_cmd(["docker", "ps", "-aq", "--filter", "label=g1_harbor_pool=1"], timeout=30)
        if rc == 0 and out.strip():
            ids = out.strip().split()
            await _run_cmd(["docker", "rm", "-f", *ids], timeout=60)

    async def _rm_container(self, cid: str) -> None:
        try:
            await _run_cmd(["docker", "rm", "-f", cid], timeout=30)
        except Exception as exc:
            logger.warning("Failed removing container %s: %s", cid[:12], exc)

    async def _spawn_one_standby(self) -> None:
        self.booting_count += 1
        name = f"g1-osw-{uuid.uuid4().hex[:10]}"
        cid = None
        try:
            cmd = [
                "docker", "run", "-d",
                "--name", name,
                "--label", "g1_harbor_pool=1",
                "--device", "/dev/kvm",
                "--device", "/dev/net/tun",
                "--cap-add", "NET_ADMIN",
                "-e", "DISK_SIZE=32G",
                "-e", f"CPU_CORES={VM_CPU_CORES}",
                "-e", f"RAM_SIZE={VM_RAM_SIZE}",
                "-e", "DISPLAY=web",
                "-e", "VM_NET_IP=172.30.0.2",
                "-e", "USER_PORTS=5000,8080,9222",
                "-e", "OSWORLD_PLATFORM=ubuntu",
                "-e", "OSWORLD_IMAGE_VERSION=upstream",
                "-e", "OSWORLD_OVERLAY_PATH=/System.qcow2",
                "-e", "OSWORLD_DOWNLOAD_CACHE_DIR=/opt/osworld-download-cache",
                "-v", f"{CACHE_VOLUME}:/osworld/cache",
                "-v", f"{DOWNLOAD_CACHE_DIR}:/opt/osworld-download-cache",
                "-v", f"{HARBOR_SRC_DIR}:/opt/harbor-osworld-src:ro",
                "-v", f"{TASKS_DIR}:/opt/harbor-tasks:ro",
                DOCKER_IMAGE,
            ]
            rc, out, err = await _run_cmd(cmd, timeout=60)
            if rc != 0:
                logger.error("docker run failed: %s", err[-500:])
                return
            cid = out.strip()
            t0 = time.monotonic()
            # Poll in-guest OSWorld Flask API until booted (~35-75s with nested KVM).
            for _ in range(90):
                if self._stop.is_set():
                    await self._rm_container(cid)
                    return
                rc_h, _, _ = await _run_cmd(
                    ["docker", "exec", cid, "curl", "-fsS", "-X", "POST", "http://172.30.0.2:5000/screen_size"],
                    timeout=10,
                )
                if rc_h == 0:
                    logger.info("Standby container %s booted in %.1fs", name, time.monotonic() - t0)
                    await self.ready.put(cid)
                    return
                await asyncio.sleep(3.0)
            logger.error("Standby container %s timed out waiting for guest OSWorld server", name)
            await self._rm_container(cid)
        except asyncio.CancelledError:
            if cid:
                await self._rm_container(cid)
        except Exception as exc:
            logger.exception("Standby spawn failed: %s", exc)
            if cid:
                await self._rm_container(cid)
        finally:
            self.booting_count -= 1

    def _schedule_refill(self) -> None:
        total_live = len(self.sessions) + self.ready.qsize() + self.booting_count
        max_total = self.max_active + self.standby_target
        deficit = min(
            self.standby_target - (self.ready.qsize() + self.booting_count),
            max_total - total_live,
        )
        for _ in range(max(0, deficit)):
            task = asyncio.create_task(self._spawn_one_standby())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _refill_loop(self) -> None:
        while not self._stop.is_set():
            async with self._refill_lock:
                self._schedule_refill()
            await asyncio.sleep(2.0)

    async def _reaper_loop(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            stale = [sid for sid, st in self.sessions.items() if now - st.last_activity > SESSION_IDLE_TTL]
            for sid in stale:
                logger.warning("Reaping idle session %s", sid)
                await self.destroy_session(sid)
            await asyncio.sleep(30.0)

    def _resolve_task_dir(self, application: str, task_id: str) -> str:
        name = f"{application}__{task_id}"
        host_dir = TASKS_DIR / name
        if not (host_dir / "tests/osworld_task.json").is_file():
            raise HTTPException(status_code=404, detail=f"Task not staged on pool: {name}")
        return f"/opt/harbor-tasks/{name}"

    async def create_session(self, application: str, task_id: str, timeout_sec: float = 240.0) -> dict[str, Any]:
        container_task_dir = self._resolve_task_dir(application, task_id)
        await self.slot_sem.acquire()
        cid = None
        try:
            t_wait0 = time.monotonic()
            async with self._refill_lock:
                if self.ready.empty() and self.booting_count == 0:
                    task = asyncio.create_task(self._spawn_one_standby())
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
            cid = await asyncio.wait_for(self.ready.get(), timeout=timeout_sec)
            wait_standby = round(time.monotonic() - t_wait0, 3)
            async with self._refill_lock:
                self._schedule_refill()

            t_reset0 = time.monotonic()
            rc, out, err = await _run_cmd(
                [
                    "docker", "exec",
                    "-e", "PYTHONPATH=/opt/harbor-osworld-src",
                    cid,
                    "/opt/osworld-verifier/bin/python", "-c", _IN_CONTAINER_SETUP_PY, container_task_dir,
                ],
                timeout=timeout_sec,
            )
            if rc != 0:
                raise RuntimeError(f"Task setup failed (rc={rc}): {err[-600:] or out[-600:]}")
            data = _extract_g1_json(out, err)
            reset_seconds = round(time.monotonic() - t_reset0, 3)

            sid = uuid.uuid4().hex
            now = time.monotonic()
            self.sessions[sid] = SessionState(
                session_id=sid,
                container_id=cid,
                application=application,
                task_id=task_id,
                container_task_dir=container_task_dir,
                created_at=now,
                last_activity=now,
            )
            return {
                "session_id": sid,
                "container_id": cid[:12],
                "application": application,
                "task_id": task_id,
                "instruction": data["instruction"],
                "screenshot_b64": data["screenshot_b64"],
                "screenshot_sha256": data["screenshot_sha256"],
                "screenshot_bytes": data["screenshot_bytes"],
                "wait_standby_seconds": wait_standby,
                "reset_seconds": reset_seconds,
            }
        except Exception:
            if cid:
                await self._rm_container(cid)
            self.slot_sem.release()
            raise

    async def step_session(self, session_id: str, commands: list[str], pause: float = 0.5) -> dict[str, Any]:
        st = self.sessions.get(session_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        async with st.lock:
            st.last_activity = time.monotonic()
            payload = json.dumps({"commands": commands, "pause": pause})
            rc, out, err = await _run_cmd(
                [
                    "docker", "exec",
                    "-e", "PYTHONPATH=/opt/harbor-osworld-src",
                    st.container_id,
                    "/opt/osworld-verifier/bin/python", "-c", _IN_CONTAINER_STEP_PY, payload,
                ],
                timeout=120.0,
            )
            if rc != 0:
                raise HTTPException(status_code=500, detail=f"Step failed (rc={rc}): {err[-500:] or out[-500:]}")
            data = _extract_g1_json(out, err)
            for cmd in commands:
                st.action_history.append(str(cmd))
            if data.get("terminal_action"):
                st.terminal_action = data["terminal_action"]
            return data

    async def verify_and_close(self, session_id: str) -> dict[str, Any]:
        st = self.sessions.pop(session_id, None)
        if st is None:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        try:
            async with st.lock:
                rc, out, err = await _run_cmd(
                    [
                        "docker", "exec",
                        "-e", f"PYTHONPATH=/opt/harbor-osworld-src:{st.container_task_dir}/tests",
                        st.container_id,
                        "/opt/osworld-verifier/bin/python", "-c", _IN_CONTAINER_VERIFY_PY,
                        st.container_task_dir,
                        json.dumps(st.action_history),
                        st.terminal_action or "",
                    ],
                    timeout=210.0,
                )
                if rc != 0:
                    raise HTTPException(status_code=500, detail=f"Verify failed (rc={rc}): {err[-500:] or out[-500:]}")
                return _extract_g1_json(out, err)
        finally:
            await self._rm_container(st.container_id)
            self.slot_sem.release()
            async with self._refill_lock:
                self._schedule_refill()

    async def destroy_session(self, session_id: str) -> bool:
        st = self.sessions.pop(session_id, None)
        if st is None:
            return False
        await self._rm_container(st.container_id)
        self.slot_sem.release()
        async with self._refill_lock:
            self._schedule_refill()
        return True

    def health(self) -> dict[str, Any]:
        tasks_loaded = sum(1 for p in TASKS_DIR.glob("*__*")) if TASKS_DIR.is_dir() else 0
        return {
            "status": "ok",
            "ready_standby": self.ready.qsize(),
            "booting": self.booting_count,
            "active_sessions": len(self.sessions),
            "max_active": self.max_active,
            "standby_target": self.standby_target,
            "tasks_loaded": tasks_loaded,
            "uptime_seconds": round(time.monotonic() - self.started_at, 1),
        }


pool = ContainerPool()


def require_auth(authorization: str | None = Header(default=None)) -> None:
    expected = os.environ.get("G1_POOL_AUTH_TOKEN", AUTH_TOKEN)
    if not expected:
        raise HTTPException(status_code=500, detail="Server auth token is not configured")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization[len("Bearer "):].strip()
    if not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Invalid Bearer token")


class CreateSessionReq(BaseModel):
    application: str
    task_id: str
    timeout_sec: float = Field(default=240.0, ge=30.0, le=600.0)


class StepReq(BaseModel):
    commands: list[str] = Field(min_length=1)
    pause: float = Field(default=0.5, ge=0.0, le=30.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await pool.start()
    try:
        yield
    finally:
        await pool.stop()


app = FastAPI(title="G1 Harbor OSWorld Pool", version="1.0", lifespan=lifespan)


@app.get("/health", dependencies=[Depends(require_auth)])
async def get_health() -> dict[str, Any]:
    return pool.health()


@app.post("/sessions", dependencies=[Depends(require_auth)])
async def post_session(req: CreateSessionReq) -> dict[str, Any]:
    return await pool.create_session(req.application, req.task_id, timeout_sec=req.timeout_sec)


@app.post("/sessions/{session_id}/step", dependencies=[Depends(require_auth)])
async def post_step(session_id: str, req: StepReq) -> dict[str, Any]:
    return await pool.step_session(session_id, req.commands, pause=req.pause)


@app.post("/sessions/{session_id}/verify", dependencies=[Depends(require_auth)])
async def post_verify(session_id: str) -> dict[str, Any]:
    return await pool.verify_and_close(session_id)


@app.delete("/sessions/{session_id}", dependencies=[Depends(require_auth)])
async def delete_session(session_id: str) -> dict[str, Any]:
    existed = await pool.destroy_session(session_id)
    return {"deleted": existed, "session_id": session_id}
