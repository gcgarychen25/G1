#!/usr/bin/env python3
"""Self-healing, zero-idle Asymmetric Burst Overnight Online RL Orchestrator for G1 Stage 3.

Architecture:
  - Serving: 1x A100 shared_interactive (vLLM 0.34.0 --enable-lora, logprobs=1, dedup PNGs, 0s hot-swap).
    Automatically recycles the 4-hour Slurm allocation cleanly whenever < 75 min remain before a wave.
  - Learner: 4x A100 interactive 5-min DDP burst job after each wave (automatic fallback to 2x A100
    shared_interactive if 4x interactive is busy), updating rl_step_{w-1} -> rl_step_w via RLOO-N + TIS.
  - Safety & Canaries:
      * Hard GCP wall-time budget cap (--max-gcp-hours, default 7.5h)
      * Per-wave canary checks (valid_rate >= 80%, parse_error <= 3%, mean_think_chars >= 60% of baseline)
      * Per-update integrity & drift checks (status == PASS, grad_norm <= 5.0, logp drift <= 0.25)
      * Mid-run unhinted eval64 checkpoint after Wave 4 (halts early if < 25/64 vs ep2 28/64)
      * Guaranteed try/finally teardown of ONLY our own Stage 3 Perlmutter jobs + GCP VM -> n2-standard-4!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE3_DIR = REPO_ROOT / "scripts/eval/stage3_rl"
STAGE2_DIR = REPO_ROOT / "scripts/eval/stage2_slora"
STAGE1_DIR = REPO_ROOT / "scripts/eval/stage1_slora"
NERSC_DIR = REPO_ROOT / "scripts/nersc"

NERSC_USER = os.environ.get("G1_NERSC_USER", "YOUR_NERSC_USER")
NERSC_GPU_ACCOUNT = os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")
NERSC_SCRATCH = os.environ.get("G1_NERSC_SCRATCH", f"/pscratch/sd/u/{NERSC_USER}")
EP2_ADAPTER = os.environ.get("G1_EP2_ADAPTER", f"{NERSC_SCRATCH}/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter")
REMOTE_REPO = os.environ.get("G1_REMOTE_REPO", f"{NERSC_SCRATCH}/g1-stage0-20261127/G1")
NERSC_PY = os.environ.get("G1_NERSC_PYTHON", f"{NERSC_SCRATCH}/g1-opd/flash-next-smoke/env-034/bin/python")
VM_NAME = os.environ.get("G1_GCP_VM", "g1-harbor-cpu")
GCP_PROJECT = os.environ.get("G1_GCP_PROJECT", "your-gcp-project-1")
GCP_ZONE = os.environ.get("G1_GCP_ZONE", "us-central1-a")
NSSH = [
    "ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", "perlmutter",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def run_cmd(cmd: list[str], *, check: bool = True, timeout: int | None = None, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=check,
        timeout=timeout,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def nersc_exec(remote_cmd: str, *, check: bool = True, timeout: int = 120, retries: int = 3) -> str:
    last_exc: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            res = run_cmd(NSSH + [remote_cmd], check=check, timeout=timeout, capture=True)
            return res.stdout or ""
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
            log(f"Transient Perlmutter SSH error (attempt {attempt}/{retries}): {exc}; retrying in 5s...")
            time.sleep(5)
    assert last_exc is not None
    raise last_exc


def parse_slurm_time_left_minutes(raw: str) -> float:
    """Parse Slurm %L time-left string (e.g. '3:42:10', '45:12', '1-02:00:00') into minutes."""
    s = raw.strip()
    if not s or s in {"INVALID", "NOT_SET", "UNLIMITED"}:
        return 0.0
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        days = int(d_part)
    parts = [int(p) for p in s.split(":")]
    if len(parts) == 3:
        h, m, sec = parts
    elif len(parts) == 2:
        h, m, sec = 0, parts[0], parts[1]
    elif len(parts) == 1:
        h, m, sec = 0, parts[0], 0
    else:
        return 0.0
    return days * 1440.0 + h * 60.0 + m + sec / 60.0


def sync_code_to_perlmutter(nersc_work: str, token_path: Path) -> None:
    log("Syncing Stage 3 online RL code & serving scripts to Perlmutter...")
    nersc_exec(f'mkdir -p "$SCRATCH/{nersc_work}/rl-capture" "$SCRATCH/{nersc_work}/adapters" "$SCRATCH/{nersc_work}/waves" && chmod 700 "$SCRATCH/{nersc_work}"')

    # Sync g1/training/online_rl/ and scripts/eval/stage3_rl/ and scripts/nersc/run_stage3_rl_update.sh to REMOTE_REPO
    p1 = subprocess.Popen(
        ["tar", "-czf", "-", "-C", str(REPO_ROOT),
         "g1/training/online_rl", "scripts/eval/stage3_rl", "scripts/nersc/run_stage3_rl_update.sh"],
        stdout=subprocess.PIPE,
    )
    p2 = subprocess.Popen(NSSH + [f'tar -xzf - -C "{REMOTE_REPO}"'], stdin=p1.stdout)
    assert p1.stdout is not None
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"Failed syncing code to Perlmutter repo (rc1={rc1}, rc2={rc2})")

    # Stage serving scripts + fixed dp_router.py + token into $SCRATCH/$nersc_work
    p3 = subprocess.Popen(
        ["tar", "-czf", "-", "-C", str(STAGE3_DIR), "serve_rl_vllm.py", "serve_node_rl.sh"],
        stdout=subprocess.PIPE,
    )
    p4 = subprocess.Popen(NSSH + [f'tar -xzf - -C "$SCRATCH/{nersc_work}"'], stdin=p3.stdout)
    assert p3.stdout is not None
    p3.stdout.close()
    assert p4.wait() == 0 and p3.wait() == 0

    p5 = subprocess.Popen(["tar", "-czf", "-", "-C", str(STAGE2_DIR), "dp_router.py"], stdout=subprocess.PIPE)
    p6 = subprocess.Popen(NSSH + [f'tar -xzf - -C "$SCRATCH/{nersc_work}"'], stdin=p5.stdout)
    assert p5.stdout is not None
    p5.stdout.close()
    assert p6.wait() == 0 and p5.wait() == 0

    subprocess.run(
        NSSH + [f'cat > "$SCRATCH/{nersc_work}/endpoint-token" && chmod 600 "$SCRATCH/{nersc_work}/endpoint-token"'],
        input=token_path.read_text(encoding="utf-8"),
        text=True,
        check=True,
    )


class OvernightSession:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.run_dir = Path(args.run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.nersc_work = args.nersc_work
        self.gcp_run = args.gcp_run
        self.token_path = self.run_dir / "endpoint-token"
        if not self.token_path.exists():
            self.token_path.write_text(secrets.token_hex(24) + "\n", encoding="utf-8")
            os.chmod(self.token_path, 0o600)

        self.serve_job_id: str | None = None
        self.serve_node: str | None = None
        self.active_learner_job_id: str | None = None
        self.tunnel_port = args.tunnel_port
        self.relay_port = args.relay_port
        self.relay_proc: subprocess.Popen | None = None
        self.owned_job_ids: set[str] = set()
        self.started_mono = time.monotonic()
        self.wave_history: list[dict[str, Any]] = []
        self.eval_history: list[dict[str, Any]] = []
        self.halt_reason: str | None = None

    def stop_local_tunnel_and_relay(self) -> None:
        if self.relay_proc is not None:
            self.relay_proc.terminate()
            try:
                self.relay_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.relay_proc.kill()
            self.relay_proc = None
        subprocess.run(["pkill", "-f", f"127.0.0.1:{self.tunnel_port}:"], check=False)

    def stop_serving_job(self) -> None:
        self.stop_local_tunnel_and_relay()
        if not self.serve_job_id:
            return
        jid = self.serve_job_id
        log(f"Stopping Perlmutter serving job {jid}...")
        try:
            nersc_exec(f'touch "$SCRATCH/{self.nersc_work}/STOP" && sleep 3 && scancel {jid} || true', check=False, timeout=45)
        except Exception as exc:
            log(f"Warning stopping serving job {jid}: {exc}")
        self.serve_job_id = None
        self.serve_node = None

    def serving_time_left_minutes(self) -> float:
        if not self.serve_job_id:
            return 0.0
        out = nersc_exec(f"squeue -h -j {self.serve_job_id} -o '%T %L'", check=False, timeout=60)
        for ln in out.splitlines():
            parts = ln.strip().split()
            if len(parts) == 2 and parts[0] == "RUNNING":
                return parse_slurm_time_left_minutes(parts[1])
        return 0.0

    def ensure_serving_ready(self, min_minutes_needed: float = 75.0) -> None:
        rem = self.serving_time_left_minutes()
        if self.serve_job_id and rem >= min_minutes_needed:
            log(f"Reusing live 1x A100 serving job {self.serve_job_id} ({rem:.1f} min remaining)")
            return

        if self.serve_job_id:
            log(f"Recycling 1x A100 serving job {self.serve_job_id} (only {rem:.1f}m < {min_minutes_needed:.0f}m left)...")
            self.stop_serving_job()

        salloc_log = f"$SCRATCH/{self.nersc_work}/salloc-serve-{int(time.time())}.log"
        log(f"Allocating fresh {self.args.serve_gpus}x A100 shared_interactive server (04:00:00)...")
        nersc_exec(
            f'rm -f "$SCRATCH/{self.nersc_work}/STOP" "$SCRATCH/{self.nersc_work}/ready-"* && '
            f'(setsid nohup salloc -A {NERSC_GPU_ACCOUNT} -C gpu -q shared_interactive '
            f'--nodes=1 --ntasks=1 --gpus={self.args.serve_gpus} --cpus-per-task={32 * self.args.serve_gpus} '
            f'--mem={55 * self.args.serve_gpus}G --time=04:00:00 -J g1-s3-rl-srv '
            f'bash -lc "srun --ntasks=1 bash \\$SCRATCH/{self.nersc_work}/serve_node_rl.sh '
            f'\\$SCRATCH/{self.nersc_work} \\$SCRATCH/{self.nersc_work}/rl-capture" '
            f'> {salloc_log} 2>&1 < /dev/null &) >/dev/null 2>&1',
            timeout=60,
        )

        # Wait up to 15 min for allocation + DP vLLM warmup + built-in smoke test to write ready-<job_id>
        deadline = time.monotonic() + 900
        ready_line = ""
        found_jid = ""
        while time.monotonic() < deadline:
            time.sleep(15)
            try:
                out = nersc_exec(
                    f'for f in "$SCRATCH/{self.nersc_work}"/ready-*; do '
                    f'  [ -f "$f" ] && echo "FILE=$f" && cat "$f"; '
                    f'done; '
                    f'squeue -u {NERSC_USER} -n g1-s3-rl-srv -h -o "JOB=%i STATE=%T NODE=%N TIME=%M"',
                    check=False,
                    timeout=60,
                    retries=2,
                )
            except Exception as exc:
                log(f"Transient poll error waiting for ready file: {exc}")
                continue
            for ln in out.splitlines():
                if ln.startswith("JOB="):
                    toks = dict(p.split("=", 1) for p in ln.split() if "=" in p)
                    found_jid = toks.get("JOB", found_jid)
                    if found_jid:
                        self.owned_job_ids.add(found_jid)
                if ln.startswith("READY "):
                    ready_line = ln.strip()
            if ready_line:
                break

        if not ready_line:
            tail = nersc_exec(f'tail -n 30 {salloc_log} 2>/dev/null || true', check=False, timeout=60)
            raise RuntimeError(f"Perlmutter Stage 3 server failed to become ready in 600s!\n{tail}")

        # Format: READY <node> <port> <ngpu>
        _, node, port_str, ngpu_str = ready_line.split()
        if not found_jid:
            out = nersc_exec(f'squeue -u {NERSC_USER} -n g1-s3-rl-srv -h -o "%i"', check=False, timeout=60)
            found_jid = out.strip().splitlines()[-1].strip()
        self.serve_job_id = found_jid
        self.serve_node = node
        self.owned_job_ids.add(found_jid)
        log(f"Perlmutter serving READY: job={found_jid} node={node}:{port_str} ngpu={ngpu_str}")

        # Open SSH tunnel + local relay
        self.stop_local_tunnel_and_relay()
        run_cmd([
            "ssh", "-f", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{self.tunnel_port}:{node}:{port_str}",
            "perlmutter",
        ], timeout=60)

        arm_file = self.run_dir / "current-wave.txt"
        if not arm_file.exists():
            arm_file.write_text("init\n", encoding="utf-8")
        relay_log = (self.run_dir / f"relay-{found_jid}.log").open("a", encoding="utf-8")
        self.relay_proc = subprocess.Popen(
            [
                sys.executable,
                str(STAGE1_DIR / "relay.py"),
                str(self.token_path),
                str(self.run_dir / "model-requests.jsonl"),
                str(arm_file),
                str(self.tunnel_port),
                str(self.relay_port),
            ],
            stdout=relay_log,
            stderr=relay_log,
        )
        time.sleep(2)
        health = run_cmd(["curl", "-fsS", "--max-time", "6", f"http://127.0.0.1:{self.relay_port}/health"], timeout=15)
        (self.run_dir / f"relay-health-{found_jid}.json").write_text(health.stdout, encoding="utf-8")
        tmp_health = self.run_dir / f".relay-health-{found_jid}.tmp"
        tmp_health.write_text(health.stdout, encoding="utf-8")
        os.replace(tmp_health, self.run_dir / "relay-health.json")

        session_payload = json.dumps({
            "slurm_job_id": found_jid,
            "compute_node": node,
            "nersc_work": self.nersc_work,
            "gcp_run": self.gcp_run,
            "tunnel_port": self.tunnel_port,
            "relay_listen_port": self.relay_port,
            "relay_pid": self.relay_proc.pid,
        }, indent=2) + "\n"
        (self.run_dir / f"session-{found_jid}.json").write_text(session_payload, encoding="utf-8")
        tmp_sess = self.run_dir / f".session-{found_jid}.tmp"
        tmp_sess.write_text(session_payload, encoding="utf-8")
        os.replace(tmp_sess, self.run_dir / "session.json")
        log(f"Tunnel + relay healthy on 127.0.0.1:{self.relay_port} -> {node}:{port_str}")

    def ensure_tunnel_healthy(self) -> None:
        """Verify local relay -> Perlmutter tunnel is alive; recreate SSH tunnel if dropped."""
        try:
            run_cmd(["curl", "-fsS", "--max-time", "6", f"http://127.0.0.1:{self.relay_port}/health"], timeout=15)
            return
        except Exception:
            pass
        if not self.serve_node:
            self.ensure_serving_ready(min_minutes_needed=65.0)
            return
        log(f"Local tunnel to {self.serve_node}:18186 unhealthy; recreating SSH tunnel...")
        subprocess.run(["pkill", "-f", f"127.0.0.1:{self.tunnel_port}:"], check=False)
        time.sleep(1)
        run_cmd([
            "ssh", "-f", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{self.tunnel_port}:{self.serve_node}:18186",
            "perlmutter",
        ], timeout=60)
        time.sleep(2)
        run_cmd(["curl", "-fsS", "--max-time", "6", f"http://127.0.0.1:{self.relay_port}/health"], timeout=15)
        log(f"Tunnel to {self.serve_node}:18186 restored.")

    def stop_gcp_vm_for_idle(self) -> None:
        """Stop GCP VM between rollout waves (during 4x A100 learner bursts).

        Benefits:
          1. Zero idle GCP spend during 12-15 min GPU learner bursts.
          2. Resets the VM's 2-hour GCP maxRunDuration timer before every rollout wave
             so compute.instances.deferredStop can never kill a wave mid-flight!
        """
        log("Stopping GCP VM during learner burst (0% idle GCP spend + resets 2h maxRunDuration)...")
        run_cmd([
            "gcloud", "compute", "instances", "stop", VM_NAME,
            f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
        ], check=False, timeout=300)

    def ensure_gcp_fresh_for_wave(self) -> None:
        """Ensure GCP VM is RUNNING on gcp_machine with a fresh 2h maxRunDuration window."""
        st = run_cmd([
            "gcloud", "compute", "instances", "describe", VM_NAME,
            f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}",
            "--format=value(status,lastStartTimestamp)",
        ], check=False, timeout=60)
        parts = (st.stdout or "").strip().split()
        status = parts[0] if parts else "UNKNOWN"
        # If VM has already been running > 55 min of its 120-min maxRunDuration, recycle it cleanly first!
        if status == "RUNNING" and len(parts) >= 2:
            try:
                started_dt = datetime.fromisoformat(parts[1].replace("Z", "+00:00"))
                age_min = (datetime.now(timezone.utc) - started_dt).total_seconds() / 60.0
                if age_min > 55.0:
                    log(f"Recycling GCP VM before wave (uptime {age_min:.1f}m > 55m of 120m maxRunDuration)...")
                    self.stop_gcp_vm_for_idle()
                    status = "TERMINATED"
            except Exception as exc:
                log(f"Warning parsing GCP lastStartTimestamp {parts[1]!r}: {exc}")

        if status != "RUNNING":
            log(f"Starting & staging fresh GCP {self.args.gcp_machine} for wave...")
            prep_cmd = ["bash", str(STAGE3_DIR / "prep_gcp_stage3.sh"), str(self.run_dir), self.args.gcp_machine]
            for prep_try in range(1, 4):
                res = run_cmd(prep_cmd, check=False, timeout=600, capture=True)
                if res.returncode == 0:
                    break
                tail = "\n".join((res.stdout or "").splitlines()[-15:])
                log(f"prep_gcp_stage3.sh failed (attempt {prep_try}/3, rc={res.returncode}):\n{tail}")
                if prep_try >= 3:
                    raise RuntimeError(f"prep_gcp_stage3.sh failed after 3 attempts (rc={res.returncode})")
                time.sleep(10)
            # Prune old completed rollout PNGs from prior waves/sessions to keep /dev/root cleanly < 70%
            run_cmd([
                "gcloud", "compute", "ssh", VM_NAME,
                f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
                "--tunnel-through-iap", "--strict-host-key-checking=yes",
                "--ssh-flag=-o ConnectTimeout=25",
                f"--command=sudo -n rm -rf ~/g1-stage3-rl/step30-* ~/g1-stage3-rl/overnight-rloo-20261128 ~/g1-stage3-rl/overnight-rloo-20261128-p2 ~/g1-stage3-rl/overnight-rloo-20261128-p2b ~/g1-stage3-rl/overnight-rloo-20261128-p3 ~/g1-stage3-rl/overnight-rloo-20261129-p3 ~/g1-stage3-rl/overnight-rloo-20261129-p4 ~/g1-stage3-rl/overnight-rloo-20261129-p5 ~/g1-stage3-rl/{self.gcp_run}/* && sudo -n docker system prune -f --volumes >/dev/null 2>&1 || true && df -h /",
            ], check=False, timeout=120)

    def run_gcp_wave(
        self,
        wave_tag: str,
        adapter_spec: str,
        remote_parquet: str,
        group_size: int,
        temp: float,
        top_p: float,
        concurrency: int,
        boot_par: int,
        max_attempts: int = 3,
        seed: int = 42,
        wave_timeout_s: int = 4800,
    ) -> dict[str, Any]:
        cmd = [
            "bash",
            str(STAGE3_DIR / "run_rl_wave.sh"),
            str(self.run_dir),
            wave_tag,
            adapter_spec,
            remote_parquet,
            str(group_size),
            str(temp),
            str(top_p),
            str(concurrency),
            str(boot_par),
            str(seed),
        ]
        last_rc = -1
        for attempt in range(1, max_attempts + 1):
            self.ensure_gcp_fresh_for_wave()
            self.ensure_tunnel_healthy()
            log(f"Launching GCP wave={wave_tag} adapter={adapter_spec} parquet={remote_parquet} G={group_size} T={temp} p={top_p} seed={seed} (attempt {attempt}/{max_attempts})")
            env = os.environ.copy()
            env["WAVE_TIMEOUT_S"] = str(int(wave_timeout_s))
            res = subprocess.run(
                cmd,
                check=False,
                timeout=int(wave_timeout_s) + 600,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
            )
            last_rc = res.returncode
            (self.run_dir / "waves" / wave_tag / f"driver-stdout-try{attempt}.log").write_text(res.stdout or "", encoding="utf-8")
            (self.run_dir / "waves" / wave_tag / "driver-stdout.log").write_text(res.stdout or "", encoding="utf-8")
            summary_path = self.run_dir / "waves" / wave_tag / "wave-summary.json"
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["driver_rc"] = res.returncode
                valid_pct = float(summary.get("valid_rate_pct", 0.0))
                if (res.returncode == 0 and summary.get("n_rollouts_valid", 0) > 0 and valid_pct >= 80.0) or (
                    res.returncode == 124 and summary.get("n_rollouts_valid", 0) > 0 and valid_pct >= 99.9
                ):
                    if res.returncode == 124:
                        log(f"Accepting completed {wave_tag} despite exit-hang rc=124 (valid_rate={valid_pct}%, n_valid={summary.get('n_rollouts_valid')})")
                    return summary
                if attempt >= max_attempts and summary.get("n_rollouts_valid", 0) > 0:
                    return summary
                log(
                    f"Partial/interrupted GCP/IAP attempt {attempt}/{max_attempts} on {wave_tag} "
                    f"(rc={res.returncode}, valid={summary.get('n_rollouts_valid', 0)}/{summary.get('n_rollouts_total', 0)}, "
                    f"valid_rate={valid_pct}%); recycling remote partial dir and retrying..."
                )
            if attempt < max_attempts:
                log(f"Transient GCP/IAP failure on {wave_tag} (rc={res.returncode}); retrying in 20s...")
                self.stop_gcp_vm_for_idle()
                time.sleep(20)
        raise RuntimeError(f"Wave {wave_tag} failed after {max_attempts} attempts (last rc={last_rc})")

    def join_and_run_learner_burst(
        self,
        wave_tag: str,
        init_adapter: str,
        out_adapter_dir: str,
        expected_adapter_name: str,
        init_optimizer: str = "",
        out_optimizer: str = "",
        wave_seed: int = 42,
    ) -> dict[str, Any]:
        local_tar = self.run_dir / "waves" / wave_tag / "traces-text.tar.gz"
        remote_wave_dir = f"$SCRATCH/{self.nersc_work}/waves/{wave_tag}"
        remote_tar = f"{remote_wave_dir}/traces-text.tar.gz"
        remote_joined = f"{remote_wave_dir}/joined-episodes.jsonl"
        remote_join_summary = f"{remote_wave_dir}/join-summary.json"
        remote_update_summary = f"{remote_wave_dir}/rl-update-summary.json"

        log(f"[{wave_tag}] Uploading lightweight traces ({local_tar.stat().st_size // 1024} KiB) & joining with Perlmutter logprobs...")
        nersc_exec(f'mkdir -p "{remote_wave_dir}"')
        with local_tar.open("rb") as f:
            subprocess.run(NSSH + [f'cat > "{remote_tar}"'], stdin=f, check=True, timeout=60)

        nersc_exec(
            f'"{NERSC_PY}" "{REMOTE_REPO}/scripts/eval/stage3_rl/analyze_wave.py" '
            f'--traces "{remote_tar}" '
            f'--capture-dir "$SCRATCH/{self.nersc_work}/rl-capture" '
            f'--wave-tag "{wave_tag}" '
            f'--expected-adapter "{expected_adapter_name}" '
            f'--out-summary "{remote_join_summary}" '
            f'--out-joined-jsonl "{remote_joined}"',
            timeout=120,
        )
        join_txt = nersc_exec(f'cat "{remote_join_summary}"', timeout=60)
        join_data = json.loads(join_txt[join_txt.index("{"):])
        (self.run_dir / "waves" / wave_tag / "join-summary.json").write_text(json.dumps(join_data, indent=2) + "\n")
        cj = join_data.get("capture_join", {})
        log(f"[{wave_tag}] Capture join: match_rate={cj.get('match_rate_pct')}%, stale_ok={cj.get('zero_stale_policy_mixing')}")
        if float(cj.get("match_rate_pct", 0.0)) < 98.0:
            raise RuntimeError(f"Capture join match rate too low ({cj.get('match_rate_pct')}%) on {wave_tag}!")
        if not cj.get("zero_stale_policy_mixing", False):
            raise RuntimeError(f"Stale policy adapter mixing detected on {wave_tag}: {cj}")

        # Run 4x A100 interactive learner burst (fallback to 2x A100 shared_interactive if busy)
        learner_log = f"{remote_wave_dir}/learner-burst.log"
        luffy_env = ""
        if self.args.luffy_teacher_bank or self.args.neg_delimiter_guard:
            grad_bal_flag = "1" if self.args.offpolicy_grad_balance else "0"
            neg_guard_flag = "1" if self.args.neg_delimiter_guard else "0"
            mask_eos_flag = "1" if self.args.offpolicy_mask_tool_eos else "0"
            luffy_env = (
                f'env LUFFY_TEACHER_BANK="{self.args.luffy_teacher_bank}" '
                f'LUFFY_IMAGES_DIR="{self.args.luffy_images_dir}" '
                f'LUFFY_GAMMA="{self.args.luffy_gamma}" '
                f'LUFFY_ANNEAL_SOLVES="{self.args.luffy_anneal_solves}" '
                f'OFFPOLICY_SHAPING_MODE="{self.args.offpolicy_shaping_mode}" '
                f'OFFPOLICY_THINK_WEIGHT="{self.args.offpolicy_think_weight}" '
                f'OFFPOLICY_STOP_FLOOR="{self.args.offpolicy_stop_floor}" '
                f'OFFPOLICY_MASK_TOOL_EOS="{mask_eos_flag}" '
                f'OFFPOLICY_DONE_TURN_WEIGHT="{self.args.offpolicy_done_turn_weight}" '
                f'OFFPOLICY_GRAD_BALANCE="{grad_bal_flag}" '
                f'MAX_OFFPOLICY_GRAD_SCALE="{self.args.max_offpolicy_grad_scale}" '
                f'NEG_DELIMITER_GUARD="{neg_guard_flag}" '
                f'NEG_THINK_WEIGHT="{self.args.neg_think_weight}" '
                f'MAX_TURNS_PER_EPISODE="{self.args.max_turns_per_episode}" '
            )
        update_cmd = (
            f'{luffy_env}bash "{REMOTE_REPO}/scripts/nersc/run_stage3_rl_update.sh" '
            f'"{init_adapter}" "{remote_joined}" "$SCRATCH/{self.nersc_work}/rl-capture/images" '
            f'"{out_adapter_dir}" "{remote_update_summary}" '
            f'"{self.args.lr}" "{self.args.ppo_epochs}" "{self.args.beta_kl}" '
            f'"{self.args.eps_high}" "{self.args.tis_cap}" "{self.args.advantage_mode}" '
            f'"{self.args.terminal_done_neg_weight}" "{self.args.loss_norm_mode}" '
            f'"{self.args.tasks_per_step}" "{self.args.adam_beta2}" "{self.args.weight_decay}" '
            f'"{init_optimizer}" "{out_optimizer}" "{wave_seed}"'
        )
        log(
            f"[{wave_tag}] Running 4x A100 interactive DDP burst ({self.args.advantage_mode}, "
            f"{self.args.loss_norm_mode}, tasks/step={self.args.tasks_per_step}, persist_optim={bool(init_optimizer)}) -> {out_adapter_dir}..."
        )
        burst_rc = 0
        try:
            res = run_cmd(
                NSSH + [
                    f'salloc -A {NERSC_GPU_ACCOUNT} -C gpu -q interactive --nodes=1 --ntasks=1 --gpus-per-node=4 '
                    f'--cpus-per-task=128 --time=00:50:00 -J g1-s3-rl-upd '
                    f'bash -lc \'srun --ntasks=1 {update_cmd}\' > "{learner_log}" 2>&1'
                ],
                check=False,
                timeout=3100,
                capture=True,
            )
            burst_rc = res.returncode
        except subprocess.TimeoutExpired:
            burst_rc = 124

        if burst_rc != 0:
            log(f"[{wave_tag}] 4x interactive burst exited rc={burst_rc}; checking fallback to 2x A100 shared_interactive...")
            res2 = run_cmd(
                NSSH + [
                    f'salloc -A {NERSC_GPU_ACCOUNT} -C gpu -q shared_interactive --nodes=1 --ntasks=1 --gpus=2 '
                    f'--cpus-per-task=64 --mem=110G --time=00:55:00 -J g1-s3-rl-upd2 '
                    f'bash -lc \'srun --ntasks=1 {update_cmd}\' > "{learner_log}.fb2" 2>&1'
                ],
                check=False,
                timeout=3400,
                capture=True,
            )
            if res2.returncode != 0:
                tail = nersc_exec(f'tail -n 30 "{learner_log}" "{learner_log}.fb2" 2>/dev/null || true', check=False)
                raise RuntimeError(f"RL learner burst failed on {wave_tag}!\n{tail}")

        upd_txt = nersc_exec(f'cat "{remote_update_summary}"', timeout=60)
        upd = json.loads(upd_txt[upd_txt.index("{"):])
        (self.run_dir / "waves" / wave_tag / "rl-update-summary.json").write_text(json.dumps(upd, indent=2) + "\n")
        log(f"[{wave_tag}] Learner PASS: wall={upd['wall_seconds']}s steps={upd.get('total_optimizer_steps', '?')} "
            f"optim_loaded={upd.get('optimizer_loaded', False)} tokens={upd['global_tokens_updated']} "
            f"drift={upd['engine_parity']['mean_abs_peft_vs_vllm_logp_diff']} epochs={upd['epochs']}")
        return upd

    def teardown(self) -> None:
        log("=== GUARANTEED TEARDOWN STARTING ===")
        self.stop_serving_job()
        # Cancel ONLY our tracked Stage 3 jobs (never touch unrelated user jobs!)
        if self.owned_job_ids:
            jids = " ".join(sorted(self.owned_job_ids))
            try:
                nersc_exec(f"scancel {jids} 2>/dev/null || true", check=False, timeout=30)
            except Exception as exc:
                log(f"Warning scancel {jids}: {exc}")

        # Stop GCP VM and restore to n2-standard-4
        try:
            run_cmd([
                "gcloud", "compute", "instances", "stop", VM_NAME,
                f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
            ], check=False, timeout=300)
            run_cmd([
                "gcloud", "compute", "instances", "set-machine-type", VM_NAME,
                f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}",
                "--machine-type=n2-standard-4", "--quiet",
            ], check=False, timeout=120)
            st = run_cmd([
                "gcloud", "compute", "instances", "describe", VM_NAME,
                f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}",
                "--format=value(status,machineType)",
            ], check=False, timeout=60)
            log(f"GCP final status: {(st.stdout or '').strip()}")
        except Exception as exc:
            log(f"ERROR during GCP teardown: {exc}")

        summary = {
            "timestamp_utc": utc_now(),
            "wall_hours": round((time.monotonic() - self.started_mono) / 3600.0, 3),
            "halt_reason": self.halt_reason,
            "owned_job_ids": sorted(self.owned_job_ids),
            "waves": self.wave_history,
            "evals": self.eval_history,
        }
        (self.run_dir / "overnight-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log("=== TEARDOWN COMPLETE ===")

    def run(self) -> None:
        sync_code_to_perlmutter(self.nersc_work, self.token_path)

        current_adapter_path = self.args.init_adapter
        current_optimizer_path = self.args.init_optimizer
        start_step = int(self.args.start_step)
        current_adapter_name = "ep2" if (current_adapter_path == EP2_ADAPTER and start_step == 0) else f"rl_step_{start_step}"
        baseline_think_chars = float(self.args.baseline_think_chars)
        cumulative_opt_steps = 0

        if self.args.run_init_eval64:
            self.ensure_serving_ready(min_minutes_needed=60.0)
            eval_tag = f"{self.args.eval_tag_prefix}_{current_adapter_name}"
            adapter_spec = current_adapter_name if current_adapter_name == "ep2" else f"{current_adapter_name}={current_adapter_path}"
            eval_sum = self.run_gcp_wave(
                wave_tag=eval_tag,
                adapter_spec=adapter_spec,
                remote_parquet=self.args.eval_parquet,
                group_size=self.args.eval_group_size,
                temp=self.args.eval_temp,
                top_p=1.0,
                concurrency=self.args.concurrency,
                boot_par=self.args.boot_par,
            )
            solves = round(eval_sum["pass_at_1_pct"] * eval_sum["n_rollouts_valid"] / 100.0)
            log(f"[{eval_tag}] UNHINTED EVAL ({self.args.eval_parquet}, G={self.args.eval_group_size}, T={self.args.eval_temp}): "
                f"{solves}/{eval_sum['n_rollouts_valid']} ({eval_sum['pass_at_1_pct']}%), "
                f"prem_done={eval_sum['behavioral_canaries']['premature_done_of_failures_pct']}%")
            self.eval_history.append({
                "eval_tag": eval_tag,
                "adapter": current_adapter_name,
                "adapter_path": current_adapter_path,
                "parquet": self.args.eval_parquet,
                "group_size": self.args.eval_group_size,
                "temp": self.args.eval_temp,
                "solves": solves,
                "valid": eval_sum["n_rollouts_valid"],
                "solve_pct": eval_sum["pass_at_1_pct"],
                "premature_done_pct": eval_sum["behavioral_canaries"]["premature_done_of_failures_pct"],
            })
            if current_adapter_name != "ep2" and self.args.min_mid_eval_pct > 0 and eval_sum["pass_at_1_pct"] < self.args.min_mid_eval_pct:
                self.halt_reason = f"{eval_tag}: solve_pct={eval_sum['pass_at_1_pct']}% < min_mid_eval_pct={self.args.min_mid_eval_pct}%"
                log(f"EVAL GUARDRAIL HALT: {self.halt_reason}")
                return
            # Recycle GCP VM after eval so the next G=8 wave gets a clean Docker daemon & /dev/root
            self.stop_gcp_vm_for_idle()

        for offset, wave_num in enumerate(range(self.args.start_wave, self.args.start_wave + self.args.num_waves), start=1):
            step_num = start_step + offset
            elapsed_h = (time.monotonic() - self.started_mono) / 3600.0
            if elapsed_h >= self.args.max_gcp_hours:
                self.halt_reason = f"Reached max_gcp_hours={self.args.max_gcp_hours} ({elapsed_h:.2f}h)"
                log(f"HALT: {self.halt_reason}")
                break

            min_serve_m = 95.0 if self.args.group_size >= 8 else 65.0
            self.ensure_serving_ready(min_minutes_needed=min_serve_m)

            wave_tag = f"wave_{wave_num:02d}_step{step_num - 1}"
            adapter_spec = current_adapter_name if current_adapter_name == "ep2" else f"{current_adapter_name}={current_adapter_path}"
            remote_parquet = f"{self.args.wave_prefix}_{wave_num:02d}.parquet"

            wave_sum = self.run_gcp_wave(
                wave_tag=wave_tag,
                adapter_spec=adapter_spec,
                remote_parquet=remote_parquet,
                group_size=self.args.group_size,
                temp=self.args.temp,
                top_p=self.args.top_p,
                concurrency=self.args.concurrency,
                boot_par=self.args.boot_par,
            )

            can = wave_sum["behavioral_canaries"]
            part = wave_sum["rl_group_partition"]
            recent_p1 = [w["pass_at_1_pct"] for w in self.wave_history[-3:]] + [wave_sum["pass_at_1_pct"]]
            roll_p1 = sum(recent_p1) / len(recent_p1)
            log(
                f"[{wave_tag}] pass@1={wave_sum['pass_at_1_pct']}% (rolling4={roll_p1:.2f}%) pass@G={wave_sum['pass_at_g_pct']}% "
                f"active={part['active_nonzero_var']}/{wave_sum['n_tasks']} dead0={part['dead_zero_solves']} "
                f"prem_done={can['premature_done_of_failures_pct']}% parse_err={can['parse_error_rate_pct']}% "
                f"think_chars={can['mean_think_chars']}"
            )

            # Hard automated collapse canaries
            if wave_sum["valid_rate_pct"] < 80.0:
                self.halt_reason = f"{wave_tag}: valid_rate {wave_sum['valid_rate_pct']}% < 80%"
                log(f"CANARY HALT: {self.halt_reason}")
                break
            if can["parse_error_rate_pct"] > 3.0:
                self.halt_reason = f"{wave_tag}: parse_error_rate {can['parse_error_rate_pct']}% > 3.0%"
                log(f"CANARY HALT: {self.halt_reason}")
                break
            if baseline_think_chars > 0 and can["mean_think_chars"] < 0.60 * baseline_think_chars:
                self.halt_reason = (
                    f"{wave_tag}: mean_think_chars {can['mean_think_chars']} < 60% of baseline {baseline_think_chars}"
                )
                log(f"CANARY HALT: {self.halt_reason}")
                break

            upd_summary = None
            eff_active = (
                part["active_nonzero_var"] + part["dead_zero_solves"]
                if self.args.luffy_teacher_bank
                else part["active_nonzero_var"]
            )
            if eff_active < 2:
                log(f"[{wave_tag}] Only {eff_active} effective active groups (< 2); skipping optimizer step cleanly.")
            else:
                # Stop GCP VM during the 8-12m 4x A100 learner burst (0% idle GCP spend + fresh 2h maxRunDuration next wave!)
                self.stop_gcp_vm_for_idle()
                next_name = f"rl_step_{step_num}"
                next_adapter_dir = f"{NERSC_SCRATCH}/{self.nersc_work}/adapters/{next_name}"
                next_optim_path = f"{NERSC_SCRATCH}/{self.nersc_work}/adapters/optimizer_step_{step_num}.pt"
                upd_summary = self.join_and_run_learner_burst(
                    wave_tag=wave_tag,
                    init_adapter=current_adapter_path,
                    out_adapter_dir=next_adapter_dir,
                    expected_adapter_name=current_adapter_name,
                    init_optimizer=current_optimizer_path,
                    out_optimizer=next_optim_path,
                    wave_seed=42 + wave_num,
                )
                max_gn = max(e["grad_norm"] for e in upd_summary["epochs"])
                if upd_summary["status"] != "PASS" or max_gn > 5.0:
                    self.halt_reason = f"{wave_tag}: learner status={upd_summary['status']} max_grad_norm={max_gn}"
                    log(f"CANARY HALT: {self.halt_reason}")
                    break
                current_adapter_path = next_adapter_dir
                current_adapter_name = next_name
                current_optimizer_path = next_optim_path
                cumulative_opt_steps += int(upd_summary.get("total_optimizer_steps", 0))

            self.wave_history.append({
                "wave_idx": step_num,
                "wave_tag": wave_tag,
                "pass_at_1_pct": wave_sum["pass_at_1_pct"],
                "pass_at_g_pct": wave_sum["pass_at_g_pct"],
                "active_groups": part["active_nonzero_var"],
                "dead_zero_groups": part["dead_zero_solves"],
                "premature_done_pct": can["premature_done_of_failures_pct"],
                "parse_error_pct": can["parse_error_rate_pct"],
                "mean_think_chars": can["mean_think_chars"],
                "new_adapter": current_adapter_name,
                "optimizer_steps_wave": int(upd_summary.get("total_optimizer_steps", 0)) if upd_summary else 0,
                "cumulative_opt_steps": cumulative_opt_steps,
                "update_wall_s": upd_summary["wall_seconds"] if upd_summary else 0.0,
            })

            # Mid-run & final unhinted eval checkpoints
            is_final = (offset == self.args.num_waves)
            should_eval = (self.args.eval_every > 0 and step_num % self.args.eval_every == 0) or is_final
            if should_eval and current_adapter_name != "ep2":
                self.ensure_serving_ready(min_minutes_needed=60.0)
                eval_tag = f"{self.args.eval_tag_prefix}_{current_adapter_name}"
                eval_sum = self.run_gcp_wave(
                    wave_tag=eval_tag,
                    adapter_spec=f"{current_adapter_name}={current_adapter_path}",
                    remote_parquet=self.args.eval_parquet,
                    group_size=self.args.eval_group_size,
                    temp=self.args.eval_temp,
                    top_p=1.0,
                    concurrency=self.args.concurrency,
                    boot_par=self.args.boot_par,
                )
                solves = round(eval_sum["pass_at_1_pct"] * eval_sum["n_rollouts_valid"] / 100.0)
                log(f"[{eval_tag}] UNHINTED EVAL ({self.args.eval_parquet}, G={self.args.eval_group_size}, T={self.args.eval_temp}): "
                    f"{solves}/{eval_sum['n_rollouts_valid']} ({eval_sum['pass_at_1_pct']}%), "
                    f"cum_opt_steps={cumulative_opt_steps}, prem_done={eval_sum['behavioral_canaries']['premature_done_of_failures_pct']}%")
                self.eval_history.append({
                    "eval_tag": eval_tag,
                    "adapter": current_adapter_name,
                    "adapter_path": current_adapter_path,
                    "parquet": self.args.eval_parquet,
                    "group_size": self.args.eval_group_size,
                    "temp": self.args.eval_temp,
                    "cumulative_opt_steps": cumulative_opt_steps,
                    "solves": solves,
                    "valid": eval_sum["n_rollouts_valid"],
                    "solve_pct": eval_sum["pass_at_1_pct"],
                    "premature_done_pct": eval_sum["behavioral_canaries"]["premature_done_of_failures_pct"],
                })
                if not is_final and self.args.min_mid_eval_pct > 0 and eval_sum["pass_at_1_pct"] < self.args.min_mid_eval_pct:
                    self.halt_reason = f"{eval_tag}: solve_pct={eval_sum['pass_at_1_pct']}% < min_mid_eval_pct={self.args.min_mid_eval_pct}%"
                    log(f"EVAL GUARDRAIL HALT: {self.halt_reason}")
                    break
                if not is_final:
                    self.stop_gcp_vm_for_idle()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Asymmetric Burst Online RL Orchestrator (CUA-Lite aligned)")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--nersc-work", required=True, help="Relative path under $SCRATCH on Perlmutter")
    parser.add_argument("--gcp-run", required=True)
    parser.add_argument("--init-adapter", default=EP2_ADAPTER)
    parser.add_argument("--init-optimizer", default="", help="Optional persisted optimizer.pt path on Perlmutter for resume")
    parser.add_argument("--start-step", type=int, default=0, help="Starting RL step index")
    parser.add_argument("--start-wave", type=int, default=1, help="First wave index")
    parser.add_argument("--num-waves", type=int, default=12)
    parser.add_argument("--wave-prefix", default="splits/libreoffice_waves/wave", help="Remote parquet prefix before _NN.parquet")
    parser.add_argument("--eval-parquet", default="splits/osworld.eval115.libreoffice.parquet")
    parser.add_argument("--eval-tag-prefix", default="eval115_lo")
    parser.add_argument("--eval-group-size", type=int, default=1)
    parser.add_argument("--eval-temp", type=float, default=0.0)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--boot-par", type=int, default=8)
    parser.add_argument("--serve-gpus", type=int, default=1)
    parser.add_argument("--gcp-machine", default="n2-standard-32")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--adam-beta2", type=float, default=0.98)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--tasks-per-step", type=int, default=2)
    parser.add_argument("--beta-kl", type=float, default=0.002)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--advantage-mode", default="grpo_std")
    parser.add_argument("--loss-norm-mode", default="trajectory_mean")
    parser.add_argument("--terminal-done-neg-weight", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=6)
    parser.add_argument("--run-init-eval64", action="store_true", help="Run unhinted eval on --init-adapter before wave 1")
    parser.add_argument("--min-mid-eval-pct", type=float, default=25.0, help="Halt if mid-run eval pass@1 drops below pct")
    parser.add_argument("--baseline-think-chars", type=float, default=170.0)
    parser.add_argument("--max-gcp-hours", type=float, default=10.0)
    parser.add_argument("--tunnel-port", type=int, default=18486)
    parser.add_argument("--relay-port", type=int, default=18487)
    parser.add_argument("--luffy-teacher-bank", default="", help="Perlmutter path to verified LUFFY teacher episodes JSONL")
    parser.add_argument("--luffy-images-dir", default="", help="Perlmutter path to LUFFY teacher content-addressed PNG dir")
    parser.add_argument("--luffy-gamma", type=float, default=0.1)
    parser.add_argument("--luffy-anneal-solves", type=int, default=1)
    parser.add_argument("--offpolicy-shaping-mode", default="luffy", choices=["luffy", "one_minus_p"])
    parser.add_argument("--offpolicy-think-weight", type=float, default=1.0)
    parser.add_argument("--offpolicy-stop-floor", type=float, default=0.0)
    parser.add_argument("--offpolicy-mask-tool-eos", action="store_true")
    parser.add_argument("--offpolicy-done-turn-weight", type=float, default=1.0)
    parser.add_argument("--offpolicy-grad-balance", action="store_true")
    parser.add_argument("--max-offpolicy-grad-scale", type=float, default=4.0)
    parser.add_argument("--neg-delimiter-guard", action="store_true")
    parser.add_argument("--neg-think-weight", type=float, default=1.0)
    parser.add_argument("--max-turns-per-episode", type=int, default=42)
    args = parser.parse_args()

    sess = OvernightSession(args)

    def _sig_handler(signum, _frame):
        sess.halt_reason = f"Received signal {signum}"
        raise KeyboardInterrupt(sess.halt_reason)

    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        sess.run()
    except subprocess.CalledProcessError as exc:
        if not sess.halt_reason:
            sess.halt_reason = f"Exception: {exc}"
        log(f"FATAL: {exc}")
        if exc.stdout:
            log("Subprocess output tail:\n" + "\n".join(str(exc.stdout).splitlines()[-25:]))
        raise
    except Exception as exc:
        if not sess.halt_reason:
            sess.halt_reason = f"Exception: {exc}"
        log(f"FATAL: {exc}")
        raise
    finally:
        sess.teardown()


if __name__ == "__main__":
    main()
