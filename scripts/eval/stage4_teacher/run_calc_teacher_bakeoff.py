#!/usr/bin/env python3
"""Stage 4 Calc Teacher Bake-Off Orchestrator (46 official eval115 LibreOffice Calc tasks).

Runs both open-weight teachers sequentially on ONE 4x A100-80GB Perlmutter allocation:
  Arm 1: Qwen/Qwen3.8-27B           (DP=4, thinking=OFF, desktop.use.highr.i1.yaml)
  Arm 2: Qwen/Qwen3.8-Flash-Next-FP8 (TP=4+EP=4, thinking=ON, desktop.use.highr.i1.reasoning.yaml)

Features:
  - Zero-idle GCP lifecycle: VM stays TERMINATED while Arm 1 boots; docker prune overlaps Arm 2 boot.
  - Full trace capture: Perlmutter saves turns + logprobs + dedup PNGs; local pulls traces-text.tar.gz.
  - Built-in OPD prompt_logprobs probe receipt for both teachers.
  - Guaranteed teardown (Slurm scancel ONLY our job, tunnel/relay cleanup, GCP STOP + restore n2-standard-4).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from typing import Any

REPO = Path(__file__).resolve().parents[3]
STAGE1_DIR = REPO / "scripts" / "eval" / "stage1_slora"
STAGE3_DIR = REPO / "scripts" / "eval" / "stage3_rl"
STAGE4_DIR = REPO / "scripts" / "eval" / "stage4_teacher"

GCP_PROJECT = os.environ.get("G1_GCP_PROJECT", "your-gcp-project-1")
GCP_ZONE = os.environ.get("G1_GCP_ZONE", "us-central1-a")
GCP_VM = os.environ.get("G1_GCP_VM", "g1-harbor-cpu")
NERSC_USER = os.environ.get("G1_NERSC_USER", "YOUR_NERSC_USER")
NERSC_GPU_ACCOUNT = os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")
NSSH = [
    "ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
    "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
    "perlmutter",
]
GSSH = [
    "gcloud", "compute", "ssh", GCP_VM,
    f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
    "--tunnel-through-iap", "--strict-host-key-checking=yes",
    "--ssh-flag=-o ConnectTimeout=25", "--ssh-flag=-o ServerAliveInterval=30", "--ssh-flag=-o ServerAliveCountMax=3",
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def atomic_write(path: Path, text: str) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_cmd(cmd: list[str], *, check: bool = True, timeout: int | None = None, capture: bool = True, input_bytes: bytes | None = None):
    env = os.environ.copy()
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    return subprocess.run(
        cmd,
        check=check,
        timeout=timeout,
        input=input_bytes,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        env=env,
    )


def nersc_exec(script: str, *, check: bool = True, timeout: int = 120) -> str:
    res = run_cmd(NSSH + [script], check=check, timeout=timeout)
    return (res.stdout or b"").decode("utf-8", errors="replace")


def gcp_ssh(command: str, *, extra_flags: list[str] | None = None, check: bool = True, timeout: int = 300, retries: int = 3) -> subprocess.CompletedProcess:
    cmd = list(GSSH)
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.append(f"--command={command}")
    last = None
    for attempt in range(1, retries + 1):
        res = run_cmd(cmd, check=False, timeout=timeout)
        last = res
        if res.returncode == 0 or not check:
            return res
        log(f"gssh retry {attempt}/{retries} rc={res.returncode}")
        time.sleep(3 * attempt)
    raise subprocess.CalledProcessError(last.returncode, cmd, output=last.stdout)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


class TeacherBakeoffSession:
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
        self.token = self.token_path.read_text(encoding="utf-8").strip()
        self.slurm_job_id: str | None = None
        self.compute_node: str | None = None
        self.tunnel_proc: subprocess.Popen | None = None
        self.relay_proc: subprocess.Popen | None = None
        self.gcp_started = False
        self.gcp_ever_started = False
        self.results: dict[str, Any] = {}

    def stage_perlmutter_scripts(self) -> None:
        log(f"Staging Stage 4 teacher scripts to Perlmutter $SCRATCH/{self.nersc_work}...")
        nersc_exec(f'mkdir -p "$SCRATCH/{self.nersc_work}" && rm -f "$SCRATCH/{self.nersc_work}"/ready-* "$SCRATCH/{self.nersc_work}"/done-* "$SCRATCH/{self.nersc_work}"/skip-*')
        files = [
            (STAGE4_DIR / "serve_teacher_vllm.py", "serve_teacher_vllm.py"),
            (STAGE4_DIR / "serve_node_teachers.sh", "serve_node_teachers.sh"),
            (STAGE1_DIR / "dp_router.py", "dp_router.py"),
        ]
        for local_p, remote_name in files:
            data = local_p.read_bytes()
            subprocess.run(
                NSSH + [f'cat > "$SCRATCH/{self.nersc_work}/{remote_name}" && chmod +x "$SCRATCH/{self.nersc_work}/{remote_name}"'],
                input=data, check=True, timeout=60,
            )
        subprocess.run(
            NSSH + [f'umask 077 && cat > "$SCRATCH/{self.nersc_work}/endpoint-token"'],
            input=(self.token + "\n").encode("utf-8"), check=True, timeout=30,
        )
        if self.args.skip_27b:
            nersc_exec(f'touch "$SCRATCH/{self.nersc_work}/skip-qwen38_27b"')
        if self.args.skip_flash_next:
            nersc_exec(f'touch "$SCRATCH/{self.nersc_work}/skip-flash_next_fp8"')

    def allocate_interactive_4x_80g(self, *, wall: str = "02:00:00") -> str:
        """Allocate 4x A100-80GB immediately via Perlmutter interactive QOS (must use salloc, not sbatch!)."""
        salloc_log = f"$SCRATCH/{self.nersc_work}/salloc-tchr-{int(time.time())}.log"
        jname = "g1-s4-tchr"
        log(f"Allocating 4x A100-80GB via salloc -q interactive ({wall})...")
        nersc_exec(
            f'(setsid nohup salloc -A {NERSC_GPU_ACCOUNT} -C "gpu&hbm80g" -q interactive '
            f'--nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --time={wall} -J {jname} '
            f'bash -lc "srun --ntasks=1 --gpus-per-task=4 bash \\$SCRATCH/{self.nersc_work}/serve_node_teachers.sh \\$SCRATCH/{self.nersc_work}" '
            f'> {salloc_log} 2>&1 < /dev/null &) >/dev/null 2>&1',
            timeout=60,
        )
        # Discover allocated job ID from squeue
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            out = nersc_exec(f'squeue -u {NERSC_USER} -n {jname} -h -o "%i %T %N"', check=False, timeout=45)
            for ln in out.splitlines():
                parts = ln.strip().split()
                if len(parts) >= 2 and parts[0].isdigit():
                    jid = parts[0]
                    self.slurm_job_id = jid
                    atomic_write(self.run_dir / "slurm_job_id.log", jid + "\n")
                    log(f"Allocated 4x A100-80GB interactive Slurm job={jid} state={parts[1]} node={parts[2] if len(parts) > 2 else '?'}")
                    return jid
            time.sleep(3)
        tail = nersc_exec(f'tail -n 30 {salloc_log} 2>/dev/null || true', check=False)
        raise RuntimeError(f"Interactive 4x A100-80GB salloc did not appear in squeue!\n{tail}")

    def stop_gcp_for_idle(self) -> None:
        if not self.gcp_started:
            return
        log("Stopping GCP VM during Slurm wait (0% idle GCP spend)...")
        run_cmd([
            "gcloud", "compute", "instances", "stop", GCP_VM,
            f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
        ], check=False, timeout=180)
        self.gcp_started = False

    def pull_telemetry_and_cancel_current_job(self) -> None:
        if not self.slurm_job_id:
            return
        jid = self.slurm_job_id
        try:
            csv_txt = nersc_exec(f'cat "$SCRATCH/{self.nersc_work}/gpu-telemetry-{jid}.csv" 2>/dev/null || true', check=False, timeout=45)
            if "timestamp" in csv_txt:
                (self.run_dir / f"gpu-telemetry-{jid}.csv").write_text(
                    csv_txt[csv_txt.index("timestamp"):], encoding="utf-8"
                )
        except Exception:
            pass
        nersc_exec(f'scancel {jid} 2>/dev/null || true', check=False, timeout=30)
        self.slurm_job_id = None

    def wait_for_arm_ready(self, arm: str, timeout_s: int = 1200) -> str:
        log(f"Waiting for Perlmutter ready-{arm} (job={self.slurm_job_id}, timeout={timeout_s}s)...")
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            out = nersc_exec(
                f'if [ -f "$SCRATCH/{self.nersc_work}/ready-{arm}" ]; then cat "$SCRATCH/{self.nersc_work}/ready-{arm}"; '
                f'else st=$(squeue -h -j {self.slurm_job_id} -o "%T %M %R" 2>/dev/null | head -n 1); '
                f'if [ -n "$st" ]; then echo "STATE:$st"; else echo "STATE:GONE"; fi; fi',
                check=False, timeout=45,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            tail = lines[-1] if lines else ""
            if tail.startswith(f"READY {arm} "):
                parts = tail.split()
                node = parts[2]
                self.compute_node = node
                log(f"Perlmutter {arm} READY on {node}:{parts[3]}!")
                # Pull smoke + OPD probe receipt
                smoke_txt = nersc_exec(f'cat "$SCRATCH/{self.nersc_work}/smoke-{arm}.json" 2>/dev/null || true', check=False)
                if "{" in smoke_txt:
                    smoke_json = smoke_txt[smoke_txt.index("{"):]
                    (self.run_dir / f"smoke-{arm}.json").write_text(smoke_json, encoding="utf-8")
                    try:
                        sd = json.loads(smoke_json)
                        log(f"[{arm}] Smoke: has_tool_call={sd.get('has_tool_call')}, has_think_close={sd.get('has_think_close')}, "
                            f"gen_dt={sd.get('gen_latency_s')}s, opd_probe={sd.get('opd_prompt_logprobs_probe')}")
                    except Exception:
                        pass
                return node
            if "STATE:GONE" in tail:
                err_tail = nersc_exec(f'tail -n 60 "$SCRATCH/{self.nersc_work}"/salloc-tchr-*.log "$SCRATCH/{self.nersc_work}/slurm-{self.slurm_job_id}.out" 2>/dev/null || true', check=False)
                raise RuntimeError(f"Slurm job {self.slurm_job_id} exited before ready-{arm}!\n{err_tail}")
            if int(time.monotonic() - t0) % 30 < 6:
                log(f"  still waiting for ready-{arm}: {tail}")
            time.sleep(6)
        raise TimeoutError(f"Timed out waiting for ready-{arm}")

    def start_tunnel_and_relay(self, node: str) -> None:
        self.stop_tunnel_and_relay()
        tport = self.args.tunnel_port
        rport = self.args.relay_port
        self.tunnel_proc = subprocess.Popen(
            [
                "ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
                "-L", f"127.0.0.1:{tport}:{node}:18186",
                "perlmutter",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        arm_file = self.run_dir / "current-arm.log"
        if not arm_file.exists():
            atomic_write(arm_file, "init\n")
        relay_log = (self.run_dir / "relay.log").open("ab")
        relay_env = os.environ.copy()
        if self.args.reject_invalid_keys:
            relay_env["G1_REJECT_INVALID_KEYS"] = "1"
        self.relay_proc = subprocess.Popen(
            [
                sys.executable, str(STAGE1_DIR / "relay.py"),
                str(self.token_path),
                str(self.run_dir / "model-requests.jsonl"),
                str(arm_file),
                str(tport),
                str(rport),
            ],
            stdout=relay_log, stderr=relay_log,
            env=relay_env,
        )
        for _ in range(30):
            res = run_cmd(["curl", "-fsS", "--max-time", "3", f"http://127.0.0.1:{rport}/health"], check=False)
            if res.returncode == 0:
                log(f"Tunnel + relay healthy on 127.0.0.1:{rport} -> {node}:18186")
                return
            time.sleep(1)
        raise RuntimeError("Tunnel/relay failed health check")

    def stop_tunnel_and_relay(self) -> None:
        for proc in (self.relay_proc, self.tunnel_proc):
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self.relay_proc = None
        self.tunnel_proc = None

    def ensure_gcp_ready_and_stage_calc46(self) -> None:
        log("Starting & staging GCP n2-standard-32 + filtering 46 Calc tasks...")
        # Resize to n2-standard-32 if terminated, start VM
        st = run_cmd([
            "gcloud", "compute", "instances", "describe", GCP_VM,
            f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}",
            "--format=value(status,machineType.basename())",
        ]).stdout.decode().strip().split()
        status, mtype = (st[0], st[1]) if len(st) >= 2 else ("UNKNOWN", "")
        if status == "TERMINATED" and mtype != "n2-standard-32":
            self.gcp_ever_started = True
            run_cmd([
                "gcloud", "compute", "instances", "set-machine-type", GCP_VM,
                f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
                "--machine-type=n2-standard-32",
            ])
        if status != "RUNNING":
            self.gcp_ever_started = True
            last_start = None
            for s_try in range(1, 4):
                r_st = run_cmd([
                    "gcloud", "compute", "instances", "start", GCP_VM,
                    f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
                ], check=False, timeout=180)
                last_start = r_st
                if r_st.returncode == 0:
                    break
                log(f"Transient GCP instances start error (attempt {s_try}/3 rc={r_st.returncode}); retrying in {8 * s_try}s...")
                time.sleep(8 * s_try)
            else:
                raise subprocess.CalledProcessError(last_start.returncode, ["gcloud", "compute", "instances", "start"], output=last_start.stdout)
        self.gcp_started = True
        self.gcp_ever_started = True
        # Wait for SSH (cold VM start can take 20-45s before sshd accepts IAP connections)
        time.sleep(8)
        ssh_ready = False
        for attempt in range(1, 20):
            try:
                r = gcp_ssh("echo GCP_SSH_OK", check=False, timeout=45, retries=1)
                if r.returncode == 0:
                    ssh_ready = True
                    break
            except subprocess.TimeoutExpired:
                log(f"  GCP SSH cold-boot wait attempt {attempt}/19 timed out; retrying...")
            time.sleep(4)
        if not ssh_ready:
            raise RuntimeError("GCP VM SSH never became ready after 19 attempts")
        # Upload YAML configs + hardened stage4 rollout runner (with os._exit(0) hang fix) to ~/g1-stage3-rl/
        yaml_uploads: list[tuple[Path, str]] = [
            (STAGE1_DIR / "desktop.use.highr.i1.yaml", "desktop.use.highr.i1.yaml"),
            (STAGE1_DIR / "desktop.use.highr.i1.reasoning.yaml", "desktop.use.highr.i1.reasoning.yaml"),
        ]
        flash_yaml_path = Path(self.args.flash_yaml).resolve()
        if flash_yaml_path.name not in {name for _, name in yaml_uploads}:
            yaml_uploads.append((flash_yaml_path, flash_yaml_path.name))
        for local_p, remote_name in yaml_uploads:
            data = local_p.read_bytes()
            subprocess.run(
                GSSH + [f"--command=cat > \"$HOME/g1-stage3-rl/{remote_name}\""],
                input=data, check=True, timeout=60,
            )
        stage4_runner = REPO / "scripts" / "eval" / "stage4_multiapp" / "run_rollout_stage4.py"
        if stage4_runner.is_file():
            subprocess.run(
                GSSH + ["--command=cat > \"$HOME/g1-stage3-rl/run_rollout_stage4.py\" && chmod +x \"$HOME/g1-stage3-rl/run_rollout_stage4.py\""],
                input=stage4_runner.read_bytes(), check=True, timeout=60,
            )
        if self.args.extra_tasks_jsonl:
            for raw_jl in [x.strip() for x in self.args.extra_tasks_jsonl.split(":") if x.strip()]:
                local_jl = Path(raw_jl).resolve()
                subprocess.run(
                    GSSH + [f"--command=mkdir -p \"$HOME/g1-stage3-rl/splits\" && cat > \"$HOME/g1-stage3-rl/splits/{local_jl.name}\""],
                    input=local_jl.read_bytes(), check=True, timeout=90,
                )
                log(f"GCP staging: uploaded extra tasks JSONL {local_jl.name} -> splits/{local_jl.name}")
        # Stage target parquet(s) on GCP: comma-separated --prompt-parquet (for sharded Calc harvest)
        # or default 46-task Calc eval slice from osworld.eval115.libreoffice.parquet.
        if self.args.prompt_parquet:
            for raw_pq in [x.strip() for x in self.args.prompt_parquet.split(",") if x.strip()]:
                local_pq = Path(raw_pq).resolve()
                remote_pq_name = local_pq.name
                subprocess.run(
                    GSSH + [f"--command=mkdir -p \"$HOME/g1-stage3-rl/splits\" && cat > \"$HOME/g1-stage3-rl/splits/{remote_pq_name}\""],
                    input=local_pq.read_bytes(), check=True, timeout=90,
                )
                log(f"GCP staging: uploaded custom prompt parquet {local_pq.name} -> splits/{remote_pq_name}")
        else:
            prep_py = r"""
import pandas as pd
from pathlib import Path
src = Path.home() / "g1-stage3-rl/splits/osworld.eval115.libreoffice.parquet"
dst = Path.home() / "g1-stage3-rl/splits/osworld.eval46.calc.parquet"
df = pd.read_parquet(src)
if "metadata" in df.columns:
    mask = df["metadata"].apply(lambda m: "libreoffice_calc" in str(m.get("env_key", "") if isinstance(m, dict) else m))
elif "task_id" in df.columns:
    mask = df["task_id"].astype(str).str.contains("libreoffice_calc")
else:
    raise RuntimeError(f"Unexpected parquet columns: {list(df.columns)}")
calc = df[mask].reset_index(drop=True)
assert len(calc) == 46, f"Expected 46 Calc tasks, got {len(calc)} (cols={list(df.columns)})"
calc.to_parquet(dst, index=False)
print(f"STAGED_CALC46 rows={len(calc)} path={dst}")
"""
            res = gcp_ssh(f'"$HOME/g1-public-five-20261126/cua/.venv/bin/python" - <<\'PY\'\n{prep_py}\nPY', timeout=90)
            log("GCP staging: " + (res.stdout or b"").decode(errors="replace").strip().splitlines()[-1])

    def prune_gcp_docker(self) -> None:
        log("Pruning GCP Docker containers/volumes cleanly...")
        gcp_ssh(
            'orphans=$(sudo -n docker ps -aq --filter name=lite-env); '
            'if [ -n "$orphans" ]; then sudo -n docker rm -f -v $orphans >/dev/null; fi; '
            'sudo -n docker system prune -f --volumes >/dev/null 2>&1 || true',
            check=False, timeout=90, retries=2,
        )

    def run_arm(
        self,
        arm_id: str,
        served_name: str,
        yaml_name: str,
        concurrency: int = 32,
        boot_par: int = 8,
        remote_parquet_name: str | None = None,
    ) -> dict[str, Any]:
        arm_dir = self.run_dir / "arms" / arm_id
        arm_dir.mkdir(parents=True, exist_ok=True)
        atomic_write(self.run_dir / "current-arm.log", f"{arm_id}\n")
        rport = self.args.relay_port

        if remote_parquet_name:
            remote_pq = remote_parquet_name
        elif self.args.prompt_parquet:
            remote_pq = Path(self.args.prompt_parquet.split(",")[0].strip()).name
        else:
            remote_pq = "osworld.eval46.calc.parquet"
        extra_jl_env = ""
        if self.args.extra_tasks_jsonl:
            remote_jls = ":".join(
                f"$stage/splits/{Path(x.strip()).name}"
                for x in self.args.extra_tasks_jsonl.split(":")
                if x.strip()
            )
            extra_jl_env = f'G1_EXTRA_TASKS_JSONL="{remote_jls}" '
        self.prune_gcp_docker()
        remote_cmd = f"""
set -euo pipefail
stage="$HOME/g1-stage3-rl"
suite="$HOME/g1-public-five-20261126/cua"
proc="$HOME/g1-public-five-20261126/processor"
out="$stage/{self.gcp_run}/{arm_id}"
mkdir -p "$out"
curl -fsS --max-time 6 http://127.0.0.1:30012/v1/models | grep -q "{served_name}"
sudo -n "$suite/.venv/bin/python" "$stage/vm-sampler.py" >> "$out/vm.jsonl" &
sampler=$!
cleanup_remote() {{
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
}}
trap cleanup_remote EXIT
cd "$suite"
sudo -n env \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    {extra_jl_env}G1_BOOT_PARALLELISM={boot_par} G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \
    timeout --signal=TERM --kill-after=30 {int(self.args.rollout_timeout)} \
    "$suite/.venv/bin/python" "$stage/run_rollout_stage4.py" \
    --model-id Qwen/Qwen3.5-4B --model-path "$proc" \
    --env-id lite.osworld --sglang-server-url http://127.0.0.1:30012 \
    --prompt-data "$stage/splits/{remote_pq}" \
    --group-size {int(self.args.group_size)} --seed {int(self.args.seed)} --concurrency {concurrency} \
    --config-path "$stage/{yaml_name}" \
    --sampling-kwargs '{{"temperature":{float(self.args.temperature)},"top_p":{float(self.args.top_p)},"max_new_tokens":{int(self.args.max_new_tokens)}}}' \
    --log-root "$out/rollout" --save-video false \
    --min-valid-frac 0.85 --max-attempts 3
"""
        log(f"[{arm_id}] Launching 46-task Calc eval (served={served_name}, yaml={yaml_name}, c={concurrency}, boot_par={boot_par})...")
        t0 = time.monotonic()
        res = gcp_ssh(
            remote_cmd,
            extra_flags=["--ssh-flag=-o ExitOnForwardFailure=yes", f"--ssh-flag=-R 127.0.0.1:30012:127.0.0.1:{rport}"],
            check=False, timeout=3900, retries=1,
        )
        dt = round(time.monotonic() - t0, 1)
        (arm_dir / "rollout-stdout.log").write_bytes(res.stdout or b"")
        log(f"[{arm_id}] Finished rollout rc={res.returncode} wall={dt}s")

        # Pull lightweight text-only trace archive locally (Perlmutter already captured full turns + dedup PNGs!)
        tar_proc = subprocess.run(
            GSSH + [f"--command=cd \"$HOME/g1-stage3-rl/{self.gcp_run}/{arm_id}\" && sudo -n tar --exclude='*.png' --exclude='*.jpg' --exclude='*.mp4' -czf - --ignore-failed-read vm.jsonl rollout"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180,
        )
        if tar_proc.stdout:
            (arm_dir / "traces-text.tar.gz").write_bytes(tar_proc.stdout)
        (arm_dir / "traces-copy.log").write_bytes(tar_proc.stderr or b"")

        # Analyze arm
        summary_path = arm_dir / "wave-summary.json"
        if (arm_dir / "traces-text.tar.gz").exists() and (arm_dir / "traces-text.tar.gz").stat().st_size > 100:
            run_cmd([
                sys.executable, str(STAGE3_DIR / "analyze_wave.py"),
                "--traces", str(arm_dir / "traces-text.tar.gz"),
                "--out-summary", str(summary_path),
            ], check=False, timeout=120)

        if not summary_path.exists():
            raise RuntimeError(f"[{arm_id}] Missing wave-summary.json (rc={res.returncode})")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["wall_seconds"] = dt
        summary["rc"] = res.returncode
        solves = sum(1 for x in summary["per_task"] if x["solved"] >= 1)
        bc = summary["behavioral_canaries"]
        log(
            f"[{arm_id}] RESULT: {solves}/{summary['n_tasks']} ({summary['pass_at_1_pct']}%), "
            f"MER={summary['mer_pct']}%, valid={summary['valid_rate_pct']}%, "
            f"prem_done={bc['premature_done_of_failures_pct']}%, "
            f"max_steps={bc['max_steps_of_failures_pct']}%, "
            f"parse_err={bc['parse_error_rate_pct']}%, think={bc['mean_think_chars']}"
        )
        return summary

    def write_comparison(self) -> None:
        base_waves = REPO / "output/stage3-rl/lo-spec-grpo-20261129/waves"
        ep2_all = json.loads((base_waves / "eval115_lo_ep2/wave-summary.json").read_text())
        s12_all = json.loads((base_waves / "eval115_lo_rl_step_12/wave-summary.json").read_text())
        ep2_calc = {x["task_id"]: x for x in ep2_all["per_task"] if x["domain"] == "libreoffice_calc"}
        s12_calc = {x["task_id"]: x for x in s12_all["per_task"] if x["domain"] == "libreoffice_calc"}
        both_fail_ids = {tid for tid in ep2_calc if ep2_calc[tid]["solved"] == 0 and s12_calc[tid]["solved"] == 0}
        regr_ids = {tid for tid in ep2_calc if ep2_calc[tid]["solved"] >= 1 and s12_calc[tid]["solved"] == 0}

        report: dict[str, Any] = {
            "slurm_job_id": self.slurm_job_id,
            "baselines": {
                "ep2_calc": sum(1 for x in ep2_calc.values() if x["solved"] >= 1),
                "rl_step_12_calc": sum(1 for x in s12_calc.values() if x["solved"] >= 1),
                "n_tasks": len(ep2_calc),
                "n_both_fail": len(both_fail_ids),
                "n_regressions": len(regr_ids),
            },
            "arms": {},
        }
        # Include any previously completed arms in self.run_dir/arms/*/wave-summary.json
        all_arms = dict(self.results)
        arms_root = self.run_dir / "arms"
        if arms_root.exists():
            for adir in sorted(arms_root.iterdir()):
                sp = adir / "wave-summary.json"
                if sp.exists() and adir.name not in all_arms:
                    try:
                        all_arms[adir.name] = json.loads(sp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
        for arm_id, s in all_arms.items():
            tm = {x["task_id"]: x for x in s["per_task"]}
            wins_ep2 = sum(1 for tid in ep2_calc if ep2_calc[tid]["solved"] == 0 and tm.get(tid, {}).get("solved", 0) >= 1)
            loss_ep2 = sum(1 for tid in ep2_calc if ep2_calc[tid]["solved"] >= 1 and tm.get(tid, {}).get("solved", 0) == 0)
            solves = sum(1 for x in s["per_task"] if x["solved"] >= 1)
            solved_both_fail = sum(1 for tid in both_fail_ids if tm.get(tid, {}).get("solved", 0) >= 1)
            solved_regr = sum(1 for tid in regr_ids if tm.get(tid, {}).get("solved", 0) >= 1)
            report["arms"][arm_id] = {
                "solves": solves,
                "n_tasks": s["n_tasks"],
                "pass_at_1_pct": s["pass_at_1_pct"],
                "mer_pct": s["mer_pct"],
                "valid_rate_pct": s["valid_rate_pct"],
                "wall_seconds": s.get("wall_seconds"),
                "behavioral_canaries": s["behavioral_canaries"],
                "vs_ep2_wins": wins_ep2,
                "vs_ep2_losses": loss_ep2,
                "vs_ep2_mcnemar_p": round(mcnemar_exact(wins_ep2, loss_ep2), 4),
                "cracked_both_fail": f"{solved_both_fail}/{len(both_fail_ids)}",
                "solved_step12_regressions": f"{solved_regr}/{len(regr_ids)}",
            }
        out_p = self.run_dir / "bakeoff-summary.json"
        atomic_write(out_p, json.dumps(report, indent=2) + "\n")
        log(f"Wrote bakeoff-summary.json -> {out_p}")

    def teardown(self) -> None:
        log("=== GUARANTEED TEARDOWN STARTING ===")
        self.stop_tunnel_and_relay()
        if self.slurm_job_id and not self.args.keep_slurm_alive:
            try:
                nersc_exec(
                    f'touch "$SCRATCH/{self.nersc_work}/done-qwen38_27b" "$SCRATCH/{self.nersc_work}/done-flash_next_fp8" 2>/dev/null || true; '
                    f'scancel {self.slurm_job_id} 2>/dev/null || true',
                    check=False, timeout=30,
                )
            except Exception as exc:
                log(f"Warning cancelling Slurm {self.slurm_job_id}: {exc}")
        elif self.slurm_job_id and self.args.keep_slurm_alive:
            log(f"Keeping Perlmutter Slurm job={self.slurm_job_id} warm (--keep-slurm-alive set).")
        if self.gcp_ever_started and not self.args.keep_gcp_alive:
            try:
                run_cmd([
                    "gcloud", "compute", "instances", "stop", GCP_VM,
                    f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
                ], check=False, timeout=180)
                run_cmd([
                    "gcloud", "compute", "instances", "set-machine-type", GCP_VM,
                    f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}", "--quiet",
                    "--machine-type=n2-standard-4",
                ], check=False, timeout=120)
                st = run_cmd([
                    "gcloud", "compute", "instances", "describe", GCP_VM,
                    f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}",
                    "--format=value(status,machineType.basename())",
                ], check=False, timeout=45).stdout.decode().strip()
                log(f"GCP final status: {st}")
            except Exception as exc:
                log(f"Warning tearing down GCP: {exc}")
        elif self.gcp_ever_started and self.args.keep_gcp_alive:
            log("Keeping GCP VM running (--keep-gcp-alive set) for immediate next shard.")
        # Pull GPU telemetry CSV from Perlmutter if present
        if self.slurm_job_id:
            try:
                csv_txt = nersc_exec(f'cat "$SCRATCH/{self.nersc_work}/gpu-telemetry-{self.slurm_job_id}.csv" 2>/dev/null || true', check=False, timeout=45)
                if "timestamp" in csv_txt:
                    (self.run_dir / f"gpu-telemetry-{self.slurm_job_id}.csv").write_text(
                        csv_txt[csv_txt.index("timestamp"):], encoding="utf-8"
                    )
            except Exception:
                pass
        log("=== TEARDOWN COMPLETE ===")

    def run(self) -> None:
        if self.args.attach_job:
            self.slurm_job_id = str(self.args.attach_job)
            log(f"Attaching to already-running Perlmutter Slurm job={self.slurm_job_id} (zero reboot)!")
        else:
            self.stage_perlmutter_scripts()
            # Allocate ONE 4x A100-80GB interactive node immediately (allocated in ~5-15s!)
            self.allocate_interactive_4x_80g(wall=self.args.wall)

        # ARM 1: Qwen3.8-27B (DP=4 x TP=1 across all 4x A100-80GB)
        if not self.args.skip_27b:
            node = self.wait_for_arm_ready("qwen38_27b", timeout_s=900)
            self.start_tunnel_and_relay(node)
            self.ensure_gcp_ready_and_stage_calc46()
            self.results["qwen38_27b_nothink"] = self.run_arm(
                "qwen38_27b_nothink", "qwen38_27b", "desktop.use.highr.i1.yaml",
                concurrency=self.args.concurrency, boot_par=self.args.boot_par,
            )
            self.write_comparison()
            log("Signaling Perlmutter to stop 27B DP=4 and start loading Flash-Next-FP8 TP=4...")
            nersc_exec(f'touch "$SCRATCH/{self.nersc_work}/done-qwen38_27b"')
            # Overlap Docker prune on GCP while Flash-Next-FP8 loads on Perlmutter (~5m)
            self.prune_gcp_docker()

        # ARM 2: Qwen3.8-Flash-Next-FP8 (TP=4 + EP=4 on the EXACT SAME 4x A100-80GB node!)
        if not self.args.skip_flash_next:
            node = self.wait_for_arm_ready("flash_next_fp8", timeout_s=1200)
            if not self.gcp_started:
                self.ensure_gcp_ready_and_stage_calc46()
            self.start_tunnel_and_relay(node)
            smoke_p = self.run_dir / "smoke-flash_next_fp8.json"
            yaml_fn = Path(self.args.flash_yaml).name
            arm_fn = self.args.flash_arm_id
            if smoke_p.exists():
                sd = json.loads(smoke_p.read_text())
                if not sd.get("has_tool_call", True):
                    log("WARNING: Flash-Next smoke missed <tool_call> with thinking=ON; continuing to measure full 46-task parse rate honestly.")
            pq_list = [Path(x.strip()).name for x in self.args.prompt_parquet.split(",") if x.strip()] if self.args.prompt_parquet else ["osworld.eval46.calc.parquet"]
            for p_idx, pq_name in enumerate(pq_list, start=1):
                sub_arm = arm_fn if len(pq_list) == 1 else f"{arm_fn}_p{p_idx}"
                if p_idx > 1:
                    # Cycle GCP VM between chunks to reset hard 2h maxRunDuration & clear Docker state!
                    self.stop_gcp_for_idle()
                    self.ensure_gcp_ready_and_stage_calc46()
                self.results[sub_arm] = self.run_arm(
                    sub_arm, "flash_next_fp8", yaml_fn,
                    concurrency=self.args.concurrency, boot_par=self.args.boot_par,
                    remote_parquet_name=pq_name,
                )
                self.write_comparison()
            if not self.args.keep_slurm_alive:
                nersc_exec(f'touch "$SCRATCH/{self.nersc_work}/done-flash_next_fp8"')

        self.write_comparison()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 46-task LibreOffice Calc Teacher Bake-Off")
    parser.add_argument("--run-dir", default="output/stage4-teacher/calc46-bakeoff-20261129")
    parser.add_argument("--nersc-work", default="g1-stage4-teacher/calc46-bakeoff-20261129")
    parser.add_argument("--gcp-run", default="stage4-calc46-bakeoff-20261129")
    parser.add_argument("--wait-timeout", type=int, default=7200)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--boot-par", type=int, default=8)
    parser.add_argument("--tunnel-port", type=int, default=18586)
    parser.add_argument("--relay-port", type=int, default=18587)
    parser.add_argument("--skip-27b", action="store_true")
    parser.add_argument("--skip-flash-next", action="store_true")
    parser.add_argument("--flash-yaml", default=str(STAGE1_DIR / "desktop.use.highr.i1.reasoning.yaml"),
                        help="Path to local YAML config for Flash-Next-FP8 arm")
    parser.add_argument("--flash-arm-id", default="flash_next_fp8_think",
                        help="Arm name under run_dir/arms/ for Flash-Next-FP8")
    parser.add_argument("--max-new-tokens", type=int, default=2048,
                        help="max_new_tokens passed via --sampling-kwargs")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (default 0.0)")
    parser.add_argument("--top-p", type=float, default=1.0,
                        help="Sampling top_p (default 1.0)")
    parser.add_argument("--group-size", type=int, default=1,
                        help="Rollout group_size per task (default 1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Rollout seed (default 42)")
    parser.add_argument("--prompt-parquet", default="",
                        help="Optional local parquet uploaded to GCP splits/ (defaults to eval46 Calc slice)")
    parser.add_argument("--extra-tasks-jsonl", default="",
                        help="Optional local JSONL catalog(s) uploaded to GCP splits/ and passed via G1_EXTRA_TASKS_JSONL")
    parser.add_argument("--keep-slurm-alive", action="store_true",
                        help="Keep Perlmutter Slurm job & vLLM server alive on exit for immediate follow-up/retry wave")
    parser.add_argument("--keep-gcp-alive", action="store_true",
                        help="Keep GCP VM running on exit for immediate follow-up/retry wave")
    parser.add_argument("--reject-invalid-keys", action="store_true",
                        help="Enable rejection-sampling in relay.py when teacher emits fatal keys=['shift','click']")
    parser.add_argument("--rollout-timeout", type=int, default=3600,
                        help="Timeout in seconds for GCP rollout command")
    parser.add_argument("--wall", default="02:00:00",
                        help="Perlmutter interactive Slurm walltime (e.g. 02:00:00 or 03:30:00)")
    parser.add_argument("--attach-job", default="", help="Attach to an already-running Perlmutter Slurm job ID")
    args = parser.parse_args()

    sess = TeacherBakeoffSession(args)

    def _sig(_s, _f):
        raise KeyboardInterrupt("Received SIGTERM")

    signal.signal(signal.SIGTERM, _sig)
    try:
        sess.run()
    finally:
        sess.teardown()


if __name__ == "__main__":
    main()
