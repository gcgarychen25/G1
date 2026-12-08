#!/usr/bin/env python3
"""Stage 6 Flagship Concurrent 3-Arm S-LoRA `3x eval328` Orchestrator (`2,952` rollouts).

Runs ALL THREE ARMS CONCURRENTLY on ONE shared `Qwen3.5-4B` S-LoRA server (`2x A100-80GB` co-hosting
`ep2`, `lo_rl_step_12`, `mopd_step_8`, and `router10`) driven in parallel by BOTH existing GCP
`n2-standard-32` VMs (`your-gcp-project-2` + `your-gcp-project-1`, `96` concurrent desktop VMs):

  - Phase 0 (`~5m`): Controlled `k=1` homogeneous single-LoRA latency baseline (`24 + 24 = 48` tasks
    at `96` concurrent desktop VMs) for apples-to-apples `k=1` vs `k=4` S-LoRA kernel comparison.
  - Passes 1..3 (`seeds 42, 43, 44`):
    Each 328-task pass is partitioned into 6 domain-balanced slices (`55, 55, 55, 55, 54, 54` = `328`).
    Executed as 3 dual-VM pairs (`slices 0&1`, `2&3`, `4&5`). On every slice, 3 workers (`c=16` each)
    evaluate `arm1_ep2`, `arm2_lo_s12`, and `arm3_slora` concurrently.
  - Preserves ALL evaluation traces (`traces-text.tar.gz` per slice/arm + Perlmutter `turns-*.jsonl`,
    `slora-telemetry-*.jsonl`, `dp-requests.jsonl`, `routing-decisions.jsonl`, and `gpu-telemetry.csv`).
  - Guaranteed `try/finally` `$0/hr` teardown on BOTH GCP projects (`n2-standard-4 TERMINATED`) + Perlmutter.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE6_DIR = Path(__file__).resolve().parent
STAGE3_DIR = REPO_ROOT / "scripts/eval/stage3_rl"
STAGE1_DIR = REPO_ROOT / "scripts/eval/stage1_slora"
STAGE4_DIR = REPO_ROOT / "scripts/eval/stage4_multiapp"
REF_SCRIPTS = REPO_ROOT / "output/cua-lite-step1-eval64/scripts"

sys.path.insert(0, str(STAGE6_DIR))
from analyze_stage6_slora import generate_stage6_report  # noqa: E402

VM_NAME = os.environ.get("G1_GCP_VM", "g1-harbor-cpu")
GCP_ZONE = os.environ.get("G1_GCP_ZONE", "us-central1-a")
DEFAULT_PROJECTS = tuple(
    p.strip()
    for p in os.environ.get("G1_GCP_PROJECTS", "your-gcp-project-2,your-gcp-project-1").split(",")
    if p.strip()
)
NSSH = [
    "ssh", "-q", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", "perlmutter",
]
NERSC_USER = os.environ.get("G1_NERSC_USER", "YOUR_NERSC_USER")
NERSC_GPU_ACCOUNT = os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")
NERSC_SCRATCH = os.environ.get("G1_NERSC_SCRATCH", f"/pscratch/sd/u/{NERSC_USER}")
REMOTE_REPO = os.environ.get("G1_REMOTE_REPO", f"{NERSC_SCRATCH}/g1-stage0-20261127/G1")

DOMAIN_PRIORITY = {
    "multi_apps": 0,
    "gimp": 1,
    "libreoffice_impress": 2,
    "libreoffice_calc": 3,
    "libreoffice_writer": 4,
    "chrome": 5,
    "thunderbird": 6,
    "vs_code": 7,
    "vlc": 8,
    "os": 9,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def run_cmd(cmd: list[str], *, check: bool = True, timeout: int | None = None, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=check,
        timeout=timeout,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def nersc_exec(remote_cmd: str, *, check: bool = True, timeout: int = 120, retries: int = 3) -> str:
    last_exc: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            res = run_cmd(NSSH + [remote_cmd], check=check, timeout=timeout)
            return (res.stdout or b"").decode("utf-8", errors="replace")
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
            log(f"Transient Perlmutter SSH error ({attempt}/{retries}): {exc}; retrying in 5s...")
            time.sleep(5)
    assert last_exc is not None
    raise last_exc


def parse_slurm_minutes_left(raw: str) -> float:
    s = raw.strip()
    if not s or s in {"INVALID", "NOT_SET", "UNLIMITED"}:
        return 0.0
    days = 0
    if "-" in s:
        d_str, s = s.split("-", 1)
        days = int(d_str)
    parts = [int(x) for x in s.split(":")]
    if len(parts) == 3:
        h, m, sec = parts
    elif len(parts) == 2:
        h, m, sec = 0, parts[0], parts[1]
    else:
        return 0.0
    return days * 1440.0 + h * 60.0 + m + sec / 60.0


def write_osworld_parquet(rows: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = [{"env_key": f"lite.osworld@{r['task_id']}", "split": "eval"} for r in rows]
    tbl = pa.Table.from_pydict({"metadata": meta})
    pq.write_table(tbl, out_path)
    return out_path


def build_stage6_slice_parquets(splits_json: Path, out_dir: Path, n_slices: int = 6) -> dict[str, Any]:
    """Partition all 328 official uncontaminated OSWorld tasks into 6 domain-balanced slices."""
    data = json.loads(splits_json.read_text(encoding="utf-8"))
    seen: set[str] = set()
    all_rows: list[dict[str, Any]] = []
    for k in ("eval64", "test100", "rl_train164"):
        for item in data[k]:
            tid = item["task_id"]
            assert tid.startswith("osworld_"), f"Expected canonical osworld_* task_id, got {tid}"
            if tid in seen:
                continue
            seen.add(tid)
            all_rows.append(item)
    assert len(all_rows) == 328, f"Expected 328 official tasks, got {len(all_rows)}"

    # Sort deterministically by (domain, task_id), then deal round-robin across 6 slices -> exact domain balance!
    by_dom_sorted = sorted(all_rows, key=lambda r: (r["domain"], r["task_id"]))
    slices: list[list[dict[str, Any]]] = [[] for _ in range(n_slices)]
    for idx, row in enumerate(by_dom_sorted):
        slices[idx % n_slices].append(row)

    # Order each slice heavy-domains-first (`multi_apps`, `gimp`, `libreoffice_*`) to minimize tail stragglers
    slice_paths: list[Path] = []
    for s_idx, s_rows in enumerate(slices):
        s_rows.sort(key=lambda r: (DOMAIN_PRIORITY.get(r["domain"], 99), r["task_id"]))
        p = write_osworld_parquet(s_rows, out_dir / f"eval328_slice_{s_idx}.parquet")
        slice_paths.append(p)

    # Also build 2 x 24-task domain-balanced parquets for the 5-min `k=1` homogeneous single-LoRA reference!
    b_a = slices[0][:24]
    b_b = slices[1][:24]
    p_ba = write_osworld_parquet(b_a, out_dir / "baseline_1lora_24_a.parquet")
    p_bb = write_osworld_parquet(b_b, out_dir / "baseline_1lora_24_b.parquet")

    manifest = {
        "total_tasks": len(all_rows),
        "n_slices": n_slices,
        "slice_counts": [len(s) for s in slices],
        "slice_files": [p.name for p in slice_paths],
        "baseline_files": [p_ba.name, p_bb.name],
    }
    (out_dir / "stage6-slices-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def prep_and_stage_one_gcp_vm(project: str, local_splits_dir: Path, machine_type: str = "n2-standard-32") -> None:
    """Start (resizing to n2-standard-32 if TERMINATED) and stage Stage 6 scripts + slice parquets on 1 GCP VM."""
    cloud = [f"--project={project}", f"--zone={GCP_ZONE}", "--quiet"]
    st = run_cmd(["gcloud", "compute", "instances", "describe", VM_NAME, *cloud, "--format=value(status)"], timeout=60)
    status = st.stdout.decode().strip()
    if status != "RUNNING":
        if status != "TERMINATED":
            run_cmd(["gcloud", "compute", "instances", "stop", VM_NAME, *cloud], check=False, timeout=300)
        log(f"[{project}] Resizing {VM_NAME} -> {machine_type} & starting...")
        run_cmd(["gcloud", "compute", "instances", "set-machine-type", VM_NAME, *cloud, f"--machine-type={machine_type}"], timeout=180)
        run_cmd(["gcloud", "compute", "instances", "start", VM_NAME, *cloud], timeout=240)

    gssh = [
        "gcloud", "compute", "ssh", VM_NAME, *cloud, "--tunnel-through-iap", "--strict-host-key-checking=yes",
        "--ssh-flag=-o ConnectTimeout=25",
    ]
    for _ in range(25):
        r = run_cmd(gssh + ["--command=sudo -n docker info >/dev/null && test -x ~/g1-public-five-20261126/cua/.venv/bin/python"], check=False, timeout=45)
        if r.returncode == 0:
            break
        time.sleep(5)
    else:
        raise RuntimeError(f"[{project}] {VM_NAME} failed SSH+Docker readiness check!")

    run_cmd(gssh + ["--command=sudo -n sysctl -w fs.inotify.max_user_instances=8192 fs.inotify.max_user_watches=1048576 vm.max_map_count=262144 >/dev/null && mkdir -p ~/g1-stage3-rl/splits/stage6"], timeout=60)

    # Stage runner scripts + YAML + slice parquets via single tar stream
    stage_tar = subprocess.check_output([
        "tar", "-czf", "-",
        "-C", str(REF_SCRIPTS), "run_rollout_hardened.py", "vm-sampler.py",
        "-C", str(STAGE4_DIR), "run_rollout_stage4.py",
        "-C", str(STAGE1_DIR), "desktop.use.highr.i1.reasoning.yaml",
    ])
    run_cmd(gssh + ["--command=tar -xzf - -C ~/g1-stage3-rl"], input_bytes=stage_tar, timeout=90)

    splits_tar = subprocess.check_output(["tar", "-czf", "-", "-C", str(local_splits_dir), "."])
    run_cmd(gssh + ["--command=tar -xzf - -C ~/g1-stage3-rl/splits/stage6"], input_bytes=splits_tar, timeout=90)
    log(f"[{project}] {VM_NAME} READY on {machine_type} with Stage 6 slices staged.")


def recycle_gcp_vm(project: str, machine_type: str = "n2-standard-32") -> None:
    """Stop & restart GCP VM between wave pairs (~90s) to reset its 2h maxRunDuration timer & clear /dev/shm."""
    cloud = [f"--project={project}", f"--zone={GCP_ZONE}", "--quiet"]
    log(f"[{project}] Recycling {VM_NAME} (resets 120m maxRunDuration timer)...")
    run_cmd(["gcloud", "compute", "instances", "stop", VM_NAME, *cloud], check=False, timeout=300)
    run_cmd(["gcloud", "compute", "instances", "set-machine-type", VM_NAME, *cloud, f"--machine-type={machine_type}"], check=False, timeout=120)
    run_cmd(["gcloud", "compute", "instances", "start", VM_NAME, *cloud], timeout=240)
    gssh = [
        "gcloud", "compute", "ssh", VM_NAME, *cloud, "--tunnel-through-iap", "--strict-host-key-checking=yes",
        "--ssh-flag=-o ConnectTimeout=25",
    ]
    for _ in range(25):
        r = run_cmd(gssh + ["--command=sudo -n docker info >/dev/null"], check=False, timeout=45)
        if r.returncode == 0:
            run_cmd(gssh + ["--command=sudo -n sysctl -w fs.inotify.max_user_instances=8192 fs.inotify.max_user_watches=1048576 vm.max_map_count=262144 >/dev/null"], check=False, timeout=45)
            log(f"[{project}] {VM_NAME} recycled & Docker ready.")
            return
        time.sleep(5)
    raise RuntimeError(f"[{project}] {VM_NAME} failed to come back after recycle!")


def teardown_gcp_vm_to_zero(project: str) -> None:
    """Stop GCP VM and downsize to n2-standard-4 ($0/hr compute)."""
    cloud = [f"--project={project}", f"--zone={GCP_ZONE}", "--quiet"]
    for attempt in range(1, 4):
        try:
            st = run_cmd(["gcloud", "compute", "instances", "describe", VM_NAME, *cloud, "--format=value(status)"], check=False, timeout=60).stdout.decode().strip()
            if st == "RUNNING":
                log(f"[{project}] Stopping {VM_NAME}...")
                run_cmd(["gcloud", "compute", "instances", "stop", VM_NAME, *cloud], check=False, timeout=300)
            for _ in range(20):
                st2 = run_cmd(["gcloud", "compute", "instances", "describe", VM_NAME, *cloud, "--format=value(status)"], check=False, timeout=60).stdout.decode().strip()
                if st2 == "TERMINATED":
                    break
                time.sleep(5)
            run_cmd(["gcloud", "compute", "instances", "set-machine-type", VM_NAME, *cloud, "--machine-type=n2-standard-4"], check=False, timeout=120)
            final = run_cmd(["gcloud", "compute", "instances", "describe", VM_NAME, *cloud, "--format=value(status,machineType.basename())"], check=False, timeout=60).stdout.decode().strip()
            log(f"[{project}] Final GCP VM state: {final}")
            return
        except Exception as exc:
            log(f"[{project}] Teardown retry {attempt}/3 error: {exc}")
            time.sleep(5)


class Stage6ConcurrentSession:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.run_dir = (REPO_ROOT / args.run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "slices").mkdir(exist_ok=True)
        (self.run_dir / "telemetry").mkdir(exist_ok=True)
        self.splits_dir = self.run_dir / "splits"
        self.nersc_work = args.nersc_work
        self.projects = [x.strip() for x in args.gcp_projects.split(",") if x.strip()]
        assert len(self.projects) in (1, 2), f"Expected 1 or 2 GCP projects, got {self.projects}"
        self.seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        self.tunnel_port = args.tunnel_port
        self.relay_base_port = args.relay_base_port
        self.token_path = self.run_dir / "endpoint-token"
        if not self.token_path.exists():
            self.token_path.write_text(secrets.token_hex(24) + "\n", encoding="utf-8")
            os.chmod(self.token_path, 0o600)
        self.wave_file = self.run_dir / "current-wave.txt"
        self.wave_file.write_text("init\n", encoding="utf-8")
        self.serve_job_id: str | None = None
        self.serve_node: str | None = None
        self.owned_job_ids: set[str] = set()
        self.relay_proc: subprocess.Popen | None = None

    def sync_code_to_perlmutter(self) -> None:
        log("Syncing Stage 6 code & token to Perlmutter...")
        tar_bytes = subprocess.check_output([
            "tar", "-C", str(REPO_ROOT), "-czf", "-",
            "scripts/nersc/train_stage6_router10_lora.py",
            "scripts/eval/stage3_rl/serve_rl_vllm.py",
            "scripts/eval/stage5_eval328/dp_router_stage6.py",
            "scripts/eval/stage5_eval328/serve_node_stage6.sh",
            "configs/eval/osworld-stage3-splits.json",
        ])
        run_cmd(
            NSSH + [f'mkdir -p "{REMOTE_REPO}" "$SCRATCH/{self.nersc_work}" && tar -C "{REMOTE_REPO}" -xzf -'],
            input_bytes=tar_bytes,
            timeout=90,
        )
        tok = self.token_path.read_text(encoding="utf-8").strip()
        nersc_exec(
            f'umask 077 && printf "%s\\n" "{tok}" > "$SCRATCH/{self.nersc_work}/endpoint-token"',
            timeout=45,
        )

    def set_wave_tag(self, wtag: str) -> None:
        self.wave_file.write_text(wtag + "\n", encoding="utf-8")
        nersc_exec(f'printf "%s\\n" "{wtag}" > "$SCRATCH/{self.nersc_work}/active-wave.txt"', check=False, timeout=30)

    def stop_local_tunnel_and_relay(self) -> None:
        if self.relay_proc is not None:
            self.relay_proc.terminate()
            try:
                self.relay_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.relay_proc.kill()
            self.relay_proc = None
        subprocess.run(["pkill", "-f", "--", f"127.0.0.1:{self.tunnel_port}:"], check=False)
        subprocess.run(["pkill", "-f", "--", f"listen-base-port {self.relay_base_port}"], check=False)

    def stop_serving_job(self) -> None:
        self.stop_local_tunnel_and_relay()
        if self.serve_job_id:
            log(f"Stopping Perlmutter Stage 6 S-LoRA job {self.serve_job_id}...")
            nersc_exec(
                f'touch "$SCRATCH/{self.nersc_work}/STOP"; scancel {self.serve_job_id} 2>/dev/null || true',
                check=False,
                timeout=45,
            )
            self.serve_job_id = None
            self.serve_node = None

    def serve_minutes_left(self) -> float:
        if not self.serve_job_id:
            return 0.0
        out = nersc_exec(f"squeue -j {self.serve_job_id} -h -o '%T %L'", check=False, timeout=45)
        for ln in reversed([x.strip() for x in out.splitlines() if x.strip()]):
            parts = ln.split()
            if len(parts) == 2 and parts[0] == "RUNNING":
                return parse_slurm_minutes_left(parts[1])
        return 0.0

    def ensure_serving_ready(self, min_minutes_needed: float = 65.0) -> None:
        rem = self.serve_minutes_left()
        if rem >= min_minutes_needed:
            self.ensure_tunnel_healthy()
            return

        if self.serve_job_id:
            log(f"Recycling 2x A100 S-LoRA serving job {self.serve_job_id} ({rem:.1f}m < {min_minutes_needed:.0f}m left)...")
            self.pull_telemetry_snapshot()
            self.stop_serving_job()

        ngpu = self.args.serve_gpus
        salloc_log = f"$SCRATCH/{self.nersc_work}/salloc-serve-{int(time.time())}.log"
        log(f"Allocating fresh {ngpu}x A100 shared_interactive S-LoRA server (04:00:00, 4 co-resident LoRAs)...")
        nersc_exec(
            f'rm -f "$SCRATCH/{self.nersc_work}/STOP" "$SCRATCH/{self.nersc_work}/ready-"* && '
            f'(setsid nohup salloc -A {NERSC_GPU_ACCOUNT} -C gpu -q shared_interactive '
            f'--nodes=1 --ntasks=1 --gpus={ngpu} --cpus-per-task={32 * ngpu} '
            f'--mem={55 * ngpu}G --time=04:00:00 -J g1-s6-slora '
            f'bash -lc "srun --ntasks=1 bash {REMOTE_REPO}/scripts/eval/stage5_eval328/serve_node_stage6.sh '
            f'\\$SCRATCH/{self.nersc_work} \\$SCRATCH/{self.nersc_work}/slora-capture" '
            f'> {salloc_log} 2>&1 < /dev/null &) >/dev/null 2>&1',
            timeout=60,
        )

        deadline = time.monotonic() + 960
        ready_line = ""
        found_jid = ""
        while time.monotonic() < deadline:
            time.sleep(15)
            try:
                out = nersc_exec(
                    f'for f in "$SCRATCH/{self.nersc_work}"/ready-*; do [ -f "$f" ] && cat "$f"; done; '
                    f'squeue -u {NERSC_USER} -n g1-s6-slora -h -o "JOB=%i STATE=%T NODE=%N TIME=%M"',
                    check=False,
                    timeout=60,
                )
            except Exception as exc:
                log(f"Transient poll error waiting for S-LoRA ready: {exc}")
                continue
            for ln in out.splitlines():
                if ln.startswith("JOB="):
                    toks = dict(p.split("=", 1) for p in ln.split() if "=" in p)
                    if toks.get("JOB"):
                        found_jid = toks["JOB"]
                        self.owned_job_ids.add(found_jid)
                if ln.startswith("READY "):
                    ready_line = ln.strip()
            if ready_line:
                break

        if not ready_line:
            tail = nersc_exec(f"tail -n 45 {salloc_log} 2>/dev/null || true", check=False, timeout=60)
            raise RuntimeError(f"Perlmutter Stage 6 S-LoRA server failed to start within 960s:\n{tail}")

        _, node, port_str, ngpu_str = ready_line.split()
        if not found_jid:
            out = nersc_exec(f"squeue -u {NERSC_USER} -n g1-s6-slora -h -o '%i'", check=False, timeout=60)
            found_jid = out.strip().splitlines()[-1].strip()
        self.serve_job_id = found_jid
        self.serve_node = node
        self.owned_job_ids.add(found_jid)
        log(f"Perlmutter 4-LoRA S-LoRA server READY: job={found_jid} node={node}:{port_str} ngpu={ngpu_str}")

        self.stop_local_tunnel_and_relay()
        run_cmd([
            "ssh", "-f", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{self.tunnel_port}:{node}:{port_str}",
            "perlmutter",
        ], timeout=60)

        rlog = (self.run_dir / f"relay-{found_jid}.log").open("a", encoding="utf-8")
        self.relay_proc = subprocess.Popen(
            [
                sys.executable,
                str(STAGE6_DIR / "relay_stage6.py"),
                "--token-file", str(self.token_path),
                "--log-file", str(self.run_dir / "telemetry" / "relay-requests.jsonl"),
                "--wave-file", str(self.wave_file),
                "--upstream-port", str(self.tunnel_port),
                "--listen-base-port", str(self.relay_base_port),
            ],
            stdout=rlog,
            stderr=rlog,
        )
        time.sleep(2)
        for off in range(4):
            run_cmd(["curl", "-fsS", "--max-time", "6", f"http://127.0.0.1:{self.relay_base_port + off}/health"], timeout=15)
        log(f"Local 4-port Stage 6 relay READY on 127.0.0.1:{self.relay_base_port}..{self.relay_base_port + 3}")

    def ensure_tunnel_healthy(self) -> None:
        ok = True
        for off in range(4):
            r = run_cmd(["curl", "-fsS", "--max-time", "6", f"http://127.0.0.1:{self.relay_base_port + off}/health"], check=False, timeout=12)
            if r.returncode != 0:
                ok = False
                break
        if ok:
            return
        if not self.serve_node:
            self.ensure_serving_ready(min_minutes_needed=65.0)
            return
        log(f"Recreating SSH tunnel to {self.serve_node}:18186...")
        subprocess.run(["pkill", "-f", f"127.0.0.1:{self.tunnel_port}:"], check=False)
        time.sleep(1)
        run_cmd([
            "ssh", "-f", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{self.tunnel_port}:{self.serve_node}:18186",
            "perlmutter",
        ], timeout=60)
        time.sleep(2)
        for off in range(4):
            run_cmd(["curl", "-fsS", "--max-time", "6", f"http://127.0.0.1:{self.relay_base_port + off}/health"], timeout=15)
        log("SSH tunnel + 4-port relay verified healthy.")

    def pull_telemetry_snapshot(self) -> None:
        """Download Perlmutter S-LoRA telemetry & routing logs (excluding multi-GB PNGs) into run_dir/telemetry."""
        tdir = self.run_dir / "telemetry"
        try:
            res = run_cmd(
                NSSH + [
                    f'cd "$SCRATCH/{self.nersc_work}" && '
                    f'tar -czf - --ignore-failed-read slora-logs slora-capture/slora-telemetry-*.jsonl'
                ],
                check=False,
                timeout=120,
            )
            if res.returncode == 0 and res.stdout:
                sub = tdir / "_sync_tmp"
                sub.mkdir(parents=True, exist_ok=True)
                run_cmd(["tar", "-xzf", "-", "-C", str(sub)], input_bytes=res.stdout, check=False, timeout=60)
                for p in (sub / "slora-logs").glob("*"):
                    p.replace(tdir / p.name)
                for p in (sub / "slora-capture").glob("slora-telemetry-*.jsonl"):
                    p.replace(tdir / p.name)
        except Exception as exc:
            log(f"Non-fatal telemetry snapshot warning: {exc}")

    def _slice_complete(self, slice_dir: Path, expected_min_valid: int = 45) -> bool:
        for arm in ("arm1_ep2", "arm2_lo_s12", "arm3_slora"):
            ws = slice_dir / arm / "wave-summary.json"
            if not ws.is_file():
                return False
            try:
                d = json.loads(ws.read_text())
                if int(d.get("n_rollouts_valid") or 0) < expected_min_valid:
                    return False
            except Exception:
                return False
        return True

    def _run_one_vm_slice(
        self,
        project: str,
        slice_dir: Path,
        wave_tag: str,
        remote_parquet: str,
        seed: int,
        mode: str = "concurrent_3arm",
    ) -> None:
        cmd = [
            "bash",
            str(STAGE6_DIR / "run_vm_slice_3arm.sh"),
            project,
            str(slice_dir),
            wave_tag,
            remote_parquet,
            str(seed),
            str(self.relay_base_port),
            mode,
            str(self.args.per_arm_concurrency),
            str(self.args.per_arm_boot_par),
        ]
        for attempt in range(1, 4):
            self.ensure_tunnel_healthy()
            res = run_cmd(cmd, check=False, timeout=6000)
            if mode == "baseline_1lora":
                ws = slice_dir / "baseline_1lora" / "wave-summary.json"
                if ws.is_file() and int(json.loads(ws.read_text()).get("n_rollouts_valid") or 0) >= 20:
                    return
            elif self._slice_complete(slice_dir, expected_min_valid=45):
                return
            log(f"[{project}] Slice {wave_tag} attempt {attempt}/3 incomplete (rc={res.returncode}); recycling VM & retrying...")
            recycle_gcp_vm(project, self.args.gcp_machine)
        raise RuntimeError(f"[{project}] Slice {wave_tag} failed after 3 attempts!")

    def run(self) -> None:
        splits_json = REPO_ROOT / "configs/eval/osworld-stage3-splits.json"
        manifest = build_stage6_slice_parquets(splits_json, self.splits_dir, n_slices=6)
        log(f"Built 6 zero-overlap eval328 slices: {manifest['slice_counts']} (sum={manifest['total_tasks']})")

        self.sync_code_to_perlmutter()

        # Boot Perlmutter S-LoRA server AND prepare active GCP VM(s) concurrently!
        with ThreadPoolExecutor(max_workers=1 + len(self.projects)) as pool:
            f_srv = pool.submit(self.ensure_serving_ready, 90.0)
            f_vms = [
                pool.submit(prep_and_stage_one_gcp_vm, proj, self.splits_dir, self.args.gcp_machine)
                for proj in self.projects
            ]
            f_srv.result()
            for fv in f_vms:
                fv.result()

        # Phase 0: Controlled 5-min `k=1` Homogeneous Single-LoRA Latency Baseline
        b_dir_a = self.run_dir / "slices" / "baseline_1lora_vm0"
        b_dir_b = self.run_dir / "slices" / "baseline_1lora_vm1"
        if not self.args.skip_baseline_1lora and not (b_dir_a / "baseline_1lora/wave-summary.json").is_file():
            log("=== PHASE 0: Running 5-min Homogeneous Single-LoRA (k=1) Latency Reference ===")
            self.set_wave_tag("baseline_1lora_c96")
            with ThreadPoolExecutor(max_workers=len(self.projects)) as pool:
                futs = [
                    pool.submit(
                        self._run_one_vm_slice,
                        self.projects[0], b_dir_a, "baseline_1lora_vm0",
                        "splits/stage6/baseline_1lora_24_a.parquet", 42, "baseline_1lora",
                    )
                ]
                if len(self.projects) >= 2:
                    futs.append(pool.submit(
                        self._run_one_vm_slice,
                        self.projects[1], b_dir_b, "baseline_1lora_vm1",
                        "splits/stage6/baseline_1lora_24_b.parquet", 42, "baseline_1lora",
                    ))
                for f in futs:
                    f.result()
            self.pull_telemetry_snapshot()
            with ThreadPoolExecutor(max_workers=len(self.projects)) as pool:
                for f in [pool.submit(recycle_gcp_vm, p, self.args.gcp_machine) for p in self.projects]:
                    f.result()

        # Phases 1..3: Interleaved Passes (`seed 42 -> seed 43 -> seed 44`), batched across active GCP VM(s)
        batch_sz = len(self.projects)
        slice_batches = [list(range(i, min(6, i + batch_sz))) for i in range(0, 6, batch_sz)]
        for p_idx, seed in enumerate(self.seeds, start=1):
            ptag = f"pass{p_idx}_seed{seed}"
            log(f"================ STARTING {ptag.upper()} (328 tasks x 3 concurrent arms = 984 rollouts) ================")
            for b_idx, s_indices in enumerate(slice_batches):
                dirs = [self.run_dir / "slices" / f"{ptag}_slice{s}" for s in s_indices]
                dones = [self._slice_complete(d) for d in dirs]
                if all(dones):
                    log(f"[{ptag}] Batch {b_idx + 1}/{len(slice_batches)} (slices {s_indices}) already checkpointed; skipping.")
                    continue

                self.ensure_serving_ready(min_minutes_needed=55.0)
                pair_wtag = f"{ptag}_pair{b_idx + 1}"
                self.set_wave_tag(pair_wtag)
                desc = " + ".join(f"{self.projects[k]}(slice_{s_indices[k]})" for k in range(len(s_indices)))
                log(f"[{ptag}] Launching Batch {b_idx + 1}/{len(slice_batches)}: {desc}")

                t_pair = time.monotonic()
                with ThreadPoolExecutor(max_workers=len(self.projects)) as pool:
                    futs = []
                    for k, s_num in enumerate(s_indices):
                        if not dones[k]:
                            futs.append(pool.submit(
                                self._run_one_vm_slice,
                                self.projects[k], dirs[k], f"{ptag}_slice{s_num}",
                                f"splits/stage6/eval328_slice_{s_num}.parquet", seed, "concurrent_3arm",
                            ))
                    for f in as_completed(futs):
                        f.result()

                dt_min = (time.monotonic() - t_pair) / 60.0
                log(f"[{ptag}] Batch {b_idx + 1}/{len(slice_batches)} DONE in {dt_min:.1f} min! Updating live telemetry & report...")
                self.pull_telemetry_snapshot()
                rep = generate_stage6_report(
                    self.run_dir,
                    seeds=self.seeds,
                    splits_json=splits_json,
                    out_file=self.run_dir / "eval328-concurrent-3arm-summary.json",
                )
                cur_p = rep["capability_summary"]["per_pass_detail"].get(ptag, {})
                for arm in ("arm1_ep2", "arm2_lo_s12", "arm3_slora"):
                    if arm in cur_p:
                        a_d = cur_p[arm]
                        log(f"  [{ptag} cumulative {a_d['tasks_valid']}/328] {arm}: pass@1={a_d['pass_at_1_pct']}% MER={a_d['mer_pct']}%")

                is_very_last = (p_idx == len(self.seeds)) and (b_idx == len(slice_batches) - 1)
                if not is_very_last:
                    with ThreadPoolExecutor(max_workers=len(self.projects)) as pool:
                        for f in [pool.submit(recycle_gcp_vm, p, self.args.gcp_machine) for p in self.projects]:
                            f.result()

            log(f"================ COMPLETED {ptag.upper()} ================")

    def teardown(self) -> None:
        log("Running guaranteed Stage 6 $0/hr teardown across Perlmutter + BOTH GCP projects...")
        self.pull_telemetry_snapshot()
        try:
            generate_stage6_report(
                self.run_dir,
                seeds=self.seeds,
                splits_json=REPO_ROOT / "configs/eval/osworld-stage3-splits.json",
                out_file=self.run_dir / "eval328-concurrent-3arm-summary.json",
            )
        except Exception as exc:
            log(f"Report generation warning during teardown: {exc}")

        self.stop_local_tunnel_and_relay()
        try:
            jids = set(self.owned_job_ids)
            if self.serve_job_id:
                jids.add(self.serve_job_id)
            scancel_str = f"scancel {' '.join(sorted(jids))} 2>/dev/null || true" if jids else "true"
            nersc_exec(
                f'touch "$SCRATCH/{self.nersc_work}/STOP" 2>/dev/null || true; '
                f'{scancel_str}; scancel -u {NERSC_USER} -n g1-s6-slora 2>/dev/null || true',
                check=False,
                timeout=45,
            )
        except Exception as exc:
            log(f"Perlmutter teardown warning: {exc}")

        with ThreadPoolExecutor(max_workers=len(self.projects)) as pool:
            for f in [pool.submit(teardown_gcp_vm_to_zero, p) for p in self.projects]:
                f.result()
        log("Stage 6 $0/hr teardown complete on GCP VM(s) + Perlmutter.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="output/stage6-eval328/concurrent-3arm-20261205")
    p.add_argument("--nersc-work", default="g1-stage6-eval328/concurrent-3arm-20261205")
    p.add_argument("--gcp-projects", default=",".join(DEFAULT_PROJECTS))
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--serve-gpus", type=int, default=2)
    p.add_argument("--gcp-machine", default="n2-standard-32")
    p.add_argument("--per-arm-concurrency", type=int, default=16)
    p.add_argument("--per-arm-boot-par", type=int, default=2)
    p.add_argument("--tunnel-port", type=int, default=18886)
    p.add_argument("--relay-base-port", type=int, default=18891)
    p.add_argument("--skip-baseline-1lora", action="store_true")
    args = p.parse_args()

    sess = Stage6ConcurrentSession(args)

    def _sig_handler(signum, _frame):
        log(f"Received signal {signum}; triggering graceful teardown...")
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        sess.run()
    finally:
        sess.teardown()


if __name__ == "__main__":
    main()
