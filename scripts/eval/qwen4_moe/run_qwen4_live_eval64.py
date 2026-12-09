#!/usr/bin/env python3
"""Qwen4-35B-A3B Live OSWorld eval64 Orchestrator (R1 -> R2 -> R3).

Executes all 3 live OSWorld arms on ONE 4x A100-80GB Perlmutter allocation + ONE GCP
`n2-standard-32` VM (`your-gcp-project`, `32` concurrent desktop containers):
  - R1 (`r1_bf16_half_a`):     BF16 TP=4+EP=4, MTP=off -> eval64 Half A (32 tasks)
  - R2 (`r2_bf16_mtp_half_b`): BF16 TP=4+EP=4, MTP=k3  -> eval64 Half B (32 tasks)
    ==> Combined R1 + R2 = complete uncontaminated 64/64 BF16 eval64 baseline!
  - R3 (`r3_fp8_half_a`):      FP8  TP=4+EP=4, MTP=off -> paired Half A (same 32 tasks)
    ==> Exact paired 32-task BF16 vs FP8 capability & live coupled throughput comparison!

Guarantees:
  - Zero-idle GCP start (VM stays TERMINATED until R1 model server passes multimodal smoke).
  - Guaranteed try/finally `$0/hr` teardown (Perlmutter scancel + tunnel/relay stop +
    GCP VM STOP & restore to `n2-standard-4`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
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

REPO_ROOT = Path(__file__).resolve().parents[3]
QWEN4_DIR = Path(__file__).resolve().parent
STAGE1_DIR = REPO_ROOT / "scripts" / "eval" / "stage1_slora"
STAGE3_DIR = REPO_ROOT / "scripts" / "eval" / "stage3_rl"
STAGE4_MA_DIR = REPO_ROOT / "scripts" / "eval" / "stage4_multiapp"

sys.path.insert(0, str(QWEN4_DIR))
from prepare_eval64_halves import DEFAULT_SPLITS_JSON, build_eval64_halves  # noqa: E402

DEFAULT_GCP_PROJECT = os.environ.get("G1_GCP_PROJECT", "your-gcp-project")
DEFAULT_GCP_ZONE = "us-central1-a"
DEFAULT_GCP_VM = os.environ.get("G1_GCP_VM", "g1-harbor-cpu")

NSSH = [
    "ssh", "-q", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
    "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
    "perlmutter",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    timeout: int | None = None,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    return subprocess.run(
        cmd,
        check=check,
        timeout=timeout,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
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


def aggregate_live_eval64_summary(
    r1_summary: dict[str, Any] | None,
    r2_summary: dict[str, Any] | None,
    r3_summary: dict[str, Any] | None,
    *,
    ref_4b_by_task: dict[str, dict[str, int]] | None = None,
    stats_by_arm: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Combine R1 (Half A BF16) + R2 (Half B BF16+MTP) into full 64-task BF16 baseline,
    plus exact paired 32-task R1 vs R3 (BF16 vs FP8) comparison.
    """
    arms: dict[str, dict[str, Any]] = {}
    for arm_name, s in (
        ("r1_bf16_half_a", r1_summary),
        ("r2_bf16_mtp_half_b", r2_summary),
        ("r3_fp8_half_a", r3_summary),
    ):
        if s is None:
            continue
        per_task = s.get("per_task") or []
        solves = sum(1 for x in per_task if x.get("solved", 0) >= 1)
        arms[arm_name] = {
            "n_tasks": int(s.get("n_tasks", len(per_task))),
            "solves": solves,
            "pass_at_1_pct": s.get("pass_at_1_pct"),
            "mer_pct": s.get("mer_pct"),
            "valid_rate_pct": s.get("valid_rate_pct"),
            "wall_seconds": s.get("wall_seconds"),
            "behavioral_canaries": s.get("behavioral_canaries", {}),
            "server_stats": (stats_by_arm or {}).get(arm_name),
        }

    # Combine R1 + R2 -> unified 64-task BF16 eval64 baseline
    bf16_tasks: dict[str, dict[str, Any]] = {}
    for s in (r1_summary, r2_summary):
        if not s:
            continue
        for row in s.get("per_task") or []:
            bf16_tasks[str(row["task_id"])] = row

    bf16_combined: dict[str, Any] | None = None
    if bf16_tasks:
        n_tot = len(bf16_tasks)
        solves_tot = sum(1 for x in bf16_tasks.values() if x.get("solved", 0) >= 1)
        valid_tot = sum(1 for x in bf16_tasks.values() if x.get("valid", 0) >= 1)
        mer_vals = [float(x.get("mer", x.get("mean_return", 0.0))) for x in bf16_tasks.values() if x.get("valid", 0) >= 1]
        by_dom: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "total": 0})
        for row in bf16_tasks.values():
            dom = str(row.get("domain", "unknown"))
            by_dom[dom]["total"] += 1
            if row.get("solved", 0) >= 1:
                by_dom[dom]["solved"] += 1
        by_dom_out = {
            dom: {
                "solved": d["solved"],
                "total": d["total"],
                "pass_at_1_pct": round(100.0 * d["solved"] / max(1, d["total"]), 2),
            }
            for dom, d in sorted(by_dom.items())
        }
        bf16_combined = {
            "n_tasks": n_tot,
            "valid_tasks": valid_tot,
            "solves": solves_tot,
            "pass_at_1_pct": round(100.0 * solves_tot / max(1, n_tot), 2),
            "mer_pct": round(100.0 * sum(mer_vals) / max(1, len(mer_vals)), 2) if mer_vals else None,
            "per_domain": by_dom_out,
        }
        if ref_4b_by_task:
            vs_refs: dict[str, Any] = {}
            for ref_name, ref_map in ref_4b_by_task.items():
                shared = sorted(set(bf16_tasks) & set(ref_map))
                if not shared:
                    continue
                q4_s = sum(1 for t in shared if bf16_tasks[t].get("solved", 0) >= 1)
                rf_s = sum(1 for t in shared if ref_map[t] >= 1)
                w = sum(1 for t in shared if bf16_tasks[t].get("solved", 0) >= 1 and ref_map[t] == 0)
                l = sum(1 for t in shared if bf16_tasks[t].get("solved", 0) == 0 and ref_map[t] >= 1)
                vs_refs[ref_name] = {
                    "shared_tasks": len(shared),
                    "qwen4_solves": q4_s,
                    "ref_solves": rf_s,
                    "delta_pp": round(100.0 * (q4_s - rf_s) / len(shared), 2),
                    "wins": w,
                    "losses": l,
                    "mcnemar_p": round(mcnemar_exact(w, l), 4),
                }
            bf16_combined["vs_qwen35_4b"] = vs_refs

    # Paired R1 (BF16 Half A) vs R3 (FP8 Half A)
    paired_bf16_vs_fp8: dict[str, Any] | None = None
    if r1_summary and r3_summary:
        m1 = {str(x["task_id"]): x for x in (r1_summary.get("per_task") or [])}
        m3 = {str(x["task_id"]): x for x in (r3_summary.get("per_task") or [])}
        shared = sorted(set(m1) & set(m3))
        if shared:
            s1 = sum(1 for t in shared if m1[t].get("solved", 0) >= 1)
            s3 = sum(1 for t in shared if m3[t].get("solved", 0) >= 1)
            fp8_wins = sum(1 for t in shared if m3[t].get("solved", 0) >= 1 and m1[t].get("solved", 0) == 0)
            bf16_wins = sum(1 for t in shared if m1[t].get("solved", 0) >= 1 and m3[t].get("solved", 0) == 0)
            w1 = r1_summary.get("wall_seconds")
            w3 = r3_summary.get("wall_seconds")
            paired_bf16_vs_fp8 = {
                "shared_tasks": len(shared),
                "bf16_solves": s1,
                "fp8_solves": s3,
                "bf16_pass_at_1_pct": round(100.0 * s1 / len(shared), 2),
                "fp8_pass_at_1_pct": round(100.0 * s3 / len(shared), 2),
                "delta_fp8_minus_bf16_pp": round(100.0 * (s3 - s1) / len(shared), 2),
                "fp8_wins": fp8_wins,
                "bf16_wins": bf16_wins,
                "mcnemar_p": round(mcnemar_exact(fp8_wins, bf16_wins), 4),
                "bf16_wall_s": w1,
                "fp8_wall_s": w3,
                "live_wall_speedup_fp8_vs_bf16": round(float(w1) / float(w3), 3) if (w1 and w3 and float(w3) > 0) else None,
            }

    return {
        "schema_version": 1,
        "timestamp_utc": utc_now(),
        "arms": arms,
        "bf16_combined_eval64": bf16_combined,
        "paired_half_a_bf16_vs_fp8": paired_bf16_vs_fp8,
    }


class Qwen4LiveEvalSession:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.run_dir = Path(args.run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.nersc_work = args.nersc_work
        self.gcp_run = args.gcp_run
        self.gcp_project = args.gcp_project
        self.gcp_zone = args.gcp_zone
        self.gcp_vm = args.gcp_vm
        self.gssh = [
            "gcloud", "compute", "ssh", self.gcp_vm,
            f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet",
            "--tunnel-through-iap", "--strict-host-key-checking=yes",
            "--ssh-flag=-o ConnectTimeout=25",
            "--ssh-flag=-o ServerAliveInterval=30",
            "--ssh-flag=-o ServerAliveCountMax=6",
        ]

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
        self.arm_summaries: dict[str, dict[str, Any]] = {}
        self.arm_stats: dict[str, dict[str, Any]] = {}

    def gcp_ssh(
        self,
        command: str,
        *,
        extra_flags: list[str] | None = None,
        check: bool = True,
        timeout: int = 300,
        retries: int = 3,
    ) -> subprocess.CompletedProcess:
        cmd = list(self.gssh)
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
        assert last is not None
        raise subprocess.CalledProcessError(last.returncode, cmd, output=last.stdout)

    def stage_perlmutter_scripts(self) -> None:
        log(f"Staging Qwen4 R1-R3 scripts to Perlmutter $SCRATCH/{self.nersc_work}...")
        nersc_exec(
            f'mkdir -p "$SCRATCH/{self.nersc_work}" '
            f'&& rm -f "$SCRATCH/{self.nersc_work}"/ready-* "$SCRATCH/{self.nersc_work}"/done-* "$SCRATCH/{self.nersc_work}"/skip-*'
        )
        for local_p, remote_name in (
            (QWEN4_DIR / "serve_qwen4_vllm.py", "serve_qwen4_vllm.py"),
            (QWEN4_DIR / "serve_node_qwen4.sh", "serve_node_qwen4.sh"),
        ):
            subprocess.run(
                NSSH + [f'cat > "$SCRATCH/{self.nersc_work}/{remote_name}" && chmod +x "$SCRATCH/{self.nersc_work}/{remote_name}"'],
                input=local_p.read_bytes(), check=True, timeout=60,
            )
        subprocess.run(
            NSSH + [f'umask 077 && cat > "$SCRATCH/{self.nersc_work}/endpoint-token"'],
            input=(self.token + "\n").encode("utf-8"), check=True, timeout=30,
        )
        for arm in self.args.skip_arms:
            nersc_exec(f'touch "$SCRATCH/{self.nersc_work}/skip-{arm}"')

    def allocate_interactive_4x_80g(self) -> str:
        salloc_log = f"$SCRATCH/{self.nersc_work}/salloc-qwen4-{int(time.time())}.log"
        jname = "g1-qwen4-live"
        env_prefix = (
            f"REASONING_EFFORT={self.args.reasoning_effort} "
            f"FP8_MOE_BACKEND={self.args.fp8_moe_backend} "
            f"BF16_MOE_BACKEND={self.args.bf16_moe_backend} "
            f"ENFORCE_EAGER={1 if self.args.enforce_eager else 0}"
        )
        log(f"Allocating 4x A100-80GB via salloc -q interactive ({self.args.wall})...")
        nersc_exec(
            f'(setsid nohup salloc -A {os.environ.get("G1_NERSC_GPU_ACCOUNT", "YOUR_NERSC_GPU_ACCOUNT")} -C "gpu&hbm80g" -q interactive '
            f'--nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --time={self.args.wall} -J {jname} '
            f'bash -lc "srun --ntasks=1 --gpus-per-task=4 env {env_prefix} bash \\$SCRATCH/{self.nersc_work}/serve_node_qwen4.sh \\$SCRATCH/{self.nersc_work}" '
            f'> {salloc_log} 2>&1 < /dev/null &) >/dev/null 2>&1',
            timeout=60,
        )
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            out = nersc_exec(f'squeue -u $USER -n {jname} -h -o "%i %T %N"', check=False, timeout=45)
            for ln in out.splitlines():
                parts = ln.strip().split()
                if len(parts) >= 2 and parts[0].isdigit():
                    jid = parts[0]
                    self.slurm_job_id = jid
                    atomic_write(self.run_dir / "slurm_job_id.log", jid + "\n")
                    log(f"Allocated 4x A100-80GB Slurm job={jid} state={parts[1]} node={parts[2] if len(parts) > 2 else '?'}")
                    return jid
            time.sleep(3)
        tail = nersc_exec(f'tail -n 40 {salloc_log} 2>/dev/null || true', check=False)
        raise RuntimeError(f"Interactive 4x A100-80GB salloc did not appear in squeue!\n{tail}")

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
                smoke_txt = nersc_exec(f'cat "$SCRATCH/{self.nersc_work}/smoke-{arm}.json" 2>/dev/null || true', check=False)
                if "{" in smoke_txt:
                    smoke_json = smoke_txt[smoke_txt.index("{"):]
                    atomic_write(self.run_dir / f"smoke-{arm}.json", smoke_json)
                    try:
                        sd = json.loads(smoke_json)
                        log(
                            f"[{arm}] Smoke: has_think_close={sd.get('has_think_close')}, "
                            f"has_tool_call={sd.get('has_tool_call')}, has_eos_leak={sd.get('has_eos_leak')}, "
                            f"gen_dt={sd.get('gen_latency_s')}s, plp={sd.get('prompt_logprobs_probe')}"
                        )
                    except Exception:
                        pass
                return node
            if "STATE:GONE" in tail:
                err_tail = nersc_exec(
                    f'tail -n 80 "$SCRATCH/{self.nersc_work}"/salloc-qwen4-*.log '
                    f'"$SCRATCH/{self.nersc_work}/server-{arm}-"*.log 2>/dev/null || true',
                    check=False,
                )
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
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
                "-L", f"127.0.0.1:{tport}:{node}:18186",
                "perlmutter",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        arm_file = self.run_dir / "current-arm.log"
        if not arm_file.exists():
            atomic_write(arm_file, "init\n")
        relay_log = (self.run_dir / "relay.log").open("ab")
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

    def ensure_gcp_ready_and_stage_halves(self, splits_dir: Path) -> None:
        log(f"Starting & staging GCP {self.gcp_project}/{self.gcp_vm} (n2-standard-32)...")
        st = run_cmd([
            "gcloud", "compute", "instances", "describe", self.gcp_vm,
            f"--project={self.gcp_project}", f"--zone={self.gcp_zone}",
            "--format=value(status,machineType.basename())",
        ]).stdout.decode().strip().split()
        status, mtype = (st[0], st[1]) if len(st) >= 2 else ("UNKNOWN", "")
        if status == "TERMINATED" and mtype != "n2-standard-32":
            self.gcp_ever_started = True
            run_cmd([
                "gcloud", "compute", "instances", "set-machine-type", self.gcp_vm,
                f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet",
                "--machine-type=n2-standard-32",
            ])
        if status != "RUNNING":
            self.gcp_ever_started = True
            for s_try in range(1, 4):
                r_st = run_cmd([
                    "gcloud", "compute", "instances", "start", self.gcp_vm,
                    f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet",
                ], check=False, timeout=180)
                if r_st.returncode == 0:
                    break
                log(f"Transient GCP start error ({s_try}/3 rc={r_st.returncode}); retrying...")
                time.sleep(8 * s_try)
            else:
                raise RuntimeError("Failed to start GCP VM after 3 retries")
        self.gcp_started = True
        self.gcp_ever_started = True
        time.sleep(8)
        for attempt in range(1, 20):
            try:
                r = self.gcp_ssh("echo GCP_SSH_OK", check=False, timeout=45, retries=1)
                if r.returncode == 0:
                    break
            except subprocess.TimeoutExpired:
                log(f"  GCP SSH cold-boot wait attempt {attempt}/19 timed out...")
            time.sleep(4)
        else:
            raise RuntimeError("GCP VM SSH never became ready")

        self.gcp_ssh('mkdir -p "$HOME/g1-stage3-rl/splits"', timeout=60)
        uploads: list[tuple[Path, str]] = [
            (QWEN4_DIR / "desktop.use.highr.i1.reasoning.qwen4.yaml", "$HOME/g1-stage3-rl/desktop.use.highr.i1.reasoning.qwen4.yaml"),
            (STAGE4_MA_DIR / "run_rollout_stage4.py", "$HOME/g1-stage3-rl/run_rollout_stage4.py"),
            (splits_dir / "eval64_half_a.parquet", "$HOME/g1-stage3-rl/splits/eval64_half_a.parquet"),
            (splits_dir / "eval64_half_b.parquet", "$HOME/g1-stage3-rl/splits/eval64_half_b.parquet"),
        ]
        for local_p, remote_dst in uploads:
            subprocess.run(
                self.gssh + [f'--command=cat > "{remote_dst}" && chmod +x "{remote_dst}"'],
                input=local_p.read_bytes(), check=True, timeout=90,
            )
        log("Staged Qwen4 YAML, rollout runner, and eval64 Half A/B parquets onto GCP VM.")

    def prune_gcp_docker(self) -> None:
        log("Pruning GCP Docker containers/volumes cleanly...")
        self.gcp_ssh(
            'orphans=$(sudo -n docker ps -aq --filter name=lite-env); '
            'if [ -n "$orphans" ]; then sudo -n docker rm -f -v $orphans >/dev/null; fi; '
            'sudo -n docker system prune -f --volumes >/dev/null 2>&1 || true',
            check=False, timeout=90, retries=2,
        )

    def run_arm(self, arm_id: str, remote_parquet_name: str) -> dict[str, Any]:
        arm_dir = self.run_dir / "arms" / arm_id
        arm_dir.mkdir(parents=True, exist_ok=True)
        atomic_write(self.run_dir / "current-arm.log", f"{arm_id}\n")
        self.prune_gcp_docker()
        rport = self.args.relay_port
        remote_cmd = f"""
set -euo pipefail
stage="$HOME/g1-stage3-rl"
suite="$HOME/g1-public-five-20261126/cua"
proc="$HOME/g1-public-five-20261126/processor"
out="$stage/{self.gcp_run}/{arm_id}"
mkdir -p "$out"
curl -fsS --max-time 6 http://127.0.0.1:30012/v1/models | grep -q "{arm_id}"
if [ -f "$stage/vm-sampler.py" ]; then
    sudo -n "$suite/.venv/bin/python" "$stage/vm-sampler.py" >> "$out/vm.jsonl" &
    sampler=$!
else
    sampler=""
fi
cleanup_remote() {{
    if [ -n "$sampler" ]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
    fi
}}
trap cleanup_remote EXIT
cd "$suite"
sudo -n env \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    G1_BOOT_PARALLELISM={int(self.args.boot_parallelism)} G1_CDP_MAX_ATTEMPTS=25 G1_CDP_RETRY_SLEEP_S=2.0 \
    timeout --signal=TERM --kill-after=30 {int(self.args.rollout_timeout)} \
    "$suite/.venv/bin/python" "$stage/run_rollout_stage4.py" \
    --model-id Qwen/Qwen3.5-4B --model-path "$proc" \
    --env-id lite.osworld --sglang-server-url http://127.0.0.1:30012 \
    --prompt-data "$stage/splits/{remote_parquet_name}" \
    --group-size 1 --seed {int(self.args.seed)} --concurrency {int(self.args.concurrency)} \
    --config-path "$stage/desktop.use.highr.i1.reasoning.qwen4.yaml" \
    --sampling-kwargs '{{"temperature":0.0,"top_p":1.0,"max_new_tokens":{int(self.args.max_new_tokens)}}}' \
    --log-root "$out/rollout" --save-video false \
    --min-valid-frac 0.85 --max-attempts 3
"""
        log(
            f"[{arm_id}] Launching 32-task OSWorld eval ({remote_parquet_name}, "
            f"c={self.args.concurrency}, bp={self.args.boot_parallelism}, max_new_tokens={self.args.max_new_tokens})..."
        )
        t0 = time.monotonic()
        res = self.gcp_ssh(
            remote_cmd,
            extra_flags=[
                "--ssh-flag=-o ExitOnForwardFailure=yes",
                f"--ssh-flag=-R 127.0.0.1:30012:127.0.0.1:{rport}",
            ],
            check=False, timeout=int(self.args.rollout_timeout) + 300, retries=1,
        )
        dt = round(time.monotonic() - t0, 1)
        (arm_dir / "rollout-stdout.log").write_bytes(res.stdout or b"")
        log(f"[{arm_id}] Finished rollout rc={res.returncode} wall={dt}s")

        # Pull lightweight text-only trace archive locally (Perlmutter already captured full turns + dedup PNGs)
        tar_proc = subprocess.run(
            self.gssh + [
                f'--command=cd "$HOME/g1-stage3-rl/{self.gcp_run}/{arm_id}" '
                f'&& sudo -n tar --exclude="*.png" --exclude="*.jpg" --exclude="*.mp4" -czf - --ignore-failed-read vm.jsonl rollout'
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180,
        )
        if tar_proc.stdout:
            (arm_dir / "traces-text.tar.gz").write_bytes(tar_proc.stdout)
        (arm_dir / "traces-copy.log").write_bytes(tar_proc.stderr or b"")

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
        atomic_write(summary_path, json.dumps(summary, indent=2) + "\n")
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

    def signal_arm_done_and_pull_stats(self, arm_id: str) -> None:
        nersc_exec(f'touch "$SCRATCH/{self.nersc_work}/done-{arm_id}"', check=False, timeout=30)
        time.sleep(2)
        st_txt = nersc_exec(f'cat "$SCRATCH/{self.nersc_work}/stats-{arm_id}.json" 2>/dev/null || true', check=False)
        if "{" in st_txt:
            raw = st_txt[st_txt.index("{"):]
            atomic_write(self.run_dir / f"stats-{arm_id}.json", raw)
            try:
                self.arm_stats[arm_id] = json.loads(raw)
            except Exception:
                pass

    def _load_4b_eval64_refs(self) -> dict[str, dict[str, int]]:
        refs: dict[str, dict[str, int]] = {}
        showdown = REPO_ROOT / "output/stage5-mopd/mopd-3teacher-v2-20261205/eval64-showdown-summary.json"
        if showdown.is_file():
            try:
                data = json.loads(showdown.read_text(encoding="utf-8"))
                for key, label in (("ep2", "qwen35_4b_ep2"), ("lo_rl_step_12", "qwen35_4b_lo_rl_step_12")):
                    arm_obj = (data.get("arms") or {}).get(key) or {}
                    per_task = arm_obj.get("per_task") or []
                    if per_task:
                        refs[label] = {str(x["task_id"]): int(x.get("solved", 0)) for x in per_task}
            except Exception:
                pass
        return refs

    def write_final_summary(self) -> Path:
        report = aggregate_live_eval64_summary(
            self.arm_summaries.get("r1_bf16_half_a"),
            self.arm_summaries.get("r2_bf16_mtp_half_b"),
            self.arm_summaries.get("r3_fp8_half_a"),
            ref_4b_by_task=self._load_4b_eval64_refs(),
            stats_by_arm=self.arm_stats,
        )
        report["slurm_job_id"] = self.slurm_job_id
        report["nersc_work"] = self.nersc_work
        out_p = self.run_dir / "qwen4-eval64-summary.json"
        atomic_write(out_p, json.dumps(report, indent=2) + "\n")
        log(f"Wrote qwen4-eval64-summary.json -> {out_p}")
        return out_p

    def teardown(self) -> None:
        log("=== GUARANTEED $0/hr TEARDOWN STARTING ===")
        self.stop_tunnel_and_relay()
        if self.slurm_job_id:
            jid = self.slurm_job_id
            for fname in (f"gpu-telemetry-{jid}.csv", f"host-ram-{jid}.csv", f"gpu-device-{jid}.csv"):
                try:
                    txt = nersc_exec(f'cat "$SCRATCH/{self.nersc_work}/{fname}" 2>/dev/null || true', check=False, timeout=45)
                    if txt.strip():
                        atomic_write(self.run_dir / fname, txt)
                except Exception:
                    pass
            if not self.args.keep_slurm_alive:
                nersc_exec(
                    f'touch "$SCRATCH/{self.nersc_work}/done-r1_bf16_half_a" '
                    f'"$SCRATCH/{self.nersc_work}/done-r2_bf16_mtp_half_b" '
                    f'"$SCRATCH/{self.nersc_work}/done-r3_fp8_half_a" 2>/dev/null || true; '
                    f'scancel {jid} 2>/dev/null || true',
                    check=False, timeout=30,
                )
        if self.gcp_ever_started and not self.args.keep_gcp_alive:
            try:
                run_cmd([
                    "gcloud", "compute", "instances", "stop", self.gcp_vm,
                    f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet",
                ], check=False, timeout=180)
                run_cmd([
                    "gcloud", "compute", "instances", "set-machine-type", self.gcp_vm,
                    f"--project={self.gcp_project}", f"--zone={self.gcp_zone}", "--quiet",
                    "--machine-type=n2-standard-4",
                ], check=False, timeout=120)
                st = run_cmd([
                    "gcloud", "compute", "instances", "describe", self.gcp_vm,
                    f"--project={self.gcp_project}", f"--zone={self.gcp_zone}",
                    "--format=value(status,machineType.basename())",
                ], check=False, timeout=45).stdout.decode().strip()
                log(f"GCP final status ({self.gcp_project}/{self.gcp_vm}): {st}")
            except Exception as exc:
                log(f"Warning tearing down GCP: {exc}")
        log("=== TEARDOWN COMPLETE ===")

    def run(self) -> None:
        splits_dir = self.run_dir / "splits"
        build_eval64_halves(Path(self.args.splits_json), splits_dir)

        if self.args.attach_job:
            self.slurm_job_id = str(self.args.attach_job)
            log(f"Attaching to running Perlmutter job={self.slurm_job_id}")
        else:
            self.stage_perlmutter_scripts()
            self.allocate_interactive_4x_80g()

        plan = [
            ("r1_bf16_half_a", "eval64_half_a.parquet"),
            ("r2_bf16_mtp_half_b", "eval64_half_b.parquet"),
            ("r3_fp8_half_a", "eval64_half_a.parquet"),
        ]
        skip_set = set(self.args.skip_arms)
        for arm_id, pq_name in plan:
            if arm_id in skip_set:
                log(f"Skipping {arm_id} (--skip-arms)")
                continue
            node = self.wait_for_arm_ready(arm_id, timeout_s=1200)
            self.start_tunnel_and_relay(node)
            if not self.gcp_started:
                self.ensure_gcp_ready_and_stage_halves(splits_dir)
            try:
                self.arm_summaries[arm_id] = self.run_arm(arm_id, pq_name)
            finally:
                self.stop_tunnel_and_relay()
                self.signal_arm_done_and_pull_stats(arm_id)
                self.write_final_summary()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default=str(REPO_ROOT / "output/qwen4-moe-eval64/live-20261206"))
    p.add_argument("--nersc-work", default="g1-qwen4/live-eval64-20261206")
    p.add_argument("--gcp-run", default="qwen4-live-eval64-20261206")
    p.add_argument("--gcp-project", default=DEFAULT_GCP_PROJECT)
    p.add_argument("--gcp-zone", default=DEFAULT_GCP_ZONE)
    p.add_argument("--gcp-vm", default=DEFAULT_GCP_VM)
    p.add_argument("--splits-json", default=str(DEFAULT_SPLITS_JSON))
    p.add_argument("--wall", default="02:00:00")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--boot-parallelism", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=3072)
    p.add_argument("--rollout-timeout", type=int, default=2400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--bf16-moe-backend", default="auto")
    p.add_argument("--fp8-moe-backend", default="auto")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--tunnel-port", type=int, default=18327)
    p.add_argument("--relay-port", type=int, default=18328)
    p.add_argument("--skip-arms", nargs="*", default=[])
    p.add_argument("--attach-job", default="")
    p.add_argument("--keep-slurm-alive", action="store_true")
    p.add_argument("--keep-gcp-alive", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    session = Qwen4LiveEvalSession(args)

    def _sig_handler(signum, _frame):
        log(f"Received signal {signum}; running guaranteed teardown...")
        session.teardown()
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    try:
        session.run()
        return 0
    finally:
        session.teardown()


if __name__ == "__main__":
    raise SystemExit(main())
