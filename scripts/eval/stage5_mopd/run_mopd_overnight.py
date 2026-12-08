#!/usr/bin/env python3
"""Stage 5 Task 2 Same-Base Multi-Teacher On-Policy Distillation (MOPD) Overnight Orchestrator.

Reuses Stage 3's hardened OvernightSession infrastructure (1x A100 persistent vLLM with 0s LoRA
hot-swap, auto 4h Slurm recycle, zero-idle GCP VM stop/start, IAP retry, guaranteed teardown),
replacing the RL learner burst with our 4x A100 DDP same-base MOPD burst (`mopd_learner.py`)
co-hosting student + 3 frozen safe8 r=64 teachers (lo_rl_step_12, specialist_calc_rl, ep2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts/eval/stage3_rl"))
import run_overnight_rl as base_orch  # noqa: E402


def sync_mopd_code_to_perlmutter(nersc_work: str, token_path: Path) -> None:
    base_orch.sync_code_to_perlmutter(nersc_work, token_path)
    base_orch.log("Syncing Stage 5 MOPD code & burst script to Perlmutter...")
    p1 = subprocess.Popen(
        [
            "tar", "-czf", "-", "-C", str(REPO_ROOT),
            "g1/training/opd",
            "scripts/nersc/run_stage5_mopd_update.sh",
            "scripts/eval/stage5_mopd",
        ],
        stdout=subprocess.PIPE,
    )
    p2 = subprocess.Popen(base_orch.NSSH + [f'tar -xzf - -C "{base_orch.REMOTE_REPO}"'], stdin=p1.stdout)
    assert p1.stdout is not None
    p1.stdout.close()
    assert p2.wait() == 0 and p1.wait() == 0


class MOPDOvernightSession(base_orch.OvernightSession):
    def join_and_run_mopd_burst(
        self,
        *,
        wave_tag: str,
        init_student: str,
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
        remote_update_summary = f"{remote_wave_dir}/mopd-update-summary.json"

        base_orch.log(f"[{wave_tag}] Uploading traces ({local_tar.stat().st_size // 1024} KiB) & joining captures...")
        base_orch.nersc_exec(f'mkdir -p "{remote_wave_dir}"')
        with local_tar.open("rb") as f:
            subprocess.run(base_orch.NSSH + [f'cat > "{remote_tar}"'], stdin=f, check=True, timeout=60)

        base_orch.nersc_exec(
            f'"{base_orch.NERSC_PY}" "{base_orch.REMOTE_REPO}/scripts/eval/stage3_rl/analyze_wave.py" '
            f'--traces "{remote_tar}" '
            f'--capture-dir "$SCRATCH/{self.nersc_work}/rl-capture" '
            f'--wave-tag "{wave_tag}" '
            f'--expected-adapter "{expected_adapter_name}" '
            f'--out-summary "{remote_join_summary}" '
            f'--out-joined-jsonl "{remote_joined}"',
            timeout=120,
        )
        join_txt = base_orch.nersc_exec(f'cat "{remote_join_summary}"', timeout=60)
        join_data = json.loads(join_txt[join_txt.index("{"):])
        (self.run_dir / "waves" / wave_tag / "join-summary.json").write_text(json.dumps(join_data, indent=2) + "\n")
        cj = join_data.get("capture_join", {})
        base_orch.log(f"[{wave_tag}] Capture join: match_rate={cj.get('match_rate_pct')}%, stale_ok={cj.get('zero_stale_policy_mixing')}")
        if float(cj.get("match_rate_pct", 0.0)) < 95.0:
            raise RuntimeError(f"Capture join too low ({cj.get('match_rate_pct')}%) on {wave_tag}!")

        learner_log = f"{remote_wave_dir}/mopd-burst.log"
        vgate_flag = "1" if self.args.calc_verifier_gate else "0"
        update_cmd = (
            f'env CALC_POE_ALPHA="{self.args.calc_poe_alpha}" CALC_VERIFIER_GATE="{vgate_flag}" '
            f'bash "{base_orch.REMOTE_REPO}/scripts/nersc/run_stage5_mopd_update.sh" '
            f'"{init_student}" "{self.args.teacher_iw}" "{self.args.teacher_calc}" "{self.args.teacher_anchor}" '
            f'"{remote_joined}" "$SCRATCH/{self.nersc_work}/rl-capture/images" '
            f'"{out_adapter_dir}" "{remote_update_summary}" '
            f'"{self.args.lr}" "{self.args.episodes_per_step}" "{init_optimizer}" "{out_optimizer}" "{wave_seed}"'
        )
        base_orch.log(f"[{wave_tag}] Running 4x A100 interactive MOPD DDP burst (calc_poe={self.args.calc_poe_alpha}) -> {out_adapter_dir}...")
        burst_rc = 0
        try:
            res = base_orch.run_cmd(
                base_orch.NSSH + [
                    f'salloc -A {base_orch.NERSC_GPU_ACCOUNT} -C gpu -q interactive --nodes=1 --ntasks=1 --gpus-per-node=4 '
                    f'--cpus-per-task=128 --time=00:45:00 -J g1-s5-mopd '
                    f'bash -lc \'srun --ntasks=1 {update_cmd}\' > "{learner_log}" 2>&1'
                ],
                check=False,
                timeout=2400,
                capture=True,
            )
            burst_rc = res.returncode
        except subprocess.TimeoutExpired:
            burst_rc = 124
        if burst_rc != 0:
            base_orch.log(f"[{wave_tag}] 4x interactive burst rc={burst_rc}; falling back to 2x A100 shared_interactive...")
            res2 = base_orch.run_cmd(
                base_orch.NSSH + [
                    f'salloc -A {base_orch.NERSC_GPU_ACCOUNT} -C gpu -q shared_interactive --nodes=1 --ntasks=1 --gpus=2 '
                    f'--cpus-per-task=64 --mem=110G --time=00:55:00 -J g1-s5-mopd2 '
                    f'bash -lc \'srun --ntasks=1 {update_cmd}\' > "{learner_log}.fb2" 2>&1'
                ],
                check=False,
                timeout=3000,
                capture=True,
            )
            if res2.returncode != 0:
                tail = base_orch.nersc_exec(f'tail -n 35 "{learner_log}" "{learner_log}.fb2" 2>/dev/null || true', check=False)
                raise RuntimeError(f"MOPD burst failed on {wave_tag} (rc={res2.returncode})!\n{tail}")

        upd_txt = base_orch.nersc_exec(f'cat "{remote_update_summary}"', timeout=60)
        upd = json.loads(upd_txt[upd_txt.index("{"):])
        (self.run_dir / "waves" / wave_tag / "mopd-update-summary.json").write_text(json.dumps(upd, indent=2) + "\n")
        base_orch.log(
            f"[{wave_tag}] MOPD PASS: wall={upd['wall_seconds']}s steps={upd['total_steps']} "
            f"per_teacher_jsd={upd['per_teacher_mean_jsd']} grad_cos={upd.get('cross_domain_grad_cosine')}"
        )
        return upd

    def run(self) -> None:
        sync_mopd_code_to_perlmutter(self.nersc_work, self.token_path)

        current_adapter_path = self.args.init_student
        current_optimizer_path = self.args.init_optimizer
        start_step = int(self.args.start_step)
        current_adapter_name = f"mopd_step_{start_step}"
        baseline_think_chars = float(self.args.baseline_think_chars)

        if self.args.run_init_eval and self.args.eval_parquet and start_step > 0:
            self.ensure_serving_ready(min_minutes_needed=60.0)
            eval_tag = f"{self.args.eval_tag_prefix}_{current_adapter_name}"
            eval_sum = self.run_gcp_wave(
                wave_tag=eval_tag,
                adapter_spec=f"{current_adapter_name}={current_adapter_path}",
                remote_parquet=self.args.eval_parquet,
                group_size=1,
                temp=0.0,
                top_p=1.0,
                concurrency=self.args.concurrency,
                boot_par=self.args.boot_par,
            )
            solves = round(eval_sum["pass_at_1_pct"] * eval_sum["n_rollouts_valid"] / 100.0)
            base_orch.log(f"[{eval_tag}] INIT EVAL ({self.args.eval_parquet}): {solves}/{eval_sum['n_rollouts_valid']} ({eval_sum['pass_at_1_pct']}%)")
            self.eval_history.append({
                "eval_tag": eval_tag,
                "adapter": current_adapter_name,
                "adapter_path": current_adapter_path,
                "solves": solves,
                "valid": eval_sum["n_rollouts_valid"],
                "solve_pct": eval_sum["pass_at_1_pct"],
            })
            if self.args.num_waves > 0 and self.args.min_mid_eval_pct > 0 and eval_sum["pass_at_1_pct"] < self.args.min_mid_eval_pct:
                self.halt_reason = f"{eval_tag}: solve_pct={eval_sum['pass_at_1_pct']}% < min_mid_eval_pct={self.args.min_mid_eval_pct}%"
                base_orch.log(f"MOPD EVAL GUARDRAIL HALT: {self.halt_reason}")
                return
            if self.args.num_waves > 0:
                self.stop_gcp_vm_for_idle()

        for offset in range(1, self.args.num_waves + 1):
            wave_num = self.args.start_wave + offset - 1
            step_num = start_step + offset
            elapsed_h = (time.monotonic() - self.started_mono) / 3600.0
            if elapsed_h >= self.args.max_gcp_hours:
                self.halt_reason = f"Reached max_gcp_hours={self.args.max_gcp_hours} before wave {wave_num}"
                break

            self.ensure_serving_ready(min_minutes_needed=70.0)
            wave_tag = f"mopd_wave_{wave_num:02d}_step{step_num - 1}"
            adapter_spec = f"{current_adapter_name}={current_adapter_path}"
            remote_parquet = f"{self.args.wave_prefix}_{wave_num:02d}.parquet"

            wave_sum = self.run_gcp_wave(
                wave_tag=wave_tag,
                adapter_spec=adapter_spec,
                remote_parquet=remote_parquet,
                group_size=1,
                temp=self.args.temp,
                top_p=self.args.top_p,
                concurrency=self.args.concurrency,
                boot_par=self.args.boot_par,
            )
            can = wave_sum["behavioral_canaries"]
            base_orch.log(
                f"[{wave_tag}] G=1 on-policy pass@1={wave_sum['pass_at_1_pct']}% valid={wave_sum['valid_rate_pct']}% "
                f"prem_done={can['premature_done_of_failures_pct']}% parse_err={can['parse_error_rate_pct']}% "
                f"think_chars={can['mean_think_chars']}"
            )
            if wave_sum["valid_rate_pct"] < 80.0 or can["parse_error_rate_pct"] > 3.0:
                self.halt_reason = f"{wave_tag}: canary fail valid={wave_sum['valid_rate_pct']}% parse={can['parse_error_rate_pct']}%"
                break
            if baseline_think_chars > 0 and can["mean_think_chars"] < 0.55 * baseline_think_chars:
                self.halt_reason = f"{wave_tag}: think collapse {can['mean_think_chars']}"
                break

            # Stop GCP VM during 4x A100 MOPD burst (0% idle GCP spend!)
            self.stop_gcp_vm_for_idle()
            next_name = f"mopd_step_{step_num}"
            next_adapter_dir = f"{base_orch.NERSC_SCRATCH}/{self.nersc_work}/adapters/{next_name}"
            next_optim_path = f"{base_orch.NERSC_SCRATCH}/{self.nersc_work}/adapters/optimizer_step_{step_num}.pt"
            upd = self.join_and_run_mopd_burst(
                wave_tag=wave_tag,
                init_student=current_adapter_path,
                out_adapter_dir=next_adapter_dir,
                expected_adapter_name=current_adapter_name,
                init_optimizer=current_optimizer_path,
                out_optimizer=next_optim_path,
                wave_seed=100 + wave_num,
            )
            if upd["status"] != "PASS":
                self.halt_reason = f"{wave_tag}: MOPD learner integrity failed"
                break

            current_adapter_path = next_adapter_dir
            current_adapter_name = next_name
            current_optimizer_path = next_optim_path

            self.wave_history.append({
                "wave_idx": step_num,
                "wave_tag": wave_tag,
                "pass_at_1_pct": wave_sum["pass_at_1_pct"],
                "premature_done_pct": can["premature_done_of_failures_pct"],
                "parse_error_pct": can["parse_error_rate_pct"],
                "mean_think_chars": can["mean_think_chars"],
                "new_adapter": current_adapter_name,
                "per_teacher_mean_jsd": upd["per_teacher_mean_jsd"],
                "cross_domain_grad_cosine": upd.get("cross_domain_grad_cosine", {}),
                "update_wall_s": upd["wall_seconds"],
            })

            # Optional mid-run & final eval115 gate
            is_final = (offset == self.args.num_waves)
            should_eval = (self.args.eval_every > 0 and step_num % self.args.eval_every == 0) or is_final
            if should_eval and self.args.eval_parquet:
                self.ensure_serving_ready(min_minutes_needed=60.0)
                eval_tag = f"{self.args.eval_tag_prefix}_{current_adapter_name}"
                eval_sum = self.run_gcp_wave(
                    wave_tag=eval_tag,
                    adapter_spec=f"{current_adapter_name}={current_adapter_path}",
                    remote_parquet=self.args.eval_parquet,
                    group_size=1,
                    temp=0.0,
                    top_p=1.0,
                    concurrency=self.args.concurrency,
                    boot_par=self.args.boot_par,
                )
                solves = round(eval_sum["pass_at_1_pct"] * eval_sum["n_rollouts_valid"] / 100.0)
                base_orch.log(f"[{eval_tag}] EVAL ({self.args.eval_parquet}): {solves}/{eval_sum['n_rollouts_valid']} ({eval_sum['pass_at_1_pct']}%)")
                self.eval_history.append({
                    "eval_tag": eval_tag,
                    "adapter": current_adapter_name,
                    "adapter_path": current_adapter_path,
                    "solves": solves,
                    "valid": eval_sum["n_rollouts_valid"],
                    "solve_pct": eval_sum["pass_at_1_pct"],
                })
                if not is_final and self.args.min_mid_eval_pct > 0 and eval_sum["pass_at_1_pct"] < self.args.min_mid_eval_pct:
                    self.halt_reason = f"{eval_tag}: solve_pct={eval_sum['pass_at_1_pct']}% < min_mid_eval_pct={self.args.min_mid_eval_pct}%"
                    base_orch.log(f"MOPD EVAL GUARDRAIL HALT: {self.halt_reason}")
                    break
                if not is_final:
                    self.stop_gcp_vm_for_idle()


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 5 Task 2 Same-Base MOPD Overnight Orchestrator")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--nersc-work", required=True)
    p.add_argument("--gcp-run", required=True)
    p.add_argument("--init-student", required=True, help="Perlmutter path to SVD-merged or ep2 init adapter")
    p.add_argument("--teacher-iw", required=True, help="Perlmutter path to frozen lo_rl_step_12")
    p.add_argument("--teacher-calc", required=True, help="Perlmutter path to frozen specialist_calc_rl")
    p.add_argument("--teacher-anchor", default=base_orch.EP2_ADAPTER, help="Perlmutter path to frozen ep2 anchor")
    p.add_argument("--init-optimizer", default="")
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--start-wave", type=int, default=1)
    p.add_argument("--num-waves", type=int, default=8)
    p.add_argument("--wave-prefix", default="splits/mopd_waves/mopd_wave")
    p.add_argument("--eval-parquet", default="splits/osworld.eval115.libreoffice.parquet")
    p.add_argument("--eval-tag-prefix", default="eval115_mopd")
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--run-init-eval", action="store_true", help="Evaluate init_student on eval_parquet before starting waves")
    p.add_argument("--min-mid-eval-pct", type=float, default=38.0, help="Early-stop guardrail on mid-run eval115 (ep2=40.0%)")
    p.add_argument("--calc-poe-alpha", type=float, default=0.30, help="Logit PoE weight on teacher_calc vs teacher_anchor for Calc turns")
    p.add_argument("--calc-verifier-gate", action="store_true", help="Anchor solved Calc episodes and Done turns 100% to ep2")
    p.add_argument("--temp", type=float, default=0.7, help="On-policy student rollout temperature (G=1)")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--episodes-per-step", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=56)
    p.add_argument("--boot-par", type=int, default=6)
    p.add_argument("--serve-gpus", type=int, default=2)
    p.add_argument("--gcp-machine", default="n2-standard-32")
    p.add_argument("--baseline-think-chars", type=float, default=170.0)
    p.add_argument("--max-gcp-hours", type=float, default=6.0)
    p.add_argument("--tunnel-port", type=int, default=18686)
    p.add_argument("--relay-port", type=int, default=18687)
    args = p.parse_args()

    sess = MOPDOvernightSession(args)

    def _sig_handler(signum, _frame):
        sess.halt_reason = f"Received signal {signum}"
        raise KeyboardInterrupt(sess.halt_reason)

    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        sess.run()
    finally:
        sess.teardown()


if __name__ == "__main__":
    main()
