# G1 Master Plan — Multi-Stage S-LoRA & Online RL Post-Training for Multimodal Computer-Use Agents

**Status:** ACTIVE SINGLE SOURCE OF TRUTH (Updated `2026-11-28 EST`)  
**Supersedes:** All prior specs, Codex drafts, OPD-only plans, and Oct/Nov workstreams (preserved in [docs/archive/](archive/README.md)).  
**Base Model:** `Qwen/Qwen3.5-4B` (rev `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, hybrid 3:1 Gated DeltaNet + Full Attention VLM)  
**Benchmark:** `Lite.OSWorld` (pinned CUA-Lite `2af69268c0573f4c12aac391cc03125e6d5c7974`, official 328-task eval catalog, `eval64` stratified dev/eval suite + final `eval328` target)  
**Core Thesis:** Build an end-to-end, systems-engineered **multi-stage S-LoRA post-training pipeline** — **Generalist LoRA SFT → Domain-Specialized Composable S-LoRA → Online Multimodal LoRA GRPO** — that matches or exceeds full-parameter fine-tuning (`44.8%–46.65%`) while updating only **`2.05%`** of parameters (`95.2M` / `4.63B`) and serving multiple domain adapters concurrently over a single frozen base model via **`vLLM 0.34.0 --enable-lora`**.

---

## 1. End-to-End Post-Training Architecture

```mermaid
flowchart LR
    data["Lite.ScaleCUA<br/>10,945 GPT-5.5 + &lt;think&gt;<br/>1920x1080 trajectories"]
    s0["Stage 0 (DONE)<br/>vLLM S-LoRA Parity<br/>DDP + Kernel Tuning<br/>LR Probe"]
    s1["Stage 1 (DONE — 43.8%)<br/>Generalist LoRA SFT<br/>5K trajs x 2 ep<br/>safe8 r=64 (2.05% params)"]
    s2["Stage 2 (NEXT)<br/>Domain Specialists S-LoRA<br/>LibreOffice + multi_apps<br/>+ Matched Control (5.9K unseen)"]
    s3["Stage 3 (PLANNED)<br/>Online Multimodal GRPO<br/>Verifiable OSWorld Rewards<br/>0s LoRA Hot-Swap Policy Sync"]
    serve["DP=4 vLLM 0.34.0 --enable-lora<br/>Concurrent Multi-Adapter Serving<br/>(base + generalist + specialists + RL)<br/>0s switching, 364 MiB/adapter"]

    data --> s0 --> s1 --> s2 --> s3
    s1 --> serve
    s2 --> serve
    s3 --> serve
```

### Why This Architecture Matters (ML + Systems Pillars)
- **ML Post-Training Rigor:** Strict train/eval multimodal protocol parity (`highr.i1`: `1920×1080`, `image_max=1`, `fold_size=1`, `history_n=100`, `<think>` reasoning), failure-trace-driven data curation, family-disjoint hyperparameter probing, 3-phase domain annealing with replay floor, LoRA weight souping (`WiSE-FT`), matched-budget causal controls (`General + Extra Data` vs. `Domain Specialist`), honest regression accounting (unrouted vs. routed S-LoRA), `pass@k` pre-RL headroom diagnostics, and verifiable on-policy RL (`GRPO`).
- **Systems Post-Training Rigor:** Verified unmerged multi-LoRA serving parity (`safe8` Punica kernels `<1e-2` vs. PEFT), DDP super-block length-grouped sharding eliminating left-padding waste (`14,951 tok/s`, `96.4%` A100 utilization, `375 W / 400 W` TDP), lossless Slurm chunked checkpointing, `DP=4` / `DP=2` least-inflight inference routing (`1,169/1,169/1,169/1,168` load balance, `5.9×` lower latency), SSD-backed hardened container orchestration (`0 / 576` infra/CDP errors across all `eval64` campaigns), and `0`-second adapter hot-swapping.

### Operating Principles (First-Principles Frontier Post-Training Discipline)
1. **Audit failure traces before designing the next stage:** Never tune from aggregate scores alone — diagnose *why* failures happen (e.g., Stage 1 `ep2_think`'s `36` failures = `58%` false-confidence premature `Done.` at mean `15.9` turns + `42%` `max_steps=30`, vs. `8.8` mean turns on solved tasks and `0` token-cap truncations).
2. **Data curation > blind volume:** Shape the training distribution (horizon/difficulty weighting, domain annealing, replay floors) to match the failure regime rather than uniformly sampling short trivial trajectories.
3. **Every intervention gets a fast pre-flight diagnostic & causal control:** Run family-disjoint dual-NLL probes before full runs, test free-lunch LoRA souping (`WiSE-FT`) before eval, include matched-compute general controls (`general_matched_ctrl`), and run `pass@4` headroom checks before spending RL compute.
4. **Co-design ML & Systems:** Right-size GPU DP vs. VM disk I/O from live telemetry (`26%` A100 util vs. `17–33%` `pd-standard` IO PSI → `DP=2` + `pd-balanced` SSD).

---

## 2. Canonical Stack, Invariants & Provenance Pins

| Component | Locked Value / Path | Invariant |
| :--- | :--- | :--- |
| **Student base model** | `Qwen/Qwen3.5-4B` (`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), `/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B` | Frozen base SHA-256 verified before & after every training run; vision tower 100% frozen |
| **LoRA profile** | **`safe8`** (`152` text-backbone modules: `q/k/v/o_proj`, `gate/up/down_proj`, DeltaNet `out_proj`), `r=64`, `alpha=128`, `dropout=0.0`, BF16 (`95,158,272` trainable params = `2.05%`, `364 MiB` artifact) | Locked by Stage 0 Gate 0A (`within-vLLM unmerged vs merged` median `0.0068` / max `0.088`, excess vs PEFT `<1e-2`) |
| **Multimodal protocol** | **`highr.i1` + `<think>`** (`configs/data/renderer.paper-reasoning.json` ↔ `desktop.use.highr.i1.reasoning.yaml`): native `1920×1080` (`smart_resize` → `1920×1088`), `image_max=1`, `fold_size=1`, `history_n=100`, `max_seq=32768`, `max_steps=30`, `temperature=0.0` | **Strict train/eval parity:** never score a `highr.i1` checkpoint under `lowr/compact` |
| **Teacher corpus (staged)** | `cua-lite/Lite.ScaleCUA` (`40c2acc496df283f175929313686255b2baa6869`), `desktop.use.train.gpt5_5` — all `745` shards (`59.78 GiB`) on `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/raw-shards` (`10,945` verifier-success eligible trajectories: `5,000` used in Stage 1, **`5,945` unseen reserved for Stage 2**) | Zero eval task ID or family overlap; deterministic seeded manifests |
| **Training runtime** | Perlmutter `podman-hpc` `sglang:v0.5.9-cu129-amd64` + `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python` (`torch 2.9.1+cu129`, `transformers 5.24.1`, `peft 0.18.1`, `fla 0.6.0`, `causal-conv1d 1.7.0`) | Pure DDP, `MBS=1`, `grad_ckpt=True`, `trajectory_grouping="length"` (super-block sharding), `require_fast_kernels=True` |
| **Serving runtime** | Perlmutter host `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python` (**`vLLM 0.34.0 --enable-lora`**, `DP=4` via `scripts/eval/stage1_slora/`) + GCP `n2-standard-32` (`32` OSWorld workers, `boot_parallelism=8`) | Local `/tmp` FlashInfer/Triton caches per GPU; guaranteed teardown (`squeue` empty + GCP `TERMINATED` & restored to `n2-standard-4`) |

---

## 3. Master 4-Stage Roadmap & Live Scorecard

### Stage 0 — S-LoRA Parity, DDP Optimization & Eval Calibration (`COMPLETE`)
- **Gate 0A (Multi-LoRA vLLM Parity, Job `62130047`):** Verified concurrent mixed-batch serving (`base + adapter_a + adapter_b` in `0.86s`, exact prompt length `2081 == 2081`, PEFT logprob parity `<1e-2`), locking `safe8` over `full12`. Receipt: [multilora-vllm-parity.json](../output/stage0-sft-prep/multilora-vllm-parity.json).
- **Gate 0C (DDP Throughput & Memory Sweep, Jobs `62130047` / `62132071`):** Caught & fixed silent Accelerate `BatchSamplerShard` double-sharding bug in `TrajectoryLengthSampler`; proved `MBS=1 + grad_ckpt=True + super-block length grouping` is `+74%` faster than `MBS=2` (eliminating left-padding waste) at `<32 GiB` peak VRAM on 40 GB A100s. Receipts: [sft-ddp-bench-mbs1.json](../output/stage0-sft-prep/sft-ddp-bench-mbs1.json).
- **Eval Calibration (`step1-eval64`, Job `62121563`):** Hardened 64-task stratified official Lite.OSWorld harness (`0/256` infra errors), reproducing CUA-Lite's public full-FT checkpoints (`Base 25.0% → GPT-5.5 FT 32.8% → Qwen3.8-27B FT 37.5%`). Receipt: [step1-eval64 README](../output/cua-lite-step1-eval64/run-20261128T0135Z/README.md).
- **Family-Disjoint Mini 3-LR Probe (Job `62133558`):** `0` family overlap (`64` held-out trajs, `66,503` tokens): Base `0.8680` → `2e-5`: `0.6201` → `5e-5`: `0.5470` → **`1e-4`: `0.5100` (`-0.3581`, ppl `1.665`, zero grad spikes)**. Receipt: [lr-probe-results.json](../output/stage1-generalist/lr-probe-results.json).

---

### Stage 1 — Flagship Generalist LoRA SFT (`COMPLETE — GATE PASSED`)
- **Training (`Jobs 62135223 → 62141016`, `4× A100-40GB`):** `5,000` `gpt5_5 + <think>` × `highr.i1` trajectories × 2 epochs (`314/314` steps, `10,000` trajs, `84,946` turns, `349.65M` input tokens, `9.47M` supervised tokens), `LR=1e-4 → 2e-5` cosine (`10%` warmup), **`14,951 tok/s`** steady-state, **`96.84% / 95.92%`** active A100 util (`370 W` mean power), **`26.91` A100-hrs**, `0` NaNs/spikes, `adapter_reload_equal=True`, `frozen_base_unchanged=True`, `reload-generation=PASS (1.0 valid/match)`.
- **Saved Flagship Artifacts on Perlmutter `$PSCRATCH`:**
  - Champion Epoch 2 adapter (step `314`): `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter` (`checkpoint_hash: d3834a9db2e1771b1c9342127ff36a5f77220787815499d3d32cade492005408`)
  - Exact Epoch 1 checkpoint (step `157`): `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p1/checkpoints/checkpoint-157`
  - Plus 11 additional full resumable checkpoints (`30, 60, 90, 120, 150, 177, 180, 210, 240, 270, 300, 314`).
- **Live 5-Arm `eval64` Results (Job `62151942`, `DP=4` Unmerged `vLLM 0.34.0 --enable-lora`, `320` rollouts, `4,672/4,672` HTTP-200, `0` infra errors):**
  - `base_nothink`: **`13 / 64 (20.3%)`** (`64/64` valid)
  - `ep2_nothink`: **`18 / 64 (28.1%)`** (`64/64` valid)
  - `base_think`: **`19 / 64 (29.7%)`** (`64/64` valid — calibrated to upstream `28.50%`)
  - `ep1_think` (step `157`): **`26 / 64 (40.6%)`** (`63/64` valid)
  - **`ep2_think` (step `314`, Champion):** **`28 / 64 (43.8%)`** (`64/64` valid, `0` parse failures, `p50=2.31s` latency)
  - **Statistically Significant Paired Gains (`n=64`):**
    - `ep2_think − base_think`: **`+9/64 (+14.1 pts, 11W/2L, p = 0.0225)`**
    - `ep2_think − ep2_nothink`: **`+10/64 (+15.6 pts, 13W/3L, p = 0.0213)`**
    - `ep2_think − base_nothink`: **`+15/64 (+23.4 pts, 16W/1L, p = 0.0003)`**
    - Beats CUA-Lite public full-FT `GPT-5.5` (`+10.9 pts`) & `Qwen3.8-27B` (`+6.2 pts`) on the exact same 64 tasks, beats 14/15 upstream full-FT cells, and lands within **`1.0 pt`** of upstream `#1` full-FT full solves (`147/328 = 44.8%`).
  - Full details: [Stage 1 Plan](plans/2026-11-27-stage1-slora-generalist-plan.md) · [Stage 1 eval64 Report](../output/stage1-generalist/eval64-20261128/README.md).

---

### Stage 2 — Domain-Specialized S-LoRA & Concurrent Multi-Adapter Routing (`NEXT — IN PROGRESS`)
**Objective:** Lift our two highest-headroom, deterministic desktop failure domains (**LibreOffice Suite** + **`multi_apps`**, representing **75% of all Stage 1 unsolved tasks**, deliberately excluding Chrome due to live-website anti-bot noise) while proving **zero off-domain regression** via concurrent multi-adapter S-LoRA serving and **causal specialization lift** over a matched-budget general control.

- **Failure-Trace Diagnosis Driving Stage 2 (`ep2_think` audit, `36` failures):**
  - Solved tasks (`28`): mean **`8.8` turns** (matching Stage 1's `8.5`-turn training average).
  - Failures (`36`): **`58%` (`21/36`) false-confidence premature `Done.` (`response` tool) at mean `15.9` turns** (`4/5` Calc failures, `7/14` `multi_apps` failures) + **`42%` (`15/36`) hit `max_steps=30`** (`7/14` `multi_apps`, `3/5` Impress); **`0`** token-cap truncations (max response `1,297` chars).
- **Data Source & Horizon-Aware Curation (Already Staged, Zero Download):**
  - Strictly disjoint **`5,945` UNSEEN** verifier-successful `gpt5_5 + <think>` trajectories remaining in `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/raw-shards` (`Stage 2 ∩ Stage 1 = ∅`, zero eval family overlap).
  - **Length/Complexity-Aware Sampling:** Upsample **medium-to-long-horizon unseen trajectories (`≥ 6–8` turns)** inside LibreOffice and `multi_apps` (retaining a calibrated fraction of shorter trajectories) so Stage 2 directly targets the 10–25 turn reasoning, dialog-handling, and end-of-task verification regime where Stage 1 fails.
- **3-Phase Smooth Domain Annealing + Cold-Start Protection (Option A — 2 Specialists + 1 Causal Control):**
  - All 3 runs initialize from Stage 1 Champion **`ep2`** (`init_adapter_path = p2/adapter`, keeping every adapter a standalone **`364 MiB` `safe8` `r=64` LoRA** over the single frozen `Qwen3.5-4B` base), using **`15%` linear warmup** (to protect against AdamW `m_t, v_t` cold-start shock) + **lower cosine peak LR** selected by a **5-min Dual-NLL Mini-Probe** (`LR ∈ {1e-5, 2e-5, 5e-5}` scored simultaneously on family-disjoint **`val_nll_target`** AND **`val_nll_nontarget`**!).
  - **3-Phase Domain Annealing Schedule** implemented inside super-block `TrajectoryLengthSampler` (preserving `~15,000 tok/s` / `96%` GPU util):
    - **Phase 1 (first `25%` of steps, warmup → peak LR):** **`50%` target / `50%` general replay** (`16/16` per `GBS=32` step) — gentle manifold entry.
    - **Phase 2 (middle `50%` of steps, mid cosine):** **`75%` target / `25%` general replay** (`24/8`) — concentrated domain specialization.
    - **Phase 3 (final `25%` of steps, low-LR cooldown):** **`85%` target / `15%` general replay** (`27/5`) — domain sharpening with a permanent `15%` replay floor blocking late recency forgetting.
  - **The 3 Stage 2 Adapters (`~4–5` A100-hrs each):**
    1. **`specialist_office`** (`libreoffice_calc` + `libreoffice_impress` + `libreoffice_writer`; `22/64` eval tasks, `13` unsolved)
    2. **`specialist_multiapp`** (`multi_apps`; `18/64` eval tasks, `14` unsolved)
    3. **`general_matched_ctrl`** *(Causal Control)* — exact same optimizer step budget, warmup, LR, and unseen trajectory count, sampled uniformly across all 10 domains.
- **Free-Lunch LoRA Weight Souping (`WiSE-FT`) Before Live Eval:**
  - Because `θ_ep2` and `θ_specialist` share linear mode connectivity, interpolate on CPU (`0` GPU-hrs, 2 s): `θ_soup(α) = (1 - α)·θ_ep2 + α·θ_specialist` for `α ∈ {0.5, 0.75, 1.0}` and evaluate on disjoint dual-NLL val (`val_nll_target` vs. `val_nll_nontarget`) to pick the Pareto-optimal adapter before OSWorld evaluation.
- **Step-0 Router & Evaluation Protocol (`eval64`, `DP=2` `vLLM 0.34.0 --enable-lora` + `pd-balanced` SSD option):**
  - **Zero-Shot Step-0 Base Router:** Uses the already-loaded `Qwen3.5-4B` base (`lora_request=None`, `enable_thinking=False`, `<10` tokens, `<0.2s`, `0` extra VRAM) to classify `(instruction + initial 1920×1080 screenshot) → {"office", "multi_apps", "general"}` once per episode; validated first on **`300` labeled unseen `gpt5_5` trajectories** (`≥ 90%` accuracy gate; train a 2-min `router_lora` only if zero-shot misses the `office` vs. `multi_apps` boundary).
  - **Unrouted Evals:** Score `specialist_office`, `specialist_multiapp`, and `general_matched_ctrl` individually across all 64 tasks → transparent target-domain lift vs. non-target forgetting.
  - **Live Concurrent S-LoRA Routed Eval:** Load `base`, `ep2`, `specialist_office`, and `specialist_multiapp` simultaneously in **ONE `vLLM 0.34.0 --enable-lora` server**, reporting **both** end-to-end **Predicted-Router S-LoRA** (zero oracle leakage) and **Oracle-Routed S-LoRA** (upper bound) plus real mixed-adapter serving latency/throughput!
- **Stage 2 Estimated Budget:** `~14–18` A100-hrs training + `~4–5` A100-hrs & `~$2.50` GCP evaluation.

---

### Stage 3 — Online Multimodal LoRA GRPO RL (`PLANNED — AFTER STAGE 2`)
**Objective:** Close the full post-training loop (**SFT → Domain S-LoRA → Online Verifiable RL**) and directly attack SFT's exposure-bias wall (`58%` false-confidence early `Done.` stops + `42%` lack of off-policy recovery) using authentic OSWorld verifier rewards.

- **Step 3.0 — Pre-RL `pass@4` Headroom Diagnostic (Industry Best Practice):**
  - Before spending RL training compute, run `pass@4` (`temperature = 0.7`) on a small slice of tasks where our SFT champion failed at `temperature = 0.0`. Confirms whether failed tasks sit inside the student's sampling distribution (`pass@4 >> pass@1` → high RL signal, directly guiding GRPO task selection!).
- **Architecture (`g1/training/async_grpo/` — clean, minimal, reusing 100% of verified Stage 0–2 components):**
  1. **Policy Serving (`vLLM 0.34.0 --enable-lora`):** Serve current LoRA policy `rl_step_k` (`safe8`, `r=64`, initialized from best Stage 1/2 S-LoRA checkpoint). After each GRPO optimizer update, save `rl_step_{k+1}` (`364 MiB`, ~2 s) and **hot-swap `LoRARequest` path with 0-second restart**!
  2. **Group Rollout Collection (`Lite.OSWorld`):** Sample **`G = 4` (or `8`) rollouts per task** from identical clean OSWorld initial states (`temperature = 0.7`, `top_p = 0.95`) on verifiable training/synthetic tasks (strictly disjoint from held-out eval!), recording exact prompt token IDs, `1920×1080` screenshots, sampled action/`<think>` token IDs, and serving log-probabilities, graded by the authentic OSWorld verifier (`r_i ∈ [0, 1]`).
  3. **GRPO Policy Update (`safe8` BF16 LoRA Learner):**
     - Filter zero-variance groups (`std(r) == 0`) to maximize signal-to-noise.
     - Group-normalized advantages: `A_i = (r_i - mean(r)) / (std(r) + 1e-6)` applied across supervised assistant tokens (directly penalizing false-confidence `Done.` with `A_i < 0` and reinforcing verified completions with `A_i > 0`!).
     - Clipped PPO/GRPO surrogate objective (`eps_clip = 0.2`) using exact serving `old_logp` + KL penalty (`beta_kl = 0.01–0.04`) against the **frozen SFT reference LoRA** (zero extra base-model memory — just toggle adapter weights!).
     - Log per-wave reward mean/std, non-zero-variance fraction, policy KL, clip fraction, grad norm, response length, and stale-policy assertions (`0` version mixing).
  4. **Verification Gate:** Complete **≥ 3–5 end-to-end rollout → verifier reward → GRPO update → LoRA hot-swap → next-wave rollout cycles**, verify checkpoint save/reload integrity, and run matched `eval64` before/after comparison.
- **Stage 3 Estimated Budget:** `~12–20` A100-hrs + `~$4–6` GCP.

---

### Stage 4 — High-N Final Verification (`eval128` / `eval328`) & Portfolio Release (`PLANNED`)
- Run a **high-N final evaluation (`eval128` or all `328` official Lite.OSWorld tasks)** comparing **`Base + <think>`** vs. **`Stage 1 Generalist (ep2)`** vs. **`Stage 2 Routed S-LoRA`** *(+ `Stage 3 GRPO` if positive)* — shrinking binomial SE from `±6.2%` (`n=64`) to `±2.7%` (`n=328`) for a direct apples-to-apples headline comparison against CUA-Lite's full 328-task benchmark (`~80 min` & `~$2.20` GCP per 328-task arm).
- Consolidate final publication-grade plots (loss/grad_norm/GPU-util curves, 9-arm domain heatmaps, latency/throughput scaling, S-LoRA vs. full-FT Pareto frontier), reproducible scripts, and release manifest.

---

## 4. Systems Engineering Ledger (Verified Fixes & Benchmarks)

| Systems Problem Encountered | Root Cause Diagnosed | Solution Implemented | Verified Impact |
| :--- | :--- | :--- | :--- |
| **DeltaNet LoRA parity in vLLM** | Unmerged Punica kernels on `in_proj_*` (`full12`) showed `0.171` max logprob drift | Audited `full12` vs `safe8` (Gate 0A); locked `safe8` (`152` modules, `out_proj` + full attn + MLP) | Within-vLLM max diff cut **2×** (`0.088`), PEFT excess `<1e-2`, `64/64` valid OSWorld rollouts |
| **Silent DDP data loss (`28/32` trajs)** | Accelerate `BatchSamplerShard` re-sharded an already-rank-sharded `TrajectoryLengthSampler` | Rewrote sampler to emit full-epoch length-matched super-blocks of `MBS × world_size` | Exact **`10,000 / 10,000`** trajectories processed over 2 epochs; covered by unit test |
| **Multimodal SFT padding waste & OOM** | Variable-length multi-turn `1920×1080` batches wasted compute on `MBS≥2`; `grad_ckpt=False` hit `67 GiB` on 5K tokens | Locked `MBS=1 + grad_ckpt=True + super-block length grouping` | **`+74%` throughput** over `MBS=2`; **`14,951 tok/s`**, **`96.4%` A100 util** (`370 W`), `<32 GiB` on 40 GB A100 |
| **Lossless Slurm multi-chunk training** | 4h interactive wall limit < 6.7h 2-epoch run | Implemented `graceful_stop_seconds` Trainer callback + strict `resume_identity` hash validation | Exact seamless handoff `step 177 → 178` (`LR 5.866e-5 → 5.822e-5`, zero loss jump) |
| **GPFS `flock` crash (`Errno 524`) in vLLM** | FlashInfer JIT `FileLock` fails on Perlmutter GPFS `$HOME` | Isolated per-GPU local `/tmp` caches (`HOME`, `XDG_CACHE_HOME`, `FLASHINFER_WORKSPACE_BASE`, `TRITON_CACHE_DIR`) | All 4 vLLM S-LoRA replicas boot cleanly with `570K` KV tokens/GPU (`2.28M` total) |
| **Single-GPU eval queueing (`13.6s` p50)** | `1× A100` queued `13` reqs on `thinking=ON` even at `1280×720` | Built `DP=4` `vLLM 0.34.0 --enable-lora` + `asyncio` least-inflight router (`dp_router.py`) + `0 s` adapter switch | **`1,169/1,169/1,169/1,168`** balance across 4,675 calls, **`2.31s` p50** at `1920×1080` (**`5.9×` faster!**), `0` HTTP errors |
| **OSWorld Chrome CDP boot storms** | Cold parallel container starts starved disk/CDP readiness | Staggered `asyncio.Semaphore(boot_parallelism=8)` + fail-fast retryable CDP readiness guard | **`0 / 576`** infra/CDP errors across `step1-eval64` (`256`) + Stage 1 `eval64` (`320`) |

---

## 5. Cumulative Compute & Budget Tracker

| Stage | Perlmutter (`YOUR_NERSC_GPU_ACCOUNT` A100-hrs) | GCP Credit (`$`) | Status |
| :--- | :---: | :---: | :--- |
| Stage 0 (Gates 0A/0C + `step1-eval64` + 3-LR Probe) | `~5.5` hrs | `~$2.24` | Done |
| Stage 1 Generalist Training (`5K × 2 ep`, Jobs `62135223` + `62141016`) | **`26.91` hrs** | `\$0.00` | Done |
| Stage 1 `eval64` (5 arms / 320 rollouts, Job `62151942`) | **`7.72` hrs** | **`~$3.07`** | Done |
| **Spent (Stages 0–1)** | **`~40.1` hrs** | **`~$5.31`** | — |
| **Remaining Runway** | **`~750+` hrs** | **`~$114+`** | **Plenty for Stages 2–4** |
| Projected Stage 2 (2 specialists + control + `eval64`) | `~22` hrs | `~$2.50` | Next |
| Projected Stage 3 (Online Multimodal LoRA GRPO) | `~18` hrs | `~$5.00` | Planned |
| Projected Stage 4 (Final `eval328` 3-arm confirmation) | `~20` hrs | `~$7.00` | Planned |

---

## 6. Active Ground-Truth Files Index

- **Master Game Plan (this file):** [docs/G1_MASTER_PLAN.md](G1_MASTER_PLAN.md)
- **Top-Level Overview:** [README.md](../README.md)
- **Stage 1 Detailed Plan & Execution Log:** [docs/plans/2026-11-27-stage1-slora-generalist-plan.md](plans/2026-11-27-stage1-slora-generalist-plan.md)
- **Stage 1 `eval64` Full Comparison Report:** [output/stage1-generalist/eval64-20261128/README.md](../output/stage1-generalist/eval64-20261128/README.md)
- **Stage 1 Raw Training & Telemetry Receipts:** [output/stage1-generalist/](../output/stage1-generalist/)
- **Chronological Run Log:** [docs/G1_RUN_LOG.md](G1_RUN_LOG.md)
- **Archived Historical Docs (Oct 25 – Nov 27):** [docs/archive/README.md](archive/README.md)
