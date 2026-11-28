# G1 Stage 1 Experiment Plan — Flagship Generalist LoRA (`gpt5_5` + `<think>` × `highr.i1`)

**Created:** 2026-11-27 (EST)  
**Status:** COMPLETE — STAGE 1 GATE PASSED (**`28 / 64 = 43.8%`** unmerged S-LoRA on `eval64`, **`+14.1 pts` vs Base+`<think>`**, `p = 0.0225`; ready for Stage 2 specialists)  
**Project Goal:** End-to-end post-training of `Qwen/Qwen3.5-4B` on `Lite.OSWorld` using domain-specialized LoRA adapters served concurrently via **S-LoRA** (`vLLM 0.34.0 --enable-lora`), targeting CUA-Lite paper capability (`37–46%` on OSWorld).  
**Role of Stage 1:** Train **one** flagship multi-domain Generalist LoRA adapter that serves both as (a) our strong generalist SFT baseline and (b) the shared initialization (`init_adapter_path`) for Stage 2 domain-specialized LoRA adapters.

---

## 1. Immutable Inputs & Provenance Pins

| Asset | Exact Pin / Location | Verification |
| :--- | :--- | :--- |
| **Base student model** | `Qwen/Qwen3.5-4B`, rev `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B`) | `revision.txt` verified by `model_source()`; frozen base hash checked before & after training |
| **Teacher dataset** | `cua-lite/Lite.ScaleCUA`, rev `40c2acc496df283f175929313686255b2baa6869`, cohort `desktop/use/train/desktop.use.train.gpt5_5/*` (all 745 shards, `59.78 GiB`) | All 745 shard sizes & SHA-256s verified against `configs/data/scalecua-source.json` (`15,677` raw rows → `10,945` verifier-success eligible candidates) |
| **Staged raw shards** | `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/raw-shards` | Downloaded in `314.8s` |
| **Exported 5K bundle** | `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning` | Deterministic `seed=42`, `5,000` trajectories, zero truncation (reject whole trajectory on overflow), content-addressed PNGs, sidecar `train.jsonl.manifest.json` + `selected-trajectories.json` |
| **Pinned CUA-Lite parser** | `https://github.com/cua-lite/cua-lite.git`, commit `2af69268c0573f4c12aac391cc03125e6d5c7974` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git`) | Clean git HEAD verified by `prepare_upstream()` |
| **Training container & venv** | `docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64` + `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python` (`torch 2.9.1+cu129`, `transformers 5.24.1`, `peft 0.18.1`, `fla 0.6.0`, `causal-conv1d 1.7.0`) | Invoke via `podman-hpc run --rm --gpu --net=host --ipc=host` |
| **Serving / eval engine** | `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python` (`vllm 0.34.0`, `torch 2.14.0+cu130`, `transformers 5.22.2`) | Native host execution (outside podman) |

---

## 2. Locked Training Recipe (1-to-1 Parity with CUA-Lite's Best `46.65%` Cell)

Upstream reference: `gpt5_5 + <think> × highr.i1` achieved **`46.65% ± 0.11%` (`147/328`, 3× repeated)** on `Lite.OSWorld`, beating `base + <think>` (`28.50%`) by `+18.2 pts` and leading every other cell in the 15-cell matrix by `≥ +5.0 pts`.

| Setting | Stage 1 Value | Rationale |
| :--- | :--- | :--- |
| **Prompt & vision protocol** | `configs/data/renderer.paper-reasoning.json` — native `1920×1080` (`smart_resize` → `1920×1088`), `image_max=1`, `fold_size=1`, `history_n=100` (full text + `<think>` + `<tool_call>` history), `teacher_reasoning="include"`, `student_thinking=True`, `max_length=32768` | Byte-identical to upstream `desktop.use.highr.i1.reasoning.yaml` |
| **Loss objective** | `mean_assistant_tokens` (global token-averaged CE across all supervised assistant tokens: **`<think>...</think>` + `<tool_call>...</tool_call>` + `<\|im_end\|>` EOS**; prompt/image/history masked `-100`) | Matches upstream `--loss-type sft_loss --calculate-per-token-loss` |
| **LoRA architecture** | `r=64`, `lora_alpha=128` (`alpha/r=2.0`), `lora_dropout=0.0`, `bias="none"`, text backbone only (**vision tower frozen**) | Doubled capacity over `r=32` (~100–150M trainable params) to absorb `<think>` reasoning + `1920×1080` pixel grounding across 10+ desktop apps while preserving multi-adapter vLLM compatibility (`--max-lora-rank 64`) |
| **LoRA target profile** | **`safe8`** (`152` modules: full attn `q/k/v/o_proj` + MLP `gate/up/down_proj` + DeltaNet `out_proj`) | **LOCKED by Stage 0 Gate 0A (`62130047`):** strictly cleaner than `full12` (`within_vllm_unmerged_vs_merged` median `0.0068` / max `0.088` vs. `full12` `0.0097` / `0.171`; both `adapter_a` `+0.0097` and `adapter_b` `-0.0119` passed `<1e-2` excess vs. PEFT; concurrent 6-req mixed batch in `0.86s`) |
| **Batch size & schedule** | Global batch = **`32` trajectories**, **`2` epochs** (`314` optimizer steps: `157` steps/epoch), AdamW (`β₁=0.9`, `β₂=0.95`, `weight_decay=0.1`, `max_grad_norm=1.0`), cosine decay to `min_lr_ratio=0.2`, **`warmup_ratio=0.10`** (~31 warmup steps) | Exact match to upstream `run_sft.sh:233-242` (`GLOBAL_BATCH_SIZE=32, NUM_EPOCH=2, lr-warmup-fraction=0.1`) |
| **Learning rate** | **`1e-4`** (cosine decay to `2e-5` [`min_lr_ratio=0.2`], `warmup_ratio=0.10` = `31` warmup steps) | **LOCKED by family-disjoint 3-LR probe (`output/stage1-generalist/lr-probe-results.json`, Job `62133558`, `66,503` held-out tokens / `64` unseen trajs / `0` family overlap):** Base `0.8680` → `2e-5`: `0.6201` (`-0.2480`) → `5e-5`: `0.5470` (`-0.3210`) → **`1e-4`: `0.5100` (`-0.3581`, ppl `1.665`)** with monotone train loss (`0.9238 → 0.4837`) and smooth `grad_norm` (`3.07 → 0.37`, zero spikes) |
| **Parallelism & kernels** | Pure **DDP** (`no_sync()` across multi-turn accumulation, length-grouped `TrajectoryLengthSampler`, `logits_to_keep=True`), `attn_implementation="sdpa"`, `require_fast_kernels=True` (`fla` + `causal_conv1d`) | Fail-closed against silent DeltaNet PyTorch fallback; no FSDP/TP/CP overhead on 4B LoRA |
| **Microbatch & grad ckpt** | **`MBS=1`, `grad_ckpt=True`, `trajectory_grouping="length"` (super-block DDP), `WORKERS=4`, `GA=32/(NGPU*MBS)` (`GA=8` on 4 GPU / `GA=16` on 2 GPU), eligible on BOTH 40 GB and 80 GB A100s** | **LOCKED by Job `62132071` (`output/stage0-sft-prep/sft-ddp-bench-mbs1.json`):** `MBS=1, ckpt=True` ran **`8,125 tok/s`** steady-state on `2× A100` (`4,062 tok/s/GPU`, `313 W`, `100%` P95 util) at only **`14.1 GiB` peak VRAM** (`12.63 GB` PyTorch) — **+74% faster than `MBS=2`** (zero left-padding waste + super-block matched turns across ranks), zero OOM risk on 32K turns (whereas `MBS=1, ckpt=False` hit `67.0 GiB` on just a 5K-token turn!), `~4.4 h` on 4× A100 or `~8.8 h` on 2× A100 (`~17.6` A100-hrs total) |
| **Checkpointing** | `save_steps=30`, `save_total_limit=14`, **plus automatic exact epoch-boundary save (`step 157` = Epoch 1, `step 314` = Epoch 2)** | `$PSCRATCH` has `19+ TiB` free; keeping all 13 full resumable checkpoints (`1.1 GiB` each = `~14.3 GiB`) + final standalone `adapter/` (`383 MiB`) enabled seamless Chunk 1 → Chunk 2 resume and full checkpoint selection on `eval64` |
| **Telemetry & acceptance** | Local JSONL/CSV raw logs (no W&B dependency): per-step `training.jsonl` (`step`, `epoch`, `loss`, `grad_norm`, `learning_rate`, `supervised_tokens`, `input_tokens`, `step_seconds`, `step_input_tokens_per_second`, `est_aggregate_tok_per_second`, `gpu_allocated_bytes`, `peak_gpu_memory_bytes`), per-microbatch `microbatches.jsonl`, and 1 s `nvidia-smi` CSV (`utilization.gpu`, `memory.used`, `power.draw`); post-run verification of `fallback_detected==False`, `adapter_reload_equal==True`, `frozen_base_unchanged==True`, `nonzero_gradient_observed==True`, `finite_loss_observed==True`, `reload-generation.json` valid native actions | Complete raw data for offline plotting & analysis with zero network/hang risk |

---

## 3. Pre-Launch Checklist (In Exact Execution Order)

1. **Stage 0 Gate 0A & 0C Complete (Job `62130047`):**
   - Lock `PROFILE` (`full12` vs. `safe8`) from within-vLLM unmerged-vs-merged parity.
   - Lock `MBS`, `GA`, `GRAD_CKPT`, `WORKERS`, and `40GB` vs. `80GB` eligibility from Gate 0C throughput/VRAM/GPU-utilization telemetry.
   - Pull all Stage 0 receipts locally into `output/stage0-sft-prep/`.
2. **Stage 1 5,000-Trajectory Export Complete:**
   - Verify `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning/train.jsonl.manifest.json` has `trajectory_count == 5000`, `complete_source_pool == True`, `accepted == True`, and record exact turn count, supervised token count, and domain distribution.
3. **Stage 1 Mini LR Probe (~8–10 min, ~0.5 A100-hr):**
   - Run `scripts/nersc/stage1_lr_probe.py` on `480` train trajectories (`15` steps @ `GBS=32`) with **`64` family-disjoint held-out validation trajectories** (`parent_overlap == 0`).
   - Compare Step-0 Base vs. `2e-5` vs. `5e-5` vs. `1e-4` on exact held-out token-averaged NLL & train loss curve.
   - Lock `LR` = lowest held-out val NLL (sanity-checking smooth loss & zero spikes).
4. **Perlmutter Queue Selection & Overnight Launch (`scripts/nersc/run_stage1_generalist.sbatch`):**
   - Check `sbatch --test-only` on `regular` (`4× A100-40GB` if peak VRAM `<36 GB`, else `4× A100-80GB`) vs. `shared_interactive` (`2× A100`, 4 h resumable chunks).
   - Verify live training starts cleanly, `fallback_detected` is clean, GPU utilization is healthy, and Step 1–5 loss drops smoothly before leaving overnight.
5. **Update This File:** Record the exact resolved values (job IDs, chosen LR, profile, MBS/GA, export stats, measured `tok/s`, GPU util, peak VRAM, and final loss curve) in Section 6 below.

---

## 4. Tomorrow Morning Evaluation Plan (`eval64` on `Lite.OSWorld`)

**Strict Train/Eval Parity Rule:** Every arm MUST be evaluated under **`desktop.use.highr.i1.reasoning.yaml`** (native `1920×1080`, `image_max=1`, `fold_size=1`, `history_n=100`, `max_steps=30`, `loop_detect=5`, `extra_tools=["response", "terminate"]`, `temperature=0.0`) — toggling ONLY `enable_thinking` for the thinking-ON vs. thinking-OFF ablation. Never score a `highr.i1` adapter under `lowr.i4`.

**Planned `eval64` Arms (~16 min & ~$0.56 GCP per arm; total ~$2.80–$3.50):**
1. **`Base` (`highr.i1`, thinking ON)** — matched zero-shot control (upstream reference `28.50%` on 328 tasks).
2. **`Base` (`highr.i1`, thinking OFF)** — measures thinking-only gain on `highr.i1` (upstream reference `23.29%` on 328 tasks).
3. **`Stage 1 Generalist LoRA — Epoch 2 (step 314)` (`highr.i1`, thinking ON)** — primary candidate (target: **≥ 37–45%** on `eval64`, closing on upstream full-FT `46.65%`).
4. **`Stage 1 Generalist LoRA — Epoch 1 (step 157)` (`highr.i1`, thinking ON)** — checks Epoch 1 vs. Epoch 2 generalization & `parse_failure` rate; optionally also test `step 240` if Epoch 1 > Epoch 2.
5. **`Stage 1 Generalist LoRA — Best Epoch` (`highr.i1`, thinking OFF)** — measures whether `<think>` adds the same `+6–8 pts` lift on our LoRA adapter as in upstream (`38.8% → 46.7%`).
6. **Serving Verification:** Serve the Stage 1 adapter via **`vLLM 0.34.0 --enable-lora`** (unmerged!) to confirm live OSWorld parity in the exact S-LoRA deployment path.

---

## 5. Budget Guardrails & Handoff to Stage 2 (S-LoRA Specialists)

- **Remaining budget entering Stage 1:** ~800 A100 GPU-hours (NERSC `YOUR_NERSC_GPU_ACCOUNT`) + ~$120 GCP credit.
- **Stage 1 budget allocation:**
  - Mini LR probe: ~0.5–1 A100-hr
  - Full 5K × 2-epoch Generalist LoRA: ~24–36 A100-hr (~3–5% of remaining NERSC budget)
  - Tomorrow's 5–6 `eval64` arms: ~1.5 A100-hr + ~$3.00–$3.50 GCP
- **Success gate to proceed to Stage 2:**
  - Stage 1 Generalist LoRA clears **`Base + <think>`** by **≥ +10 pts** on `eval64` (ideally **≥ 38–44%**, matching or beating the public action-only `Qwen3.8-27B` SFT baseline `37.5%`) with low `parse_failure` and `0` infra/CDP errors.
  - Per-domain breakdown across the 10 OSWorld domains will immediately reveal which domains still underperform or exhibit cross-domain interference → guiding **Stage 2**: training 4–5 **domain-specialized LoRA adapters** initialized from our best Stage 1 Generalist checkpoint (`init_adapter_path`, 75% target domain + 25% general replay, 500–1,000 trajectories each = ~4–6 A100-hrs per specialist) + lightweight task-domain router + concurrent **S-LoRA** (`vLLM 0.34.0 --enable-lora`) evaluation on `eval64` (and full `eval128` / `eval328` for the final showcase!).

---

## 6. Live Execution Log (Filled In As Runs Complete)

- **Stage 0 Gate 0A (`output/stage0-sft-prep/multilora-vllm-parity.json`, Job `62130047`, `2× A100-80GB`):** **PASS** — locked **`safe8`** (`152` modules, `r=64, alpha=128`). Concurrent mixed batch (`2× base + 2× adapter_a + 2× adapter_b`) in `0.860s`, prompt length `2081 == 2081`, excess logprob diff vs. PEFT `adapter_a = +0.009748`, `adapter_b = -0.011946` (both `<1e-2`), within-vLLM unmerged-vs-merged median `0.006761` / max `0.088412` (vs. `full12` median `0.009706` / max `0.170790`).
- **Stage 0 Gate 0C (`output/stage0-sft-prep/sft-ddp-bench-2gpu.json`, Job `62130047`):** **PASS** (`fallback_detected == false`, `adapter_reload_equal == true`, `frozen_base_unchanged == true` across all passing runs). Key discoveries:
  - `2gpu_mbs2_nockpt` OOM'd (`81,107 MiB`) → `MBS=2` requires `grad_ckpt=True`.
  - `1gpu_mbs1_ckpt` steady-state (after cold Triton JIT on MB 1–2) ran **`4,060 tok/s/GPU`** at only **`12.28 GB` alloc (`19.5 GiB` nvidia-smi)** — 18% faster/GPU than `MBS=2` (`3,387 tok/s`) and `MBS=4` (`3,452 tok/s`) due to zero left-padding waste!
  - `1gpu_mbs2_nockpt` ran **`4,488 tok/s/GPU`** (`62.61 GB` alloc) → testing **`2gpu_mbs1_nockpt`** (`~35 GB` est., `~5,200 tok/s/GPU` est.) alongside `2gpu_mbs1_ckpt`.
  - **Critical bug caught & fixed from `microbatches.jsonl`:** `TrajectoryLengthSampler` was double-sharded by Accelerate's `BatchSamplerShard` (`28` instead of `32` trajs in `2gpu_mbs2_ckpt`). Fixed to emit full-epoch length-matched super-blocks (verified by unit test simulating `BatchSamplerShard`, `75/75` tests passing) + allowed `trajectory_grouping="length"` at `MBS=1` for `stage="slora"`.
- **5K Export (`output/stage1-generalist/export-manifest.json`, Job `62131970`):** **PASS (`1973.2s`)** — `5,000` trajectories, `42,571` turns, `170,693,395` prompt tokens + `4,750,936` supervised tokens = **`175,444,331` tokens/epoch** (**`350,888,662` tokens** for 2 epochs; exact projected 2-epoch wall-time = **`6.09 h` on 4× A100** / `24.4` A100-hrs). Domain breakdown: `multi_apps: 995`, `libreoffice_calc: 969`, `libreoffice_impress: 893`, `libreoffice_writer: 465`, `vs_code: 364`, `os: 361`, `chrome: 343`, `vlc: 314`, `thunderbird: 222`, `gimp: 74`.
- **Mini LR Probe (`output/stage1-generalist/lr-probe-results.json`, Job `62133558`, `2× A100-80GB`):** **PASS** — locked **`LR = 1e-4`** (`val_token_nll = 0.5100`, `-0.3581` vs Base `0.8680`, beating `5e-5` `0.5470` and `2e-5` `0.6201`; `grad_norm` smoothly dropped `3.074 → 0.368`, throughput rock-steady `8,086–8,242 tok/s` @ `13.25 GB` peak PyTorch VRAM).
- **Stage 1 Full Run (`PASS` — `314 / 314` optimizer steps, `2.000` epochs, `0` anomalies):**
  - **Chunk 1 (`Job 62135223`, `nid001040`, `4× A100-SXM4-40GB`, `RUN_ID=stage1-gpt55-5k-2ep-r64-p1`):** Steps `1–177` (`5,640` trajs, `47,956` turns), lossless graceful stop (`status: PARTIAL`, `graceful_stop_triggered: true`), `wall_seconds=13,316.4s` (`3.70h`), `14.80` A100 GPU-hrs, active `nvidia-smi` util **`96.84%`** mean (`100%` P50/P95 across all 4 GPUs, `370.4 W` mean power, `31.89 GiB` max VRAM). Preserved checkpoints: `30, 60, 90, 120, 150`, exact Epoch 1 **`157`**, `177`.
  - **Chunk 2 (`Job 62141016`, `nid003616`, `4× A100-SXM4-40GB`, `RUN_ID=stage1-gpt55-5k-2ep-r64-p2`):** Seamless resume from `p1/checkpoints/checkpoint-177` (`LR 5.8663e-5 → 5.8218e-5`, zero jump), Steps `178–314` (`4,360` trajs, `36,990` turns), **`status: PASS`**, `wall_seconds=10,898.2s` (`3.03h`), `12.11` A100 GPU-hrs, active `nvidia-smi` util **`95.92%`** mean (`99–100%` P50, `100%` P95, `368.7 W` mean power, `26.70 GiB` max VRAM). Preserved checkpoints: `180, 210, 240, 270, 300`, exact Epoch 2 **`314`**, plus standalone final adapter **`/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter`** (`checkpoint_hash: d3834a9db2e1771b1c9342127ff36a5f77220787815499d3d32cade492005408`).
  - **Combined Totals & Integrity Receipts (`output/stage1-generalist/`):** Exact **`10,000`** trajectories (`5,000 × 2 epochs`), **`84,946`** turns, **`349,652,938`** input tokens, **`9,468,856`** supervised assistant tokens, **`6.73 h`** training wall-time, **`26.91` A100 GPU-hours** (`~3.4%` of NERSC budget), steady-state **`14,951 tok/s`** aggregate (`74.68 s/step` mean, `71.11 s/step` median). Trainable params: **`95,158,272 / 4,634,423,808` (`2.05%`)** across `152` `safe8` modules. Convergence: `loss` `0.5749 (1–30) → 0.4017 (31–60) → 0.3662 (61–90) → 0.3560 (91–120) → 0.3470 (121–157, Epoch 1) → 0.2987 (158–180) → 0.2998 (181–210) → 0.2776 (211–240) → 0.2684 (241–270) → 0.2768 (271–300) → 0.2792 (301–314, final step 314: 0.1032)`, `grad_norm` post-warmup steady `0.27–0.32` (`0` NaNs, `0` spikes). All verification gates passed: `adapter_reload_equal=true`, `frozen_base_unchanged=true`, `fallback_detected=false`, `optimizer_steps_match=true`, `reload-generation.json`: **`PASS`** (`valid_native_action_rate=1.0`, `action_match_rate=1.0`, `arguments_match_rate=1.0`, `reasoning_present_rate=1.0`, `malformed_action_rate=0.0`).
  - **Local Receipts Pulled (`output/stage1-generalist/`):** `training-merged.jsonl` (314 contiguous steps), `p1-training.jsonl`, `p2-training.jsonl`, `p1-compatibility.json`, `p2-compatibility.json`, `p1-run.json`, `p2-run.json`, `p2-reload-generation.json`, `p2-parameters.json`, `p1-gpu-telemetry.csv`, `p2-gpu-telemetry.csv`, `gpu-telemetry-summary.json`.
- **Stage 1 `eval64` Results (`output/stage1-generalist/eval64-20261128/README.md`, Perlmutter `Job 62151942` `4× A100-40GB` `DP=4` unmerged `vLLM 0.34.0 --enable-lora` [`7.72` A100-hrs] + GCP `n2-standard-32` [`1h 58m 50s` ≈ `\$3.07`]):** **GATE PASSED (`320` rollouts, `4,672 / 4,672` HTTP 200, `0` infra/CDP errors, `319/320` valid):**
  - **`base_nothink` (`highr.i1`, OFF):** `13 / 64 (20.3%)` (`64/64` valid)
  - **`ep2_nothink` (`highr.i1`, OFF):** `18 / 64 (28.1%)` (`64/64` valid, `13.3` mean turns)
  - **`base_think` (`highr.i1`, ON):** `19 / 64 (29.7%)` (`64/64` valid — calibrated to paper's `28.50%`)
  - **`ep1_think` (`checkpoint-157`, ON):** `26 / 64 (40.6%)` (`63/64` valid, `+10.9 pts` vs `base_think`)
  - **`ep2_think` (`p2/adapter`, step `314`, ON — CHAMPION):** **`28 / 64 (43.8%)`** (`64/64` valid, `0` parse failures, `p50=2.31s` latency)
  - **Statistically Significant Paired Wins (`n=64`):** `ep2_think − base_think = +9/64 (+14.1 pts, 11W/2L, p=0.0225)`; `ep2_think − ep2_nothink = +10/64 (+15.6 pts, 13W/3L, p=0.0213)`; `ep2_think − base_nothink = +15/64 (+23.4 pts, 16W/1L, p=0.0003)`; `ep2_think − ep1_think = +2/64 (+3.1 pts, 6W/4L)`. Beats CUA-Lite public full-FT `Qwen3.8-27B` (`37.5%`) by `+6.3 pts` and `GPT-5.5` action-only (`32.8%`) by `+11.0 pts` on the exact same 64 tasks.
  - **Stage 2 Specialist Target Domains (from unsolved breakdown):** `multi_apps` (`4/18`, 14 unsolved), `libreoffice_calc` (`4/9`, 5 unsolved), `libreoffice_impress` (`4/9`, 5 unsolved), `chrome` (`3/8`, 5 unsolved), `libreoffice_writer` (`1/4`, 3 unsolved). All compute torn down cleanly (`squeue` empty, GCP `TERMINATED` & restored to `n2-standard-4`).
