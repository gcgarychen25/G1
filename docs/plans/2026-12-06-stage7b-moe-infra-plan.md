# Stage 7B — `Qwen4-35B-A3B` Sparse MoE Training & RL Alignment Infrastructure Plan

**Status:** READY FOR LAUNCH (awaiting user approval — zero Slurm jobs submitted)  
**Parent Project:** [docs/G1_MASTER_PLAN.md](../G1_MASTER_PLAN.md) · **Preceding Stage:** [Stage 7A Roofline & Parity Plan (COMPLETE)](2026-12-06-qwen4-35b-moe-baseline-and-roofline-plan.md)  
**Target Model:** `Qwen/Qwen4-35B-A3B` (BF16, `main` SHA `849378c8db0d4537b7c6731738147378729d8920`, `56.82B` total / `113.65 GB`: `36.35B` / `72.7 GB` GPU weights + `20.47B` / `41.0 GB` Layer-2 PLE N-gram table in host RAM)  
**Perlmutter Artifact Root:** `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/` (model weights, `R1–R2` captures, and `R4–R5` fixtures already staged)

**Authorized Resource Envelope:**
- **Perlmutter GPU (`YOUR_NERSC_GPU_ACCOUNT`, `4× A100-SXM4-80GB`, `256 GB` host RAM):** Hard cap **`≤ 20.0` A100-hrs** (`~15–18` A100-hrs expected across Gates `7B.1` + `7B.2` + `7B.3`).
- **GCP Compute (`1× n2-standard-32`, 32 OSWorld workers, Gate `7B.3` only):** Hard cap **`≤ $2.00`** (`~$0.80–$1.50` expected for 1-wave smoke; immediately stopped to `TERMINATED n2-standard-4` / `$0/hr` before learner bursts).

---

## 1. Unified Backbone Design (Shared by Stage 7C SFT, Stage 7C Online RL & Stage 8 QAD)

Stage 7B stands up **one** `4× A100-80GB` `FSDP2 + 41 GB PLE CPU Offload + LoRA` backbone (`g1/training/qwen4_moe/`) paired with Stage 7A's verified BF16 serving winner **`M1` (`BF16 DP=2 × TP=2 + MTP k=3`, `746.4 tok/s` at `B=64`, `9.6 ms` TPOT at `B=8`, `152.2 GB` host RSS)**:

- **Why `FSDP2 + LoRA` (not Full-FT):** Full-parameter mixed-precision AdamW on `36.35B` GPU weights requires `581.6 GB` static state (`145.4 GB/GPU > 80 GB` HBM), collides with the `41 GB` PLE table in `256 GB` host RAM, and breaks `0s` vLLM LoRA hot-swap (`~6 min` cold reload/wave). `FSDP2` shards frozen BF16 base weights to **`18.2 GB/GPU`**, offloads the `41 GB` PLE table to host RAM (`< 220 GB / 256 GB` node RSS cap), and combines `MBS=1` length-matched grouping + activation checkpointing + `logits_to_keep = r_len + 1` to leave `~60 GB/GPU` for `32K` multimodal activations and LoRA optimizer state.
- **Literature Gate (*LoRA Without Regret*):** Keep **MoE Router Gate (`mlp.gate`)** and **Vision Encoder (`visual.*` / `mmproj`)** strictly frozen. Benchmark both LoRA target profiles in Gate `7B.2` so Stage 7C `2-Epoch SFT` is never artificially capacity-capped:
  1. **`shared_backbone` (`r=64, α=128`):** QSA Attention (`q_proj, k_proj, v_proj, o_proj`) + Gated DeltaNet `out_proj` (avoiding `in_proj_*` Punica drift verified in Arc 1 Stage 0) + Shared Expert MLP (`shared_expert.{gate,up,down}_proj`).
  2. **`all_linear_moe` (`r=16–32, α=32–64`, `~10×` Full-FT LR):** `shared_backbone` **plus** all 256 routed MoE experts (`mlp.experts.*`), explicitly verifying `peft ≥ 0.22` + `FSDP2` atomic rank-0 export (`save_fsdp2_lora_adapter`) + vLLM `--enable-lora` `0s` hot-swap parity.
- **MoE RL Stability Gate:** Stage 7A `R5` proved pure BF16 topology variation flips top-8 expert routing (`C2 vs C3 mean |Δlogp| = 0.1013`, `1.44% > 2.0`, uncapped IS `58.6×`). Gate `7B.3` directly compares:
  - **`GSPO` / `CISPO` + `Score Centering` (`MTP k=3` ON):** Sequence-level geometric-mean IS (`GSPO`) or detached clipped IS (`CISPO`) + group/batch `Score Centering` + TIS cap (`2.0`) + `1/L` trajectory norm + persistent AdamW — retains `M1`'s full `MTP k=3` rollout speedup.
  - **`R3` Rollout Routing Replay (`--enable-return-routed-experts`, `MTP` OFF):** Records exact top-8 routed expert IDs per token during rollout and replays identical routing inside the `FSDP2` learner — zero router-flip IS spikes at the cost of disabling `MTP k=3`.

---

## 2. Sequential Execution Gates (`7B.1 → 7B.2 → 7B.3`)

| Gate | Objective | Compute Budget | Launcher | Primary Artifacts |
| :---: | :--- | :---: | :--- | :--- |
| **7B.1** | Close `0.4961` live-vs-prefill drift via verbatim `prompt_token_ids + output_token_ids` + verify `transformers ≥ 5.26` `FSDP2` BF16 reference parity vs. `M1` | `~2` A100-hrs · `$0` GCP | `GATE=7b1` [`run_stage7b_gates.sbatch`](../../scripts/eval/qwen4_moe/run_stage7b_gates.sbatch) | `gate7b1-live-parity.json`, `gate7b1-fsdp2-ref-parity.json` |
| **7B.2** | Smoke `4× A100-80GB` `FSDP2 + 41 GB PLE` LoRA (`shared_backbone` & `all_linear_moe`), telemetry (`<72 GiB` HBM, `<220 GB` RSS), atomic export & `0s` vLLM hot-swap | `~6` A100-hrs · `$0` GCP | `GATE=7b2` [`run_stage7b_gates.sbatch`](../../scripts/eval/qwen4_moe/run_stage7b_gates.sbatch) | `gate7b2-shared_backbone/`, `gate7b2-all_linear_moe/`, `gate7b2-hotswap-parity.json` |
| **7B.3** | 1-wave end-to-end MoE RL stability smoke (`M1` rollout ↔ `FSDP2` learner): **`GSPO` / `CISPO` + `Score Centering`** (MTP ON) vs. **`R3`** (`--enable-return-routed-experts`, MTP OFF) | `~7–10` A100-hrs · `≤ $2` GCP | [`run_qwen4_rl_wave.sbatch`](../../scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch) | `wave_7b3/{gspo,cispo,r3}/learner-summary.json`, locked Stage 7C config |

### Gate 7B.1 — Eliminate `0.4961` Drift & Verify `transformers ≥ 5.26` Reference Parity (`~2` A100-hrs, `$0` GCP)
1. **Runtime preflight (`0` GPU-hrs on login node):** Verify or build the `$WORK_ROOT/train-venv` overlay (inside `docker.io/vllm/vllm-openai:qwen4` with `--system-site-packages`) providing `transformers ≥ 5.26.0`, `peft ≥ 0.22.0`, and `fla` (`flash-linear-attention`) without breaking vLLM's `torch 2.14.0+cu132` ABI.
2. **Live `M1` verbatim token-ID parity:** Boot `M1` (`BF16 DP=2 × TP=2 + MTP k=3`, `engram_config.cpu_offload=True`, `/tmp` JIT caches) with updated `serve_qwen4_vllm.py` accepting verbatim `prompt_token_ids` on `/prompt_logprobs`. Run `diagnose_r5_drift_and_parity.py --mode live-parity-gate` across split `R1` (no-MTP) vs. `R2` (MTP `k=3`) captures to prove exact `prompt_token_ids + output_token_ids` eliminates string re-tokenization drift across `<think>` / `</think>` / `<tool_call>` (`token_id_match_rate == 1.0`, `mean |Δlogp| < 0.10`).
3. **Teardown `M1` → PyTorch `FSDP2` BF16 parity:** Shut down `M1` cleanly (`< 500 MiB` VRAM on all 4 GPUs) so PLE tables never double-allocate in host RAM, then run `torchrun --nproc_per_node=4` `FSDP2` BF16 reference logprob scoring on the same 16-turn captured fixture and compare directly against `M1`.

### Gate 7B.2 — `4× A100-80GB` `FSDP2 + 41 GB PLE Offload` LoRA Smoke & `0s` Hot-Swap (`~6` A100-hrs, `$0` GCP)
1. **Dual-profile `FSDP2` smoke (`torchrun --nproc_per_node=4`):** Run `g1.training.qwen4_moe.sft_trainer` for `SMOKE_STEPS=4–8` steps on real `highr.i1` (`1920×1080`) multimodal trajectories (`MBS=1`, length grouping, grad ckpt, `logits_to_keep`, Router Gate + Vision frozen) for:
   - `shared_backbone` (`r=64, α=128`)
   - `all_linear_moe` (`r=32, α=64`, routed experts included)
2. **Memory, throughput & checkpoint audit:** Record peak HBM/GPU (`1s` `nvidia-smi`), peak node host RSS (`5s` `free -m`, must stay `< 220 GB / 256 GB`), step throughput (`tok/s`, `s/step`), finite gradients, and lossless checkpoint resume.
3. **Atomic export & `0s` vLLM hot-swap parity:** Run `save_fsdp2_lora_adapter` (rank-0 gather → atomic rename of `adapter_model.safetensors` + `adapter_config.json`). Boot `M1` with `--enable-lora --max-lora-rank 64 --max-loras 4`, hot-swap each exported adapter with zero restart (`0s`), verify decode TPOT, `0` EOS leaks, and trainer-vs-vLLM post-adapter `mean |Δlogp| < 0.10`. Lock the winning Stage 7C LoRA profile.

### Gate 7B.3 — 1-Wave MoE RL Stability Smoke: `GSPO/CISPO + Score Centering` vs. `R3` (`~7–10` A100-hrs, `≤ $2` GCP)
1. **1-Wave live rollout collection (`M1` ↔ GCP `n2-standard-32`):** Collect `16–24` active frontier OSWorld tasks × `G=4` (`64–96` rollouts) with `M1` (`BF16 DP=2 × TP=2 + MTP k=3 + --enable-lora`, capturing exact `prompt_token_ids`, `output_token_ids`, `output_logprobs`, and dedup PNGs), plus a matched short non-MTP capture slice with `--enable-return-routed-experts` for the `R3` arm. **Immediately stop GCP VM (`TERMINATED n2-standard-4`, `$0/hr`) before starting learner bursts.**
2. **Matched `FSDP2` burst learner comparison (`run_qwen4_rl_wave.sbatch`):** Execute 3 matched 1-wave updates on the exact same `4× A100-80GB` stack with persistent AdamW (`beta2=0.98`, `wd=0.01`, `1/L` trajectory norm, exact `prompt_token_ids` pass-through):
   - **Arm 1 (`GSPO` + `Score Centering`, MTP ON):** `RL_ALGO=gspo SCORE_CENTERING=1`
   - **Arm 2 (`CISPO` + `Score Centering`, MTP ON):** `RL_ALGO=cispo SCORE_CENTERING=1`
   - **Arm 3 (`R3`, MTP OFF):** `RL_ALGO=r3 ENABLE_R3_ROUTING_REPLAY=1`
3. **Post-update hot-swap & lock:** Verify atomic flat vLLM LoRA export, `0s` hot-swap on `M1`, `0` XML/parse regressions on smoke prompts, and lock the exact Stage 7C RL stabilizer + LoRA profile.

---

## 3. Quantitative Pass / Fail Gate Matrix

| Gate | Metric | Pass Threshold (GO) | Hard Abort / No-Go | Verification Artifact |
| :---: | :--- | :--- | :--- | :--- |
| **7B.1** | Token-ID alignment (`prompt_token_ids + output_token_ids`) | **`token_id_match_rate == 1.000`** | `< 1.0` on any turn | `gate7b1-live-parity.json` |
| **7B.1** | vLLM `M1` prefill vs. live decode drift (`R1`/`R2` split) | **`mean \|Δlogp\| < 0.10`**, `p95 < 0.35`, `% > 2.0 < 2.0%` | `mean \|Δlogp\| ≥ 0.15` | `gate7b1-live-parity.json` |
| **7B.1** | Training runtime versions | **`transformers ≥ 5.26.0`**, **`peft ≥ 0.22.0`**, `fla` importable | `< 5.26.0` or import error | Slurm preflight log |
| **7B.1** | PyTorch `FSDP2` BF16 vs. vLLM `M1` parity (`16` turns) | **`mean \|Δlogp\| < 0.10`**, `% > 2.0 < 2.0%` | `mean \|Δlogp\| ≥ 0.15` or NaN | `gate7b1-fsdp2-ref-parity.json` |
| **7B.2** | Peak GPU HBM (`4× A100-80GB`, `MBS=1`, `32K` ctx) | **`< 72.0 GiB / 80 GiB`** (`0` OOMs) | Any OOM or `≥ 76 GiB` | `gpu-telemetry-*.csv` |
| **7B.2** | Peak Node Host RSS (`41 GB` PLE CPU offload) | **`< 220 GB / 256 GB`** | `≥ 235 GB` or OOM-kill | `host-ram-*.csv` |
| **7B.2** | Router Gate & Vision Encoder freeze audit | **`0` trainable params** in `mlp.gate` & `visual.*` | Any trainable param leak | Trainer init summary JSON |
| **7B.2** | Atomic `save_fsdp2_lora_adapter` + `0s` vLLM hot-swap | Valid `adapter_model.safetensors`, `0s` swap, **`mean \|Δlogp\| < 0.10`**, `0` EOS leaks | Missing keys, swap fail, or drift `≥ 0.10` | `gate7b2-hotswap-parity.json` |
| **7B.3** | End-to-end RL train–infer drift & gradient health | **`0` OOMs**, **`mean \|Δlogp\| < 0.10`**, finite pre-clip grad norm `< 2.0`, `ESS > 0.50` | Drift guard trip (`> 0.15`), NaN/Inf, or entropy collapse | `learner-summary.json` |
| **7B.3** | Behavioral & budget integrity | **`0` XML/EOS parse regressions**, total Stage 7B **`≤ 20` A100-hrs** & **`≤ $2.00` GCP** | Parse spike or idle VM left running | `sacct` + GCP `TERMINATED` check |

---

## 4. Exact CLI Launch Commands (Ready on Go-Ahead — Do Not Run Yet)

### 4.0 One-Time Login-Node Runtime Check (`0` GPU-hrs)
```bash
# Verify or build the transformers >= 5.26 + peft >= 0.22 + fla overlay venv on $PSCRATCH
# inside docker.io/vllm/vllm-openai:qwen4 (note: --entrypoint "" is mandatory).
WORK_ROOT=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4
podman-hpc run --rm --net=host --entrypoint "" \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    docker.io/vllm/vllm-openai:qwen4 \
    bash -lc '
        if [ ! -x "'"$WORK_ROOT"'/train-venv/bin/python" ]; then
            python3 -m venv --system-site-packages "'"$WORK_ROOT"'/train-venv"
            "'"$WORK_ROOT"'/train-venv/bin/pip" install --no-deps --upgrade "transformers>=5.26.0" "peft>=0.22.0" flash-linear-attention
        fi
        "'"$WORK_ROOT"'/train-venv/bin/python" -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)"
    '
```

### 4.1 Gate 7B.1 & Gate 7B.2 (`run_stage7b_gates.sbatch`)
```bash
# Run Gate 7B.1 only (fast 30-min debug QoS check, ~2 A100-hrs max):
sbatch --qos=debug --time=00:30:00 \
    --export=ALL,GATE=7b1 \
    scripts/eval/qwen4_moe/run_stage7b_gates.sbatch

# Run Gate 7B.2 only (dual-profile FSDP2 + PLE offload + 0s vLLM hot-swap, ~1.5h wall):
sbatch --qos=regular --time=01:30:00 \
    --export=ALL,GATE=7b2,LORA_PROFILES="shared_backbone all_linear_moe",SMOKE_STEPS=4 \
    scripts/eval/qwen4_moe/run_stage7b_gates.sbatch

# Or run Gates 7B.1 + 7B.2 sequentially in one allocation (default GATE=all):
sbatch scripts/eval/qwen4_moe/run_stage7b_gates.sbatch
```

### 4.2 Stage 7C `2-Epoch` Generalist LoRA SFT & Entropy Audit (`run_qwen4_sft.sbatch`)
```bash
# Quick 8-step SFT dry-run on 4x A100-80GB (debug QoS):
sbatch --qos=debug --time=00:30:00 \
    --export=ALL,RUN_ID=qwen4-sft-smoke,LORA_PROFILE=all_linear_moe,LORA_RANK=32,LORA_ALPHA=64,MAX_STEPS=8 \
    scripts/eval/qwen4_moe/run_qwen4_sft.sbatch

# Full 2-Epoch SFT with 0.25/0.5/1.0/2.0 ep Entropy Audit checkpoints + graceful stop:
sbatch --qos=regular --time=06:00:00 \
    --export=ALL,RUN_ID=qwen4-35b-sft-2ep-r32,LORA_PROFILE=all_linear_moe,LORA_RANK=32,LORA_ALPHA=64,EPOCHS=2.0,AUDIT_EPOCHS="0.25,0.5,1.0,2.0",GRACEFUL_STOP_SECONDS=20400 \
    scripts/eval/qwen4_moe/run_qwen4_sft.sbatch

# Lossless continuation chunk (auto-resumes latest_checkpoint or explicit RESUME_FROM):
sbatch --qos=regular --time=06:00:00 \
    --export=ALL,RUN_ID=qwen4-35b-sft-2ep-r32,RESUME_FROM=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/sft/qwen4-35b-sft-2ep-r32/latest_checkpoint \
    scripts/eval/qwen4_moe/run_qwen4_sft.sbatch
```

### 4.3 Gate 7B.3 & Stage 7C Online MoE RL Burst Learner (`run_qwen4_rl_wave.sbatch`)
```bash
# Arm 1: GSPO + Score Centering (MTP k=3 ON rollout data, exact prompt_token_ids, atomic vLLM export):
sbatch --qos=regular --time=01:00:00 \
    --export=ALL,WAVE_TAG=7b3_gspo,RL_ALGO=gspo,SCORE_CENTERING=1,JOINED_JSONL=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/rl/waves/7b3/joined-mtp.jsonl,IMAGES_DIR=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/rl/capture/images,INIT_ADAPTER=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/stage7b/init-adapter \
    scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch

# Arm 2: CISPO + Score Centering (MTP k=3 ON rollout data, same init & wave):
sbatch --qos=regular --time=01:00:00 \
    --export=ALL,WAVE_TAG=7b3_cispo,RL_ALGO=cispo,SCORE_CENTERING=1,JOINED_JSONL=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/rl/waves/7b3/joined-mtp.jsonl,IMAGES_DIR=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/rl/capture/images,INIT_ADAPTER=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/stage7b/init-adapter \
    scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch

# Arm 3: R3 Rollout Routing Replay (MTP OFF capture with --enable-return-routed-experts):
sbatch --qos=regular --time=01:00:00 \
    --export=ALL,WAVE_TAG=7b3_r3,RL_ALGO=r3,ENABLE_R3_ROUTING_REPLAY=1,JOINED_JSONL=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/rl/waves/7b3/joined-r3.jsonl,IMAGES_DIR=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/rl/capture/images,INIT_ADAPTER=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/stage7b/init-adapter \
    scripts/eval/qwen4_moe/run_qwen4_rl_wave.sbatch
```

---

## 5. Locked Perlmutter Invariants & Execution Ledger

- **Mandatory Perlmutter flags:** `-A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm80g"`, `--entrypoint ""` on every `podman-hpc` call against `docker.io/vllm/vllm-openai:qwen4`, per-job `/tmp` JIT cache isolation (`HOME`, `XDG_CACHE_HOME`, `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `TMPDIR`), `engram_config.cpu_offload=True` / `--ple-cpu-offload`, `--kv-cache-dtype auto` (never `nvfp4` on `sm_80`), and `HF_HUB_OFFLINE=1`.
- **Zero-overlap memory discipline:** Always tear down `M1` (`< 500 MiB` VRAM on all 4 GPUs) before launching `torchrun` `FSDP2` jobs so `M1` (`152 GB` RSS) and `FSDP2` PLE offload never overlap in the `256 GB` host RAM ceiling.
- **Zero-waste teardown:** After every gate, confirm `squeue -u $USER` is empty and (after Gate `7B.3` rollout) GCP VM is `TERMINATED` at `n2-standard-4` (`$0/hr`).

| Gate | Job ID / Host | Actual A100-hrs | Actual GCP (`$`) | Outcome / Key Metrics | Artifact Path |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **7B.1** | *pending* | `—` | `$0.00` | `token_id_match_rate`, `mean \|Δlogp\|`, `transformers` ver | — |
| **7B.2** | *pending* | `—` | `$0.00` | Peak HBM/GPU, Peak RSS, `tok/s`, `0s` hot-swap parity | — |
| **7B.3** | *pending* | `—` | `—` | `GSPO`/`CISPO`+SC vs. `R3` stability, locked 7C config | — |
| **TOTAL** | *budget cap: `≤ 20.0` hrs / `≤ $2.00`* | **`0.0` / `20.0`** | **`$0.00` / `$2.00`** | **READY FOR LAUNCH** | — |
