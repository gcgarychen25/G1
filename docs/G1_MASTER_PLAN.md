# G1 Master Plan — Dense S-LoRA & Sparse MoE Post-Training, 4-Bit & Extreme 2-Bit On-Policy QAD

**Status:** COMPLETE SINGLE SOURCE OF TRUTH (`2026-12-10 EST` — **ALL 10 STAGES COMPLETE: Arc 1 Dense 4B Stages 0–6 + Arc 2 Sparse MoE `Qwen4-35B-A3B` Stages 7–10 COMPLETE, `$0/hr` Idle**)  
**Supersedes:** Prior drafts and Oct/Nov workstreams (archived in [docs/archive/](archive/README.md)).  
**Models:**
- **Arc 1 — Dense (Stages 0–6, COMPLETE):** `Qwen/Qwen3.5-4B` (`851bf6e8...`, 3:1 Gated DeltaNet + GQA)
- **Arc 2 — Sparse MoE (Stages 7–10, COMPLETE):** `Qwen/Qwen4-35B-A3B` (`849378c8...`, `56.82B` total = `72.7 GB` BF16 GPU weights [`64.4 GB` 256 routed experts Top-8 + `8.3 GB` dense/router/ViT] + `41.0 GB` host-RAM Layer-2 PLE N-gram table, 3:1 Gated DeltaNet/QSA + 1-layer MTP) & `-FP8` (`39.7 GB` GPU + `20.5 GB` PLE)  
**Benchmark:** Official uncontaminated `Lite.OSWorld` (`2af69268...`, `328` tasks; dev slices `eval64`, `eval115` LibreOffice, `eval90` Multi-Apps; `highr.i1` `1920×1080`, `image_max=1`, `history_n=100`, `<think>`, `T=0.0`).

**Core Thesis (Two Causal Arcs, One Unified Codebase):**
1. **Arc 1 — Dense 4B (Stages 0–6, DONE):** Proved offline SFT saturation (`43.8% → 35.9%`), fixed long-horizon RL length bias (`1/L` GRPO + TIS), cracked `dead0` via `(1-p)`-balanced hybrid RL (`22/46` union), exposed single-adapter consolidation interference (`MOPD`), and resolved it via **Multi-Tenant S-LoRA** (`42.89 ± 1.99%` mean / `44.82%` peak on `3× eval328`, `3.43×` weight VRAM savings, `-30.9%` shared-ViT TTFT).
2. **Arc 2 — Sparse 35B MoE (Stages 7–10, DONE):** Built the full post-training, quantization, and edge-deployment stack for a 256-expert MoE GUI agent on `4× A100-80GB` (`LoRA + FSDP2`): **Roofline & Parity (`7A`) → Unified MoE Infra (`7B`) → SFT/RL & BF16 Champion (`7C`: `48.17%`) → Mixed-Precision `4-Bit On-Policy QAD` (`Stage 8–9A`: `47.87%` = `99.37%` retention, `p=1.0000`) → `1×32 GiB` & `0-ULP MLX` Edge (`Stage 9B`: `35.31 GiB`, `134.0 tok/s`) → Extreme `2-Bit Hadamard On-Policy QAD` (`Stage 10`: `41.46%` = `86.08%` retention, `17.07 GiB` GPU / `23.03 GiB` total, unlocks `1×24 GiB` RTX 4090 class & `395.2 tok/s` at `B=8`)**.

---

## 1. Architecture & Operating Principles

```mermaid
flowchart LR
    data["ScaleCUA 5K SFT + synth814<br/>+ 176 G1 Bridge Tasks (100% Oracle)"]
    s0["Stage 0–1 (DONE)<br/>4B Parity, DDP 96.4%<br/>Generalist LoRA ep2 (43.8%)"]
    s2["Stage 2–4 (DONE)<br/>SFT Saturation Proved<br/>1/L GRPO + TIS (lo_rl 48.4% eval64)"]
    s5["Stage 5 (DONE)<br/>5A (1-p) Calc Hybrid GRPO (6 dead0)<br/>5B 3-Teacher MOPD (Writer 59.1%)"]
    s6["Stage 6 (DONE — 3x3x328)<br/>3-Expert S-LoRA 42.89% (44.82% pk)<br/>3.43x VRAM + -30.9% Shared-ViT TTFT"]
    s7a["Stage 7A (DONE — 6.07 hrs)<br/>Qwen4 R0–R5 Roofline & Parity<br/>49.1% Parse-Valid, FP8 Paradox, 1,288 tok/s"]
    s7b["Stage 7B (DONE)<br/>Unified FSDP2 + PLE MoE Infra<br/>Fix 0.496 Drift + 3D LoRA + GSPO/SC"]
    s7c["Stage 7C (DONE)<br/>SFT ep0.25 (54.69% eval64) + 8w RL<br/>Locked BF16 Champion (48.17% 328)"]
    s8["Stage 8 (DONE)<br/>Mixed-Precision 4-Bit On-Policy QAD<br/>PTQ vs Static vs OPD-QAD (24.6 GiB)"]
    s9["Stage 9 (DONE)<br/>OSWorld-328 47.87% (99.4% ret)<br/>1x32GB 134 tok/s + 0-ULP MLX 35.3 GiB"]
    s10["Stage 10 (DONE)<br/>Extreme 2-Bit Hadamard OPD-QAD<br/>41.46% (86.1% ret) · 1x24GB · 395 tok/s"]

    data --> s0 --> s2 --> s5 --> s6
    data --> s7a --> s7b --> s7c --> s8 --> s9 --> s10
```

### Operating Principles (First-Principles Frontier Discipline)
1. **Literature & trace forensics before compute:** Audit upstream logs, raw failure traces, and 2025–2026 frontier findings before spending GPU-hours; never tune from aggregate scores alone.
2. **Eliminate confounds at the root:** Strict train/eval protocol parity (`highr.i1`), zero eval task/family overlap, matched fake-quant ↔ export grids (`Stage 8 → 9`), and same-engine accuracy comparison (`Stage 9A`) separate from edge runtime benchmarking (`Stage 9B`).
3. **Co-design ML & Systems:** Right-size serving topologies from empirical rooflines (`4B DP=4→1`, `35B FP8 DP=4×TP=1+MTP`), enforce zero-idle GCP VM teardown (`$0/hr`), and verify every gate with fast pre-flight probes (`pass@k`, entropy, logprob parity).

---

## 2. Canonical Stack & Invariants

| Component | Locked Value / Path | Invariant |
| :--- | :--- | :--- |
| **Arc 1 Dense 4B Base & LoRA** | `Qwen/Qwen3.5-4B` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B`), **`safe8`** (`152` modules, `r=64`, `alpha=128`, `2.05%` params, `364 MiB`) | Vision tower frozen; Gate 0A Punica unmerged-vs-merged max diff `0.088` (`<1e-2` vs PEFT) |
| **Arc 1 Serving & Training** | Train: `podman-hpc` `sglang:v0.5.9-cu129` (`torch 2.9.1`, `transformers 5.24.1`, `fla 0.6.0`, `MBS=1` DDP); Serve: `vLLM 0.34.0 --enable-lora` (`DP=4→2→1`) | Local `/tmp` JIT caches per GPU; `logits_to_keep`; zero-idle GCP `n2-standard-32` (`32` workers) |
| **Multimodal Protocol** | **`highr.i1` + `<think>`** (`1920×1080` → `1920×1088`, `image_max=1`, `fold_size=1`, `history_n=100`, `max_seq=32768`, `max_steps=30`, `T=0.0`) | Strict train/eval parity; exact `prompt_token_ids` pass-through across `<think>` |
| **Shared Training Data** | SFT: `Lite.ScaleCUA` `gpt5_5` (`5,000` Stage 1 + `5,945` Stage 2 unseen); RL: `libreoffice.synth814` (`814` tasks) + **`176` Docker-verified G1 Bridge tasks** (`80` Multi-App + `96` Calc, `100%` No-op/Oracle) | Zero overlap with all `328` official OSWorld eval tasks; deterministic seeded manifests |
| **Arc 2 Sparse 35B MoE Models** | `Qwen/Qwen4-35B-A3B` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B`) & `-FP8` (`MarlinExperts` W8A16 on `sm_80`) | `engram_config.cpu_offload=True` (`41.0 GB` BF16 / `20.5 GB` FP8 PLE in `256 GB` host RAM); A100 `sm_80` flags (`--kv-cache-dtype auto`) |
| **Arc 2 Serving, Training & QAD** | Serve: `vllm/vllm-openai:qwen4` (`M1`: BF16 `DP=2×TP=2+MTP` `746 tok/s`; `M2`: FP8 `DP=4×TP=1+MTP` `1,288 tok/s`); Train: `4× A100-80GB` **`FSDP2`** (`transformers ≥ 5.26`, `peft ≥ 0.22`) | **Router Gate (`mlp.gate`) & Vision Encoder frozen**; gate `all-linear` (incl. 256 routed experts) vs. shared-only LoRA in 7B; lock `W4A16 affine group=64/128` grid across Stage 8 QAD & Stage 9 export |

---

## 3. Master 9-Stage Roadmap & Live Scorecard

### Arc 1 — Dense `Qwen/Qwen3.5-4B` (`Stages 0–6 COMPLETE — ~198–202 A100-hrs, ~$80–83 GCP`)

- **Stage 0 — Parity, DDP & Eval Calibration (`COMPLETE`):**
  - Locked `safe8` LoRA over `full12` (Gate 0A, Job `62130047`: max Punica drift `0.171 → 0.088`, `<1e-2` vs PEFT).
  - Fixed silent Accelerate double-sharding bug; proved `MBS=1 + grad_ckpt + length super-blocks` is `+74%` faster than `MBS=2` at `<32 GiB` VRAM (Jobs `62130047`/`62132071`).
  - Calibrated `eval64` harness (`0/256` infra errs, Job `62121563`) and family-disjoint 3-LR probe (`1e-4` optimum, `-0.3581` NLL, Job `62133558`).
- **Stage 1 — Flagship Generalist LoRA SFT (`COMPLETE`):**
  - Trained `ep2` (`5K × 2 ep`, `314` steps, `349.65M` input tok, **`14,951 tok/s`**, `96.4%` A100 util, `26.91` A100-hrs, Jobs `62135223`→`62141016`). Artifact: `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter`.
  - Live 5-arm `eval64` (`320` rollouts, `0` infra errs, Job `62151942`): `base_nothink 20.3%` → `base_think 29.7%` → `ep1_think 40.6%` → **`ep2_think 43.8%`** (`+14.1 pts` vs `base_think`, `p=0.0225`; `+15.6 pts` vs `ep2_nothink`, `p=0.0213`).
- **Stage 2 — SFT Saturation Proved & Step-0 Router (`COMPLETE`):**
  - Failure autopsy on `ep2`: `58%` (`21/36`) failures were premature `Done.`. Built 7 disjoint data bundles (`35,667` PNGs in `11m48s`, Job `62165445`) and multimodal **`router_lora`** (`93.57%` family-disjoint, `100%` LibreOffice recall, `0` extra base VRAM).
  - Scout domain SFT (`specialist_multiapp`, `WiSE-FT` sweep, Jobs `62175980`/`62188006`) cut val NLL `-0.00843` with zero NLL forgetting, yet **regressed live `eval64` `43.8% → 35.9%`** (`86%` of losses were premature `Done.`, Job `62190406`) — proving positive-only SFT saturates and triggering pivot to Online RL (saving `~18+` A100-hrs).
- **Stage 3 — Online RL Infrastructure & LibreOffice Specialist RL (`COMPLETE`):**
  - Built decoupled burst RL (`1× A100-80GB` prefix-cached vLLM `0s` hot-swap = `4×` cheaper + `4× A100` DDP learner with `logits_to_keep` `-14 GiB`, `81.5%` util).
  - **Stage 3A Control (`rl_step_4`):** Generalist 10-domain RL regressed `eval64` `43.8% → 39.1%`, exposing `Per-token Loss` `4.06×` neg-length bias, AdamW state resets, and cross-domain `gimp/vlc` interference.
  - **Stage 3B (`lo_rl_step_12`, `12` waves / `56` opt steps on `libreoffice.synth814`):** Applied `1/L_i` trajectory mean + `DAPO Clip-Higher` + `TIS` + persistent AdamW + single-pass task minibatches. Lifted official `eval115` **`40.00% → 44.35%`** (`Impress 40.4% → 55.3%`, `p=0.0391`; `premature_done 81.2% → 51.6%`) and unrouted `eval64` to **`48.44%`** via zero-shot persistence transfer. Artifact: `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12`.
- **Stage 4 — Teacher Forensics & Multi-App Bridge (`COMPLETE`):**
  - **4A (`eval46` Calc Bake-Off):** Raw-trace autopsy overturned `88.9%` aggregate premature `Done.` on `Flash-Next-FP8` (`41.3%`), isolating `56%` action-schema/truncation kills and blocking unfiltered OPD.
  - **4B (`multi_apps` RL):** Stripped contaminated upstream splits, authored & Docker-verified **`80` zero-overlap Multi-App bridge tasks** (`100%` No-op/Oracle), mapping the on-policy `dead0` boundary (`eval90`: `21.1% → 23.3%` at `s3`).
- **Stage 5 — `(1-p)`-Balanced Hybrid GRPO & Same-Base 3-Teacher `MOPD` (`COMPLETE`):**
  - **5A (Calc `dead0` Wall Cracked):** Prompt fix + `4096` causally jumped `Flash-Next-FP8` **`41.3% → 60.87%` (`p=0.0127`)**; authored **`96` 8-bucket Calc bridge tasks** (`100%` Docker-verified), cleaned `188` teacher traces, and replaced naive LUFFY (`7:1` neg-gradient drift) with **`(1-p)`-balanced Compound-Preserving Hybrid GRPO** → cracked `6` true `dead0` Calc tasks (**`ep2 ∪ v3 = 22/46 = 47.83%`**). Confirmed static 4-arm thin-QR SVD weight merge blurs multi-turn policies.
  - **5B (Verifier-Gated `MOPD`):** `mopd_step_8` hit **`44.35%` (`46.27%` MER) on `eval115`** with all-time peak **Writer `59.1%`**, but anchoring non-Office domains back to `ep2` re-imported premature `Done.` (`eval64`: `40.62%` vs. `lo_rl 48.44%`), exposing single-Adapter consolidation conflict.
- **Stage 6 — Flagship Concurrent 3-Arm S-LoRA `3 × 3 × eval328` (`COMPLETE — 3,000` Rollouts, `55,213` Turns, `100%` Valid):**
  - Zero-leakage 10-app Step-0 **`router10_lora`** (`98.58%` live 3-expert dispatch across `984` episodes, **`-0.10pp` ~0 regret**) routing `ep2` + `lo_rl_step_12` + `mopd_step_8` achieved **`42.89 ± 1.99%` `pass@1` (`44.28%` MER; peak `44.82%` matching `100%`-param Full-FT `44.8%`)** vs. `ep2 41.16 ± 1.33%` and unrouted `lo_rl 41.77 ± 1.06%` (`3/3` seed win over SFT; Writer `57.6%`, VS Code `70.4%`, Calc `34.8%`).
  - **S-LoRA Systems Proof:** **`3.43×` model-weight VRAM compression** (`10.02` vs `34.40 GiB`; `33.26 GiB` hosting 4 adapters + `48×32K` sessions on `1×40GB` A100), **`+3.2%–18.5%`** matched-batch Punica `TPOT`, **`1.12%` (`p50`)** amortized routing overhead, and **`96%` sticky-replica shared-ViT cache hit cutting Turn-0 expert `TTFT` by `30.9%` (`489.6 → 338.1 ms`)**.

---

### Arc 2 — Sparse 256-Expert MoE `Qwen/Qwen4-35B-A3B` (`Stages 7–9 ACTIVE`)

#### Stage 7 — `Qwen4-35B-A3B` Sparse MoE Post-Training (`COMPLETE — Stage 7 Champion Locked: SFT ep0.25 @ 54.69%`)

**Why `LoRA + FSDP2` (not Full-FT) on `4× A100-80GB`:** Full-parameter mixed-precision AdamW on `36.35B` GPU params requires `581.6 GB` static state (`145.4 GB/GPU > 80 GB` HBM), collides with `41 GB` PLE in `256 GB` host RAM, and breaks `0s` vLLM LoRA hot-swap (`6 min` cold reload/wave). `FSDP2` shards the frozen BF16 base to **`18.2 GB/GPU`**, leaving `~60 GB/GPU` for `32K` multimodal activations + LoRA optimizer state.

- **Stage 7A — Day-0 Baseline, `sm_80` MoE Roofline & Parity Audit (`COMPLETE — 6.07 A100-hrs, ~$1.00 GCP`):**
  - **Live `eval64` (`0/96` infra errs):** Zero-shot BF16 scored **`27/64 (42.19%)`** (`+12.5pp` vs 4B Base; fixed-detok same-harness Base **`25/64 = 39.06%`**). Autopsy proved `9/64 (14.1%)` failed strictly on zero-shot XML/schema `parse_failure`; on parse-valid episodes, zero-shot Qwen4 ALREADY hits **`27/55 = 49.1%`** (beating trained 4B `lo_rl 48.44%`), with `84%` of remaining failures being `premature_done`.
  - **FP8 Overthinking Paradox (`R3` vs `R1`, paired `32` tasks):** Offline `FP8` beat `BF16` by `1.65–1.69×`, yet live `FP8` **dropped `-6.25pp` (`40.6% → 34.4%`) and ran `0.60×` slower wall-clock (`750s` vs `451s`)** due to `1.93×` longer `<think>` (`540 → 1,040` chars) and `4.5×` more `>3,000`-char loops.
  - **Ampere Roofline (`R4`, H1/H2/H4 Refuted, H3 Confirmed):** Crossing `TP=1` eliminates 4-GPU NCCL collectives and single-EngineCore ViT/PLE serialization → **`M2` (`FP8 DP=4×TP=1 + MTP k=3`) hit `1,288.4 tok/s`** (`2.06×` vs `TP=4+EP=4` `580 tok/s`); **`M1` (`BF16 DP=2×TP=2 + MTP k=3`) hit `746.4 tok/s`** (`+23%` vs `TP=4`). `EP=4` trailed `TP=4` by `3.2–6.8%` without Hopper DeepEP; `MTP` speedup shrank `1.44× → 1.08×` with batch size (`τ=2.50–2.62`) due to unaccelerated 5.3K prefill + `4×` MoE/PLE verify cost.
  - **Parity & Router-Flip Proof (`R5`, `3,541` tok):** `C1` BF16 vs `C4` FP8 drift (`0.0979`, `1.13% > 2.0`) matched pure BF16 topology change (`C2 vs C3 = 0.1013`, `1.44% > 2.0`, uncapped IS `58.6×`), proving **MoE router flips require `GSPO/CISPO/Score Centering` even in pure BF16 RL**. Passed `--enable-lora` smoke (`7.56 ms` TPOT); flagged **`C1 prefill vs R1/R2 live decode = 0.4961` (`HIGH_DRIFT_REVIEW`)**.

- **Stage 7B — Unified MoE Training & RL Alignment Infrastructure (`COMPLETE`):**
  - Built ONE shared `4× A100-80GB` `FSDP2 + 41GB PLE mmap` backbone powering Stage 7C SFT, Stage 7C Online MoE RL, and Stage 8 QAD (`Qwen4-35B-A3B` 3D fused `Qwen4MoeTextExperts` LoRA + frozen Router Gate & Vision Encoder).
  - Resolved the `0.4961` detok/parity drift (`spaces_between_special_tokens=False`, `skip_special_tokens=False`, verbatim `prompt_token_ids` pass-through) and validated `GSPO` + `CISPO` + `Score Centering` + `1/L` trajectory norm + persistent AdamW online RL orchestration.

- **Stage 7C — Generalist LoRA SFT & Online MoE RL (`COMPLETE — SFT ep0.25 Locked as Stage 7 BF16 Champion`):**
  - **Arm A1 (`LoRA SFT` on `5K gpt5_5 + <think>` × `highr.i1`, audited across epochs):**
    - **`ep0.25` = `35/64 (54.69%)`** (`+15.63pp` vs fixed-detok Base `39.06%`, `0/833` parse fail) — **LOCKED STAGE 7 CHAMPION**!
    - `ep0.50` = `48.44%`, `ep1.00` = `50.00%` (confirms early-epoch peak headroom before SFT overfitting).
  - **Arm A2 (`SFT ep0.25 → Online MoE RL`, Nemotron-Cascade recipe, 8 full waves):** Monotonic recovery on `online_rl 1×64` (`rl_step_2 = 27/64 (42.19%)` → `rl_step_4 = 31/64 (48.44%)` → `rl_step_6 = 32/64 (50.00%)` → `rl_step_8 = 32/64 (50.00%)`, `0/920` parse fail, `fmt_reward = 1.0`, `multi_apps 8/18`, `impress 5/9`).
  - **Stage 7 Champion BF16 Merge (`PASS`, `212.8s`, `7.50 GiB` peak RSS):** Merged `540/540` LoRA tensors (`190` 2D linear + `80` 3D MoE experts; `0` router/vision/PLE touched; `all_merged_tensors_finite: true`) into `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B-SFT-ep025-Champion`. User explicitly locked `SFT ep0.25 (54.69%)` as Stage 7 Champion and waived Arm B v2 Zero-RL + redundant showdown to proceed directly to Stage 8.

---

#### Stage 8 — Mixed-Precision `4-Bit On-Policy QAD` (`COMPLETE — Stage 8 Champion Locked: Static QAD W4A16 @ 53.12% = 97.14% BF16 Retention!`)

**Goal:** Compress the merged BF16 Stage 7 Champion (`72.69 GB` GPU + `40.96 GB` RAM) to **`24.57 GiB` GPU + `10.73 GiB` RAM** (`3.00×` total compression, fits Apple Silicon `48 GB` unified memory) while retaining **`≥95%`** of BF16 `eval64` performance (`≥51.96%` vs `54.69%`) and eliminating 4-bit `<think>` loop collapse.

1. **Locked Mixed-Precision `W4A16` Grid (`group_size=64`, affine, `vLLM Marlin` & `MLX 4-bit` 1-to-1 parity — VERIFIED `0` VIOLATIONS):**
   - **Quantized to `4-Bit`:** `30,720` routed MoE expert triplets (`64.42 GB → 18.12 GB` GPU) + offline 4-bit PLE (`40.96 GB → 11.52 GB` RAM).
   - **Preserved Strictly in `BF16` (`1,258` tensors, `8.26 GB` GPU):** `visual` (`333`), `router_gate` (`82`), `linear_attn` DeltaNet (`270`), `self_attn` QSA (`99`), `shared_expert` (`123`), `lm_head`/`embed_tokens`/`mtp` (`19`).
2. **All 3 Stage 8 Arms Trained, Exported & Edge-Verified (`4× A100-80GB` FSDP2, zero eval contamination):**
   - **Arm 1 — Naive Mixed-Precision `4-Bit W4A16 PTQ` (`0` steps):** Exported & live-boot-verified (`dp2_tp2 + MTP k=3`, `4m 38s` boot). Generating `640` on-policy student rollouts (`571.6 tok/s`) exposed **`5.62%` (`36/640`) `<think>` loop collapse** (worst on `libreoffice_calc: 22.4%`, `os: 16.7%`, `chrome: 10.2%`) and `93.44%` valid `<tool_call>` rate.
   - **Arm 2 — `Static Off-Policy QAD` (`JSD_0.5`, `160` steps, `LR=5e-5, SCALE_LR=5e-6`, `4,926s`):** Cut 32-turn probe `JSD_0.5` by **`-38.20%`** (`0.003914 → 0.002419`, `mean_grad_norm=0.125`, peak `65.96 GiB` HBM / `56.64 GB` RAM).
   - **Arm 3 — `On-Policy QAD` (`OPD-QAD`, `0.7 RKL + 0.3 JSD_0.5` on true 4-bit student rollouts, `160` steps, stabilized `LR=2e-5, SCALE_LR=2e-6, clip=0.5`, `4,996s`):** Cut 32-turn probe `Hybrid RKL+JSD` by **`-34.75%`** (`0.005675 → 0.003703`, `mean_grad_norm=0.298`, peak `65.60 GiB` HBM / `53.65 GB` RAM).
3. **Unseen 128-Turn Held-Out 4-Model Greedy Audit (`128/128` unseen task IDs & screenshots across all 10 domains, `TP=4 + MTP k=3`, `T=0.0`):**
   - **`BF16 Champion` (`SFT ep0.25`):** `1.56%` (`2/128`) loop collapse, `92.19%` valid `<tool_call>`, `472.3 tok/s`.
   - **Arm 1 (`Naive 4-Bit PTQ`):** Loop collapse jumped **`2.5×`** to **`3.91%` (`5/128`)**, `56.78%` exact `<tool_call>` match vs BF16, `92.54%` coord `≤25u`, `498.2 tok/s`.
   - **Arm 2 (`Static QAD`):** Loop collapse reduced partially to **`2.34%` (`3/128`)**, `55.93%` exact match vs BF16, `94.12%` coord `≤25u`, `496.4 tok/s`.
   - **Arm 3 (`On-Policy QAD / OPD-QAD`):** **100% CURED loop collapse back to BF16 parity (`1.56%`, `2/128`)**, highest exact `<tool_call>` match vs BF16 (**`61.02%`**, **`+4.24pp` vs PTQ / `+5.09pp` vs Static QAD**), **`94.03%`** coord `≤25u` (`0.0` median L2), `492.0 tok/s`.
4. **Live OSWorld `eval64` 3-Arm Showdown (`192/192` episodes, `0` infra errors, `100.0%` parse-valid, `--w4a16-topology dp2_tp2 --mtp-tokens 3`):**
   - **Stage 7 BF16 Champion (`SFT ep0.25`, reference):** **`35/64 (54.69%)`** (`100.0%` ceiling).
   - **Arm 1 (`ptq_w4a16`, Naive 4-Bit PTQ):** **`30/64 (46.88%)`** → **`85.71%` retention (`-7.81pp`) — FAILS `≥95%` gate** (`85.3%` premature done, `4/858 = 0.47%` loop collapse).
   - **Arm 2 (`static_qad_w4a16`, Static Off-Policy QAD `JSD_0.5`):** **`34/64 (53.12%)`** → **`97.14%` BF16 retention (`+6.25pp` vs PTQ, `-1.56pp` vs BF16) — PASSES `≥95%` STAGE 8 GATE & LOCKED AS STAGE 8 CHAMPION!** Cut premature done `-14.3pp` (`85.3% → 71.0%`), matched/beat BF16 in `8/10` domains (`gimp 3/3`, `impress 5/9`, `multi_apps 8/18`, `os 3/4`, `vs_code 3/3`).
   - **Arm 3 (`onpolicy_qad_w4a16`, OPD-QAD `0.7 RKL + 0.3 JSD`):** **`31/64 (48.44%)`** → **`88.57%` retention (`+1.56pp` vs PTQ)**; achieved lowest live `<think>` loop collapse (**`1/815 = 0.12%`**, `-79%` vs PTQ) and highest **`multi_apps` (`9/18 = 50.0%`, beating BF16 `8/18`)**, while mode-seeking `0.7 RKL` at lower `LR=2e-5` narrowed multi-step coverage vs symmetric `JSD_0.5` on clean BF16 trajectories.
5. **Stage 9B Edge Export Verification (`g1.training.qad.edge_export`):** **`PASS`** across all 3 exports (`0` sensitive-layer violations, `24.57 GiB` GPU + `10.73 GiB` RAM, MLX `4-bit` & `llama.cpp` bundles archived).

---

#### Stage 9 — Same-Engine `OSWorld-328` Final Scoreboard & Local Edge Deployment (`COMPLETE — ALL STAGES 0–9B DONE!`)

*Strictly decouples accuracy attribution (`9A`) from local runtime benchmarking (`9B`) to eliminate backend confounds.*

- **Stage 9A — Official Uncontaminated `OSWorld-328` (`COMPLETE — Same Perlmutter vLLM Engine, 984 live episodes, 14,454 turns, 0 GCP-idle waste`):**
  - Run under identical `highr.i1`, `T=0.0`, `DP=2×TP=2 + MTP k=3`, fixed detok, `concurrency=32` (`n2-standard-32` pushing Perlmutter A100 utilization `2.3×` from `25% → 57.3% mean / 74% p50`):
    1. **`bf16_champion` (`Stage 7 SFT ep0.25`, `BF16`, `72.69 GB` GPU + `40.96 GB` RAM):** **`158/328 (48.17%)`** (`100.0%` valid, `100.0%` parse-valid, `0.19%` loops) — beats Arc 1 Dense 4B Stage 6 `3×328 avg@3` (`42.89%`) by **`+5.28pp`** (`+3.35pp` above Dense 4B peak `44.82%`) with a single unified MoE model!
    2. **`static_qad_w4a16` (`Stage 8 Static Off-Policy QAD JSD_0.5`, `W4A16 g=64`, `24.57 GiB` GPU + `10.73 GiB` RAM):** **`149/328 (45.43%)`** (`99.7%` valid, `100.0%` parse-valid, `0.17%` loops) → **`94.31%` BF16 retention** (`-2.74pp`, `McNemar p=0.2717`) — narrowly misses `≥95%` gate at full `n=328` scale.
    3. **`onpolicy_qad_w4a16` (`Stage 8 On-Policy QAD / OPD-QAD 0.7 RKL + 0.3 JSD`, `W4A16 g=64`, `24.57 GiB` GPU + `10.73 GiB` RAM):** **`157/328 (47.87%)`** (`100.0%` valid, `100.0%` parse-valid, **`0.13%` loops = lowest of all 3 arms!**) → **`99.38%` BF16 retention** (`-0.30pp` — 1 single task shy of BF16, `McNemar p=1.0000`, **`+2.44pp` / `+8` tasks above Static QAD**, beats BF16 in `vs_code 83.3%`, `chrome 58.5%`, `impress 53.2%`, `calc 41.3%`) — **PASSES `≥95%` GATE & LOCKED AS OFFICIAL STAGE 9A QUANTIZATION CHAMPION!**
- **Stage 9B — Edge Deployment Optimization & Single-GPU Verification (`COMPLETE — $0 GCP`):**
  - **Single-GPU Consumer VRAM Serving (`TP=1`, real `1920×1080` OSWorld prompts, `--max-num-seqs 32` Mamba/DeltaNet state-block tuning):**
    - **`w4a16_1x32gb_mtp3` (`1× 32 GiB` consumer cap, `MTP k=3`):** **`PASS` (`32.05 GiB` peak VRAM — `2.38×` lower than BF16's `76.42 GiB`!)**; **`B=1` interactive `133.96 tok/s` (`0.728s` mean turn latency incl. `1920×1080` prefill — `+41.4%` faster than `MTP=0` `94.74 tok/s`, and `+10.5%` faster than full BF16 `121.25 tok/s`!)**, `B=4` `283.13 tok/s`.
    - **`w4a16_1x32gb_mtp0` (`1× 32 GiB`, `MTP k=0`):** **`PASS`**; wins high-batch server throughput at **`B=8: 301.36 tok/s` (`+30.8%` vs BF16 `230.34 tok/s`)**.
    - **`w4a16_1x24gb_mtp3` (`1× 24 GiB` RTX 4090 probe):** `BOOT_FAILED` — empirically establishes `32 GiB` VRAM / `48 GB` Apple Silicon unified memory as the exact zero-offload single-GPU floor (`24 GiB` requires 1–2 layer CPU offload via `llama.cpp`).
  - **Bit-Exact Apple Silicon `MLX 4-Bit` + Packed `4-Bit PLE` Self-Contained Release (`/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/edge-release/Qwen4-35B-A3B-G1-OPD-QAD-W4A16-MLX`):**
    - Converted all `30,720` routed experts with **`0.0` FP32 max error (`zero_ulp_exact_in_f32: true`)**, preserved all `1,258` BF16-sensitive tensors (`0` violations), and packed all `128` Layer-2 PLE shards to 4-bit affine (`40.96 GB → 11.52 GB`, `3.56×`, `20.95 dB` SQNR, `0.9960` cosine similarity).
    - **Measured on-disk footprint:** **`37.91 GB` (`35.31 GiB` total = exact `3.00×` compression vs BF16 `113.65 GB`: `24.58 GiB` GPU shards + `10.73 GiB` 4-bit PLE)** — fits Apple Silicon `48–64 GB` & `32 GB VRAM` workstations.
- **Stage 10 — Extreme 2-Bit (`W2A16`) Hadamard + On-Policy QAD Exploration (`COMPLETE — $0/hr Idle`):**
  - **Architecture & 2-Phase QAD ([w2a16_humming.py](../g1/training/qad/w2a16_humming.py), [G1_STAGE10_W2A16_REPORT.md](G1_STAGE10_W2A16_REPORT.md)):** Applied `uint2` (`group_size=64`, `hadamard_block_size=64`, continuous BF16 `scale` & `zero_point`, 10-iter Alternating Lloyd-Max boosting Layer-0 SQNR `6.27 → 9.82 dB`) to all `256` routed MoE experts (`30,720` projections → `10.07 GB` = `2.50 bpp`) while preserving all `1,258` BF16-sensitive tensors (`8.26 GB`, `0` violations). Total GPU footprint: **`18,327 MB` (`17.07 GiB`, `3.97×` GPU compression, `4.034 bpp` GPU / `3.481 bpp` whole w/ 2-bit PLE `23.03 GiB`)**.
  - **Training convergence:** Phase 1 (`100` steps `jsd_0.5` on `1,280` cached turns): probe **`0.0181 → 0.0075` (−58.35%)**; Phase 2 (`80` steps `0.7 RKL + 0.3 JSD` on `640` fresh 2-bit rollouts resuming continuous Phase-1 latents + Step-40 atomic rolling checkpoint): probe **`0.0245 → 0.0209` (−14.95%)**. Held-out 128-turn `≤25u` grounding rose **`83.1% → 91.94%`** and loops dropped **50%** (`4.69% → 2.34%`).
  - **Official `OSWorld-328` (`328/328` valid, `0/5,074` HTTP errs, `100.0%` parse-valid, `0.14%` loops):** **`136/328 (41.46%)` = `86.08%` BF16 retention** (`−6.71pp`, `McNemar p=0.0071`), beating BF16 in `libreoffice_writer` (`54.5%` vs `36.4%`) and `vs_code` (`66.7%` vs `61.1%`), beating 4-bit in `os` (`78.9%` vs `68.4%`), and finishing `OSWorld-328` **`19.4%` faster** (`3,549s` vs `4,403s`).
  - **Single-GPU `1×24 GiB` Unlock & Kernel Roofline (`Stage 10B`, `$0` GCP):** First Qwen4-35B-A3B build to **`PASS` `1×24 GiB` RTX-4090 class** (`22.46 / 24.08 GiB` `MTP=0` `8K` ctx `320.7 tok/s` at `B=8`; `22.74 / 24.36 GiB` `MTP=3` `6K` ctx `112.2 tok/s` `B=1`). On `1×32 GiB` (`MTP=3`, `16K` ctx), matches 4-bit at `B=1` (`133.9 tok/s`, `735 ms/step`, bottlenecked by `95.9%` BF16 text-backbone read floor + `45–48 µs` standalone Hadamard `process_input` launch overhead; `96.6%` SM util vs `31.9%` HBM util) and **surges `+43.5%` at `B=8` (`395.2` vs `275.5 tok/s`) and `+47.0%` at `B=16` (`347.5` vs `236.4 tok/s`)**!

---

## 4. Systems Engineering Ledger (Verified Fixes & Benchmarks)

| Problem | Root Cause | Solution | Verified Impact |
| :--- | :--- | :--- | :--- |
| **DeltaNet vLLM LoRA parity** | Punica `in_proj_*` (`full12`) drifted `0.171` | Audited & locked `safe8` (`152` modules, `out_proj` + attn + MLP) | Max diff cut **`2×` (`0.088`)**, `<1e-2` vs PEFT, `64/64` valid |
| **Silent DDP data loss & padding** | Accelerate double-sharded sampler; `MBS≥2` padded 1080p turns | Rewrote length-matched super-block sampler + `MBS=1 + grad_ckpt` | Exact `10K/10K` trajs; **`+74%` speedup**, **`14,951 tok/s`**, **`96.4%`** util |
| **Lossless multi-chunk Slurm** | `4h` wall cap < `6.7h` 2-ep run | `graceful_stop_seconds` + `resume_identity` hash validation | Seamless `step 177 → 178` handoff, zero loss jump |
| **vLLM GPFS lock & queueing** | FlashInfer `flock` failed on GPFS; `DP=4` wasted GPUs | Per-GPU `/tmp` JIT caches + `DP=1` prefix-cached `1×80GB` (`0s` hot-swap) | `64` concurrent rollouts at `p50=2.8–4.3s`, **`4×` cheaper**, `0` HTTP errs |
| **40GB A100 DDP OOM (`lm_head`)** | `7.6K` prompt tok × `248K` vocab hit `40.2 GiB` | `logits_to_keep = r_len + 1` + cached CPU multimodal tensors | Peak VRAM **`40.2 → 23.7–28.0 GiB` (`-14 GiB`)**, util **`54.5% → 81.5%`** |
| **OSWorld CDP storms & GCP cap** | Cold container floods; `7200s` VM auto-stop | `boot_parallelism=8` + CDP guard + stop VM during learner bursts + `docker prune` | **`0`** CDP/GCP-idle/timeout failures across `>4,000` rollouts |
| **Lustre PNG & CPU RAM stalls** | Serial PNG decode + `53 GB` float32 cache | 8-thread dedup PNG cache + exact thin-QR `2r×2r` SVD (`~1,500×` faster) | Learner waves `8m44s–10m40s` at `95–100%` GPU util, `<5 GB` RAM |
| **Stage 6 Multi-Tenant S-LoRA** | Serving 4 `r=64` LoRAs across `3,000` rollouts on `40GB` A100 | Sticky-replica `dp_router_stage6.py` + 6-slice checkpointing | **`3.43×` weight VRAM saved**, **`-30.9%` Turn-0 `TTFT`**, `+3.2%–18.5%` `TPOT` |
| **Stage 7A MoE Roofline & Parity** | `TP=4+EP=4` capped at `580 tok/s`; live FP8 overthought `1.93×`; BF16 topology shift caused `58×` IS spikes | 5-config × MTP sweep (`R4`), paired live `eval64` (`R1–R3`), token parity (`R5`) w/ PLE CPU offload | **`FP8 DP=4×TP=1+MTP = 1,288 tok/s` (`2.06×`)**; isolated FP8 paradox; proved MoE RL needs `GSPO/SC/TIS` |
| **Stage 8–9B 4-Bit QAD & `1×32GB` Edge** | Naive 4-bit PTQ dropped `-7.81pp` & `2.5×` loops; Reverse-KL overshot at `5e-5`; `1×32GB` hit `max_num_seqs=256 > 217` Mamba blocks | Mixed-precision W4A16 (`256` routed experts 4-bit, `1,258` sensitive BF16) + stabilized `OPD-QAD` (`LR=2e-5, clip=0.5`) + `--max-num-seqs 32` + 4-bit PLE MLX export | **`47.87%` `OSWorld-328` (`99.38%` BF16 retention, `0.13%` loops)**; **`1×32 GiB` `133.96 tok/s` (`0.73s`/turn)**; **`35.31 GiB` (`3.00×`) MLX `0-ULP` release** |
| **Stage 10 Extreme 2-Bit (`W2A16`) Humming QAD** | Naive 2-bit SQNR `6.27 dB`; Lion STE diverged; FSDP2 FP32 reduce OOMed `79.2 GiB`; vLLM `Humming` omitted `scale_type="group"` on `zero_point` | Block FWHT (`B=64`, `0-ULP` vs CUDA) + 10-iter Lloyd-Max (`9.82 dB`) + chunked STE + CPU-offloaded BF16-SR AdamW + `reduce_dtype=bf16` + atomic rolling ckpt & wall guard + `vllm_patch` hook | **`41.46%` `OSWorld-328` (`86.08%` BF16 ret., `0.14%` loops)**; **`17.07 GiB` GPU unlocks `1×24 GiB`**; **`395.2 tok/s` at `B=8` (`+43.5%` vs 4-bit)** |

---

## 5. Cumulative Compute & Budget Tracker

| Stage | Perlmutter (`YOUR_NERSC_GPU_ACCOUNT` A100-hrs) | GCP Credit (`$`) | Status |
| :--- | :---: | :---: | :--- |
| Stage 0–1 (Parity, DDP, `eval64`, `5K × 2 ep` SFT + 5-arm eval) | **`~40.1` hrs** | **`~$5.31`** | Done (`ep2 43.8%`) |
| Stage 2 (4-node export, `router_lora`, `multiapp` SFT + `WiSE-FT` + `eval64`) | **`~24.0` hrs** | **`~$1.10`** | Done (SFT Saturation Proved) |
| Stage 3A–3B (`pass@4`, Generalist Control + `12`-wave LibreOffice RL) | **`~32–34` hrs** | **`~$17–19`** | Done (`eval115 44.35%`, `eval64 48.44%`) |
| Stage 4A–4B (`Calc46` bake-off + `80` Multi-App bridge RL) | **`~23–27` hrs** | **`~$14.5–16.5`** | Done (Unfiltered OPD Blocked) |
| Stage 5A–5B (`96` Calc bridge + `(1-p)` Hybrid GRPO + 3-Teacher `MOPD`) | **`~62` hrs** | **`~$25`** | Done (`22/46` union, Writer `59.1%`) |
| Stage 6 (`router10` + Concurrent 3-Arm S-LoRA `3,000` rollouts) | **`~15` hrs** | **`~$16.50`** | Done (**`42.89%` / `44.82%` peak**, `$0/hr`) |
| **Subtotal — Arc 1 Dense 4B (Stages 0–6)** | **`~198–202` hrs** | **`~$80–83`** | **COMPLETE (`$0/hr`)** |
| Stage 7A (`Qwen4-35B-A3B` R0–R5 Baseline, Roofline, MTP & Parity) | **`6.07` hrs** | **`~$1.00`** | **Done (`49.1%` valid, `1,288 tok/s`, `$0/hr`)** |
| Stage 7B (Unified `FSDP2+PLE` SFT/RL/QAD Infra + `0.496` Fix + LoRA/`GSPO`/`SC`/`R3` Gate) | `~18` hrs | `~$1.50` | **Done** |
| Stage 7C (Generalist SFT `ep0.25/0.5/1.0` + 8-wave Online MoE RL + BF16 Champion Merge) | `~65` hrs | `~$10.00` | **Done (`SFT ep0.25 = 54.69%` Locked)** |
| Stage 8 (Mixed-Precision `4-Bit W4A16`: `PTQ` vs. `Static QAD` vs. `On-Policy QAD` + Live `eval64` & Edge) | `~22.2` hrs | `~$1.70` | **Done (`Static QAD = 53.12% = 97.14%` BF16 Retention, `$0/hr`)** |
| Stage 9A (Same-Engine Official `OSWorld-328` 3-Arm: `BF16` vs `Static QAD` vs `On-Policy QAD`, `984` eps) | `~18` hrs | `~$6.50` | **Done (`On-Policy QAD = 47.87% = 99.38%` BF16 Retention, `$0/hr`)** |
| Stage 9B (Single-GPU `1×32GB` Bench + Bit-Exact MLX 4-Bit & 4-Bit PLE Release) | `~1.5` hrs | `$0` | **Done (`133.96 tok/s` @ `32.05 GiB`, `35.31 GiB` `0-ULP` MLX Release)** |
| Stage 10 (Extreme `2-Bit W2A16` Hadamard+Lloyd-Max `OPD-QAD` + `OSWorld-328` + `1×24/32GB` & Kernel Audit) | `~26` hrs | `~$1.20` | **Done (`41.46%` = `86.08%` ret., `17.07 GiB` `1×24GB` PASS, `395.2 tok/s` `B=8`, `$0/hr`)** |
| **Final Grand Total (Arc 1 + Arc 2, Stages 0–10 COMPLETE)** | **`~352.5` hrs** (of `~780`) | **`~$101`** | **ALL 10 STAGES COMPLETE (~427 A100-hrs Buffer, `$0/hr` Idle)** |

---

## 6. Active Ground-Truth Files Index

- **Master Plan & Chronological Log:** [docs/G1_MASTER_PLAN.md](G1_MASTER_PLAN.md) · [docs/G1_RUN_LOG.md](G1_RUN_LOG.md) · [README.md](../README.md) · [docs/archive/](archive/README.md)
- **Arc 1 Key Receipts (Stages 0–6):**
  - Stage 0–1: [multilora-vllm-parity.json](../output/stage0-sft-prep/multilora-vllm-parity.json) · [sft-ddp-bench-mbs1.json](../output/stage0-sft-prep/sft-ddp-bench-mbs1.json) · [Stage 1 eval64 Report](../output/stage1-generalist/eval64-20261128/README.md)
  - Stage 2–3: [router-lora-val-300-results.json](../output/stage2-specialists/router-lora-val-300-results.json) · [eval64-multiapp-summary.json](../output/stage2-specialists/eval64-multiapp-scout-20261128/eval64-multiapp-summary.json) · [eval115_lo_rl_step_12](../output/stage3-rl/lo-spec-grpo-20261129/waves/eval115_lo_rl_step_12/wave-summary.json)
  - Stage 4–5: [bakeoff-summary.json](../output/stage4-teacher/calc46-bakeoff-20261129-r3/bakeoff-summary.json) · [eval64-showdown-summary.json](../output/stage5-mopd/mopd-3teacher-v2-20261205/eval64-showdown-summary.json)
  - Stage 6 (`3,000` rollouts): [eval328-concurrent-3arm-summary.json](../output/stage6-eval328/concurrent-3arm-20261205/eval328-concurrent-3arm-summary.json) · [router10-lora-results.json](../output/stage6-eval328/concurrent-3arm-20261205/router10-lora-results.json)
- **Core Reusable Trainers & Routers:** [g1/training/online_rl/objective.py](../g1/training/online_rl/objective.py) · [learner.py](../g1/training/online_rl/learner.py) · [g1/training/opd/objective.py](../g1/training/opd/objective.py) · [g1/training/qad/qad_trainer.py](../g1/training/qad/qad_trainer.py) · [g1/training/qad/edge_export.py](../g1/training/qad/edge_export.py) · [dp_router_stage6.py](../scripts/eval/stage5_eval328/dp_router_stage6.py)
- **Arc 2 `Qwen4-35B-A3B` Receipts (Stages 7A–9A):**
  - Stage 7A Baseline & Roofline: [qwen4-eval64-summary.json](../output/qwen4-moe-eval64/live-20261206/qwen4-eval64-summary.json) · [roofline-report.md](../output/qwen4-moe-eval64/r4-r5-20261206/roofline-report.md) · [scripts/eval/qwen4_moe/](../scripts/eval/qwen4_moe/)
  - Stage 8 Mixed-Precision `4-Bit W4A16` QAD & Live `eval64`: [Stage 8 Live `eval64` Report](../output/qwen4-moe-eval64/stage8-w4a16-3arm-showdown/eval-suite-report.md) · [Arm 1 PTQ summary](../output/qwen4-moe-qad/stage8_sft_ep025_ptq_g64/qad-summary.json) · [Arm 2 Static QAD summary](../output/qwen4-moe-qad/stage8_sft_ep025_static_qad_g64/qad-summary.json) · [Arm 3 On-Policy QAD summary](../output/qwen4-moe-qad/stage8_sft_ep025_onpolicy_qad_g64/qad-summary.json) · [128-turn held-out comparison](../output/qwen4-moe-qad/stage8-heldout-128-audit/stage8-heldout-128-comparison.json)
  - Stage 9A Official `OSWorld-328` (`984` episodes): [Stage 9A `OSWorld-328` Report](../output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md) · [Stage 9A `OSWorld-328` Summary](../output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-summary.json) · [On-Policy QAD Edge Bundle](../output/qwen4-moe-qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/edge_deployment_report.json)
  - Stage 9B Edge Optimization & Single-GPU Bench: [w4a16_1x32gb_mtp3.json](../output/qwen4-moe-stage9b-edge/w4a16_1x32gb_mtp3.json) · [w4a16_1x32gb_mtp0.json](../output/qwen4-moe-stage9b-edge/w4a16_1x32gb_mtp0.json) · [bf16_1x80gb_mtp3.json](../output/qwen4-moe-stage9b-edge/bf16_1x80gb_mtp3.json) · [mlx_edge_release_report.json](../output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json)
  - Stage 10 Extreme 2-Bit (`W2A16`) Report & Receipts: [G1_STAGE10_W2A16_REPORT.md](G1_STAGE10_W2A16_REPORT.md) · [stage10-osworld328-comparison.json](../output/qwen4-moe-stage10-w2a16/stage10-osworld328-comparison.json) · [Stage 10 `OSWorld-328` Report](../output/qwen4-moe-eval328/stage10-w2a16-official/eval-suite-report.md) · [quant_manifest.json](../output/qwen4-moe-stage10-w2a16/quant_manifest.json) · [stage10b_kernel_and_ple_audit.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/stage10b_kernel_and_ple_audit.json) · [w2a16_1x24gb_mtp0.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/w2a16_1x24gb_mtp0.json) · [w2a16_1x32gb_mtp3.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/w2a16_1x32gb_mtp3.json)
