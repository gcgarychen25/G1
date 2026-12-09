# G1 — Multimodal Post-Training, Sparse MoE RL & 4-Bit On-Policy QAD for Desktop GUI Agents

**G1** is an end-to-end multimodal post-training, quantization, and edge deployment system for desktop GUI computer-use agents evaluated on official uncontaminated **`Lite.OSWorld` (`OSWorld-328`)**, spanning two complete research arcs:
- **Arc 1 (`Stages 0–6`, Dense `Qwen/Qwen3.5-4B`):** Multi-stage LoRA SFT → Online RL → 3-Teacher MOPD → Concurrent Multi-Tenant S-LoRA (`3,000` rollouts, **`42.89%` avg@3 / `44.82%` peak** on `OSWorld-328`).
- **Arc 2 (`Stages 7–9B`, Sparse 256-Expert MoE `Qwen/Qwen4-35B-A3B`):** Unified `FSDP2 + 41 GB PLE` offload post-training → Mixed-Precision `4-Bit W4A16` On-Policy Quantization-Aware Distillation (`OPD-QAD`) → Single-GPU `32 GiB` serving (`133.96 tok/s`, `0.73s`/turn) & bit-exact `35.31 GiB` (`3.00×`) Apple Silicon MLX 4-bit edge release (**`48.17%` BF16 / `47.87%` 4-Bit On-Policy QAD = `99.38%` BF16 retention** on `OSWorld-328`).

> **Single Source of Truth:** See [docs/G1_MASTER_PLAN.md](docs/G1_MASTER_PLAN.md) for the complete Stage 0–9B research arc, locked invariants, systems ledger, and verified results; [output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md](output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md) for the Arc 2 `OSWorld-328` 3-arm scoreboard; and [output/stage6-eval328/concurrent-3arm-20261205/README.md](output/stage6-eval328/concurrent-3arm-20261205/README.md) for the Arc 1 `3,000`-rollout S-LoRA report.

---

## Flagship Result — Arc 2 (`Stages 7–9B`): `Qwen4-35B-A3B` Sparse MoE + 4-Bit On-Policy QAD on Official `OSWorld-328`

Evaluated under identical same-engine `vLLM` (`DP=2×TP=2 + MTP k=3`, `highr.i1`, `T=0.0`, `984` live episodes, `14,454` multimodal turns, `100.0%` parse-valid):

| Model / Precision | Footprint (GPU + PLE RAM) | `OSWorld-328` `pass@1` | Retention vs BF16 | `<think>` Loops | Single-GPU `1×32 GiB` (`B=1`, `MTP k=3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Arc 1 Ref: `Qwen3.5-4B` Base (`BF16`)* | *`~8 GB`* | *`27.74%`* | — | — | — |
| *Arc 1 Stage 6 Champion: 3-Expert S-LoRA (`3×328`)* | *`10.02 GiB` (4 adapters)* | *`42.89%` (`44.82%` peak)* | — | — | — |
| **Stage 7 BF16 Champion (`Qwen4-35B-A3B SFT ep0.25`)** | `72.69 GB` + `40.96 GB` | **`48.17%` (`158/328`)** | `100.00%` (ref) | `0.19%` | OOM (`76.42 GiB` on `1×80 GiB`, `121.25 tok/s`) |
| **Stage 8 Static Off-Policy QAD (`JSD_0.5`, `W4A16 g=64`)** | `24.58 GiB` + `10.73 GiB` | **`45.43%` (`149/328`)** | `94.31%` (`p=0.27`) | `0.17%` | Fits `1×32 GiB` |
| **Stage 8–9B Champion: `4-Bit On-Policy QAD (OPD-QAD)`** | **`24.58 GiB` + `10.73 GiB` (`3.00×`)** | **`47.87%` (`157/328`)** | **`99.38%` (`p=1.0000`)** | **`0.13%`** | **`PASS` (`32.05 GiB`, `133.96 tok/s`, `0.73s`/turn!)** |

- **Mixed-Precision `W4A16` Architecture (`0` Sensitive-Layer Violations):** Quantizes ONLY the `256` routed MoE experts (`30,720` triplets) + `128` Layer-2 PLE table shards (`40.96 GB → 11.52 GB`, `20.95 dB` SQNR, `0.9960` cosine) to affine 4-bit (`group_size=64`), while strictly preserving all `1,258` sensitive tensors (Vision, MoE Router Gate, Gated DeltaNet, QSA Attention, Shared Expert, `lm_head`, MTP) in BF16.
- **Bit-Exact Apple Silicon `MLX 4-Bit` Edge Release:** Verified **`0.0` FP32 max dequantization error (`0-ULP`)** between vLLM `compressed-tensors` Marlin and MLX affine `(weight [uint32], scales, biases = -zeros * scales)` at **`37.91 GB` (`35.31 GiB`)** total on-disk footprint ([mlx_edge_release_report.json](output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json)).

---

## Flagship Result — Arc 1 (`Stage 6`): Concurrent Multi-Tenant S-LoRA on Official `eval328` (`3 × 3 × 328 = 2,952` Rollouts)

Co-serving **4 lightweight `safe8 r=64` LoRA adapters (`364 MiB` each)** over **1 shared frozen `Qwen/Qwen3.5-4B` base (`10.02 GiB` weights total vs. `34.40 GiB` for `4× 4B` = `3.43×` VRAM compression)** across `55,213` live `1920×1080` multimodal turns (`highr.i1 + <think>`, `T=0.0`, seeds `42, 43, 44`):

| System (`1` Frozen `Qwen3.5-4B` Base) | `eval328` `pass@1` (`n=3`) | `eval328` `MER` (`n=3`) | Peak Pass `pass@1` / `MER` | Key Systems / Capability Role |
| :--- | :---: | :---: | :---: | :--- |
| *Ref: `Qwen3.5-4B` Base + `<think>` (CUA-Lite)* | *`27.1%`* | *`28.50 ± 1.22%`* | — | Frozen base reference |
| *Ref: CUA-Lite `Qwen3.5-4B` Full-FT (`8.6 GiB`)* | *`44.8%`* | *`46.65 ± 0.11%`* | — | `100%` parameter full-FT ceiling |
| **Arm 1: Generalist LoRA SFT (`ep2`, `364 MiB`)** | `41.16 ± 1.33%` | `42.74 ± 1.35%` | `42.68%` / `44.24%` | `2.05%` trainable-param SFT baseline |
| **Arm 2: Single RL LoRA (`lo_rl_step_12`, `364 MiB`)** | **`41.77 ± 1.06%`** | **`43.44 ± 0.99%`** | `42.99%` / `44.58%` | Unrouted champion (`31/64 = 48.44%` on `eval64`; wins `3/3` seeds vs SFT) |
| **Arm 3: Live 3-Expert S-LoRA (`ep2 + lo_s12 + mopd_s8`)** | **`42.89 ± 1.99%`** | **`44.28 ± 1.64%`** | **`44.82%` / `46.09%`** | **`98.58%`** live Turn-0 dispatch (`1.12%` `p50` overhead, **`-30.9%`** Turn-0 `TTFT` via shared-ViT reuse, fits on `1× 40GB` A100) |

---

## Stage 1 Generalist S-LoRA (`eval64`, `highr.i1`)

Trained on `5,000` verifier-successful `GPT-5.5 + <think>` trajectories × 2 epochs (`314` optimizer steps, **`26.91` A100-hrs**) updating only **`2.05%` of parameters** (`95.16M / 4.63B`, `safe8` `r=64`, vision tower frozen) and served **unmerged** via `DP=4` **`vLLM 0.34.0 --enable-lora`** (`320` official Lite.OSWorld rollouts, `4,672 / 4,672` HTTP-200, `0` infra/CDP errors):

| Model / Arm (`n = 64` stratified official tasks) | Params Updated | Protocol | Full Solves | Valid | Paired vs. `ep2_think` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| Base `Qwen/Qwen3.5-4B` (`thinking=OFF`) | 0% | `highr.i1` (`1920×1080`) | `13 / 64` (`20.3%`) | `64/64` | **`+23.4 pts`** (`16W/1L`, `p=0.0003`) |
| Stage 1 S-LoRA Epoch 2 (`thinking=OFF`) | `2.05%` | `highr.i1` (`1920×1080`) | `18 / 64` (`28.1%`) | `64/64` | **`+15.6 pts`** (`13W/3L`, `p=0.0213`) |
| Base `Qwen/Qwen3.5-4B` (`thinking=ON`) | 0% | `highr.i1` (`1920×1080`) | `19 / 64` (`29.7%`) | `64/64` | **`+14.1 pts`** (`11W/2L`, `p=0.0225`) |
| CUA-Lite Public Full-FT `GPT-5.5` *(action-only)* | `100%` | `compact` (`1280×720`) | `21 / 64` (`32.8%`) | `63/64` | `+10.9 pts` (`12W/5L`) |
| CUA-Lite Public Full-FT `Qwen3.8-27B` *(action-only)* | `100%` | `compact` (`1280×720`) | `24 / 64` (`37.5%`) | `62/64` | `+6.2 pts` (`10W/6L`) |
| Stage 1 S-LoRA Epoch 1 (`checkpoint-157`, `thinking=ON`) | `2.05%` | `highr.i1` (`1920×1080`) | `26 / 64` (`40.6%`) | `63/64` | `+3.1 pts` (`6W/4L`) |
| **Stage 1 S-LoRA Epoch 2 (`p2/adapter`, `thinking=ON`)** | **`2.05%`** | **`highr.i1` (`1920×1080`)** | **`28 / 64 (43.8%)`** | **`64/64`** | **Champion (`0` parse failures)** |

- **Matches Full-Parameter FT at `48.7×` Fewer Trainable Params:** Outperforms 14 of 15 full-parameter FT cells in CUA-Lite's official campaign and lands within **`1.0 pt`** of their `#1` full-FT full-solve rate (`147/328 = 44.8%`, `46.65%` MER), with **`25.5×` smaller checkpoints** (`364 MiB` vs. `9.3 GiB`).
- Full breakdown, domain tables, bootstrap CIs, and task-level win/loss analysis: [output/stage1-generalist/eval64-20261128/README.md](output/stage1-generalist/eval64-20261128/README.md).

---

## Multi-Stage Post-Training Pipeline

```mermaid
flowchart LR
    s0["Stage 0 (DONE)<br/>vLLM S-LoRA Parity<br/>DDP + Kernel Tuning"]
    s1["Stage 1 (DONE — 43.8% eval64)<br/>Generalist LoRA SFT (ep2)<br/>5K GPT-5.5 + &lt;think&gt;"]
    s2["Stage 2 (DONE)<br/>Offline SFT Saturation Proved<br/>Step-0 Multimodal Router"]
    s3["Stages 3–4 (DONE — 48.4% eval64)<br/>Online LoRA GRPO + TIS<br/>Zero-Shot Persistence Transfer"]
    s5["Stage 5 (DONE — 59.1% Writer)<br/>(1-p) Calc Hybrid GRPO +<br/>Verifier-Gated 3-Teacher MOPD"]
    s6["Stage 6 (DONE — 3x3 eval328)<br/>Live 3-Expert S-LoRA (42.89% / 44.82% pk)<br/>3.43x VRAM Savings + -30.9% Turn-0 TTFT"]

    s0 --> s1 --> s2
    s1 --> s3 --> s5 --> s6
```

### Key Stage 2 Empirical Finding (The NLL-vs-Rollout Paradox)
- **Built & Verified Multi-Adapter Infrastructure:** 4-node (`384`-worker) disjoint export (`11m48s`, `0` GPU-hrs), supervised multimodal `router_lora` (**`93.57%`** strict family-disjoint Step-0 accuracy, `100%` Office recall), Dual-NLL LR probe locking `2e-5`, `DomainAnnealingTrajectorySampler` (`~15K tok/s`), and **`DP=2` `vLLM` serving** (`p50 = 2.67s`, halving eval GPU cost).
- **Scout Gate Proved Offline Positive-Only SFT Saturation:** Despite clean, selective teacher-forced NLL gains (`val_multiapp -0.00843`, `2.07×` stronger than `val_office`, zero NLL forgetting), live `eval64` on `specialist_multiapp` dropped `43.8% → 35.9%` (`-7.8 pts`, `2W/7L`), with trace forensics proving **`6/7 (86%)` of regressions died on premature `</think> Done.`** (`58% → 66%`). We therefore skipped extra offline SFT (`specialist_office` / control) and pivot directly from Champion `ep2` (`43.8%`) into **Stage 3 Online Multimodal LoRA GRPO** where authentic OSWorld verifiers directly penalize premature `Done.`.

### Systems Highlights
- **Unmerged Multi-LoRA Serving Parity:** Audited Punica LoRA kernels on `Qwen3.5-4B` hybrid DeltaNet+GQA layers in `vLLM 0.34.0 --enable-lora`, locking `safe8` (`152` modules, `<1e-2` PEFT logprob excess, `0.0 s` adapter switching).
- **High-Utilization Multimodal DDP Training:** Eliminated left-padding waste (`MBS=1 + grad_ckpt=True`) and fixed Accelerate `BatchSamplerShard` double-sharding via super-block length grouping (`TrajectoryLengthSampler`), achieving **`14,951 tok/s`**, **`96.4%` mean A100 util** (`370 W / 400 W` TDP), `<32 GiB` VRAM on 40 GB A100s, and seamless lossless Slurm chunk resume.
- **High-Throughput `DP=4` Evaluation Infrastructure:** Built a 4-GPU `vLLM 0.34.0` S-LoRA cluster behind an `asyncio` least-inflight router (**`1,169/1,169/1,169/1,168`** balance across 4,675 calls, **`2.31s` p50** at `1920×1080` — **`5.9×` faster** than 1-GPU SGLang) paired with hardened staggered-boot OSWorld workers (`0 / 576` infra/CDP errors).

---

## Repository Layout & Key Entry Points

```text
G1/
├── docs/
│   ├── G1_MASTER_PLAN.md                           # Single source of truth (roadmap, invariants, systems ledger)
│   ├── G1_RUN_LOG.md                               # Chronological experiment log
│   ├── plans/2026-11-27-stage1-slora-generalist-plan.md
│   └── archive/                                    # Superseded early specs, OPD plans & workstreams
├── g1/
│   ├── training/                                   # BF16 LoRA SFT runner, super-block sampler, acceptance, OPD, planned GRPO
│   ├── data/                                       # Native CUA-Lite export, manifest validation, deduplication
│   ├── runtime/                                    # Serving clients & rollout records
│   └── evaluation/                                 # Paired metrics & protocol verification
├── scripts/
│   ├── train_sft.py                                # Main LoRA SFT entrypoint
│   ├── nersc/                                      # Stage 0 parity/DDP benches, 5K parallel export, LR probe, chunked Slurm launchers
│   └── eval/stage1_slora/                          # DP=4 vLLM 0.34.0 --enable-lora server, least-inflight router, GCP eval64 harness
├── output/
│   ├── stage0-sft-prep/                            # Gate 0A multi-LoRA parity & Gate 0C DDP benchmark receipts
│   ├── stage1-generalist/                          # Full 314-step logs, 1s GPU telemetry, LR probe, eval64 5-arm report & traces
│   ├── stage2-specialists/                         # Disjoint export, router_lora (93.6%), Dual-NLL probe, multiapp scout + eval64
│   └── cua-lite-step1-eval64/                      # Matched 64-task public full-FT reference evaluation
└── tests/                                          # Unit & integration tests (pytest)
```
