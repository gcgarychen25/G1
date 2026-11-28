# G1 — Multi-Stage S-LoRA & Online RL Post-Training for Multimodal Computer-Use Agents

**G1** is an end-to-end multimodal post-training system for desktop GUI computer-use agents built on **`Qwen/Qwen3.5-4B`** (hybrid 3:1 Gated DeltaNet + Full Attention VLM) and evaluated on **`Lite.OSWorld`** using **unmerged multi-adapter S-LoRA serving (`vLLM 0.34.0 --enable-lora`)**.

> **Single Source of Truth:** See [docs/G1_MASTER_PLAN.md](docs/G1_MASTER_PLAN.md) for the active 4-stage roadmap, locked invariants, systems ledger, and budget tracker. Historical specs and early pilots are preserved in [docs/archive/](docs/archive/README.md).

---

## Headline Result — Stage 1 Generalist S-LoRA (`eval64`, `highr.i1`)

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
    s1["Stage 1 (DONE — 43.8%)<br/>Generalist LoRA SFT<br/>5K GPT-5.5 + &lt;think&gt;"]
    s2["Stage 2 (NEXT)<br/>Domain S-LoRA Specialists<br/>LibreOffice + multi_apps<br/>+ Matched Control"]
    s3["Stage 3 (PLANNED)<br/>Online Multimodal GRPO<br/>Verifiable OSWorld RL<br/>0s LoRA Hot-Swap"]
    s4["Stage 4 (PLANNED)<br/>Full eval328 Verification<br/>& Release"]

    s0 --> s1 --> s2 --> s3 --> s4
```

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
│   └── cua-lite-step1-eval64/                      # Matched 64-task public full-FT reference evaluation
└── tests/                                          # Unit & integration tests (pytest)
```
