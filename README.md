<div align="center">

# G1 — Multimodal GUI Agents from S-LoRA to 4-Bit &amp; 2-Bit MoE Edge

*End-to-end post-training, online RL, 4-bit &amp; extreme 2-bit On-Policy QAD, and `1×24 GiB` / `1×32 GiB` / Apple Silicon edge deployment on official **OSWorld-328** (`1920×1080`)*

[![OSWorld-328](https://img.shields.io/badge/OSWorld--328-48.2%25%20BF16%20%C2%B7%2047.9%25%204b%20%C2%B7%2041.5%25%202b-4F46E5?style=flat-square)](#scoreboard)
[![4-Bit Retention](https://img.shields.io/badge/4--Bit%20Retention-99.37%25%20(p%3D1.00)-059669?style=flat-square)](#quantization--edge-systems)
[![2-Bit Edge](https://img.shields.io/badge/Extreme%202--Bit-86.08%25%20%C2%B7%201%C3%9724GB%20PASS-7C3AED?style=flat-square)](#quantization--edge-systems)
[![Peak Throughput](https://img.shields.io/badge/Single--GPU%20Peak-395.2%20tok%2Fs%20(B%3D8)-EA580C?style=flat-square)](#quantization--edge-systems)

[![Stages](https://img.shields.io/badge/Stages%200--10-Complete-0284C7?style=flat-square)](#overview)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-5%20Public%20Models-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](#pretrained-weights-hugging-face)
[![MLX Parity](https://img.shields.io/badge/MLX%20Parity-0--ULP%20Exact-0D9488?style=flat-square)](#quantization--edge-systems)
[![Stack](https://img.shields.io/badge/Stack-PyTorch%20%C2%B7%20FSDP2%20%C2%B7%20vLLM%20%C2%B7%20Humming%20%C2%B7%20MLX-1E293B?style=flat-square)](#quick-start)

[Overview](#overview) &middot; [Weights](#pretrained-weights-hugging-face) &middot; [Training Process](#training-process--4b--35b-evolution) &middot; [Scoreboard](#scoreboard) &middot; [Quantization &amp; Edge](#quantization--edge-systems) &middot; [Key Findings](#key-findings) &middot; [Quick Start](#quick-start) &middot; [Docs](#documentation)

<br/>

<img src="docs/figures/g1_hero_overview.png" width="100%" alt="G1 Two-Arc Architecture and Mixed-Precision 4-Bit & 2-Bit Overview" />

</div>

---

## Overview

**G1** builds single-GPU deployable, high-resolution (`1920×1080`) multimodal desktop GUI agents across two complete, verified research arcs (**Stages 0–10**) on official uncontaminated **`Lite.OSWorld` (`OSWorld-328`)**:

- **Arc 1 (`Stages 0–6`, Dense `Qwen3.5-4B`):** Established a full LoRA post-training recipe (`2.05%` trainable params, frozen ViT): 5K GPT-5.5 reasoning SFT → proved offline SFT saturation → single-domain `1/L` GRPO + `dead0` bridge/reweighted RL → disproved single-LoRA consolidation (`MOPD` negative gradient cosine) → **3-Expert Multi-Tenant S-LoRA** (**`42.89%` avg@3 / `44.82%` peak** across `2,952` rollouts, within `1.9pp` of `100%`-param Full-FT `44.8%` at `3.43×` lower weight VRAM).
- **Arc 2 (`Stages 7–10`, Sparse 256-Expert MoE `Qwen4-35B-A3B`):** Transferred the recipe to a sparse MoE with **`~3B` active params** (lighter compute per token than 4B dense, traded for a `114 GB` BF16 memory wall) on `4× A100-80GB` (`FSDP2 + 41 GB PLE mmap`) → locked early-stopped `ep0.25` BF16 Champion (**`48.17%`**) + stabilized MoE RL via `CISPO + Score Centering` → closed the memory wall with mixed-precision **`4-Bit W4A16` On-Policy QAD** (**`47.87%` = `99.37%` retention**, `3.00×` compression, `134.0 tok/s` on `1×32 GiB`, `0-ULP` MLX) and extreme **`2-Bit W2A16` Hadamard + Lloyd-Max On-Policy QAD** (**`41.46%` = `86.08%` retention**, `17.07 GiB` GPU, unlocking **`1×24 GiB`** and **`395.2 tok/s`** at `B=8`).

---

## Pretrained Weights (Hugging Face)

All flagship Arc 1 and Arc 2 weights are publicly released on Hugging Face Hub (`gc558`):

| Model Checkpoint | Base &amp; Format | Size (GPU / Repo) | Target Runtime | Official `OSWorld-328` |
| :--- | :--- | :---: | :--- | :---: |
| **[`Qwen4-35B-A3B-G1-OPD-QAD-W4A16-vLLM`](https://huggingface.co/gc558/Qwen4-35B-A3B-G1-OPD-QAD-W4A16-vLLM)** *(4-Bit Champion)* | `Qwen4-35B-A3B` &middot; Mixed `W4A16` (`g=64`) + BF16 PLE | `24.6 GiB` GPU / `66.6 GB` | vLLM Marlin (`1×32 GiB`, `134 tok/s`) | **`47.87%`** (`99.37%` BF16) |
| **[`Qwen4-35B-A3B-G1-OPD-QAD-W4A16-MLX`](https://huggingface.co/gc558/Qwen4-35B-A3B-G1-OPD-QAD-W4A16-MLX)** *(Apple Silicon)* | `Qwen4-35B-A3B` &middot; `0-ULP` 4-Bit + Packed 4-Bit PLE | `35.3 GiB` total (`3.00×`) | Apple Silicon MLX (`48 GB+` Mac) | `0.0` FP32 parity vs vLLM |
| **[`Qwen4-35B-A3B-G1-OPD-QAD-W2A16-Humming`](https://huggingface.co/gc558/Qwen4-35B-A3B-G1-OPD-QAD-W2A16-Humming)** *(Extreme 2-Bit)* | `Qwen4-35B-A3B` &middot; `W2A16` (`g=64, had=64`) + BF16 PLE | **`17.1 GiB` GPU** / `59.3 GB` | vLLM Humming (`1×24 GiB`, `B=8 395 tok/s`) | **`41.46%`** (`86.08%` BF16) |
| **[`Qwen4-35B-A3B-G1-SFT-ep025-LoRA`](https://huggingface.co/gc558/Qwen4-35B-A3B-G1-SFT-ep025-LoRA)** *(BF16 Champion Adapter)* | `Qwen4-35B-A3B` &middot; `all_linear_moe r=16` (`1.64%`) | `3.5 GB` adapter | PEFT / vLLM 3D LoRA (`merge_lora.py`) | **`48.17%`** (`158/328`) |
| **[`Qwen3.5-4B-G1-Flagship-S-LoRA`](https://huggingface.co/gc558/Qwen3.5-4B-G1-Flagship-S-LoRA)** *(Arc 1 4-Adapter Pack)* | `Qwen3.5-4B` &middot; 4× `safe8 r=64` (`ep2`, `lo_rl`, `mopd`, `router10`) | `1.4 GB` (`364 MiB` each) | vLLM Multi-LoRA (`1×40 GiB`, 48 seqs) | **`42.89%`** avg@3 (`44.82%` pk) |

---

## Training Process &amp; 4B → 35B Evolution

G1 followed an empirical, hypothesis-driven loop: **diagnose failure mode → isolate causal mechanism → pivot architecture or objective**.

```mermaid
flowchart LR
    subgraph A1["Act 1 · Dense Qwen3.5-4B (Build Recipe, 2.05% LoRA)"]
        direction TB
        S1["Stage 1: 5K GPT-5.5 Reasoning SFT<br/>eval64: 29.7% → 43.8% (OSWorld: 41.2%)"]
        S2["Stage 2: Extra Domain SFT<br/>Val CE Loss ↓, Live 43.8% → 35.9%<br/>(SFT Saturation → Pivot to Online RL)"]
        S3["Stage 3–5A: Single-Domain 1/L GRPO + Dead-0 Fix<br/>Impress +14.9pp (p=0.039), eval64 48.4%<br/>176 Bridge Tasks + (1-p) Balanced RL (4 dead0 cracked)"]
        S4["Stage 5B → 6: Single-LoRA MOPD Disproved<br/>9/12 Negative Grad Cosines → 3-Expert S-LoRA<br/>OSWorld-328: 42.89% avg@3 (44.82% pk)"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph A2["Act 2 · Sparse Qwen4-35B-A3B MoE (3B Active vs. 4B Dense)"]
        direction TB
        M1["Stage 7A–7B: Roofline &amp; MoE Infra<br/>FP8 Overthinking Paradox (1.66× slower live)<br/>FSDP2 + 41GB PLE mmap (44.5 GiB/GPU)<br/>Exact prompt_token_ids (drift 0.496 → 0.066)"]
        M2["Stage 7C: Early-Stop SFT vs. MoE RL<br/>Trained to 1.44 ep; ep0.25 peaked at 54.7% (48.2% 328)<br/>Later epochs shrank entropy -22% (0.332 → 0.260)<br/>CISPO+ScoreCentering cut KL 2.2× / grad 15.7×<br/>(13-step budget hit 50.0% → locked SFT ep0.25)"]
        M1 --> M2
    end

    subgraph A3["Act 3 · Close Memory Wall (On-Policy QAD)"]
        direction TB
        Q1["Stage 8–9A: 4-Bit W4A16 Mixed-Precision QAD<br/>PTQ -7.8pp (2.5× loops) · Static QAD 94.3% FAIL<br/>Group-Aligned 3D QA-LoRA + Fake-Quant STE<br/>On-Policy 0.7 RKL + 0.3 JSD → 47.87% (99.37%)"]
        Q2["Stage 9B &amp; 10: Single-GPU &amp; Extreme 2-Bit<br/>4-Bit: 1×32 GiB 134 tok/s · 0-ULP MLX 35.3 GiB<br/>2-Bit Hadamard+Lloyd-Max QAD → 41.46% (86.08%)<br/>Unlocks 1×24 GiB &amp; B=8 395.2 tok/s (+43.5%)"]
        Q1 --> Q2
    end

    A1 -->|"Transfer recipe to 256-Expert MoE"| A2 -->|"Merge SFT ep0.25 → Single BF16 Champion"| A3
```

### How the Same Recipe Behaved Differently: Dense `4B` vs. Sparse `35B-A3B`

| Training Dimension | `Qwen3.5-4B` (Dense Hybrid, `2.05%` LoRA) | `Qwen4-35B-A3B` (256-Expert MoE, `1.64%` 3D LoRA) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **SFT Sweet Spot &amp; Saturation** | Improved through `2.0 ep` (`eval64 29.7% → 43.8%`), then saturated on extra domain SFT (`35.9%`, CE loss ↓ while premature `Done.` ↑) | Trained to `1.44 ep` (`226` steps); **`ep0.25` (`39` steps) peaked at `54.7%` (`48.2%` on `328`)**, while `ep0.50/1.00` shrank policy entropy `-22%` and dropped to `48.4%–50.0%` | Stronger pretrained MoE backbones only need ultra-short SFT for schema alignment; longer SFT narrows exploration entropy |
| **Online RL Dynamics** | Single-domain Office `1/L` GRPO (`G=8`, 56 steps) beat SFT on target/transfer domains (Impress `+14.9pp`, `p=0.039`; OS `+8.8pp`; `eval64 48.4%`), though untrained-domain regressions kept 10-domain `328` avg lift to `+0.61pp` (`41.8%`) | 256-expert router flips amplified train-infer mismatch; **`CISPO + Score Centering`** cut KL `2.2×` &amp; max grad `15.7×` vs `GSPO`, stabilizing `42.2% → 50.0%` (`0` parse err), though a 13-step `G=4` 10-domain budget did not surpass `SFT ep0.25` | MoE RL requires engine-parity + `CISPO/Score Centering` stability first, and far larger step budgets (`G=8`, domain-decoupled) to beat a high-entropy SFT peak |
| **Multi-Domain Consolidation** | Static QR-SVD merge &amp; single-LoRA 3-teacher `MOPD` (`eval64 40.6%`) hit negative cross-teacher gradient cosines (`9/12` waves, `-0.18`) → solved via **3-Expert S-LoRA** (`42.89%` avg@3, `+1.73pp` over SFT) | Native 256-expert Top-8 routing provides sufficient cross-domain capacity → **single merged BF16 champion (`48.17%`)**, no external S-LoRA router needed | Capacity-limited dense models need external S-LoRA routing; sparse MoE shifts the core bottleneck from capacity to VRAM |
| **Local Single-GPU Deployment** | 4 adapters + 48 concurrent sessions on `1×40 GiB` (`3.43×` weight VRAM savings, `+3.2%–18.5%` matched-`B` TPOT, `-30.9%` warm-ViT TTFT) | **Mixed-Precision On-Policy QAD** (routed experts low-bit, 1,258 sensitive layers BF16, zero-error folded export): **4-Bit `47.87%` (`99.37%`)** on `1×32 GiB`; **2-Bit `41.46%` (`86.08%`)** on `1×24 GiB` | Low-bit quantization induces multi-turn exposure bias (`<think>` loops); only **on-policy student rollouts** (`0.7 RKL + 0.3 JSD`) cure it at full `OSWorld-328` scale |

---

## Scoreboard

Same-engine **`vLLM`** live `1920×1080` (`highr.i1`, `T=0.0`, `100%` parse-valid) across **`1,312` Arc 2 episodes (`19,518` turns)** and **`2,952` Arc 1 episodes (`55,213` turns)**:

| Model &amp; Precision | GPU / Whole Footprint (`bpp`) | `OSWorld-328` `pass@1` | BF16 Retention | `<think>` Loops | Single-GPU Edge (`TP=1`, `MTP k=3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Arc 1 Ref — `Qwen3.5-4B` Base (`BF16`)* | `~8.6 GB` (`16.0`) | `27.74%` | — | — | Fits `1×16 GiB` |
| *Arc 1 Stage 1–3 — Single LoRA (`364 MiB`)* | `8.96 GiB` | `41.77%` *(n=3)* | — | — | Fits `1×16 GiB` |
| **Arc 1 Champion — 3-Expert S-LoRA (`4` adapters)** | **`10.02 GiB` (`3.43×`)** | **`42.89%` (`44.82%` pk)** | — | — | `98.58%` Turn-0 dispatch &middot; `−30.9%` TTFT |
| **Arc 2 Stage 7 — `Qwen4-35B-A3B` BF16 Champion** | `67.69` / `105.84 GiB` (`16.0`) | **`48.17%` (`158/328`)** | `100.00%` *(ref)* | `0.19%` | OOM `<80G` (`76.4 GiB`, `121.3` / `230.3 tok/s`) |
| Arc 2 Stage 8 — 4-Bit Static QAD (`W4A16`) | `24.58` / `35.31 GiB` (`5.34`) | `45.43%` (`149/328`) | `94.31%` (`p=0.27`) | `0.17%` | Fits `1×32 GiB` (`1×24G` `BOOT_FAILED`) |
| **Arc 2 Champion — 4-Bit On-Policy QAD (`Marlin`)** | **`24.58` / `35.31 GiB` (`3.00×`)** | **`47.87%` (`157/328`)** | **`99.37%` (`p=1.00`)** | **`0.13%`** | **`1×32G PASS` (`32.1 GiB`, `134.0` / `275.5 tok/s`)** |
| **Arc 2 Stage 10 — Extreme 2-Bit QAD (`Humming`)** | **`17.07` / `23.03 GiB` (`4.60×`)** | **`41.46%` (`136/328`)** | **`86.08%` (`p=0.007`)** | **`0.14%`** | **`1×24G PASS` (`24.1G`) · `1×32G` `395.2 tok/s` (`B=8`)** |

<div align="center">
<img src="docs/figures/g1_osworld328_scoreboard.png" width="100%" alt="OSWorld-328 Progression and 10-Domain Profile across BF16, 4-Bit, and 2-Bit" />
<sub>Full receipts: <a href="output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md">Stage 9A 3-Arm Report</a> &middot; <a href="docs/G1_STAGE10_W2A16_REPORT.md">Stage 10 Extreme 2-Bit Report</a> &middot; <a href="output/stage6-eval328/concurrent-3arm-20261205/README.md">Stage 6 S-LoRA Report</a></sub>
</div>

---

## Quantization &amp; Edge Systems

<div align="center">
<img src="docs/figures/g1_qad_and_edge_systems.png" width="100%" alt="4-Bit and 2-Bit On-Policy QAD Scaling, 4.60x Compression, and Single-GPU Throughput" />
<sub>Verified artifacts: <a href="output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json">MLX 0-ULP Parity (4-Bit)</a> &middot; <a href="output/qwen4-moe-stage10-w2a16/stage10-osworld328-comparison.json">Stage 10 Paired McNemar</a> &middot; <a href="output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/stage10b_kernel_and_ple_audit.json">SM80 Kernel &amp; 2-Bit PLE Audit</a></sub>
</div>

---

## Key Findings

1. **On-Policy QAD cures quantization reasoning-loop collapse at both 4-bit and 2-bit:** Naive 4-bit PTQ spikes held-out `<think>` loop collapse `2.5×` (`3.91%`), and 2-bit PTQ spikes `3.0×` (`4.69%`). Distilling frozen BF16 teacher Top-64 logits directly on **student-generated on-policy rollouts** (`0.7 RKL + 0.3 JSD`) slashes live `OSWorld-328` loop collapse to **`0.13%`** (4-bit) and **`0.14%`** (2-bit) — lower than BF16 (`0.19%`) — recovering **`99.37%` BF16 capability at 4-bit (`47.87%`, `p=1.00`)** and **`86.08%` at extreme 2-bit (`41.46%`)**.
2. **Hadamard + Lloyd-Max `W2A16` unlocks `1×24 GiB` GPUs and `+43.5%` server throughput:** Rotating all `30,720` routed MoE experts with `B=64` Walsh-Hadamard (exact `0-ULP` match to Humming's SM80 CUDA `process_input`) + 10-iter Alternating Lloyd-Max with continuous BF16 `zero_point` boosts Layer-0 2-bit SQNR **`6.27 → 9.82 dB` (`+3.55 dB`)**, shrinks GPU weights **`3.97×`** to **`17.07 GiB`** (`2.50 bpp` routed, `3.48 bpp` whole w/ 2-bit PLE), boots cleanly inside **`1×24 GiB`** (`22.46 / 24.08 GiB` `MTP=0`; `22.74 / 24.36 GiB` `MTP=3`), and hits **`395.2 tok/s` at `B=8`** (`+43.5%` vs 4-bit Marlin, `+71.6%` vs BF16).
3. **Roofline forensics pinpoint the `B=1` speed floor:** At `B=1`, the BF16-preserved text backbone (`7.42 GB/tok`) accounts for **`95.9%`** of decode HBM traffic (`315 MB/tok` for top-8 2-bit experts), and standalone `process_input(had=64)` adds `45–48 µs` (`44.8%` of single-expert GEMM latency; `96.6%` SM util vs `31.9%` HBM util). Fusing Hadamard into RMSNorm/SiLU and quantizing the text backbone to FP8/W4A16 is the direct path to `180–210+ tok/s` single-stream and `<14 GiB` GPU footprint.
4. **Locked Mixed-Precision `W4A16` + 4-bit PLE gives `0-ULP` Apple Silicon MLX parity:** Preserving all `1,258` sensitive tensors (`8.26 GB`) in BF16 while quantizing routed experts + `128` Layer-2 PLE shards (`41.0 → 11.5 GB`, `20.95 dB` SQNR) delivers **`35.31 GiB` (`3.00×`)** self-contained storage, **`134.0 tok/s` (`0.73s/turn`)** on `1×32 GiB`, and **`0.0` FP32 max error** vs vLLM.
5. **Multi-tenant S-LoRA matches Full-FT at `3.43×` less VRAM (Arc 1):** Co-serving `4 × 364 MiB` `safe8` LoRAs over 1 frozen `Qwen3.5-4B` base (`10.02 GiB`) reaches **`42.89%` avg@3 / `44.82%` peak**, **`98.58%`** Turn-0 routing accuracy, and **`−30.9%`** shared-ViT Turn-0 TTFT.

---

## Quick Start

<details>
<summary><b>4-Bit &amp; Extreme 2-Bit Edge Serving, MLX Export &amp; Training Entrypoints</b></summary>

```bash
# 1. Stage 10 Extreme 2-Bit (W2A16) Hadamard+Lloyd-Max On-Policy QAD (4x A100-80GB FSDP2)
torchrun --standalone --nproc_per_node=4 -m g1.training.qad.w2a16_humming \
  --mode train_qad \
  --model-path /path/to/Qwen4-35B-A3B-BF16-Champion \
  --trajectories-jsonl /path/to/onpolicy_rollouts.jsonl \
  --images-dir /path/to/images \
  --export-dir /path/to/export_w2a16_humming_g64_h64 \
  --out-summary output/qad-w2a16-summary.json \
  --group-size 64 --hadamard-block-size 64 --distill-loss hybrid_rkl_jsd --rkl-weight 0.7

# 2. Single-GPU (1×24 GiB / 1×32 GiB) W2A16 or W4A16 benchmark on real 1920×1080 OSWorld states
PYTHONPATH=scripts/eval/qwen4_moe/vllm_patch:. python3 scripts/eval/qwen4_moe/stage9b_single_gpu_bench.py \
  --profile-name w2a16_1x24gb_mtp0 \
  --model-path /path/to/export_w2a16_humming_g64_h64 \
  --source-jsonl /path/to/stage8_heldout_128.jsonl --images-dir /path/to/heldout_128_images \
  --out-json output/w2a16_1x24gb_mtp0.json \
  --tp 1 --mtp-tokens 0 --gpu-memory-utilization 0.30 --max-model-len 8192 --max-num-seqs 8 --batch-sizes 1,4,8

# 3. Bit-exact 0-ULP Apple Silicon MLX 4-bit + Packed 4-bit PLE edge release export
python3 scripts/eval/qwen4_moe/stage9b_export_mlx_4bit_edge.py \
  --src-export-dir /path/to/Qwen4-35B-A3B-OPD-QAD-W4A16 \
  --out-dir /path/to/Qwen4-35B-A3B-G1-OPD-QAD-W4A16-MLX \
  --report-json output/mlx_edge_release_report.json --group-size 64

# 4. Run unit & contract test suite (incl. 7/7 Stage 10 W2A16 Humming tests)
pytest tests/
```

</details>

<details>
<summary><b>Arc 1 Deep Dive — Stage 1–6 Progression &amp; Multi-Tenant S-LoRA Telemetry Figures</b></summary>

<br/>

| Capability Progression (`eval64` → `eval328`) | Multi-Tenant S-LoRA Systems Telemetry |
| :---: | :---: |
| <img src="reports/stage6_flagship_paper/figures/fig1_capability_progression.png" width="100%" alt="Arc 1 Capability Progression" /> | <img src="reports/stage6_flagship_paper/figures/fig3_slora_systems_telemetry.png" width="100%" alt="Arc 1 S-LoRA Systems Telemetry" /> |

See the full Arc 1 manuscript in [reports/stage6_flagship_paper/G1_PAPER_DRAFT.md](reports/stage6_flagship_paper/G1_PAPER_DRAFT.md) and Stage 1 `eval64` breakdown in [output/stage1-generalist/eval64-20261128/README.md](output/stage1-generalist/eval64-20261128/README.md).

</details>

<details>
<summary><b>Repository Map (Stages 0–10 Complete)</b></summary>

```text
G1/
├── docs/
│   ├── G1_MASTER_PLAN.md                 # Single source of truth (Stages 0–10 roadmap, invariants & ledgers)
│   ├── G1_STAGE10_W2A16_REPORT.md        # Stage 10 Extreme 2-Bit Hadamard QAD, OSWorld-328 & kernel audit
│   ├── G1_RUN_LOG.md                     # Chronological experiment & systems log
│   └── figures/                          # High-DPI publication figures for README & reports
├── g1/
│   ├── training/qad/                     # Mixed-precision 4-Bit (qad_trainer.py) & 2-Bit Humming (w2a16_humming.py)
│   ├── training/                         # FSDP2 MoE SFT, GSPO/CISPO RL, LoRA SFT/OPD
│   ├── data/                             # Trajectory export, manifest validation, deduplication
│   ├── runtime/                          # Serving clients, S-LoRA router, rollout records
│   └── evaluation/                       # Paired McNemar metrics & protocol checks
├── scripts/
│   ├── eval/qwen4_moe/                   # Stages 7–10 serving, vllm_patch, OSWorld-328, 1×24/32GB bench & kernel audit
│   ├── eval/stage1_slora/ … stage5_*/    # Arc 1 DP=4 S-LoRA serving, online GRPO, MOPD & eval328 harnesses
│   └── nersc/                            # Multi-node Slurm launchers & hardware roofline scripts
├── output/
│   ├── qwen4-moe-eval328/stage9a-3arm-official/   # Official Stage 9A 3-arm OSWorld-328 scoreboard & JSON
│   ├── qwen4-moe-eval328/stage10-w2a16-official/  # Official Stage 10 2-Bit OSWorld-328 report & JSON
│   ├── qwen4-moe-stage9b-edge/                    # Stage 9B single-GPU vLLM & MLX 0-ULP parity reports
│   ├── qwen4-moe-stage10-w2a16/                   # Stage 10 QAD summaries, 1×24/32GB bench & SM80 roofline audit
│   └── stage6-eval328/concurrent-3arm-20261205/   # Arc 1 2,952-rollout multi-tenant S-LoRA results
├── reports/stage6_flagship_paper/        # Arc 1 technical paper draft & vector figures
└── tests/                                # Unit & contract tests (pytest, incl. test_w2a16_humming.py)
```

</details>

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/G1_MASTER_PLAN.md](docs/G1_MASTER_PLAN.md) | Complete Stage 0–10 research arc, locked invariants, systems ledger & verified results |
| [docs/G1_STAGE10_W2A16_REPORT.md](docs/G1_STAGE10_W2A16_REPORT.md) | Stage 10 Extreme 2-Bit (`W2A16`) Hadamard QAD, `OSWorld-328`, `1×24 GiB` & SM80 kernel audit |
| [output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md](output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md) | Stage 9A official `OSWorld-328` 3-arm comparison (BF16 vs Static QAD vs On-Policy QAD) |
| [output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json](output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json) | Stage 9B bit-exact `0-ULP` MLX 4-bit parity, 4-bit PLE SQNR & `35.31 GiB` footprint audit |
| [output/stage6-eval328/concurrent-3arm-20261205/README.md](output/stage6-eval328/concurrent-3arm-20261205/README.md) | Arc 1 `2,952`-rollout concurrent multi-tenant S-LoRA evaluation & telemetry |
| [docs/G1_RUN_LOG.md](docs/G1_RUN_LOG.md) | Chronological experiment ledger across Arc 1 & Arc 2 |
