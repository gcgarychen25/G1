<div align="center">

# G1 — Multimodal GUI Agents from S-LoRA to 4-Bit MoE Edge

*End-to-end post-training, online RL, 4-bit On-Policy QAD, and single-GPU / Apple Silicon edge deployment on official **OSWorld-328** (`1920×1080`)*

[![OSWorld-328](https://img.shields.io/badge/OSWorld--328-48.17%25%20BF16%20%C2%B7%2047.87%25%204--Bit-4F46E5?style=flat-square)](#scoreboard)
[![4-Bit Retention](https://img.shields.io/badge/4--Bit%20Retention-99.38%25%20(p%3D1.00)-059669?style=flat-square)](#4-bit-qad--edge-systems)
[![Compression](https://img.shields.io/badge/Compression-3.00%C3%97%20(35.31%20GiB)-0284C7?style=flat-square)](#4-bit-qad--edge-systems)
[![Single-GPU Edge](https://img.shields.io/badge/1%C3%9732GB%20Edge-133.96%20tok%2Fs%20(0.73s%2Fturn)-EA580C?style=flat-square)](#4-bit-qad--edge-systems)

[![Stages](https://img.shields.io/badge/Stages%200--9B-Complete-7C3AED?style=flat-square)](#overview)
[![MLX Parity](https://img.shields.io/badge/MLX%20Parity-0--ULP%20Exact-0D9488?style=flat-square)](#4-bit-qad--edge-systems)
[![Stack](https://img.shields.io/badge/Stack-PyTorch%20%C2%B7%20FSDP2%20%C2%B7%20vLLM%20%C2%B7%20MLX-1E293B?style=flat-square)](#quick-start)

[Overview](#overview) &middot; [Scoreboard](#scoreboard) &middot; [4-Bit QAD &amp; Edge](#4-bit-qad--edge-systems) &middot; [Key Findings](#key-findings) &middot; [Quick Start](#quick-start) &middot; [Docs](#documentation)

<br/>

<img src="docs/figures/g1_hero_overview.png" width="100%" alt="G1 Two-Arc Architecture and Mixed-Precision W4A16 Overview" />

</div>

---

## Overview

**G1** builds and evaluates high-resolution (`1920×1080`) multimodal desktop GUI agents across two complete, verified research arcs on official uncontaminated **`Lite.OSWorld` (`OSWorld-328`)**:

- **Arc 1 (`Stages 0–6`, Dense `Qwen3.5-4B`):** Multi-stage `safe8 r=64` LoRA SFT → online verifier-gated GRPO + TIS → 3-teacher MOPD → concurrent multi-tenant S-LoRA serving (**`42.89%` avg@3 / `44.82%` peak** across `2,952` rollouts at `3.43×` lower VRAM).
- **Arc 2 (`Stages 7–9B`, Sparse 256-Expert MoE `Qwen4-35B-A3B`):** Unified `FSDP2 + 41 GB PLE` offload post-training → mixed-precision `4-Bit W4A16` On-Policy Quantization-Aware Distillation (`OPD-QAD`) → **`47.87%` (`157/328`) = `99.38%` BF16 retention** at **`3.00×` smaller total footprint (`35.31 GiB`)**, **`133.96 tok/s`** on `1×32 GiB`, and **`0-ULP` Apple Silicon MLX** parity.

---

## Scoreboard

Same-engine **`vLLM`** live `1920×1080` (`highr.i1`, `T=0.0`, `100%` parse-valid) across **`984` Arc 2 episodes (`14,454` turns)** and **`2,952` Arc 1 episodes (`55,213` turns)**:

| Model &amp; Precision | Weights + PLE Footprint | `OSWorld-328` `pass@1` | BF16 Retention | `<think>` Loops | Single-GPU Edge (`1×32 GiB`, `MTP k=3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Arc 1 Ref — `Qwen3.5-4B` Base (`BF16`)* | `~8.6 GB` | `27.74%` | — | — | Fits `1×16 GiB` |
| *Arc 1 Stage 1–3 — Single LoRA (`364 MiB`)* | `8.96 GiB` | `41.77%` *(n=3)* | — | — | Fits `1×16 GiB` |
| **Arc 1 Champion — 3-Expert S-LoRA (`4` adapters)** | **`10.02 GiB` (`3.43×`)** | **`42.89%` (`44.82%` pk)** | — | — | `98.58%` Turn-0 dispatch &middot; `−30.9%` TTFT |
| **Arc 2 Stage 7 — `Qwen4-35B-A3B` BF16 Champion** | `72.69 GB` + `40.96 GB` | **`48.17%` (`158/328`)** | `100.00%` *(ref)* | `0.19%` | OOM (`76.42 GiB` on `1×80 GiB`, `121.3 tok/s`) |
| Arc 2 Stage 8 — Static Off-Policy QAD (`W4A16`) | `24.58 GiB` + `10.73 GiB` | `45.43%` (`149/328`) | `94.31%` (`p=0.27`) | `0.17%` | Fits `1×32 GiB` |
| **Arc 2 Champion — 4-Bit On-Policy QAD (`OPD-QAD`)** | **`24.58 GiB` + `10.73 GiB` (`3.00×`)** | **`47.87%` (`157/328`)** | **`99.38%` (`p=1.0000`)** | **`0.13%`** | **`PASS` (`32.05 GiB`, `133.96 tok/s`, `0.73s/turn`)** |

<div align="center">
<img src="docs/figures/g1_osworld328_scoreboard.png" width="100%" alt="OSWorld-328 Progression and 10-Domain Profile" />
<sub>Full receipts: <a href="output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md">Stage 9A 3-Arm OSWorld-328 Report</a> &middot; <a href="output/stage6-eval328/concurrent-3arm-20261205/README.md">Stage 6 Multi-Tenant S-LoRA Report (2,952 rollouts)</a></sub>
</div>

---

## 4-Bit QAD &amp; Edge Systems

<div align="center">
<img src="docs/figures/g1_qad_and_edge_systems.png" width="100%" alt="4-Bit On-Policy QAD Loop Collapse Cure, 3.00x Compression, and Single-GPU Edge Throughput" />
<sub>Verified artifacts: <a href="output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json">MLX 0-ULP Parity &amp; 4-Bit PLE Audit</a> &middot; <a href="output/qwen4-moe-stage9b-edge/w4a16_1x32gb_mtp3.json">1×32 GiB MTP=3 Bench</a> &middot; <a href="output/qwen4-moe-stage9b-edge/bf16_1x80gb_mtp3.json">1×80 GiB BF16 Ref</a></sub>
</div>

---

## Key Findings

1. **On-Policy QAD cures 4-bit reasoning loop collapse:** Naive 4-bit PTQ spikes held-out `<think>` loop collapse `2.5×` (`3.91%`, dropping to `85.7%` retention) and Static QAD misses the `95%` live gate (`45.43%`). Distilling teacher Top-64 logits directly on **student-generated on-policy rollouts** (`0.7 RKL + 0.3 JSD`, `LR=2e-5`) cures loops to **`0.13%`** (lowest of all arms) and recovers **`99.38%` of BF16 (`47.87%`, `McNemar p=1.0000`)**.
2. **Locked Mixed-Precision `W4A16` + 4-bit PLE unlocks single-GPU &amp; Apple Silicon edge:** Quantizing exclusively the `256` routed MoE experts (`30,720` triplets: `64.4 → 18.1 GB`) + `128` Layer-2 PLE shards (`41.0 → 11.5 GB`, `20.95 dB` SQNR, `0.9960` cosine) while preserving all `1,258` sensitive tensors in BF16 cuts total storage **`3.00×` (`113.65 → 37.91 GB` / `35.31 GiB`)**, runs **`133.96 tok/s` (`0.73s/turn`)** on `1×32 GiB` (`--max-num-seqs 32` DeltaNet state-block fix + `MTP k=3`, `+10.5%` faster than BF16), and converts bit-exact (**`0.0` FP32 max error**) to Apple Silicon MLX.
3. **Offline SFT saturates early; authentic desktop verifiers break the ceiling:** Both dense `4B` (`ep2`) and sparse `35B-A3B` (`ep0.25`) peak quickly under positive-only SFT before premature `</think> Done.` regressions appear; online verifier-gated RL (`GRPO + TIS` / `MOPD`) directly penalizes premature termination and unlocks live task gains.
4. **Multi-tenant S-LoRA matches Full-FT at `3.43×` less VRAM:** Co-serving `4 × 364 MiB` `safe8` LoRAs over 1 frozen `Qwen3.5-4B` base (`10.02 GiB` vs. `34.40 GiB`) achieves **`42.89%` avg@3 / `44.82%` peak**, **`98.58%`** live Turn-0 routing dispatch, and **`−30.9%`** Turn-0 TTFT via shared-ViT reuse.

---

## Quick Start

<details>
<summary><b>Edge Serving (1×32 GiB vLLM), Bit-Exact MLX 4-Bit Export &amp; Training Entrypoints</b></summary>

```bash
# 1. Single-GPU (1×32 GiB) W4A16 + MTP k=3 benchmark on real 1920×1080 OSWorld states
python3 scripts/eval/qwen4_moe/stage9b_single_gpu_bench.py \
  --profile-name w4a16_1x32gb_mtp3 \
  --model-path /path/to/Qwen4-35B-A3B-OPD-QAD-W4A16 \
  --source-jsonl /path/to/stage8_heldout_128.jsonl \
  --images-dir /path/to/heldout_128_images \
  --out-json output/w4a16_1x32gb_mtp3.json \
  --tp 1 --mtp-tokens 3 --gpu-memory-utilization 0.40 \
  --max-model-len 16384 --max-num-seqs 32 --batch-sizes 1,4,8,16

# 2. Bit-exact 0-ULP Apple Silicon MLX 4-bit + Packed 4-bit PLE edge release export
python3 scripts/eval/qwen4_moe/stage9b_export_mlx_4bit_edge.py \
  --src-export-dir /path/to/Qwen4-35B-A3B-OPD-QAD-W4A16 \
  --out-dir /path/to/Qwen4-35B-A3B-G1-OPD-QAD-W4A16-MLX \
  --report-json output/mlx_edge_release_report.json \
  --group-size 64

# 3. Run unit & contract test suite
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
<summary><b>Repository Map (Stages 0–9B)</b></summary>

```text
G1/
├── docs/
│   ├── G1_MASTER_PLAN.md                 # Single source of truth (Stages 0–9B roadmap, invariants & ledgers)
│   ├── G1_RUN_LOG.md                     # Chronological experiment & systems log
│   └── figures/                          # High-DPI publication figures for README & reports
├── g1/
│   ├── training/                         # FSDP2 MoE SFT, GSPO/CISPO RL, Mixed-Precision W4A16 QAD, LoRA SFT/OPD
│   ├── data/                             # Trajectory export, manifest validation, deduplication
│   ├── runtime/                          # Serving clients, S-LoRA router, rollout records
│   └── evaluation/                       # Paired McNemar metrics & protocol checks
├── scripts/
│   ├── eval/qwen4_moe/                   # Stage 7–9B serving, OSWorld-328 harness, 1×32GB bench & MLX 4-bit exporter
│   ├── eval/stage1_slora/ … stage5_*/    # Arc 1 DP=4 S-LoRA serving, online GRPO, MOPD & eval328 harnesses
│   └── nersc/                            # Multi-node Slurm launchers & hardware roofline scripts
├── output/
│   ├── qwen4-moe-eval328/stage9a-3arm-official/   # Official Stage 9A 3-arm OSWorld-328 scoreboard & JSON
│   ├── qwen4-moe-stage9b-edge/                    # Stage 9B single-GPU vLLM & MLX 0-ULP parity reports
│   └── stage6-eval328/concurrent-3arm-20261205/   # Arc 1 2,952-rollout multi-tenant S-LoRA results
├── reports/stage6_flagship_paper/        # Arc 1 technical paper draft & vector figures
└── tests/                                # Unit & contract tests (pytest)
```

</details>

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/G1_MASTER_PLAN.md](docs/G1_MASTER_PLAN.md) | Complete Stage 0–9B research arc, locked invariants, systems ledger & verified results |
| [output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md](output/qwen4-moe-eval328/stage9a-3arm-official/eval-suite-report.md) | Arc 2 official `OSWorld-328` 3-arm comparison (BF16 vs Static QAD vs On-Policy QAD) |
| [output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json](output/qwen4-moe-stage9b-edge/mlx_edge_release_report.json) | Stage 9B bit-exact `0-ULP` MLX 4-bit parity, 4-bit PLE SQNR & `35.31 GiB` footprint audit |
| [output/stage6-eval328/concurrent-3arm-20261205/README.md](output/stage6-eval328/concurrent-3arm-20261205/README.md) | Arc 1 `2,952`-rollout concurrent multi-tenant S-LoRA evaluation & telemetry |
| [docs/G1_RUN_LOG.md](docs/G1_RUN_LOG.md) | Chronological experiment ledger across Stages 0–9B |
