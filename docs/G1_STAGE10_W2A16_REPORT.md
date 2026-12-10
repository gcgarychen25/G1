# Stage 10 Report: Extreme 2-Bit (`W2A16`) Hadamard + On-Policy QAD on `Qwen/Qwen4-35B-A3B`

**Status:** COMPLETE (`2026-12-10`) — Full `OSWorld-328` official evaluation + single-GPU `1×24 GiB` / `1×32 GiB` VRAM/latency/throughput benchmark + SM80 micro-kernel roofline & 2-bit PLE audit verified.

---

## 1. Algorithmic & Systems Architecture

Pushing `Qwen/Qwen4-35B-A3B` (256-expert Sparse MoE, `56.82B` total params) from our locked 4-bit On-Policy QAD champion (`99.37%` BF16 retention) straight to **extreme 2-bit (`W2A16`)** required a train-to-serve stack natively compatible with 256-expert `FusedMoE` CUDA kernels, hybrid Gated DeltaNet + QSA attention, and 41 GB host-offloaded PLE tables:

- **Why Humming `W2A16` + Block Hadamard (`B=64`) + Lloyd-Max + End-to-End `OPD-QAD` over vanilla QTIP:**
  - Vanilla QTIP targets dense Llama checkpoints via per-layer Hessians ($W^\top H W$) and single-batch GEMV trellis lookup kernels, with no native vLLM `FusedMoE` or hybrid DeltaNet/QSA/PLE support.
  - `vllm-openai:qwen4` ships **`humming 0.1.20`** with native SM80 `uint2` + continuous BF16 `zero_point` (`is_fp_zero_point=True`) + Fast Walsh-Hadamard (`hadamard_block_size=64`) `HummingIndexedExperts` MoE kernels.
- **Exact Mixed-Precision Split (`0` sensitive-layer violations):**
  - **2-Bit `W2A16` (`uint2`, `group_size=64`, `had=64`, continuous BF16 `scale` & `zero_point`):** All `256` routed MoE experts across 40 layers (`30,720` projections, `32.21B` params → `10,066.33 MB`, **`2.500 bpp`**, `6.40×` compression vs `64.42 GB` BF16).
  - **Strictly BF16 Preserved (`1,258` tensors, `4.13B` params = `8,261.10 MB`):** Vision Encoder (`visual.*`), MoE Router Gates (`mlp.gate`, `shared_expert_gate`), Gated DeltaNet (`linear_attn.*`), QSA Attention (`self_attn.*`), Shared Experts (`mlp.shared_expert.*`), HyperConnections, PLE conv/proj/norm, `embed_tokens`, `lm_head`, Norms, and MTP.
- **0-ULP Hadamard Rotation + Alternating Lloyd-Max Init:**
  - PyTorch FWHT matches `humming.ops.process_input(..., hadamard_block_size=64)` to **`0.000000` (0-ULP)** on A100 SM80.
  - Continuous BF16 `zero_point` frees the 4 quantization levels from zero-pinning, raising real Layer-0 routed-expert 2-bit SQNR from **`6.27 dB`** (min-max) to **`9.82 dB`** (**`+3.55 dB`**, `>2.26×` lower MSE; **`9.80 dB`** across all 80 routed expert banks).
- **2-Phase End-to-End On-Policy QAD (`4× A100-80GB` FSDP2, [w2a16_humming.py](../g1/training/qad/w2a16_humming.py)):**
  - Jointly trains `32.21B` rotated latent weights via chunked custom STE (`_FusedW2A16HadamardSTE`, zero saved intermediates, CPU-offloaded BF16-state AdamW with unbiased BF16 stochastic rounding), `1.0B` continuous `(scales, zeros)` (FP32 AdamW), and `803` BF16 text/MoE recovery tensors (`shared_expert`, `linear_attn`, `self_attn`, `hyper_connection`, `layernorm`; Vision/Router/`lm_head`/embeddings/PLE/MTP strictly frozen).
  - **Phase 1 (100 steps `jsd_0.5` on `1,280` pre-cached Stage 8 turns):** Probe JSD **`0.0181 → 0.0075` (−58.35%)**, `peak_hbm=57.72 GiB / 80 GiB`.
  - **Phase 2 (80 steps true 2-bit `OPD-QAD`, `0.7 RKL + 0.3 JSD` on `640` fresh 2-bit student rollouts resuming continuous Phase-1 latents):** On-policy probe **`0.0245 → 0.0209` (−14.95%)**, `peak_hbm=57.00 GiB / 80 GiB`.
  - **Held-out 128-turn `1920×1080` audit progression:** `≤25u` GUI grounding rose **`83.1%` (2-bit PTQ) → `85.7%` (Phase 1) → `91.94%` (Phase 2 OPD-QAD)** (median L2 `1.0`), `<think>` loop collapse fell **50%** (`4.69% → 2.34%`), and `Done.` termination matched BF16 (`93.75%` vs `92.19%` `<tool_call>`).

---

## 2. Unified Comparison: BF16 vs. 4-Bit QAD vs. 2-Bit QAD

Evaluated on the **exact same official `OSWorld-328` harness** (`328` tasks, `DP=2 × TP=2 + MTP k=3`, `highr.i1` `1920×1080`, `T=0.0`, `seed=42`, `n2-standard-32`) and **single-GPU A100-80GB benchmark** (`stage9b_single_gpu_bench.py`, `MTP k=3` primary).

| Metric | BF16 Champion *(Ref)* | 4-Bit OPD-QAD *(Marlin `g=64`)* | 2-Bit Hadamard OPD-QAD *(Humming `g=64, h=64`)* |
| :--- | :---: | :---: | :---: |
| **`OSWorld-328` `pass@1` (Solves)** | **48.17%** (`158/328`) | **47.87%** (`157/328`) | **41.46%** (`136/328`) |
| **Capability (% of BF16)** | `100.00%` *(ref)* | **`99.37%`** (`−0.30pp`, `p=1.0000`) | **`86.08%`** (`−6.71pp`, `p=0.0071`) |
| **Parse Valid / `<think>` Loop Collapse** | `100.0%` / `0.19%` | `100.0%` / `0.13%` | **`100.0%` / `0.14%`** (`7/5,064`, `0` unclosed) |
| **GPU Weight Size (MB / GiB)** | `72,686 MB` (`67.69 GiB`) | `26,390 MB` (`24.58 GiB`) | **`18,327 MB` (`17.07 GiB`, `3.97×`)** |
| **Whole-Model Size (`56.82B`, w/ matched PLE)** | `113,647 MB` (`105.84 GiB`) | `37,910 MB` (`35.31 GiB`, 4-bit PLE) | **`24,728 MB` (`23.03 GiB`, 2-bit PLE)** |
| **Effective `bpp` (Routed / GPU / Whole)** | `16.00` / `16.00` / `16.00` | `4.50` / `5.81` / `5.34` | **`2.500` / `4.034` / `3.481`** |
| **Fits Single `1×24 GiB` GPU (RTX 4090 class)** | `OOM` | `BOOT_FAILED` | **`PASS` (`22.46 / 24.08 GiB` `MTP=0`; `22.74 / 24.36 GiB` `MTP=3`)** |
| **Peak VRAM (`1×80` / `1×32` / `1×24 GiB`)** | `76.42 GiB` (`1×80`) | `32.05 GiB` (`1×32`) | **`33.26 GiB` (`1×32`, `16K`) · `24.08 GiB` (`1×24`, `8K`)** |
| **`B=1` Latency (`ms/step` \| `ms/tok`)** | `875 ms` \| `8.25` | `728 ms` \| `7.46` | **`735 ms` \| `7.47`** (`1×32`) · `888 ms` (`1×24 MTP=3`) |
| **`B=1` Interactive Throughput** | `121.3 tok/s` | `134.0 tok/s` | **`133.9 tok/s`** (`1×32`) · `112.2 tok/s` (`1×24 MTP=3`) |
| **`B=8` Aggregate Throughput (`turns/m`)** | `230.3` (`155.4`) | `275.5` (`180.8`) | **`395.2 tok/s` (`269.3`, `+43.5%` vs 4-bit, `+71.6%` vs BF16)** |
| **`B=16` Aggregate Throughput (`turns/m`)** | — | `236.4` (`129.0`) | **`347.5 tok/s` (`191.0`, `+47.0%` vs 4-bit)** |
| **Live `OSWorld-328` Wall / Req `p50`** | `4,403s` / `1,940 ms` | `4,361s` / `1,411 ms` | **`3,549s` (`−19.4%`) / `1,581 ms`** (`0 / 5,074` errors) |

### Per-App `OSWorld-328` Breakdown (`n = 328`)

| Domain (`n`) | BF16 Champion | 4-Bit OPD-QAD | 2-Bit OPD-QAD | Delta vs BF16 |
| :--- | :---: | :---: | :---: | :---: |
| `libreoffice_writer` (`22`) | `36.4%` | `36.4%` | **`54.5%`** | **+18.1pp** |
| `vs_code` (`18`) | `61.1%` | `83.3%` | **`66.7%`** | **+5.6pp** |
| `libreoffice_calc` (`46`) | `39.1%` | `41.3%` | `34.8%` | −4.3pp |
| `os` (`19`) | `84.2%` | `68.4%` | **`78.9%`** | −5.3pp *(+10.5pp vs 4-bit)* |
| `vlc` (`15`) | `46.7%` | `40.0%` | `40.0%` | −6.7pp *(ties 4-bit)* |
| `multi_apps` (`90`) | `31.1%` | `30.0%` | `24.4%` | −6.7pp |
| `chrome` (`41`) | `51.2%` | `58.5%` | `43.9%` | −7.3pp |
| `libreoffice_impress` (`47`) | `48.9%` | `53.2%` | `40.4%` | −8.5pp |
| `gimp` (`16`) | `87.5%` | `81.2%` | `56.2%` | −31.3pp |
| `thunderbird` (`14`) | `85.7%` | `50.0%` | `50.0%` | −35.7pp *(ties 4-bit)* |

---

## 3. SM80 Micro-Kernel, Memory-Bandwidth & Runtime Audit

1. **BF16 Backbone Bandwidth Floor Explains `B=1` Parity vs. `B=8`/`B=16` Surge:**
   - At `B=1`, only `top-8/256` (`3.1%`) routed experts fire (`314.6 MB/tok` in 2-bit vs `566.2 MB/tok` in 4-bit), while the BF16-preserved text backbone (`7,421.1 MB/tok`) accounts for **`95.9%`** of total `B=1` decode HBM reads (`7,735.7 MB/tok` vs `7,987.3 MB/tok` for 4-bit).
   - At `B=8`–`B=16`, `~50–90` distinct routed experts activate per layer, amortizing Hadamard across the batch, cutting routed-expert reads **`1.8×`** vs 4-bit (`~2.21 GB` vs `~3.99 GB`), and freeing `+7.5 GiB` of KV cache headroom — producing **`395.2 tok/s` (`+43.5%` vs 4-bit Marlin)** at `B=8` and **`347.5 tok/s` (`+47.0%`)** at `B=16`.
2. **Standalone Hadamard Launch Overhead (`44.8%` of Single-GEMM Latency):**
   - On A100 SM80 (`gate_up_proj [M,2048]×[1024,2048]` and `down_proj [M,512]×[2048,512]`): `humming.ops.process_input(..., had=64)` adds **`45.4–48.6 µs`** per standalone call (`44.8%` of total `108.3 µs` latency vs `45.2 µs` `had=0` Humming GEMM and `14.1 µs` BF16 cuBLAS).
   - 1 Hz `nvidia-smi` telemetry during single-GPU `1×32 GiB` serving confirmed SM utilization hit **`96.6%`** while HBM memory-controller utilization averaged only **`31.9%`** (spiking to `81.0%` during vision prefill), confirming small-batch dequant/launch overhead.
3. **High-ROI Next Optimization Opportunities:**
   - **Accuracy (`86.1% → 93–95%+` while staying `<18.5 GiB` on `1×24 GiB`):** Mixed 2/4-bit MoE allocation (keep early visual-fusion `layers 0–3` or top-15% hub experts in 4-bit), `group_size=32` or 2D/8D lattice/trellis codebooks (QTIP / QuIP# E8P), and 2–3 rounds of multi-turn on-policy QAD upsampling fine-GUI domains (`gimp`, `impress`, `multi_apps`).
   - **Latency (`B=1` `134 → 180–210+ tok/s` & `17.1 → ~13.5 GiB`):** Fuse online Hadamard into the RMSNorm/SiLU-Mul epilogue (eliminating `~45 µs`/layer), quantize the BF16 text backbone (`DeltaNet`/`QSA`/`Shared Expert`) to FP8 or W4A16 (`Marlin`/`TorchAO`) to break the `95.9%` `B=1` traffic floor, and generate SM80 autotuned `E=256` tile configs (or SM90/SM100 WGMMA kernels).

---

## 4. Verified Artifacts

- Official `OSWorld-328` comparison & paired McNemar stats: [stage10-osworld328-comparison.json](../output/qwen4-moe-stage10-w2a16/stage10-osworld328-comparison.json) · [eval-suite-report.md](../output/qwen4-moe-eval328/stage10-w2a16-official/eval-suite-report.md)
- Single-GPU `1×24 GiB` & `1×32 GiB` benchmarks + SM80 roofline/PLE audit: [w2a16_1x24gb_mtp0.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/w2a16_1x24gb_mtp0.json) · [w2a16_1x24gb_mtp3.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/w2a16_1x24gb_mtp3.json) · [w2a16_1x32gb_mtp0.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/w2a16_1x32gb_mtp0.json) · [w2a16_1x32gb_mtp3.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/w2a16_1x32gb_mtp3.json) · [stage10b_kernel_and_ple_audit.json](../output/qwen4-moe-stage10-w2a16/stage10b_edge_bench/stage10b_kernel_and_ple_audit.json)
- Trainer, unit tests (`7/7` pass), & QAD receipts: [w2a16_humming.py](../g1/training/qad/w2a16_humming.py) · [test_w2a16_humming.py](../tests/test_w2a16_humming.py) · [quant_manifest.json](../output/qwen4-moe-stage10-w2a16/quant_manifest.json) · [stage10-heldout-128-comparison.json](../output/qwen4-moe-stage10-w2a16/stage10-heldout-128-comparison.json)
