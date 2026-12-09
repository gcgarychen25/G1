# Qwen4-35B-A3B Offline MoE Roofline, MTP & R5 Readiness Report

- **Generated (UTC):** `2026-12-06T19:39:23Z`
- **Host / GPUs:** `perlmutter-gpu-node` · `4x NVIDIA A100-SXM4-80GB, 81920 MiB`
- **Replay Fixture:** `64` turns (`captured`)
- **Selected Winners (by B=32 node tok/s):** BF16=`C1` (highest B=32 node_output_tok_per_s (629.94 tok/s)), FP8=`C4` (highest B=32 node_output_tok_per_s (1039.83 tok/s))

## 1. Controlled Roofline Matrix (`ignore_eos=True`, `max_tokens=256`, `T=0.0`)

| Config | Topology | Boot (s) | Peak HBM (MiB) | Host RSS (GB) | B=1 tok/s (TPOT p50) | B=8 tok/s (TPOT p50) | B=32 tok/s (TPOT p50 / TTFT p50) | B=64 tok/s (TPOT p50 / KV%) | Prefix Hit |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** | BF16 DP=2 x TP=2 | 360.6s | 73439 | 149.0 | 106.7 (7.4ms) | 385.8 (12.5ms) | **629.9** (35.9ms / 2677ms) | **707.5** (48.2ms / 11.5%) | 17.1% |
| **C2** | BF16 DP=1 x TP=4 | 214.3s | 74311 | 82.2 | 119.0 (6.9ms) | 403.0 (13.8ms) | **519.7** (43.1ms / 3838ms) | **575.8** (63.2ms / 11.9%) | 20.2% |
| **C3** | BF16 DP=1 x TP=4 + EP=4 | 200.2s | 74199 | 82.4 | 114.7 (7.2ms) | 390.3 (14.1ms) | **495.9** (45.0ms / 4114ms) | **536.6** (66.7ms / 11.5%) | 20.2% |
| **C4** | FP8 DP=4 x TP=1 | 238.5s | 73179 | 148.5 | 101.1 (7.9ms) | 619.9 (8.9ms) | **1039.8** (19.9ms / 1853ms) | **1195.8** (31.3ms / 12.7%) | 16.0% |
| **C5** | FP8 DP=1 x TP=4 + EP=4 | 186.3s | 74201 | 50.3 | 110.7 (7.5ms) | 421.0 (12.9ms) | **550.0** (38.7ms / 4146ms) | **580.0** (62.8ms / 10.4%) | 20.2% |
| **M1** | BF16 DP=2 x TP=2 + MTP k=3 | 366.6s | 73455 | 152.2 | 148.3 (4.6ms) | 455.6 (9.6ms) | **734.4** (30.5ms / 2734ms) | **746.4** (40.2ms / 23.6%) | 17.4% |
| **M2** | FP8 DP=4 x TP=1 + MTP k=3 | 264.7s | 73259 | 150.5 | 145.3 (4.7ms) | 804.5 (6.1ms) | **1170.4** (15.8ms / 2015ms) | **1288.4** (24.8ms / 31.5%) | 16.0% |

## 2. MTP (`k=3`) Batch Scaling & Natural GUI Acceptance Length

| Config | Base | B=1 Speedup | B=8 Speedup | B=32 Speedup (tau) | B=64 Speedup (tau) | Natural GUI tok/s | Natural GUI tau (Accept %) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | C1 | 1.39x | 1.18x | 1.17x (2.55) | 1.05x (2.54) | 394.4 | 2.62 (53.8%) |
| **M2** | C4 | 1.44x | 1.30x | 1.13x (2.51) | 1.08x (2.50) | 543.9 | 2.58 (52.5%) |

## 3. First-Principles Hypotheses Verification (H1–H4)

| Hypothesis | Prediction | Empirical Evidence | Verdict |
| :---: | :--- | :--- | :---: |
| **H1** (Batch Pooling Beats DP Replication in MoE) | At B=32-64, TP=4 beats DP=2xTP=2 (BF16) and DP=4xTP=1 (FP8) in both TPOT and node tok/s. | BF16 (TP=4 vs DP=2xTP=2) @ B=32: 0.82x (520 vs 630); BF16 (TP=4 vs DP=2xTP=2) @ B=64: 0.81x (576 vs 708); FP8 (TP=4+EP=4 vs DP=4xTP=1) @ B=32: 0.53x (550 vs 1040); FP8 (TP=4+EP=4 vs DP=4xTP=1) @ B=64: 0.48x (580 vs 1196) | **REFUTED** |
| **H2** (EP=4 vs. Pure TP=4 (Unsharded Experts vs. All-to-All)) | EP=4 keeps moe_intermediate_size=512 unsharded, improving GEMM efficiency unless All-to-All dominates. | B=32: 0.95x (496 vs 520); B=64: 0.93x (537 vs 576) | **REFUTED** |
| **H3** (sm_80 FP8 Marlin vs. BF16 Decode Speedup) | Halving routed MoE traffic yields ~1.4-1.6x decode speedup at B=32-64 with tight logprob parity. | B=32: 1.65x (1040 vs 630); B=64: 1.69x (1196 vs 708) | **CONFIRMED** |
| **H4** (Inverted MTP Batch Scaling in Ultra-Sparse MoE) | MTP k=3 yields a larger speedup at B=32-64 (~1.8-2.2x) than at B=1 (~1.1-1.2x). | M1/C1 (B=32 vs B=1): 1.17x vs 1.39x; M1/C1 (B=64 vs B=1): 1.05x vs 1.39x; M2/C4 (B=32 vs B=1): 1.13x vs 1.44x; M2/C4 (B=64 vs B=1): 1.08x vs 1.44x | **REFUTED** |

## 4. R5 Post-Training Readiness (Logprob Parity & S-LoRA Gate)

### 4.1 Exact Teacher-Forced `prompt_logprobs` Parity

| Comparison | Tokens | Mean `|Δlogp|` | Median `|Δlogp|` | P95 `|Δlogp|` | Max `|Δlogp|` | TIS Mean | TIS P95 | `% > 2.0` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C1 vs C4 | 3541 | 0.0979 | 0.0004 | 0.3297 | 21.3431 | 1.1407 | 1.1644 | 1.13% | **PASS_WITH_TIS** |
| C1 prefill vs R1/R2 live decode | 3541 | 0.4961 | 0.0363 | 1.0229 | 56.5312 | 1.0241 | 1.8085 | 3.22% | **HIGH_DRIFT_REVIEW** |
| Topology bf16_C2_vs_C3 | 3541 | 0.1013 | 0.0003 | 0.2414 | 12.6737 | 58.5857 | 1.1323 | 1.44% | **PASS_WITH_TIS** |
| Topology bf16_C1_vs_C3 | 3541 | 0.0841 | 0.0003 | 0.2192 | 17.2362 | 2.1987 | 1.1316 | 1.04% | **PASS_WITH_TIS** |
| Topology fp8_C4_vs_C5 | 3541 | 0.0920 | 0.0003 | 0.2637 | 15.0625 | 985.3804 | 1.1570 | 1.21% | **PASS_WITH_TIS** |

- **PyTorch `transformers` BF16 Reference:** `skipped` (transformers=`5.24.1`, detail=`transformers 5.24.1 < 5.26.0 required for qwen4_moe HF reference`)
- **`--enable-lora` S-LoRA Smoke (`r=64, max_loras=2`):** **`PASS`** (base=`C1`, boot=`350.6s`, requests_ok=`2/2`)
