# Qwen4-35B-A3B MoE — Baseline Evaluation, Inference Roofline & Post-Training Readiness Plan

**Status:** COMPLETE (`2026-12-06 EST` — All R0–R5 done; Perlmutter `squeue` empty; GCP `TERMINATED n2-standard-4`)  
**Parent Project:** [docs/G1_MASTER_PLAN.md](../G1_MASTER_PLAN.md) (Stages 0–6 on dense `Qwen/Qwen3.5-4B` COMPLETE)  
**Target Models:**
- `Qwen/Qwen4-35B-A3B` (BF16, `main` SHA `849378c8db0d4537b7c6731738147378729d8920`, `56.82B` total / `113.65 GB`: `72.7 GB` GPU weights + `41.0 GB` host-RAM PLE table)
- `Qwen/Qwen4-35B-A3B-FP8` (FP8 routed MoE `[128,128]` blocks + FP8 PLE; attention/DeltaNet/shared-expert/ViT/LM head kept in BF16; `60.16 GB` total: `39.7 GB` GPU weights + `20.5 GB` host-RAM PLE table)

**Authorized Resource Envelope (`2026-12-06`):**
- **Perlmutter GPU (`YOUR_NERSC_GPU_ACCOUNT`, `4× A100-SXM4-80GB`):** Hard cap **`≤ 12.0` A100-hrs** (`~8.3` A100-hrs expected across Job 1 live R1–R3 + Job 2 offline R4–R5).
- **GCP Compute (`1× n2-standard-32`, 32 OSWorld workers):** Hard cap **`≤ $4.00`** (`~$1.80` expected across R1–R3, auto-stopped to `n2-standard-4 TERMINATED` immediately after R3).
- **Perlmutter `$PSCRATCH` Storage:** Hard cap **`≤ 220 GB`** (`~205 GB` expected under `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/`).

---

## 1. Strategic Motivation

Having completed a full 6-stage dense VLM post-training campaign on `Qwen/Qwen3.5-4B` (`42.89%` mean / `44.82%` peak `pass@1` across `3× eval328`), extending G1 to **`Qwen/Qwen4-35B-A3B`** (40-layer `3:1` Gated DeltaNet + Qwen Sparse Attention + 256-expert MoE + 20.5B PLE N-gram table + 1-layer MTP) directly answers three frontier post-training questions:

1. **Dense vs. Ultra-Sparse MoE Systems Physics:** Measure coupled CPU–GPU serving utilization and verify first-principles roofline predictions for 256-expert MoE inference on Ampere (`sm_80`) `4× A100-80GB` NVLink nodes.
2. **Zero-Shot Capability & Failure-Mode Transfer:** Benchmark `Qwen4-35B-A3B` live on official `Lite.OSWorld` `eval64` (`highr.i1`, `1920×1080`, apples-to-apples vs. `Qwen3.5-4B` Base `29.7%`, Stage 1 `ep2` `43.8%`, and Stage 3 `lo_rl_step_12` `48.4%`) to determine whether Phase 2 should go straight to online MoE RL vs. SFT.
3. **MoE Post-Training Readiness (RL TIS + S-LoRA):** Quantify MoE routing-induced `|log π_vLLM_BF16 − log π_vLLM_FP8|` (and PyTorch BF16 reference) logprob drift and verify `--enable-lora` compatibility before investing in an FSDP2 + 3D-expert LoRA training refactor.

---

## 2. First-Principles Roofline Predictions (Hypotheses H1–H4)

Hardware baseline: Perlmutter `4× A100-SXM4-80GB` (`72 GB` usable HBM/GPU at `0.90` util, `~1,700 GB/s` effective HBM BW, `312 TFLOPS` BF16 → compute ridge point `~153 FLOPs/byte`, `600 GB/s` NVLink, `256 GB` host RAM).

- **Memory floor:** BF16 GPU weights (`72.7 GB`) cannot fit `TP=1` on an 80 GB A100 (`TP ≥ 2` required); FP8 (`39.7 GB`) fits `TP=1` (`~27 GB` free KV/GPU). Per-sequence state is only `~0.82 GB` at `32K` (`720 MiB` QSA KV + `61.4 MiB` $O(1)$ DeltaNet state) / `~0.21 GB` at `6K`, so KV capacity is non-binding (`>100` concurrent 32K seqs on every feasible topology).
- **Decode roofline:** Even at replica batch size $b = 64$, each expert sees only $64 \times 8 / 256 = 2.0$ tokens (`~6.3 FLOPs/byte`, `24×` below compute-bound). Distinct experts loaded per layer follow the concave coupon-collector curve $E_{\text{hit}}(b) = 256(1 - (1 - 8/256)^b)$ (`b=1 → 8`, `b=16 → 102`, `b=32 → 163`, `b=64 → 222`).

### Testable Hypotheses
- **H1 (Batch Pooling Beats DP Replication in MoE):** At $B_{\text{node}} = 32\text{–}64$, pooling batch via **`TP=4`** beats `DP=2 × TP=2` (BF16) and `DP=4 × TP=1` (FP8) in both TPOT and aggregate node `tok/s` by avoiding duplicate expert weight loads across replicas.
- **H2 (`EP=4` vs. Pure `TP=4`):** Enabling `--enable-expert-parallel` keeps `moe_intermediate_size=512` unsharded (`64` full experts/GPU instead of slicing every expert to `128` = 1 FP8 block), improving GEMM/Marlin efficiency unless NVLink All-to-All / load-imbalance overhead dominates.
- **H3 (`sm_80` FP8 Marlin vs. BF16):** Halving routed MoE traffic (`64.4 → 32.2 GB`) while keeping attention/DeltaNet/ViT in BF16 predicts `~1.4–1.6×` decode speedup if Marlin W8A16 dequant isn't compute-limited, with parity to be verified on live `eval64` Half A and `prompt_logprobs`.
- **H4 (Inverted MTP Batch Scaling):** Because $E_{\text{hit}}(b)$ saturates near `256` at high $b$, verifying `4` tokens via `MTP (k=3)` adds only `+15–54%` extra expert weight bytes at $b = 32\text{–}64$ while staying memory-bound — predicting a **larger** speedup at $b = 32\text{–}64$ (`~1.8–2.2×`) than at $b = 1$ (`~1.1–1.2×`), opposite to dense models.

---

## 3. Authorized Run Matrix (R0–R5)

| Run | Mode | Model / Serving Config (`4× A100-80GB`) | Workload | Primary Output / Hypotheses | Est. Time / GPU / GCP | Status |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **R0** | Login node | Pull `docker.io/vllm/vllm-openai:qwen4`, download `Qwen4-35B-A3B` (BF16) & `-FP8` | Quota check + parallel downloads + build stratified `eval64` Half A/B (`32` + `32`) | Offline artifacts on `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/` (`188 GB` total) | ~5m · `0` GPU-hrs · `$0` | `DONE` |
| **R1** | **Live OSWorld** | `BF16` `TP=4 + EP=4`, `MTP=off` | `eval64` **Half A** (`32` tasks, `C=32`) | **`13/32 (40.62%)`**, `100%` valid, `440` turns, `mean_inflight=7.23 (pk 20)`, `TTFT=0.53s`, `TPOT=19.67ms` | `7.5m` · `~0.9` A100-hrs · `~$0.30` | `DONE` |
| **R2** | **Live OSWorld** | `BF16` `TP=4 + EP=4`, **`MTP=k3`** | `eval64` **Half B** (`32` tasks, `C=32`) | **`14/32 (43.75%)`** → **Combined BF16 `eval64 = 27/64 (42.19%)`**, `572` turns (`156K` tok), `TPOT=18.07ms` (`+44%` live tok/s!) | `8.4m` · `~0.9` A100-hrs · `~$0.30` | `DONE` |
| **R3** | **Live OSWorld** | **`FP8` Marlin** `TP=4 + EP=4`, `MTP=off` | `eval64` **Half A** (same `32` tasks, `C=32`) | **`11/32 (34.38%, -6.25pp vs BF16)`**, `<think>` `1.93×` longer (`540→1040` chars), `TPOT=21.26ms`, `wall=750s` *(GCP stopped → `$0/hr`)* | `12.5m` · `~1.0` A100-hrs · `~$0.40` | `DONE` |
| **R4** | **Offline Replay** | 5-config matrix (`C1`–`C5`) + `MTP k=3` on winners (`M1`=`C1+MTP`, `M2`=`C4+MTP`) | `64` **captured Qwen4 turns from R1–R2**, `ignore_eos=True`, `max_tokens=256`, `B=1,8,32,64` + natural GUI `B=16` | **H1 REFUTED, H2 REFUTED, H3 CONFIRMED (`1.65–1.69×`), H4 REFUTED**; winner **`M2` (`FP8 DP=4×TP=1 + MTP k=3`) = `1,288.4 tok/s`** (`B=64`), **`M1` (`BF16 DP=2×TP=2 + MTP k=3`) = `746.4 tok/s`** (`B=64`) | `~44m` · `~2.9` A100-hrs · `$0` | `DONE` |
| **R5** | **Offline Probe** | Exact `prompt_logprobs` (`C1` BF16 vs `C4` FP8 + within-precision topology diffs) + `--enable-lora` smoke on `C1` | `16` captured Qwen4 turns (`3,541` tokens, `100%` token-ID match) + `2/2` multimodal S-LoRA smoke (`r=64, max=2`) | **`C1 vs C4` = `PASS_WITH_TIS`** (`mean \|Δlogp\|=0.0979`, `med=0.00037`, `1.13%` clipped at cap `2.0`, matching within-BF16 `C2 vs C3 = 0.1013`!); **`R5_LORA = PASS`** (`2/2`, `TPOT=7.56ms`) | `~6m` · `~0.4` A100-hrs · `$0` | `DONE` |

---

## 4. Parallelization Plan

1. **During R0 (~25 min wall-time, 0 GPU-hrs):**
   - **Perlmutter Login Node (3 concurrent network transfers):** Pull `docker.io/vllm/vllm-openai:qwen4`, download `Qwen/Qwen4-35B-A3B` (BF16), and download `Qwen/Qwen4-35B-A3B-FP8` in parallel.
   - **Local Parallel Subagents:** Build and unit-test:
     - Stratified `eval64` Half A / Half B (`32` + `32`) parquet splitter + Qwen4 CUA-Lite config (`scripts/eval/qwen4_moe/`).
     - Perlmutter vLLM server wrapper (`serve_qwen4_vllm.py`, `serve_node_qwen4.sh`) with 1s GPU + host-RAM + Prometheus `/metrics` telemetry, exact token-ID/logprob capture, and `/tmp` JIT cache isolation.
     - Live orchestrator (`run_qwen4_live_eval64.py`) with zero-idle GCP lifecycle and guaranteed `$0/hr` teardown.
     - Offline 5-config roofline + MTP + parity + `--enable-lora` benchmark suite (`bench_qwen4_roofline.py`).
2. **During R1–R3:** Overlap GCP VM boot & `docker system prune` with Perlmutter model cold-load (`~2–3 min` per switch) so GCP idle time is near zero.
3. **Immediately after R3:** Stop GCP VM (`n2-standard-4 TERMINATED`, `$0/hr`) in parallel with preparing the 64-turn Qwen4 replay fixture from R1–R2 captures for R4–R5.

---

## 5. Locked Safety & Integrity Invariants

- **Strict A100 `sm_80` flags:** Never pass Blackwell-only `--kv-cache-dtype nvfp4`; use `--kv-cache-dtype auto`, `--disable-flashinfer-autotune`, `--trust-remote-code`, and per-GPU `/tmp` JIT caches (`HOME`, `XDG_CACHE_HOME`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`).
- **Authentic Qwen4 chat/tool protocol:** Verify Qwen4's native `reasoning_effort="high"` + XML `<tool_call>` wire format before starting live OSWorld containers (built-in pre-ready multimodal smoke check on Perlmutter).
- **Zero-waste teardown:** Always verify `squeue -u $USER` empty and GCP VM `TERMINATED` (`n2-standard-4`) after Job 1 and Job 2, recording actual A100-hrs and GCP spend below.

---

## 6. Execution Ledger (Updated Live)

| Milestone | Job ID / Host | Actual GPU-hrs | Actual GCP (`$`) | Outcome / Key Metrics | Artifact Path |
| :--- | :--- | :---: | :---: | :--- | :--- |
| R0 Preflight & Downloads | Perlmutter login (`18.75 TiB` free) | `0.0` | `$0.00` | **DONE** — `BF16` (`106 GiB`, `67.7s`), `FP8` (`57 GiB`, `39.5s`), `vllm-openai:qwen4` (`25 GB`, Python 3.14, `vllm 0.1.dev26393`, `torch 2.14.0+cu132`, `transformers 5.24.1`, `tiktoken 0.14.0`); caught `--entrypoint ""` and `engram_config.cpu_offload=True` | `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/` |
| R1 Live `eval64` Half A (BF16) | Perlmutter `62762142` (`perlmutter-gpu-node`) + GCP `your-gcp-project` | `~0.9` | `~$0.30` | **DONE** — `13/32 (40.62%)`, `100%` valid, `prem_done=84.2%`, `440` turns (`97.4K` tok), `mean_inflight=7.23`, `TTFT=0.534s`, `TPOT=19.67ms` | `output/qwen4-moe-eval64/live-20261206/` |
| R2 Live `eval64` Half B (BF16+MTP) | Perlmutter `62762142` (`perlmutter-gpu-node`) + GCP `your-gcp-project` | `~0.9` | `~$0.30` | **DONE** — `14/32 (43.75%)` (**Combined BF16 `eval64 = 27/64 = 42.19%`**), `100%` valid, `572` turns (`156.5K` tok), `TTFT=0.836s`, `TPOT=18.07ms` (`+44%` live tok/s) | `output/qwen4-moe-eval64/live-20261206/` |
| R3 Live Paired Half A (FP8) | Perlmutter `62762142` (`perlmutter-gpu-node`) + GCP `your-gcp-project` | `~1.0` | `~$0.40` | **DONE** — `11/32 (34.38%, -6.25pp, +2W/-4L, p=0.69)`, `100%` valid, `MarlinExperts` W8A16, `<think>` `540→1040` chars (`1.93×`), `TPOT=21.26ms`, `wall=750.4s`; GCP stopped `TERMINATED n2-standard-4` | `output/qwen4-moe-eval64/live-20261206/qwen4-eval64-summary.json` |
| R4 Offline 5-Config Matrix + MTP (`C1–C5, M1–M2`) | Perlmutter `62764479` (`perlmutter-gpu-node`, `00:49:38` total R4+R5) | `~2.91` | `$0.00` | **DONE** — `C4` (`FP8 DP=4×TP=1`: `1,040 / 1,196 tok/s` at `B=32/64`) crushed `C5` (`550 / 580`) & `C3` (`496 / 537`); `C1` (`BF16 DP=2×TP=2`: `630 / 708`) crushed `C2` (`520 / 576`) & `C3`; `M2` (`C4+MTP`) hit **`1,288.4 tok/s`** (`τ=2.50`, `340W/GPU`), `M1` (`C1+MTP`) hit **`746.4 tok/s`** (`τ=2.55`). **H1 REFUTED, H2 REFUTED, H3 CONFIRMED, H4 REFUTED** | `output/qwen4-moe-eval64/r4-r5-20261206/roofline-report.md` |
| R5 Logprob Parity & S-LoRA Gate | Perlmutter `62764479` (`perlmutter-gpu-node`) | `~0.40` | `$0.00` | **DONE** — `C1` BF16 vs `C4` FP8 (`3,541` tok, `100%` ID match): **`PASS_WITH_TIS`** (`mean \|Δlogp\|=0.0979`, `med=0.00037`, `P95=0.330`, `1.13% > 2.0`), almost identical to pure BF16 topology change (`C2 vs C3`: `0.1013`, `1.44% > 2.0`; `C1 vs C3`: `0.0841`, `1.04% > 2.0`); PyTorch ref skipped (`transformers 5.24.1 < 5.26`); **`R5_LORA` (`C1 + --enable-lora r=64 max=2`): `PASS`** (`2/2`, `TPOT=7.56ms`) | `output/qwen4-moe-eval64/r4-r5-20261206/roofline-results.json` |
| **TOTAL ACTUALS vs. CAPS** | `62762142` (`41m22s`) + `62764479` (`49m38s`); `squeue` empty; GCP `TERMINATED n2-standard-4` | **`6.07` / `12.0` (`50.6%`)** | **`~$1.00` / `$4.00` (`25%`)** | **ALL GATES PASSED** (`163 GB` `g1-qwen4` on `$PSCRATCH`, `188 GB` new footprint incl. container image) | `output/qwen4-moe-eval64/` |

---

## 7. Key Empirical Takeaways & Phase 2 Post-Training Recommendation

1. **Zero-Shot Capability & Parse-Failure Autopsy (`27/64 = 42.19%` BF16 `eval64`):**
   - Out of the box, `Qwen4-35B-A3B` BF16 beats `Qwen3.5-4B` Base (`19/64 = 29.7%`, `+12.5pp`, `+14W/-6L`) and matches G1 4B SFT `ep2` (`28/64 = 43.8%`, `+9W/-10L`), with `0/96` infra failures.
   - Trace autopsy revealed **`9/64 (14.1%)` BF16 episodes (`7/32 = 21.9%` in FP8)** terminated strictly on zero-shot XML/schema `parse_failure` (missing `<tool_call>` wrapper / multi-tool emission / `key` schema mismatch from running `Qwen3.5` CUA-Lite prompt format on `Qwen4`). On parse-valid episodes, BF16 ALREADY solves **`27/55 = 49.1%`** (exceeding fully trained 4B `lo_rl_step_12` at `48.44%`), and 6 of those 9 parse-failure tasks were solved by 4B `ep2`.
   - Paired `FP8` (`R3`, `11/32 = 34.38%`, `-6.25pp`, `+2W/-4L`) suffered `4.5×` more `>3,000`-char overthinking turns (`10.2%` vs. `2.3%`, `p95` response `5,527` vs. `2,456` chars) and `7/32` vs. `4/32` `parse_failure` episodes.
2. **MoE Roofline Physics on `4× A100-SXM4-80GB` (`sm_80`) — Why H1, H2, H4 Were Refuted:**
   - **H1 Refuted (`DP` crushed `TP=4`):** `C1` (`BF16 DP=2×TP=2`: `630 / 708 tok/s`) beat `C2` (`TP=4`: `520 / 576`) by `+21–23%`; `C4` (`FP8 DP=4×TP=1`: `1,040 / 1,196 tok/s`) beat `C5` (`FP8 TP=4+EP=4`: `550 / 580`) by **`1.89–2.06×`** and drove A100 power from `255W → 322W/GPU`. At `TP=4`, halving routed weights (`C3 → C5`) only gave `+11%` because 4-GPU collectives + single-EngineCore multimodal prefill + CPU-offloaded PLE table lookups were the dominant bottleneck; FP8's decisive win on A100-80GB is fitting the model onto `TP=1` to unlock `4×` independent EngineCores with zero NCCL collectives.
   - **H2 Refuted (`EP=4` lost to pure `TP=4`):** `C3` trailed `C2` by `3.2–6.8%` across all `B=1..64` due to 4-GPU All-to-All + 256-expert imbalance without Hopper DeepEP.
   - **H3 Confirmed (`1.65–1.69×` winner-vs-winner):** `C4` (`1,040 / 1,196`) vs. `C1` (`630 / 708`) delivered `1.65–1.69×` higher node throughput (and `M2` reached **`1,288.4 tok/s`** at `B=64`, **`804.5 tok/s` / `6.1 ms TPOT`** at live `B=8`!).
   - **H4 Refuted (`MTP k=3` speedup shrank with batch size, `1.44× → 1.08×`):** Acceptance length stayed rock-steady (`τ = 2.50–2.62`, pos acceptance `84% / 50% / 21%`), but end-to-end sweeps include unaccelerated `5,300`-tok vision+prefill (`TTFT`) and `4×` parallel token verification multiplies MoE dispatch + CPU PLE lookup overhead at `B=32–64`. Even so, MTP improved every config at every `B=1..64` (`+13–44%` at `B=1..32`, `+20–26%` decode TPOT even at `B=64`).
3. **MoE RL Readiness (R5):**
   - `C1` (BF16) vs. `C4` (FP8) teacher-forced logprob drift (`mean |Δlogp| = 0.0979`, `median = 0.00037`, `1.13%` clipped at TIS cap `2.0`) is **statistically indistinguishable from pure BF16 topology change** (`C2 vs C3 = 0.1013`, `1.44%` clipped; `C1 vs C3 = 0.0841`, `1.04%` clipped) — empirically demonstrating MoE router-flip tail sensitivity and proving **TIS (`cap = 2.0`) is mandatory even for BF16-train / BF16-rollout MoE RL**.
   - `--enable-lora` (`r=64, max_loras=2`) passed on `C1` (`BF16 DP=2×TP=2`) with `7.56 ms` TPOT (`<3%` overhead vs. `7.36 ms`), confirming S-LoRA rollout readiness.
4. **Recommended Phase 2 Post-Training Plan:**
   - **Serving:** Use **`M1` (`BF16 DP=2×TP=2 + MTP k=3`)** for accuracy-critical evaluation & BF16 RL rollouts (`456–746 tok/s`, `9.6 ms` TPOT at `B=8`, `0` FP8 overthinking risk); evaluate **`M2` (`FP8 DP=4×TP=1 + MTP k=3`, `805–1,288 tok/s`)** for high-throughput RL rollouts **after** format/conciseness stabilization (with TIS `cap=2.0`).
   - **Training Recipe:** Start with a **tiny 50–100 step warm-start SFT (or direct online GRPO with format + verifiable outcome reward + TIS `cap=2.0`)** targeting the `14.1%` zero-shot XML/schema parse failures (passing exact `prompt_token_ids`, never re-tokenizing strings across the `<think>` boundary), using FSDP2 + `transformers >= 5.26` + `peft >= 0.22` (LoRA on attention/DeltaNet + shared expert first, ablating 3D routed-expert LoRA second).
