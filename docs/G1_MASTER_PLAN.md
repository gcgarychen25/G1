# G1 Master Plan — Multi-Stage S-LoRA & Online RL Post-Training for Multimodal Computer-Use Agents

**Status:** ACTIVE SINGLE SOURCE OF TRUTH (Updated `2026-11-28 EST`)  
**Supersedes:** All prior specs, Codex drafts, OPD-only plans, and Oct/Nov workstreams (preserved in [docs/archive/](archive/README.md)).  
**Base Model:** `Qwen/Qwen3.5-4B` (rev `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, hybrid 3:1 Gated DeltaNet + Full Attention VLM)  
**Benchmark:** `Lite.OSWorld` (pinned CUA-Lite `2af69268c0573f4c12aac391cc03125e6d5c7974`, official 328-task eval catalog, `eval64` stratified dev/eval suite + final `eval328` target)  
**Core Thesis:** Build an end-to-end, systems-engineered **multi-stage S-LoRA post-training pipeline** — **Generalist LoRA SFT → Domain-Specialized S-LoRA Scout Gate → Online Multimodal LoRA RL (`RLOO-N + TIS`)** — that matches or exceeds full-parameter fine-tuning (`44.8%–46.65%`) while updating only **`2.05%`** of parameters (`95.2M` / `4.63B`) and serving multiple domain adapters concurrently over a single frozen base model via **`vLLM 0.34.0 --enable-lora`**.

---

## 1. End-to-End Post-Training Architecture

```mermaid
flowchart LR
    data["Lite.ScaleCUA<br/>10,945 GPT-5.5 + &lt;think&gt;<br/>1920x1080 trajectories"]
    s0["Stage 0 (DONE)<br/>vLLM S-LoRA Parity<br/>DDP + Kernel Tuning<br/>LR Probe"]
    s1["Stage 1 (DONE — 43.8%)<br/>Generalist LoRA SFT<br/>5K trajs x 2 ep<br/>safe8 r=64 (2.05% params)"]
    s2["Stage 2 (DONE — Scout Gate)<br/>router_lora (93.6%) + multiapp scout<br/>NLL -0.0084 vs eval64 35.9% (-7.8)<br/>Positive-SFT Saturation Proved"]
    s3["Stage 3 (NEXT — from ep2 43.8%)<br/>Online Multimodal LoRA RLOO-N + TIS<br/>Cognitive Hint Annealing (H -> 0)<br/>0s LoRA Hot-Swap Policy Sync"]
    serve["DP=2 / DP=4 vLLM 0.34.0 --enable-lora<br/>Concurrent Multi-Adapter Serving<br/>(base + ep2 + router + RL)<br/>0s switching, 364 MiB/adapter"]

    data --> s0 --> s1 --> s2
    s1 --> s3
    s1 --> serve
    s2 --> serve
    s3 --> serve
```

### Why This Architecture Matters (ML + Systems Pillars)
- **ML Post-Training Rigor:** Strict train/eval multimodal protocol parity (`highr.i1`: `1920×1080`, `image_max=1`, `fold_size=1`, `history_n=100`, `<think>` reasoning), failure-trace-driven data curation, family-disjoint hyperparameter probing, 3-phase domain annealing with replay floor, LoRA weight souping (`WiSE-FT`), matched-budget causal controls (`General + Extra Data` vs. `Domain Specialist`), honest regression accounting (unrouted vs. routed S-LoRA), `pass@k` pre-RL headroom diagnostics, and verifiable on-policy RL (`GRPO`).
- **Systems Post-Training Rigor:** Verified unmerged multi-LoRA serving parity (`safe8` Punica kernels `<1e-2` vs. PEFT), DDP super-block length-grouped sharding eliminating left-padding waste (`14,951 tok/s`, `96.4%` A100 utilization, `375 W / 400 W` TDP), lossless Slurm chunked checkpointing, `DP=4` / `DP=2` least-inflight inference routing (`1,169/1,169/1,169/1,168` load balance, `5.9×` lower latency), SSD-backed hardened container orchestration (`0 / 576` infra/CDP errors across all `eval64` campaigns), and `0`-second adapter hot-swapping.

### Operating Principles (First-Principles Frontier Post-Training Discipline)
1. **Audit failure traces before designing the next stage:** Never tune from aggregate scores alone — diagnose *why* failures happen (e.g., Stage 1 `ep2_think`'s `36` failures = `58%` false-confidence premature `Done.` at mean `15.9` turns + `42%` `max_steps=30`, vs. `8.8` mean turns on solved tasks and `0` token-cap truncations).
2. **Data curation > blind volume:** Shape the training distribution (horizon/difficulty weighting, domain annealing, replay floors) to match the failure regime rather than uniformly sampling short trivial trajectories.
3. **Every intervention gets a fast pre-flight diagnostic & causal control:** Run family-disjoint dual-NLL probes before full runs, test free-lunch LoRA souping (`WiSE-FT`) before eval, include matched-compute general controls (`general_matched_ctrl`), and run `pass@4` headroom checks before spending RL compute.
4. **Co-design ML & Systems:** Right-size GPU DP vs. VM disk I/O from live telemetry (`26%` A100 util vs. `17–33%` `pd-standard` IO PSI → `DP=2` + `pd-balanced` SSD).

---

## 2. Canonical Stack, Invariants & Provenance Pins

| Component | Locked Value / Path | Invariant |
| :--- | :--- | :--- |
| **Student base model** | `Qwen/Qwen3.5-4B` (`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), `/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B` | Frozen base SHA-256 verified before & after every training run; vision tower 100% frozen |
| **LoRA profile** | **`safe8`** (`152` text-backbone modules: `q/k/v/o_proj`, `gate/up/down_proj`, DeltaNet `out_proj`), `r=64`, `alpha=128`, `dropout=0.0`, BF16 (`95,158,272` trainable params = `2.05%`, `364 MiB` artifact) | Locked by Stage 0 Gate 0A (`within-vLLM unmerged vs merged` median `0.0068` / max `0.088`, excess vs PEFT `<1e-2`) |
| **Multimodal protocol** | **`highr.i1` + `<think>`** (`configs/data/renderer.paper-reasoning.json` ↔ `desktop.use.highr.i1.reasoning.yaml`): native `1920×1080` (`smart_resize` → `1920×1088`), `image_max=1`, `fold_size=1`, `history_n=100`, `max_seq=32768`, `max_steps=30`, `temperature=0.0` | **Strict train/eval parity:** never score a `highr.i1` checkpoint under `lowr/compact` |
| **Teacher corpus (staged)** | `cua-lite/Lite.ScaleCUA` (`40c2acc496df283f175929313686255b2baa6869`), `desktop.use.train.gpt5_5` — all `745` shards (`59.78 GiB`) on `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/raw-shards` (`10,945` verifier-success eligible trajectories: `5,000` used in Stage 1, **`5,945` unseen reserved for Stage 2**) | Zero eval task ID or family overlap; deterministic seeded manifests |
| **Training runtime** | Perlmutter `podman-hpc` `sglang:v0.5.9-cu129-amd64` + `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python` (`torch 2.9.1+cu129`, `transformers 5.24.1`, `peft 0.18.1`, `fla 0.6.0`, `causal-conv1d 1.7.0`) | Pure DDP, `MBS=1`, `grad_ckpt=True`, `trajectory_grouping="length"` (super-block sharding), `require_fast_kernels=True` |
| **Serving runtime** | Perlmutter host `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python` (**`vLLM 0.34.0 --enable-lora`**, `DP=4` via `scripts/eval/stage1_slora/`) + GCP `n2-standard-32` (`32` OSWorld workers, `boot_parallelism=8`) | Local `/tmp` FlashInfer/Triton caches per GPU; guaranteed teardown (`squeue` empty + GCP `TERMINATED` & restored to `n2-standard-4`) |

---

## 3. Master 4-Stage Roadmap & Live Scorecard

### Stage 0 — S-LoRA Parity, DDP Optimization & Eval Calibration (`COMPLETE`)
- **Gate 0A (Multi-LoRA vLLM Parity, Job `62130047`):** Verified concurrent mixed-batch serving (`base + adapter_a + adapter_b` in `0.86s`, exact prompt length `2081 == 2081`, PEFT logprob parity `<1e-2`), locking `safe8` over `full12`. Receipt: [multilora-vllm-parity.json](../output/stage0-sft-prep/multilora-vllm-parity.json).
- **Gate 0C (DDP Throughput & Memory Sweep, Jobs `62130047` / `62132071`):** Caught & fixed silent Accelerate `BatchSamplerShard` double-sharding bug in `TrajectoryLengthSampler`; proved `MBS=1 + grad_ckpt=True + super-block length grouping` is `+74%` faster than `MBS=2` (eliminating left-padding waste) at `<32 GiB` peak VRAM on 40 GB A100s. Receipts: [sft-ddp-bench-mbs1.json](../output/stage0-sft-prep/sft-ddp-bench-mbs1.json).
- **Eval Calibration (`step1-eval64`, Job `62121563`):** Hardened 64-task stratified official Lite.OSWorld harness (`0/256` infra errors), reproducing CUA-Lite's public full-FT checkpoints (`Base 25.0% → GPT-5.5 FT 32.8% → Qwen3.8-27B FT 37.5%`). Receipt: [step1-eval64 README](../output/cua-lite-step1-eval64/run-20261128T0135Z/README.md).
- **Family-Disjoint Mini 3-LR Probe (Job `62133558`):** `0` family overlap (`64` held-out trajs, `66,503` tokens): Base `0.8680` → `2e-5`: `0.6201` → `5e-5`: `0.5470` → **`1e-4`: `0.5100` (`-0.3581`, ppl `1.665`, zero grad spikes)**. Receipt: [lr-probe-results.json](../output/stage1-generalist/lr-probe-results.json).

---

### Stage 1 — Flagship Generalist LoRA SFT (`COMPLETE — GATE PASSED`)
- **Training (`Jobs 62135223 → 62141016`, `4× A100-40GB`):** `5,000` `gpt5_5 + <think>` × `highr.i1` trajectories × 2 epochs (`314/314` steps, `10,000` trajs, `84,946` turns, `349.65M` input tokens, `9.47M` supervised tokens), `LR=1e-4 → 2e-5` cosine (`10%` warmup), **`14,951 tok/s`** steady-state, **`96.84% / 95.92%`** active A100 util (`370 W` mean power), **`26.91` A100-hrs**, `0` NaNs/spikes, `adapter_reload_equal=True`, `frozen_base_unchanged=True`, `reload-generation=PASS (1.0 valid/match)`.
- **Saved Flagship Artifacts on Perlmutter `$PSCRATCH`:**
  - Champion Epoch 2 adapter (step `314`): `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter` (`checkpoint_hash: d3834a9db2e1771b1c9342127ff36a5f77220787815499d3d32cade492005408`)
  - Exact Epoch 1 checkpoint (step `157`): `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p1/checkpoints/checkpoint-157`
  - Plus 11 additional full resumable checkpoints (`30, 60, 90, 120, 150, 177, 180, 210, 240, 270, 300, 314`).
- **Live 5-Arm `eval64` Results (Job `62151942`, `DP=4` Unmerged `vLLM 0.34.0 --enable-lora`, `320` rollouts, `4,672/4,672` HTTP-200, `0` infra errors):**
  - `base_nothink`: **`13 / 64 (20.3%)`** (`64/64` valid)
  - `ep2_nothink`: **`18 / 64 (28.1%)`** (`64/64` valid)
  - `base_think`: **`19 / 64 (29.7%)`** (`64/64` valid — calibrated to upstream `28.50%`)
  - `ep1_think` (step `157`): **`26 / 64 (40.6%)`** (`63/64` valid)
  - **`ep2_think` (step `314`, Champion):** **`28 / 64 (43.8%)`** (`64/64` valid, `0` parse failures, `p50=2.31s` latency)
  - **Statistically Significant Paired Gains (`n=64`):**
    - `ep2_think − base_think`: **`+9/64 (+14.1 pts, 11W/2L, p = 0.0225)`**
    - `ep2_think − ep2_nothink`: **`+10/64 (+15.6 pts, 13W/3L, p = 0.0213)`**
    - `ep2_think − base_nothink`: **`+15/64 (+23.4 pts, 16W/1L, p = 0.0003)`**
    - Beats CUA-Lite public full-FT `GPT-5.5` (`+10.9 pts`) & `Qwen3.8-27B` (`+6.2 pts`) on the exact same 64 tasks, beats 14/15 upstream full-FT cells, and lands within **`1.0 pt`** of upstream `#1` full-FT full solves (`147/328 = 44.8%`).
  - Full details: [Stage 1 Plan](plans/2026-11-27-stage1-slora-generalist-plan.md) · [Stage 1 eval64 Report](../output/stage1-generalist/eval64-20261128/README.md).

---

### Stage 2 — Domain-Specialized S-LoRA Scout Gate & Multi-Adapter Infrastructure (`COMPLETE — SFT SATURATION PROVED → PIVOTING TO STAGE 3 GRPO`)
**Objective:** Test via a capital-efficient **scout-first gate on `specialist_multiapp`** whether horizon-weighted, 3-phase domain-annealed S-LoRA specialization lifts our hardest domain (`multi_apps`, `4/18 = 22.2%`) before spending ~18+ A100-hrs on `specialist_office` and `general_matched_ctrl`.

- **Failure-Trace Diagnosis Driving Stage 2 (`ep2_think` audit, `36` failures):**
  - Solved tasks (`28`): mean **`8.8` turns** (matching Stage 1's `8.5`-turn training average).
  - Failures (`36`): **`58%` (`21/36`) false-confidence premature `Done.` (`response` tool) at mean `15.9` turns** (`4/5` Calc failures, `7/14` `multi_apps` failures) + **`42%` (`15/36`) hit `max_steps=30`** (`7/14` `multi_apps`, `3/5` Impress); **`0`** token-cap truncations (max response `1,297` chars).
- **Stage 2 Data Export (`COMPLETE`, Job `62165445`, `11m48s`, `0` GPU-hrs, commit `60d5e06`):**
  - Strictly Stage-1-disjoint unseen pool audited (`5,915` eligible `gpt5_5 + <think>` trajs across 745 shards; `55%` of unseen Calc is trivial `1–5` turns!).
  - Exported all 7 strictly provenance-verified bundles sharing `35,667` content-addressed PNGs (**`0` Stage 1 overlap**, **`0` train/val parent-family overlap across `23` held-out val families**, **`0` `router_val_300` train overlap**): `specialist_multiapp`, `specialist_office`, `general_matched_ctrl` (`1,280` trajs each, `78.7–79.9% ≥ 6` turns), `val_office`/`val_multiapp`/`val_nontarget` (`48` each), and `router_val_300` (`100/100/100`).
  - Receipt: [stage2-export-summary.json](../output/stage2-specialists/stage2-export-summary.json).
- **Dual-NLL Mini-Probe (`COMPLETE`, Jobs `62166962` + `62172811`, commit `d0686e9`):**
  - Step-0 `ep2` family-disjoint perplexity independently confirmed our domain targeting: `val_nontarget = 0.3211 (ppl 1.379)` < `val_office = 0.3301 (ppl 1.391)` << **`val_multiapp = 0.4012 (ppl 1.494)`**.
  - 20-step 3-phase annealing probe (`15%` warmup, `50/50 → 75/25 → 87.5/12.5`, `14,800–15,300 tok/s`) established a sharp inverted-U optimum at **`LR = 2e-5`**: `1e-5` (`Δoffice -0.00414`) < **`2e-5` (`Δoffice -0.00455`, `Δnontarget -0.00424`, `Δmultiapp -0.00564`)** > `5e-5` (`Δoffice -0.00338`, overshot on all 3).
  - Receipt: [stage2-dual-nll-probe.json](../output/stage2-specialists/stage2-dual-nll-probe.json).
- **Step-0 Multimodal Semantic Router (`COMPLETE — PASSED ≥ 90% GATE`, Jobs `62163610` → `62166939` → `62170417`, commits `355ebc6`/`889efee`):**
  - Zero-shot `Qwen3.5-4B` base (`enable_thinking=False`) scored `75.67%` (`48%` `multi_apps` recall, failing the `≥ 90%` gate due to text-only bias).
  - Trained a 1-epoch supervised multimodal **`router_lora`** (`safe8 r=64`, `1,950` balanced Step-0 `(screenshot + instruction)` pairs, `26.5 min` on `1× A100`): jumped to **`91.67%` on `router_val_300`** and **`93.57%` on `280` strict parent-family-disjoint unseen trajectories** (`100%` recall on Calc/Impress/Writer, `95.2%` `multi_apps` precision). Served inside the same `vLLM 0.34.0 --enable-lora` engine (`0` extra base VRAM).
  - Receipts: [router-val-300-results.json](../output/stage2-specialists/router-val-300-results.json) · [router-lora-val-300-results.json](../output/stage2-specialists/router-lora-val-300-results.json).
- **`specialist_multiapp` Scout SFT & 4-GPU `WiSE-FT` LoRA Soup Sweep (`COMPLETE — PASS`, Jobs `62175980` + `62188006`, commits `522ac7a`/`1a0ae3f`):**
  - Trained `80/80` steps (`1,280 × 2 ep = 2,560` trajs, `26,452` turns, `113.47M` input tokens, `3.11M` supervised tokens, `9.34` A100-hrs, `~15,000 tok/s`, `grad_norm 0.20–0.43`, all 7 integrity gates + `16/16` reload-generation `PASS`, `visit_count_histogram = {"2": 1280}`).
  - **4-GPU Parallel `WiSE-FT` Soup Sweep vs. Stage 1 `ep2`:**
    - `multiapp_ep1 (ckpt-40)`: `val_multiapp 0.39350 (-0.00768)`, `val_office -0.00427`, `val_nontarget -0.00535`
    - `multiapp_ep2 α=0.50`: `val_multiapp 0.39483 (-0.00635)`, `val_office -0.00384`, `val_nontarget -0.00410`
    - `multiapp_ep2 α=0.75`: `val_multiapp 0.39342 (-0.00776)`, `val_office -0.00439`, `val_nontarget -0.00497`
    - **`multiapp_ep2 α=1.00` (NLL Winner):** **`val_multiapp 0.39274 (-0.00843, 2.07× vs office)`**, `val_office -0.00407`, **`val_nontarget -0.00515`** (zero NLL forgetting!).
  - Receipts: [multiapp-scout/run.json](../output/stage2-specialists/multiapp-scout/run.json) · [multiapp-soup-summary.json](../output/stage2-specialists/multiapp-scout/multiapp-soup-summary.json).
- **Option A Live `eval64` Gate (`COMPLETE`, Job `62190406`, `DP=2` `2× A100`, `1.05` A100-hrs, `~$1.10` GCP, commit `12b2640`):**
  - **`64 / 64` valid rollouts (`0` HTTP/infra errors, `p50 = 2.67s` on `DP=2` — validating `2×` GPU halving vs Stage 1's `DP=4`!)**
  - **Headline Result — The NLL-vs-Rollout Paradox:**
    - Stage 1 `ep2_think`: **`28 / 64 (43.8%)`**, `multi_apps = 4 / 18 (22.2%)`, premature `Done.` = `21/36 (58%)`
    - Stage 2 `specialist_multiapp_think`: **`23 / 64 (35.9%)` (`-7.8 pts`, `2W / 7L`, `p=0.18`)**, **`multi_apps = 2 / 18 (11.1%)` (`1W / 3L`)**, premature `Done.` = **`27/41 (66%)`**!
    - Oracle-routed (`multi_apps → spec`, rest `→ ep2`): `26 / 64 (40.6%)` (`-3.1 pts`).
  - **Forensic Trace Finding (`6/7 = 86%` of regressions ended with `</think> Done.`!):**
    - `osworld_multi_apps_2373b66a` (`ep2` solved in `9t` → `spec` said `Done.` at `6t`), `osworld_multi_apps_3c8f201a` (`ep2` solved in `18t` → `spec` said `Done.` at `11t`), `osworld_libreoffice_calc_3a7c8185` (`20t → Done. at 16t`), plus `gimp`, `writer`, and `vlc` regressions all died on premature `Done.`. Failed mean turns shrank `21.8 → 18.6`.
    - **Root Cause:** Offline positive-only SFT (`episode_return == 1.0` exclusively) never applies negative gradient to premature `Done.`. Past Stage 1 `ep2` (`43.8%`), extra offline SFT epochs tighten teacher-forced likelihood (`-0.0084` NLL) while **over-calibrating premature termination** and drifting toward ScaleCUA's synthetic `multi_apps` templates.
  - **Scout-Gate Decision:** **Skip `specialist_office` and `general_matched_ctrl` offline SFT** (saving `~18+` A100-hrs & `~$2.50` GCP), retain Stage 1 Champion **`ep2` (`43.8%`)** as our SFT initialization (plus our verified `router_lora` `93.6%`, `DomainAnnealingTrajectorySampler`, and `DP=2` multi-LoRA eval stack), and **pivot directly to Stage 3 Online Multimodal LoRA GRPO**, which directly provides the missing `A_i < 0` verifier penalty on premature `Done.`.
  - Receipt: [eval64-multiapp-summary.json](../output/stage2-specialists/eval64-multiapp-scout-20261128/eval64-multiapp-summary.json).

---

### Stage 3 — Online Multimodal LoRA RL (`RLOO-N + TIS`) with Cognitive Hint Annealing (`NEXT — INITIALIZED FROM STAGE 1 CHAMPION ep2`)
**Objective:** Close the full post-training loop (**Generalist LoRA SFT → Scout Gate → Online Verifiable RL**) and directly attack SFT's exposure-bias wall (`58%` false-confidence premature `Done.` + `42%` `max_steps=30` loops) using authentic OSWorld verifier rewards, stabilizing multi-turn VLM LoRA RL via **RLOO-N + TIS + Token-Mean Normalization + Neutral Infra Masking** (synthesizing Dr. GRPO / DAPO / Marin Snowball v0.1 stability insights while discarding standalone FTPO and KL=0 synthetic-JSON bloat) and **Hinted-Scaling Cognitive Hint Annealing (`H → 0`)** (`arXiv:2611.02270`).

- **Zero-Leakage 3-Way Partition of Official `Lite.OSWorld` (`328` Verifiable Tasks):**
  - **`eval64` (`64` tasks):** Frozen **Dev / Model-Selection Split** (exact apples-to-apples continuity with Stages 0–2 and CUA-Lite public full-FT).
  - **`rl_train164` (`164` tasks, stratified from `328 \ eval64`):** Strictly disjoint **Stage 3 Online RL Training Pool** (zero overlap with `eval64` or `test100`).
  - **`test100` (`100` tasks, stratified from `328 \ eval64`):** **Strictly Untouched Held-Out OOD Final Test Set** (never seen by SFT, RL, or checkpoint selection).
- **Step 3.0 — Pre-RL `pass@4` Headroom & Sampling-Temperature Diagnostic (`T = 0.7` vs `T = 1.0`):**
  - Run `pass@4` (`G = 4`) on a small stratified slice of `rl_train164` (`~16` tasks × `4` = `64` rollouts per temperature, `~30 min` & `~$1` GCP on `DP=2`) comparing **`T = 0.7, top_p = 0.95`** vs. **`T = 1.0, top_p = 1.0`**.
  - Measures empirically: (a) **active non-zero-variance yield (`1/4–3/4` solves)**, (b) **`0/4`-dead task fraction**, (c) **`premature_done_rate` vs. `max_steps_loop_rate`**, and (d) **`parse_error_rate` / coordinate jitter** — locking the RL rollout sampling temperature from data instead of guessing.
- **Step 3.1 — Core Online RL Algorithm (`g1/training/online_rl/` — reusing 100% of verified Stage 0–2 components):**
  1. **Policy Serving (`DP=2` `vLLM 0.34.0 --enable-lora`):** Serve current `safe8 r=64` LoRA policy `rl_step_k` (initialized from Stage 1 Champion `ep2`). After each update, save `rl_step_{k+1}` (`364 MiB`, ~2 s) and **hot-swap `LoRARequest` with 0-second restart**.
  2. **Group Rollout Collection (`rl_train164`, `G = 4–8`):** Sample `G` rollouts per task from clean identical OSWorld initial states, recording exact prompt token IDs, `1920×1080` screenshots, sampled `<think>` + action token IDs, and serving log-probabilities `log π_vllm`, graded by authentic OSWorld verifiers (`r_i ∈ [0, 1]`).
  3. **Policy Update (`RLOO-N + TIS + Token-Mean + Frozen-ep2 KL`):**
     - **Neutral Infra Masking (`-N`):** If an OSWorld container flakes (`valid=False`), mask it (`A = 0`) and retain the remaining valid rollouts when `n_valid ≥ 2` rather than wasting the entire prompt group. Drop only zero-variance groups (`all equal r_i`).
     - **RLOO Unbiased Leave-One-Out Advantage (no `std(r)` division):** `A_i = r_i - (1 / (n_valid - 1)) * sum_{j != i} r_j`. Eliminates GRPO's difficulty bias (`1.73×–2.65×` over-weighting of `1/G` and `(G-1)/G` groups) and prevents gradient explosion on small partial-credit MER differences.
     - **TIS (Truncated Importance Sampling):** Apply truncated serving-vs-learner ratio `w_t = min(exp(log π_old_trainer - log π_vllm), C=2.0)` alongside PPO clipping (`eps_clip = 0.2`, grad clip `0.5`) to eliminate the exact `ρ_t >> 1, A_i < 0` explosion under Gate 0A's measured `0.088` Punica-vs-PEFT mismatch.
     - **Token-Mean / Fixed-Constant Normalization + `β_KL > 0` Anchor:** Normalize over valid assistant tokens (removing vanilla GRPO's `1/T_i` perverse length-inflation bias on failures) while keeping **`β_KL = 0.01–0.02`** against the **frozen Stage 1 `ep2` reference LoRA** (zero extra base VRAM) to guard against OSWorld's `~2.5:1` negative-to-positive turn-length asymmetry (`18.6–30` failed turns vs. `8.8` solved turns). *Optional targeted credit-assignment ablation:* only if uniform RLOO-N fails to reduce premature `Done.`, test gentle `1.5×–2.0×` terminal-turn weighting on `r = 0` `Done.` turns (updating `<think>` directly — never standalone logit-only FTPO).
  4. **Automated Collapse Canaries & Selection Discipline:**
     - Log per wave: `Full Solves`, `MER`, non-zero-variance group %, **`premature_done_rate`**, **`max_steps_loop_rate`**, **`parse_error_rate`** (canary: if `> 2%`, mix `10%` real Stage 1 `gpt5_5 + <think>` replay — no synthetic JSON tasks), **`mean_think_tokens`** (reasoning-collapse canary; `<think>` is worth `+15.6 pts`), policy KL, TIS clip %, grad norm, and `0` stale-policy version mixing.
     - **Checkpoint Selection:** Select checkpoints **exclusively** on fixed unhinted (`H = 0`) `eval64` broken down by domain (`multi_apps`, `office`, `other`) — never from non-stationary training reward.
- **Step 3.2 — Cognitive Hint Annealing (`H → 0`) & Self-Context-Distillation (Gated on Step 3.0 `0/4`-Dead Rate):**
  - If Step 3.0 reveals a large bucket of `0/4`-dead tasks in `rl_train164`, inject concise high-level cognitive subgoal hints (no pixel coordinates) at $H \in \{0.5, 0.25\}$ to unlock verified `r = 1` solves, then either anneal $H \to 0$ across waves OR **self-context-distill** (`H > 0 → H = 0`) by reusing our already-built, unit-tested log-space **`TopKTailJSDLoss`** in [g1/training/opd/objective.py](../g1/training/opd/objective.py) (distilling hinted `ep2` Top-64 + Tail logits into the unhinted policy with zero external teacher model!).
- **Step 3.3 — Post-RL `$0` CPU Safety Net (Exact SVD-Reprojected `DARE-TIES` & MLP-Only Selective Merge):**
  - If Stage 3 RL lifts hard domains (`multi_apps` / Office) while regressing already-solved domains (`os`/`gimp`/`chrome`), run exact weight-space merging on CPU: form dense $\Delta W_{\text{mix}} = \text{merge}(B_{\text{ep2}} A_{\text{ep2}}, B_{\text{RL}} A_{\text{RL}})$ (eliminating factor-space cross-terms $\alpha(1-\alpha)(B_0 A_1 + B_1 A_0)$) using **`DARE-TIES` (`p = 0.20`)** or **MLP-only selective delta (`gate/up/down_proj` from RL; Attention + DeltaNet `out_proj` bit-identical to `ep2`)**, then re-factor via rank-64 truncated SVD for exact `vLLM --enable-lora` compatibility.
- **Stage 3 Verification Gate:** Complete **≥ 3–5 end-to-end rollout → verifier reward → RLOO-N+TIS update → 0s LoRA hot-swap → next-wave rollout cycles**, verify checkpoint save/reload integrity, and evaluate on unhinted `eval64` before promoting to untouched `test100`.
- **Stage 3 Estimated Budget:** `~15–25` A100-hrs + `~$4–6` GCP.

---

### Stage 4 — Strictly Uncontaminated OOD Verification (`test100` / `eval328`) & Portfolio Release (`PLANNED`)
- **Strict Eval Hygiene (Zero Leakage):**
  - **Stage 1 `ep2` (SFT-only):** 100% uncontaminated across all `328` official Lite.OSWorld tasks — run full unhinted (`H = 0`) **`eval328`** (`SE = ±2.7%`) for an exact apples-to-apples headline against CUA-Lite's 15 full-FT cells (`44.8%` full solves / `46.65%` MER), reporting `eval64` (dev) and `eval264` (`328 \ eval64`) separately alongside aggregate `eval328`.
  - **Stage 3 RL (`RLOO-N + TIS`):** Report **`eval64` (dev)** and **`test100` (100% strictly untouched OOD — never seen in SFT, RL, or selection)** separately, plus combined RL-untouched **`eval164` (`eval64 ∪ test100`, `SE = ±3.9%`)** — never counting `rl_train164` training tasks as OOD test!
- **Unified Behavioral & Pareto Reporting:** Report `Full Solves`, `MER`, `premature_done_rate`, `max_steps_loop_rate`, `parse_error_rate`, `mean_think_tokens`, and trainable-param / A100-hr Pareto curves across `Base → Stage 1 ep2 → Stage 2 scout → Stage 3 RL`.
- **Optional Hinted Capability Profile & `pass@4` Ceiling Diagnostic (inspired by `arXiv:2611.02270`):** On a fixed ~30-task hard slice, plot `Acc(H ∈ {0, 1-hint, 2-hints})` and `pass@4` across stages to separate *capability ceiling* from *unhinted verification reliability*.

---

## 4. Systems Engineering Ledger (Verified Fixes & Benchmarks)

| Systems Problem Encountered | Root Cause Diagnosed | Solution Implemented | Verified Impact |
| :--- | :--- | :--- | :--- |
| **DeltaNet LoRA parity in vLLM** | Unmerged Punica kernels on `in_proj_*` (`full12`) showed `0.171` max logprob drift | Audited `full12` vs `safe8` (Gate 0A); locked `safe8` (`152` modules, `out_proj` + full attn + MLP) | Within-vLLM max diff cut **2×** (`0.088`), PEFT excess `<1e-2`, `64/64` valid OSWorld rollouts |
| **Silent DDP data loss (`28/32` trajs)** | Accelerate `BatchSamplerShard` re-sharded an already-rank-sharded `TrajectoryLengthSampler` | Rewrote sampler to emit full-epoch length-matched super-blocks of `MBS × world_size` | Exact **`10,000 / 10,000`** trajectories processed over 2 epochs; covered by unit test |
| **Multimodal SFT padding waste & OOM** | Variable-length multi-turn `1920×1080` batches wasted compute on `MBS≥2`; `grad_ckpt=False` hit `67 GiB` on 5K tokens | Locked `MBS=1 + grad_ckpt=True + super-block length grouping` | **`+74%` throughput** over `MBS=2`; **`14,951 tok/s`**, **`96.4%` A100 util** (`370 W`), `<32 GiB` on 40 GB A100 |
| **Lossless Slurm multi-chunk training** | 4h interactive wall limit < 6.7h 2-epoch run | Implemented `graceful_stop_seconds` Trainer callback + strict `resume_identity` hash validation | Exact seamless handoff `step 177 → 178` (`LR 5.866e-5 → 5.822e-5`, zero loss jump) |
| **GPFS `flock` crash (`Errno 524`) in vLLM** | FlashInfer JIT `FileLock` fails on Perlmutter GPFS `$HOME` | Isolated per-GPU local `/tmp` caches (`HOME`, `XDG_CACHE_HOME`, `FLASHINFER_WORKSPACE_BASE`, `TRITON_CACHE_DIR`) | All 4 vLLM S-LoRA replicas boot cleanly with `570K` KV tokens/GPU (`2.28M` total) |
| **Single-GPU eval queueing (`13.6s` p50)** | `1× A100` queued `13` reqs on `thinking=ON` even at `1280×720` | Built `DP=4` `vLLM 0.34.0 --enable-lora` + `asyncio` least-inflight router (`dp_router.py`) + `0 s` adapter switch | **`1,169/1,169/1,169/1,168`** balance across 4,675 calls, **`2.31s` p50** at `1920×1080` (**`5.9×` faster!**), `0` HTTP errors |
| **OSWorld Chrome CDP boot storms** | Cold parallel container starts starved disk/CDP readiness | Staggered `asyncio.Semaphore(boot_parallelism=8)` + fail-fast retryable CDP readiness guard | **`0 / 640`** infra/CDP errors across `step1-eval64` (`256`) + Stage 1 (`320`) + Stage 2 (`64`) |
| **Stage 2 CPU export > 30m debug cap** | Unbounded `1.25×` candidate buffer inflated single-node export to `4,335` trajs (`~37m`) | Trimmed buffer to `1.03×`, added atomic per-traj JSON cache, scaled to **4 CPU nodes (`384` workers)** | Exported all `3,564` unique trajs + `35,667` dedup PNGs across 7 splits in **`11m48s` (`0` GPU-hrs, `0` failures)** |
| **3-phase domain annealing DDP sharding** | Needed phase-scheduled target:replay ratios (`50/50 → 75/25 → 87.5/12.5`) without losing super-block efficiency or coverage | Built `DomainAnnealingTrajectorySampler` emitting exact rank-balanced length-grouped super-blocks per phase | **`~15,000 tok/s`**, exact `visit_count_histogram = {"2": 1280}`, `0` spikes/NaNs (`Job 62175980`) |
| **Over-provisioned `DP=4` eval GPUs & router 422** | Stage 1 telemetry showed `26%` A100 util on `DP=4`; moving `Request` import inside `build_router()` under `from __future__ import annotations` triggered FastAPI `422` | Right-sized to **`DP=2` (`2× A100`)** + hoisted FastAPI/httpx imports to module top-level + added `router_lora` Step-0 routing hook | **`2×` lower eval GPU cost** (`1.05` A100-hrs/arm), **`p50 = 2.67s`** (`965+/965+` HTTP-200, `0` errors) |
| **`podman-hpc` multi-GPU soup OOM** | Host-side `CUDA_VISIBLE_DEVICES=$gpu podman-hpc run --gpu` ignored per-process GPU pinning, piling 4 procs onto GPU 0 | Launched a single `podman-hpc --gpu` container spawning 4 workers with in-container `CUDA_VISIBLE_DEVICES=0..3` | Evaluated all `WiSE-FT` LoRA soup weights in parallel in **`15m48s`** with zero OOMs (`Job 62188006`) |

---

## 5. Cumulative Compute & Budget Tracker

| Stage | Perlmutter (`YOUR_NERSC_GPU_ACCOUNT` A100-hrs) | GCP Credit (`$`) | Status |
| :--- | :---: | :---: | :--- |
| Stage 0 (Gates 0A/0C + `step1-eval64` + 3-LR Probe) | `~5.5` hrs | `~$2.24` | Done |
| Stage 1 Generalist Training (`5K × 2 ep`, Jobs `62135223` + `62141016`) | **`26.91` hrs** | `$0.00` | Done |
| Stage 1 `eval64` (5 arms / 320 rollouts, Job `62151942`) | **`7.72` hrs** | **`~$3.07`** | Done |
| Stage 2 Scout Gate (4-node CPU export `0` GPU-hrs, `router_lora` `~1.15` hrs, Dual-NLL LR probes `~10.2` hrs, `multiapp` SFT `9.34` hrs, `WiSE-FT` soup `~2.0` hrs, `DP=2` `eval64` `~1.35` hrs) | **`~24.0` hrs** | **`~$1.10`** | Done (Scout Gate — saved ~18+ A100-hrs by skipping Office/Control offline SFT) |
| **Spent (Stages 0–2)** | **`~64.1` hrs** | **`~$6.41`** | — |
| **Remaining Runway** | **`~725+` hrs** | **`~$113+`** | **Huge runway for Stages 3–4** |
| Projected Stage 3 (Step 3.0 `pass@4` + Online Multimodal LoRA `RLOO-N + TIS` w/ Cognitive Hints) | `~15–25` hrs | `~$4–6` | Next |
| Projected Stage 4 (Uncontaminated `test100` OOD + `ep2` `eval328` + Hinted Capability Profile) | `~15–20` hrs | `~$5–7` | Planned |

---

## 6. Active Ground-Truth Files Index

- **Master Game Plan (this file):** [docs/G1_MASTER_PLAN.md](G1_MASTER_PLAN.md)
- **Top-Level Overview:** [README.md](../README.md)
- **Stage 1 Detailed Plan & Execution Log:** [docs/plans/2026-11-27-stage1-slora-generalist-plan.md](plans/2026-11-27-stage1-slora-generalist-plan.md)
- **Stage 1 `eval64` Full Comparison Report:** [output/stage1-generalist/eval64-20261128/README.md](../output/stage1-generalist/eval64-20261128/README.md)
- **Stage 1 Raw Training & Telemetry Receipts:** [output/stage1-generalist/](../output/stage1-generalist/)
- **Stage 2 Scout Gate Receipts:**
  - Data Export (7 strictly disjoint bundles): [stage2-export-summary.json](../output/stage2-specialists/stage2-export-summary.json)
  - Dual-NLL LR Probe (`LR = 2e-5` optimum): [stage2-dual-nll-probe.json](../output/stage2-specialists/stage2-dual-nll-probe.json)
  - Step-0 Semantic Router (`75.67%` zero-shot → `91.67%` / `93.57%` `router_lora`): [router-val-300-results.json](../output/stage2-specialists/router-val-300-results.json) · [router-lora-val-300-results.json](../output/stage2-specialists/router-lora-val-300-results.json)
  - `specialist_multiapp` Training & `WiSE-FT` Soup Sweep: [multiapp-scout/run.json](../output/stage2-specialists/multiapp-scout/run.json) · [multiapp-soup-summary.json](../output/stage2-specialists/multiapp-scout/multiapp-soup-summary.json)
  - Option A Live `eval64` Result (`23/64 = 35.9%`, `6/7` premature-`Done.` root cause): [eval64-multiapp-summary.json](../output/stage2-specialists/eval64-multiapp-scout-20261128/eval64-multiapp-summary.json)
- **Chronological Run Log:** [docs/G1_RUN_LOG.md](G1_RUN_LOG.md)
- **Archived Historical Docs (Oct 25 – Nov 27):** [docs/archive/README.md](archive/README.md)
