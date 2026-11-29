# G1 Master Plan — Multi-Stage S-LoRA & Online RL Post-Training for Multimodal Computer-Use Agents

**Status:** ACTIVE SINGLE SOURCE OF TRUTH (Updated `2026-11-29 EST`)  
**Supersedes:** All prior specs, Codex drafts, OPD-only plans, and Oct/Nov workstreams (preserved in [docs/archive/](archive/README.md)).  
**Base Model:** `Qwen/Qwen3.5-4B` (rev `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, hybrid 3:1 Gated DeltaNet + Full Attention VLM)  
**Benchmark:** `Lite.OSWorld` (pinned CUA-Lite `2af69268c0573f4c12aac391cc03125e6d5c7974`, official 328-task eval catalog, `eval64` dev suite, `osworld.eval115.libreoffice` 115-task LibreOffice suite, and full uncontaminated `eval328` target)  
**Core Thesis:** Build an end-to-end, systems-engineered **multi-stage S-LoRA post-training pipeline** — **Generalist LoRA SFT → Domain-Specialized S-LoRA Scout Gate → S-LoRA Domain-Specialist Online RL (`GRPO + TIS`, LibreOffice `synth814`)** — that matches or exceeds full-parameter fine-tuning (`44.8%–46.65%`) while updating only **`2.05%`** of parameters (`95.2M` / `4.63B`) and serving frozen generalist `ep2` + RL domain specialist(s) + `router_lora` concurrently over a single frozen base model via **`vLLM 0.34.0 --enable-lora`**.

---

## 1. End-to-End Post-Training Architecture

```mermaid
flowchart LR
    data["Lite.ScaleCUA<br/>10,945 GPT-5.5 + &lt;think&gt;<br/>1920x1080 trajectories"]
    s0["Stage 0 (DONE)<br/>vLLM S-LoRA Parity<br/>DDP + Kernel Tuning<br/>LR Probe"]
    s1["Stage 1 (DONE — 43.8%)<br/>Generalist LoRA SFT (ep2)<br/>5K trajs x 2 ep<br/>safe8 r=64 (2.05% params)"]
    s2["Stage 2 (DONE — Scout Gate)<br/>router_lora (100% Office recall)<br/>multiapp SFT scout 35.9% (-7.8)<br/>Positive-SFT Saturation Proved"]
    s3a["Stage 3A (DONE — Control)<br/>Generalist 10-Domain RL<br/>eval64 39.1% (-3, p=0.58)<br/>Reproduced CUA-Lite -0.25pp"]
    s3b["Stage 3B (READY — Specialist RL)<br/>specialist_libreoffice_rl<br/>libreoffice.synth814 (0 eval overlap)<br/>Traj-Mean + Persist AdamW + 4-8 steps/wave"]
    serve["1x / 2x A100 vLLM 0.34.0 --enable-lora<br/>Live S-LoRA Routed Serving<br/>router_lora + frozen ep2 + specialist_lo_rl<br/>0s switching, 0% forgetting"]

    data --> s0 --> s1 --> s2
    s1 --> s3a
    s1 --> s3b
    s1 --> serve
    s2 --> serve
    s3b --> serve
```

### Why This Architecture Matters (ML + Systems Pillars)
- **ML Post-Training Rigor:** Strict train/eval multimodal protocol parity (`highr.i1`: `1920×1080`, `image_max=1`, `fold_size=1`, `history_n=100`, `<think>` reasoning), failure-trace-driven data curation, family-disjoint hyperparameter probing, 3-phase domain annealing with replay floor, LoRA weight souping (`WiSE-FT`), honest regression accounting (unrouted vs. routed S-LoRA), `pass@k` pre-RL headroom diagnostics, diagnostic generalist-RL control reproducing upstream `-0.25pp` interference, and CUA-Lite-aligned domain-specialist verifiable RL (`libreoffice.synth814` → `eval115` + routed `eval64`/`eval328`).
- **Systems Post-Training Rigor:** Verified unmerged multi-LoRA serving parity (`safe8` Punica kernels `<1e-2` vs. PEFT), DDP super-block length-grouped sharding (`14,951 tok/s`, `96.4%` A100 utilization), asymmetric burst RL (`1× A100` persistent serving with `0s` LoRA hot-swap + `4× A100` DDP bursts at `81.5%` util & `24–28 GiB` VRAM via `logits_to_keep`), zero-idle per-wave GCP VM lifecycle + Docker pruning, persistent AdamW across burst jobs, and zero-overlap zero-leakage manifests.

### Operating Principles (First-Principles Frontier Post-Training Discipline)
1. **Audit upstream experiment logs & negative controls FIRST:** Before designing or launching any costly run, exhaustively read upstream lab notebooks and ablation logs (e.g., CUA-Lite `devs/exps/train/desktop/README.md`) to map what already failed vs. what succeeded — never repeat a documented negative result blindly.
2. **Audit failure traces before designing the next stage:** Never tune from aggregate scores alone — diagnose *why* failures happen (e.g., Stage 1 `ep2`'s `58%` premature `Done.`, Stage 3A's `gimp/vlc` cross-domain interference & `4.06×` negative token-length bias).
3. **Every intervention gets a fast pre-flight diagnostic & auth check:** Verify cloud/HPC auth lifetimes (`gcloud` + `sshproxy`), verify live container resets on new task splits (`train.synth`), run unit tests, and run `pass@k` headroom checks before spending compute.
4. **Co-design ML & Systems:** Right-size serving GPUs (`DP=4 → DP=2 → DP=1` with prefix caching), offload idle CPU VMs (`0%` idle GCP spend during learner bursts), and optimize trainer memory (`logits_to_keep`, CPU multimodal tensor cache) from live telemetry.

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

### Stage 3A — Online RL Infrastructure & Generalist 10-Domain Diagnostic Control (`COMPLETE — ARCHIVED CONTROL`)
**What We Built & Verified Live:**
- **Asymmetric Burst RL Stack (`g1/training/online_rl/`, `scripts/eval/stage3_rl/`):** Persistent `1× A100-80GB` `vLLM 0.34.0 --enable-lora` server (`DP=1`, `1.53M` KV tokens, `logprobs=1` capture, content-addressed PNG dedup, `0s` LoRA hot-swap, `p50 = 2.8–4.3s` across `64` concurrent containers — `4×` cheaper than Stage 1 `DP=4`) paired with zero-idle GCP VM stopping during `4× A100` DDP learner bursts (`81.5%` mean GPU util, `24–28 GiB` peak VRAM via `logits_to_keep = r_len + 1`, `0` prompt mismatches, `mean |logp_PEFT − logp_vLLM| = 0.023–0.025`, `mean_tis_weight = 0.9994`).
- **Step 3.0 Pre-RL `pass@4` Headroom Diagnostic (`wave_00`, `16` unseen tasks × `G = 4`):** `T = 0.7`: `48.4% → 56.3%` (`4/16` active); `T = 1.0`: `43.8% → 56.3%` (`5/16` active, unlocked `gimp 3/4`); combined `pass@8 = 62.5%` (`7/16` active, `0/2,083` parse errors). Receipt: [step30-comparison.json](../output/stage3-rl/step30-20261128/step30-comparison.json).
- **Generalist 10-Domain RL Control (Waves 1–4, `512` rollouts → `rl_step_4`, `eval64`):**
  - Waves 1–4 all completed `128/128` (`100%` valid), `100.0%` capture join, `0.0%` parse errors across `>9,000` turns, `KL = 0.0011 → 0.0018 → 0.0028 → 0.0055`, `grad_norm = 0.06–0.09`, `mean_think_chars = 198.7 → 222.2`.
  - **Mid-run unhinted `eval64_rl_step_4`:** **`25/64 (39.1%)`** vs. Stage 1 Champion `ep2` **`28/64 (43.8%)`** — paired McNemar **`+5` new wins / `-8` losses** (`p = 0.5811`, `ep2 ∪ rl_step_4 = 33/64 = 51.6%`). Unlocked **`+3` brand-new `multi_apps` tasks** (`4/18 → 5/18`) and **`+1` `libreoffice_impress`** (`4/9 → 5/9`), while losing `gimp` (`3/3 → 1/3`, `-2`) and `vlc` (`2/3 → 1/3`, `-1`).
- **Forensic Audit Against Official CUA-Lite Lab Notebook (`devs/exps/train/desktop/README.md` & `grpo.py`) — 6 Exact Root Causes Found:**
  1. **Generalist 10-domain RL fails upstream too (`-0.25pp`):** CUA-Lite's own 10-domain generalist GRPO from `sft.highr.i1.reasoning.gpt5_5/epoch_2` scored `-0.25pp`; their entire desktop RL gain (`+5.8pp` to `+11.6pp`) came from **LibreOffice family specialist RL** on `libreoffice.synth814`. In our generalist waves, `gimp` had only `1` active task out of `30`, yet non-`gimp` updates knocked `gimp` `3/3 → 1/3` (`-2`) and `vlc` `-1` (100% of our `-3` drop).
  2. **Per-token loss (`sum_of_token`) length bias:** CUA-Lite `grpo.py` explicitly throws a `ValueError` against `calculate_per_token_loss`, mandating per-trajectory `1/L_i` normalization so `22`-turn failures cannot outweigh `11`-turn solves. Our token-mean loss gave `neg/pos` token ratios of `1.42× → 2.29× → 2.11× → 4.06×`, nudging `premature_done` up (`58.3% → 64.1%`, `6/8` losses).
  3. **Resetting AdamW state every wave:** Each burst job discarded `m_t, v_t`, degrading step 1 of every wave to unsmoothed sign-SGD.
  4. **Under-stepped (`8` optimizer steps vs. `64–128` needed):** Accumulating a full wave into `1` step/epoch (`2` steps/wave) yielded only `8` total steps (`KL = 0.0055`), whereas CUA-Lite uses **`4–8` task-contiguous minibatch steps/wave** (`1` pass) and notes steps `16–32` still dip `-1.8pp` to `-3.6pp` before surging `+4.5pp → +6.0pp` at steps `64–128`.
  5. **Carved eval tasks vs. zero-overlap `libreoffice.synth814`:** Carving `rl_train164` out of `eval328` left only `58` LibreOffice tasks and shrunk OOD eval to `100`, whereas CUA-Lite ships `814` zero-overlap synthetic LibreOffice tasks (`libreoffice.synth814.parquet`), keeping all `328` official eval tasks 100% untouched!
  6. **High-noise single-draw `eval64 (n=1)` (`sd ≈ 5.5pp`):** CUA-Lite switched to `eval115/117` (`35%` of OSWorld) at `n=2–4` (`sd ≈ 1–2pp`).

---

### Stage 3B — S-LoRA Domain-Specialist Online RL (`specialist_libreoffice_rl` on `libreoffice.synth814`, `READY TO LAUNCH`)
**Objective:** Directly unify **Stage 1 (`ep2` frozen generalist)** + **Stage 2 (`router_lora`, verified `100.0%` (`100/100`) LibreOffice recall & `0.0%` (`0/100`) General false positives)** + **Stage 3 (CUA-Lite-aligned LoRA GRPO+TIS)** to match/exceed CUA-Lite's full-FT LibreOffice RL gains (`+5.8pp` on `eval117`) while updating only `2.05%` LoRA params and guaranteeing **0% cross-domain forgetting** on `os`, `gimp`, `vlc`, `chrome`, `thunderbird`, and `vs_code`.

- **Zero-Overlap Official Training Pool (`configs/eval/osworld-stage3-libreoffice-waves.json`):**
  - Built from CUA-Lite's pinned `libreoffice.synth814.parquet` (`287` Impress + `278` Calc + `249` Writer = `814` tasks, verified exact SHA-256 `aec9e158...` and **0 overlap with ALL `328` official OSWorld eval tasks** including `osworld.eval115.libreoffice.parquet`).
  - Stratified & shuffled (`seed=42`) via [prepare_libreoffice_waves.py](../scripts/eval/stage3_rl/prepare_libreoffice_waves.py) into **`50 × 16`-task balanced waves** (`~6` Impress, `~5` Calc, `~5` Writer per wave — zero task repetition across 50 waves!).
- **All 6 CUA-Lite-Aligned Algorithmic & Systems Fixes Implemented & Verified (`12/12` Unit Tests Passing):**
  1. **Per-Trajectory Normalization (`trajectory_mean`):** Exact DDP `sum_of_sample_mean` weighting (`1/L_i` per episode), eliminating the `2×–4×` negative token-length bias (`test_trajectory_mean_exact_length_invariance_vs_token_mean`).
  2. **Persistent AdamW Across Waves:** Atomic CPU save/reload of `optimizer_step_{k}.pt` (`betas=(0.9, 0.98)`, `wd=0.01`, `LR=2e-5` LoRA).
  3. **Single-Pass Task-Contiguous Minibatches (`ppo_epochs=1`, `tasks_per_step=2`):** `~4–6` optimizer steps per 16-task wave with zero split task groups (`2×` faster `~8–11m` `4× A100` bursts, reaching `~60–80` optimizer steps in `12` waves!).
  4. **Bessel-Corrected `grpo_std` + DAPO/Dual-Clip/TIS:** Exact CUA-Lite Bessel std (`correction=1`), `eps=0.20/0.28`, `dual_clip_c=3.0`, `tis_cap=2.0`, light `beta_kl=0.002` anchor to frozen `ep2`.
  5. **Matched Rollout Sampling:** `G=8`, `T=1.0`, `top_p=1.0`, `max_new_tokens=2048`, `--group-shared-seed false`.
  6. **Two-Level Evaluation & Live S-LoRA Routing Payoff:**
     - Track rolling unseen `libreoffice.synth814` `pass@1` every wave (early signal check at Wave 6, expecting upward trend matching CUA-Lite's `36.7% → 49.2%`).
     - Score `specialist_libreoffice_rl` vs. frozen `ep2` on **`osworld.eval115.libreoffice.parquet`** (`115` unseen official LibreOffice tasks, `35%` of OSWorld!).
     - Serve **frozen `ep2` + `specialist_libreoffice_rl` + `router_lora` (`100%` Office recall / `0%` General FP)** simultaneously on our `0s` S-LoRA server and evaluate live on **`eval64`** (and Stage 4 **`eval328`**).
- **Stage 3B Estimated Budget (`12` waves, `1,536` rollouts, `~60–80` opt steps):** `~7.5–8.5h` wall, `~14–16` A100-hrs, `~$9–11` GCP (zero-idle).

---

### Stage 4 — Strictly Uncontaminated Full `eval328` & `eval115` Verification (`PLANNED`)
- **Zero-Leakage Advantage of `libreoffice.synth814`:** Because `libreoffice.synth814` has **0 overlap with ALL `328` official Lite.OSWorld eval tasks**, **both** Stage 1 `ep2` (SFT-only) **and** Stage 3B `specialist_libreoffice_rl` (as well as the live S-LoRA routed system `router_lora + ep2 + specialist_libreoffice_rl`) remain **100% uncontaminated on the ENTIRE `328`-task official benchmark** and all **`115` official LibreOffice tasks**!
- **Unified Behavioral & Pareto Reporting:** Report `Full Solves`, `MER`, `premature_done_rate`, `max_steps_loop_rate`, `parse_error_rate`, `mean_think_chars`, and trainable-param / A100-hr Pareto curves across `Base → Stage 1 ep2 → Stage 2 multiapp SFT scout → Stage 3A generalist RL control → Stage 3B S-LoRA routed LibreOffice RL`.

---

## 4. Systems Engineering Ledger (Verified Fixes & Benchmarks)

| Systems Problem Encountered | Root Cause Diagnosed | Solution Implemented | Verified Impact |
| :--- | :--- | :--- | :--- |
| **DeltaNet LoRA parity in vLLM** | Unmerged Punica kernels on `in_proj_*` (`full12`) showed `0.171` max logprob drift | Audited `full12` vs `safe8` (Gate 0A); locked `safe8` (`152` modules, `out_proj` + full attn + MLP) | Within-vLLM max diff cut **2×** (`0.088`), PEFT excess `<1e-2`, `64/64` valid OSWorld rollouts |
| **Silent DDP data loss (`28/32` trajs)** | Accelerate `BatchSamplerShard` re-sharded an already-rank-sharded `TrajectoryLengthSampler` | Rewrote sampler to emit full-epoch length-matched super-blocks of `MBS × world_size` | Exact **`10,000 / 10,000`** trajectories processed over 2 epochs; covered by unit test |
| **Multimodal SFT padding waste & OOM** | Variable-length multi-turn `1920×1080` batches wasted compute on `MBS≥2`; `grad_ckpt=False` hit `67 GiB` on 5K tokens | Locked `MBS=1 + grad_ckpt=True + super-block length grouping` | **`+74%` throughput** over `MBS=2`; **`14,951 tok/s`**, **`96.4%` A100 util** (`370 W`), `<32 GiB` on 40 GB A100 |
| **Lossless Slurm multi-chunk training** | 4h interactive wall limit < 6.7h 2-epoch run | Implemented `graceful_stop_seconds` Trainer callback + strict `resume_identity` hash validation | Exact seamless handoff `step 177 → 178` (`LR 5.866e-5 → 5.822e-5`, zero loss jump) |
| **GPFS `flock` crash (`Errno 524`) in vLLM** | FlashInfer JIT `FileLock` fails on Perlmutter GPFS `$HOME` | Isolated per-GPU local `/tmp` caches (`HOME`, `XDG_CACHE_HOME`, `FLASHINFER_WORKSPACE_BASE`, `TRITON_CACHE_DIR`) | All 4 vLLM S-LoRA replicas boot cleanly with `570K` KV tokens/GPU (`2.28M` total) |
| **Single-GPU eval queueing (`13.6s` p50)** | `1× A100` queued `13` reqs on `thinking=ON` even at `1280×720` | Built `DP=4` → `DP=2` → `DP=1` (prefix-cached `1× A100-80GB`, `1.53M` KV tokens) `vLLM 0.34.0 --enable-lora` + `0s` hot-swap | `DP=1` handles `64` concurrent `G=8` rollouts at `p50 = 2.8–4.3s`, `0` HTTP errors (**`4×` cheaper** than `DP=4`!) |
| **OSWorld Chrome CDP boot storms** | Cold parallel container starts starved disk/CDP readiness | Staggered `asyncio.Semaphore(boot_parallelism=8)` + fail-fast retryable CDP readiness guard + per-wave `docker system prune -f --volumes` | **`0 / 1,280+`** infra/CDP errors across clean per-wave VM boots |
| **Stage 2 CPU export > 30m debug cap** | Unbounded `1.25×` candidate buffer inflated single-node export to `4,335` trajs (`~37m`) | Trimmed buffer to `1.03×`, added atomic per-traj JSON cache, scaled to **4 CPU nodes (`384` workers)** | Exported all `3,564` unique trajs + `35,667` dedup PNGs across 7 splits in **`11m48s` (`0` GPU-hrs, `0` failures)** |
| **3-phase domain annealing DDP sharding** | Needed phase-scheduled target:replay ratios without losing super-block efficiency | Built `DomainAnnealingTrajectorySampler` emitting exact rank-balanced length-grouped super-blocks per phase | **`~15,000 tok/s`**, exact `visit_count_histogram = {"2": 1280}`, `0` spikes/NaNs (`Job 62175980`) |
| **`podman-hpc` multi-GPU soup OOM** | Host-side `CUDA_VISIBLE_DEVICES=$gpu podman-hpc run --gpu` ignored per-process GPU pinning | Launched single `podman-hpc --gpu` container spawning 4 workers with in-container `CUDA_VISIBLE_DEVICES=0..3` | Evaluated all `WiSE-FT` LoRA soup weights in parallel in **`15m48s`** with zero OOMs (`Job 62188006`) |
| **Stage 3 DDP `40 GB` A100 OOM (`lm_head`)** | Projecting ~7,600 prompt tokens through `248K`-vocab `lm_head` spiked VRAM to `40.2 GiB` | Passed `logits_to_keep = r_len + 1` + cached CPU multimodal tensors across passes | Peak VRAM crushed **`40.2 GiB → 23.7–28.0 GiB`** (`-14 GiB`), mean `4× A100` util jumped **`54.5% → 81.5%`** (`345 W`) |
| **GCP 2h `maxRunDuration` & macOS `EPERM`** | GCP VM enforces hard `7200s` deferredStop; overwriting aged `.txt` logs in `~/Documents` threw `EPERM` | Stopped GCP VM during every learner burst (`0%` idle spend, resets 2h timer) + unique `gcp-prep/<stamp>/` dirs + `docker prune` | **Zero** idle GCP spend, **zero** `maxRunDuration` kills, **zero** file-overwrite crashes |
| **Stage 3A RL objective & optimizer flaws** | `sum_of_token` caused `4.06×` neg-length bias; discarded AdamW state per wave; only 2 full-wave steps/wave | Upgraded to CUA-Lite `trajectory_mean` (`1/L_i`), persistent `optimizer.pt` (`β2=0.98`), task-contiguous minibatches (`1` pass, `2` tasks/step), Bessel `grpo_std` | Verified exact length invariance, zero split groups, and AdamW persistence (`12/12` unit tests passing) |

---

## 5. Cumulative Compute & Budget Tracker

| Stage | Perlmutter (`YOUR_NERSC_GPU_ACCOUNT` A100-hrs) | GCP Credit (`$`) | Status |
| :--- | :---: | :---: | :--- |
| Stage 0 (Gates 0A/0C + `step1-eval64` + 3-LR Probe) | `~5.5` hrs | `~$2.24` | Done |
| Stage 1 Generalist Training (`5K × 2 ep`, Jobs `62135223` + `62141016`) | **`26.91` hrs** | `$0.00` | Done |
| Stage 1 `eval64` (5 arms / 320 rollouts, Job `62151942`) | **`7.72` hrs** | **`~$3.07`** | Done |
| Stage 2 Scout Gate (4-node CPU export `0` GPU-hrs, `router_lora` `~1.15` hrs, Dual-NLL probes, `multiapp` SFT, soup, `eval64`) | **`~24.0` hrs** | **`~$1.10`** | Done (Scout Gate) |
| Stage 3A (Step 3.0 `pass@4` + Generalist RL Control Waves 1–4 + `eval64_rl_step_4`) | **`~13.5` hrs** | **`~$6.00`** | Done (Archived Control) |
| **Spent (Stages 0–3A)** | **`~77.6` hrs** | **`~$12.41`** | — |
| **Remaining Runway** | **`~710+` hrs** | **`~$107+`** | **Huge runway for Stages 3B–4** |
| Projected Stage 3B (`specialist_libreoffice_rl`: `12` waves on `libreoffice.synth814` + `eval115` + routed `eval64`) | `~16–20` hrs | `~$10–13` | **Ready to Launch** |
| Projected Stage 4 (Full Uncontaminated `eval328`: `ep2` + live S-LoRA routed `ep2 + specialist_libreoffice_rl`) | `~10–15` hrs | `~$5–7` | Planned |

---

## 6. Active Ground-Truth Files Index

- **Master Game Plan (this file):** [docs/G1_MASTER_PLAN.md](G1_MASTER_PLAN.md)
- **Top-Level Overview:** [README.md](../README.md)
- **Stage 1 Detailed Plan & Execution Log:** [docs/plans/2026-11-27-stage1-slora-generalist-plan.md](plans/2026-11-27-stage1-slora-generalist-plan.md)
- **Stage 1 `eval64` Full Comparison Report:** [output/stage1-generalist/eval64-20261128/README.md](../output/stage1-generalist/eval64-20261128/README.md)
- **Stage 2 Scout Gate & Router Receipts:**
  - Step-0 Semantic Router (`100%` LibreOffice recall, `0%` General FP): [router-lora-val-300-results.json](../output/stage2-specialists/router-lora-val-300-results.json)
  - `specialist_multiapp` Live `eval64` (`23/64 = 35.9%`): [eval64-multiapp-summary.json](../output/stage2-specialists/eval64-multiapp-scout-20261128/eval64-multiapp-summary.json)
- **Stage 3A Generalist RL Control & Stage 3B LibreOffice Specialist Assets:**
  - Step 3.0 `pass@4` Diagnostic: [step30-comparison.json](../output/stage3-rl/step30-20261128/step30-comparison.json)
  - Generalist Control `eval64_rl_step_4` (`25/64 = 39.1%`, `+5/-8` vs `ep2`): [wave-summary.json](../output/stage3-rl/overnight-rloo-20261129-p5/waves/eval64_rl_step_4/wave-summary.json)
  - Zero-Overlap LibreOffice `synth814` Balanced Wave Manifest (`50 × 16`): [osworld-stage3-libreoffice-waves.json](../configs/eval/osworld-stage3-libreoffice-waves.json)
  - Online RL Core (`GRPO/RLOO + TIS + trajectory_mean + persistent AdamW`): [g1/training/online_rl/objective.py](../g1/training/online_rl/objective.py) · [learner.py](../g1/training/online_rl/learner.py) · [svd_merge.py](../g1/training/online_rl/svd_merge.py)
  - Orchestrator & Wave Prep: [run_overnight_rl.py](../scripts/eval/stage3_rl/run_overnight_rl.py) · [prepare_libreoffice_waves.py](../scripts/eval/stage3_rl/prepare_libreoffice_waves.py)
- **Chronological Run Log:** [docs/G1_RUN_LOG.md](G1_RUN_LOG.md)
- **Archived Historical Docs (Oct 25 – Nov 27):** [docs/archive/README.md](archive/README.md)
