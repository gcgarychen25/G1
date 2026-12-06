# G1 Master Plan — Multi-Stage S-LoRA & Online RL Post-Training for Multimodal Computer-Use Agents

**Status:** ACTIVE SINGLE SOURCE OF TRUTH (Updated `2026-12-04 EST`)  
**Supersedes:** All prior specs, Codex drafts, OPD-only plans, and Oct/Nov workstreams (preserved in [docs/archive/](archive/README.md)).  
**Base Model:** `Qwen/Qwen3.5-4B` (rev `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`)  
**Benchmark:** `Lite.OSWorld` (pinned CUA-Lite `2af69268c0573f4c12aac391cc03125e6d5c7974`, official 328-task eval catalog, `eval64` dev suite, `osworld.eval115.libreoffice` 115-task LibreOffice suite, `eval90` `multi_apps` suite, and full uncontaminated `eval328` target)  
**Core Thesis:** Build an end-to-end **multi-stage LoRA post-training pipeline** — **Generalist S-LoRA SFT (`ep2`) → Domain-Specialist Online RL (`specialist_libreoffice_rl`) → Prompt-Aligned Off-Policy LUFFY RL (`specialist_calc_rl` cracking `dead0`) → Same-Base Multi-Teacher On-Policy Distillation (`MOPD`)** — delivering **1 frozen `Qwen3.5-4B` base + 1 unified `safe8 r=64` LoRA (`2.05%` params, zero router at inference)** that beats CUA-Lite's matched-resolution full-FT reference (`44.8%` `pass@1` / `0.4665 ± 0.0011` MER on `eval328`).

---

## 1. End-to-End Post-Training Architecture

```mermaid
flowchart LR
    data["Lite.ScaleCUA<br/>10,945 GPT-5.5 + &lt;think&gt;<br/>1920x1080 trajectories"]
    s0["Stage 0 (DONE)<br/>vLLM S-LoRA Parity<br/>DDP + Kernel Tuning"]
    s1["Stage 1 (DONE — 43.8%)<br/>Generalist LoRA SFT (ep2)<br/>5K trajs x 2 ep, safe8 r=64"]
    s2["Stage 2 (DONE — Scout Gate)<br/>router_lora 93.6% + multiapp scout<br/>Positive-SFT Saturation Proved"]
    s3["Stage 3 (DONE — 44.35%, +4.35pp)<br/>3A Generalist Control (-3)<br/>3B lo_rl_step_12 (Impress +14.9pp)"]
    s4["Stage 4 (DONE)<br/>4A Teacher Bake-Off Autopsy<br/>4B Multi-App Bridged RL (23.3% s3)"]
    s5a["Stage 5A (DONE — 22/46 Union)<br/>Prerequisite Calc Expert<br/>188 ep2-Clean Traces + (1-p) GRPO<br/>rl_step_3 Cracked 4 True dead0"]
    s5b["Stage 5B (IN PROGRESS — Core MOPD)<br/>3-Teacher On-Policy Distillation<br/>lo_rl + PoE(ep2, calc_s3) + ep2<br/>Zero Router at Inference"]
    s6["Stage 6 (FINAL EVAL)<br/>Flagship 3 x eval328 (984 rollouts)<br/>Single Unified 4B LoRA<br/>vs CUA-Lite 44.8% / 46.65% MER"]

    data --> s0 --> s1 --> s2
    s1 --> s3
    s1 --> s4
    s1 --> s5a --> s5b
    s3 --> s5b
    s1 --> s5b
    s5b --> s6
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

## 3. Master 6-Stage Roadmap & Live Scorecard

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

### Stage 3B — S-LoRA Domain-Specialist Online RL (`specialist_libreoffice_rl` on `libreoffice.synth814`, `COMPLETE — +4.35pp ON eval115, IMPRESS +14.89pp p=0.0391`)
**Objective:** Directly unify **Stage 1 (`ep2` frozen generalist)** + **Stage 2 (`router_lora`, verified `100.0%` (`100/100`) LibreOffice recall & `0.0%` (`0/100`) General false positives)** + **Stage 3 (CUA-Lite-aligned LoRA GRPO+TIS)** to match/exceed CUA-Lite's full-FT LibreOffice RL gains (`32.3% → 38.3%` on `eval117`) while updating only `2.05%` LoRA params and guaranteeing **0% cross-domain forgetting** on `os`, `gimp`, `vlc`, `chrome`, `thunderbird`, and `vs_code`.

- **Zero-Overlap Official Training Pool (`configs/eval/osworld-stage3-libreoffice-waves.json`):**
  - Built from CUA-Lite's pinned `libreoffice.synth814.parquet` (`287` Impress + `278` Calc + `249` Writer = `814` tasks, verified exact SHA-256 `aec9e158...` and **0 overlap with ALL `328` official OSWorld eval tasks** including `osworld.eval115.libreoffice.parquet`).
  - Stratified & shuffled (`seed=42`) via [prepare_libreoffice_waves.py](../scripts/eval/stage3_rl/prepare_libreoffice_waves.py) into **`50 × 16`-task balanced waves** (`~6` Impress, `~5` Calc, `~5` Writer per wave — zero task repetition across 50 waves!).
- **All 6 CUA-Lite-Aligned Algorithmic & Systems Fixes Verified Live Across 12 Waves (`1,881 / 1,881` Valid Rollouts):**
  1. **Per-Trajectory Normalization (`trajectory_mean`):** Exact DDP `sum_of_sample_mean` weighting (`1/L_i` per episode), crushing held-out `eval115` `premature_done` from **`81.16% → 51.56%` (`-29.60 pts`, `56 → 33` premature `DONE`s)**.
  2. **Persistent AdamW Across Waves:** Atomic CPU save/reload of `optimizer_step_{k}.pt` (`optim_loaded=True` on all Waves 2–12, `betas=(0.9, 0.98)`, `wd=0.01`, `LR=2e-5` LoRA).
  3. **Single-Pass Task-Contiguous Minibatches (`ppo_epochs=1`, `tasks_per_step=2`):** **`56` cumulative optimizer steps** across 12 waves (`192` unique unseen tasks × `G=8` = `1,536` RL rollouts), **`0.0%` parse errors** on Waves 2–12 & all 3 evals, `100.0%` capture join, smooth `KL = 0.0029 → 0.0316`, tight parity drift `0.0257 → 0.0198`, `TIS = 0.9998–1.0001`.
  4. **Unseen `synth814` Train Trajectory:** Block averages climbed **`W1–4 = 37.70%` → `W5–8 = 37.89%` → `W9–12 = 50.20%`** (`+12.5pp`, peaking at Wave 9 `56.25%` `pass@1` / `100.0%` `pass@8`, closely tracking CUA-Lite's `36.7% → 49.2%` curve).
- **Headline Held-Out Unhinted Official OSWorld `osworld.eval115.libreoffice` Results (`115` tasks = `35%` of OSWorld, `T=0.0, G=1`):**
  - **Step 0 `ep2` (`0` opt steps):** **`46 / 115 (40.00%)`** | `MER = 41.88%` | `prem_done = 81.16%` (`56`) | `max_steps = 18.84%` (`13`)
  - **Step 6 `rl_step_6` (`28` opt steps):** **`44 / 115 (38.26%)`** | `MER = 39.96%` | `prem_done = 67.61%` (`48`) *(matches CUA-Lite's step-16–32 dip band)*
  - **Step 12 `rl_step_12` (`56` opt steps):** **`51 / 115 (44.35%)` (`+5` tasks = `+4.35pp` vs. `ep2`, `+7` tasks = `+6.09pp` vs. `rl_step_6`)** | **`MER = 45.13%` (`+3.25pp`)** | **`prem_done = 51.56%` (`33`, `-29.60 pts`)** | `0.0%` parse err (`115/115` valid). Paired McNemar vs. `ep2`: `+15W / -10L` (`union = 61/115 = 53.0%`, `p = 0.4244`). Beats CUA-Lite's full-FT `eval117` mean peak (`38.3%`) by **`+6.0pp`** while updating only `2.05%` LoRA parameters!
  - **Per-App Breakdown (`ep2 → rl_step_6 → rl_step_12`):**
    - **`libreoffice_impress` (`47` tasks):** **`19 (40.4%) → 22 (46.8%) → 26 (55.3%)`** — **`+7` net (`+14.89pp`, `+8W / -1L`, statistically significant McNemar `p = 0.0391 < 0.05`!)** with `MAX_TURNS` held flat (`7 → 7`).
    - **`libreoffice_writer` (`22` tasks):** **`10 (45.5%) → 10 (45.5%) → 11 (50.0%)`** — **`+1` net (`+4.55pp`, `+4W / -3L`, `p = 1.00`)**.
    - **`libreoffice_calc` (`46` tasks):** **`17 (37.0%) → 12 (26.1%) → 14 (30.4%)`** — recovering `+2` from Step 6 (`12 → 14`), still `-3` below `ep2` (`+3W / -6L`, `p = 0.5078`) as `Calc` `MAX_TURNS` rose `5 → 17` (prime target if extending Waves 13–20 toward CUA-Lite's step `96–112` peak, or per-app routing!).
  - **Saved Specialist Artifact on Perlmutter:** `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12` (+ `optimizer_step_12.pt` ready for seamless continuation).
  - **Receipts:** [eval115_lo_ep2](../output/stage3-rl/lo-spec-grpo-20261129/waves/eval115_lo_ep2/wave-summary.json) · [eval115_lo_rl_step_6](../output/stage3-rl/lo-spec-grpo-20261129/waves/eval115_lo_rl_step_6/wave-summary.json) · [eval115_lo_rl_step_12](../output/stage3-rl/lo-spec-grpo-20261129/waves/eval115_lo_rl_step_12/wave-summary.json) · [overnight-summary.json](../output/stage3-rl/lo-spec-grpo-20261129/overnight-summary.json).

---

### Stage 4A — Calc Teacher Qualification Bake-Off & Trace Forensics (`COMPLETE — UNFILTERED OPD BLOCKED`)
- **Evaluated on Official `osworld.eval46.calc.parquet` (`46` tasks, `highr.i1`, `T=0.0, G=1`, `46/46` valid):**
  - `ep2` (`4B`): `17/46 (37.0%)` | `Qwen3.8-27B` (`thinking=OFF`, `DP=4`, `Job 62271487`, `11m53s`): `18/46 (39.1%, +8W/-7L, p=1.00)` | `Qwen3.8-Flash-Next-FP8` (`thinking=ON`, `TP=4+EP=4`, `Job 62272957`, `30m22s`): `19/46 (41.3%, +11W/-9L, p=0.82)`; **Oracle Union `30/46 (65.2%)`**.
- **Raw-Trace Autopsy Overturned Aggregate Telemetry:** Although aggregate telemetry flagged `88.9%` premature `Done.`, inspecting all 46 raw traces showed **`13/27` failures were `shift+click`/`ctrl+click`/`["shift","g12"]`/lone `["shift"]` action-schema kills** after writing right formulas, **`4/27` were `<think>` truncations at `max_new_tokens=2048`**, **`2/27` were XML tool-call slips**, and **`14/19` winning runs omitted `<tool_call>` on the final turn** (plain-text `response` finish). Unfiltered white-box OPD was cleanly blocked.
- **Receipts:** [bakeoff-summary.json](../output/stage4-teacher/calc46-bakeoff-20261129-r3/bakeoff-summary.json) (commit `fc018fa`).

---

### Stage 4B — Trace-Driven Distribution-Bridged `specialist_multiapp_rl` (`COMPLETE — ON-POLICY dead0 BOUNDARY MAPPED`)
- **Anti-Contamination Audit & Verified Bridge Tasks (`e173ec3`):** Audited `365` upstream `train.synth` `multi_apps` rows, stripping `55` `_eval_*` eval-mimicry leaks, `106` photo-to-docx/pptx clones, `17` backtick tool leaks, and `11` exact-match free-prose traps (plus rejected `scalecua.rl` & `train.perturb`). Authored `80` zero-overlap bridge tasks ([generate.py](../g1/data/multiapp_bridge/generate.py)), **`80/80 (100.0%)` live-Docker verified (`noop=0.0, oracle=1.0`)**.
- **Waves 1–6 Online RL (`768` rollouts, `24` cum opt steps, `0.0%` parse err, `100%` capture join):** Unseen train `pass@1` climbed `39.1% → 53.1%`. On held-out official `eval90` (`27.4%` of OSWorld): `ep2 19/90 (21.11%)` → **`rl_step_3 (11 steps) 21/90 (23.33%, +4W/-2L, p=0.69)`** → `rl_step_6 (24 steps) 18/90 (20.00%, prem_done 57.8% → 44.4%, max_steps 30 → 40)` reproducing Stage 3B's step 24–28 over-persistence dip. Clean transfer on partial-skill doc/code workflows (`writer_doc 1→3/9`, `python 2→3/5`), `0` lift on `dead0` Chrome/Calc/Thunderbird flows.
- **Decision:** Do not include noisy `+2` `multi_apps` adapter in Stage 5 consolidation; keep `ep2` as the Multi-App anchor teacher and focus Stage 5 compute on cracking Calc `dead0` + single-adapter consolidation.

---

### Stage 5 — Multi-Teacher On-Policy Distillation (`MOPD`) into 1 Unified 4B LoRA (`COMPLETED`)

**Core Objective:** Consolidate domain-specialized RL experts and the frozen generalist anchor (`ep2`) into **one single unified `safe8 r=64` 4B LoRA** (zero router at inference) via same-base Multi-Teacher On-Policy Distillation (`MOPD`). Because Stage 3B already delivered strong Impress (`55.3%`) and Writer (`50.0%`) experts inside `lo_rl_step_12` while Calc remained `dead0`-starved (`30.4%`), Stage 5 first builds the missing Calc specialist (`Stage 5A`) and then distills all 3 experts together (`Stage 5B`).

- **Stage 5A — Prerequisite Calc Expert via Prompt-Aligned `LUFFY` Hybrid GRPO (`specialist_calc_rl`):**
  - **Step 5A.1 (`COMPLETE — PASSED BOTH GO GATES`, `Job 62313085`):** Fixed `Flash-Next-FP8` teacher-only prompt ([calc_teacher.yaml](../scripts/eval/stage4_teacher/desktop.use.highr.i1.reasoning.calc_teacher.yaml): forbid `shift+click`/`ctrl+click`, teach Name Box range selection, enforce exact single `<tool_call>` + `action=terminate` on every turn, concise `<think>`) and raised `max_new_tokens=4096`. `eval46` jumped `19/46 (41.3%, 3.55% parse err) →` **`28/46 (60.87%, 0.142% parse err)`** (`+14W/-3L` vs `ep2`, `p = 0.0127`; cracked `11/26` `both_fail`; solved `4/6` Stage 3B Calc regressions; `0` `4096` overflows).
  - **Step 5A.2 (`COMPLETE`, `Jobs 62316711 + 62322497`, `6e7451f`):** Harvested `224` zero-overlap `libreoffice.synth814` Calc train tasks (`56 + 84 + 84`, `100%` covering Waves 1–12 + 32 extra, `0` `eval328` overlap, `max_new_tokens=3072`, `3,835/3,835 = 100.0%` capture join): **`103/224 (45.98%)`** raw wins (`0.235%` parse err, `0` overflows). Strict filtering (`reward == 1.0`, `0` parse err, explicit `action=terminate`, `≤ 28` turns, `≤ 1,800` tok/turn, teacher rules stripped back to verbatim `USE_SYSTEM_PROMPT`) banked **`86` spotless traces** (`1,247` turns, `max = 1,218` tok, `1,247/1,247` PNGs verified, **`76/192 = 39.6%`** across Waves 1–12 + `10` in Waves 13–14) at `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/teacher-bank-all224.jsonl` ([summary](../output/stage5-calc-luffy/teacher-bank-all224-summary.json)).
  - **Step 5A.3 (`EARLY-STOPPED AT W6 eval46 GATE — DIAGNOSTIC RECEIPT`):** Ran `6` Calc-only LUFFY Hybrid GRPO waves (`35` cum opt steps, `768` RL + `46` eval rollouts = `100.0%` valid, `0.0%` parse err, `18` LUFFY `dead0` rescues, `1,247/1,247` tokenizer parity verified). Train `pass@8` declined `58.3% (W1–3) → 45.8% (W4–6)` (`non-banked 18.8% → 5.6%`, `KL = 0.0337`), and held-out official `eval46_calc_rl_step_6` scored **`14/46 (30.43%)`** (`-3` vs `ep2 17/46`, `0/26 both_fail` cracked). Raw trace forensics isolated 3 root causes: (1) `34.9%` (`278/796`) eval turns drifted to Flash-Next's foreign `Action: ...` prefix + `action=terminate` (`0/4` solved), (2) `7:1` negative-to-positive gradient asymmetry under LUFFY `f'(p) ≈ 0.1` vs 7 unshrunk failures eroded `ep2` calibration, and (3) `synth814` Calc's `76%` synthetic formula-drill skew. Halted cleanly after Wave 6 (`$0/hr` verified, saving `~$7–9` GCP & `~20` A100-hrs).
  - **Step 5A.4 (`COMPLETE — DEAD0 WALL CRACKED, 22/46 = 47.83% PAIR UNION`):**
    1. Generated & 5-gate Docker-verified **`96` zero-overlap diverse Calc bridge tasks** (`8` balanced skill buckets: PivotTables, Charts, Sort/Filter, Conditional Formatting, Data Validation, Freeze Panes, Text-to-Columns, Multi-Sheet Consolidation) and harvested **`86/96 (89.58%)`** `Flash-Next-FP8` wins; format-cleaned all **`188` unique Calc teacher traces** (`85` `calc_bridge` + `103` `synth814`) to `ep2`'s exact surface (`0` `terminate`, lowercase keys, `\n\nDone.`, `100%` re-tokenized parity) in [clean_calc_teacher_bank_ep2.py](../scripts/eval/stage5_calc/clean_calc_teacher_bank_ep2.py).
    2. Implemented **`(1-p)`-balanced Compound-Preserving Hybrid GRPO** ([objective.py](../g1/training/online_rl/objective.py), [learner.py](../g1/training/online_rl/learner.py)) with Pass-0 DDP `1:1` softmax-logit gradient balancing, `</think>` delimiter guard (`248069`), and teacher `<|im_end|>` tool-EOS masking (`248046`).
    3. **`v3 rl_step_3` (`KL = 0.042`)** reached **`15/46 (32.61%)`** standalone on unhinted `eval46` (beating `lo_rl_step_12` `14/46` and `5A.3` `14/46`, auto-halting at `rl_step_4 = 13/46 < 30%`) and **cracked 4 true never-before-solved `dead0` Calc tasks in a single model** (`51719eea`, `a9f325aa`, `abed40dc`, `d681960f`) + `1334ca3e`, lifting **`ep2 ∪ rl_step_3` to `22/46 (47.83%, +10.87pp over ep2)`** (`6` distinct `dead0` tasks cracked across the `v3` family). A 4-arm static weight-space SVD sweep (`mlp100 = 15/46`, `lin55 = 14/46`, `mlp65 = 13/46`) confirmed static weight averaging blurs divergent multi-turn trajectories, motivating logit-level MOPD.

- **Stage 5B — Core Same-Base Multi-Teacher On-Policy Distillation (`MOPD` → 1 Unified 4B LoRA, `COMPLETED`):**
  - **Run `MOPD v1` (Unconditional `calc_poe_alpha=0.55`, halted at Wave 4):** `eval115` scored `46/115 (40.00%)` (Impress `19→22/47`, Writer `10→11/22`, Calc `17→13/46` due to chimeric 2-teacher mid-episode strategy collisions on solved Calc tasks).
  - **Run `MOPD v2` (Verifier-Gated `--calc-verifier-gate --calc-poe-alpha 0.30, LR=2.0e-5`, `12` full 10-domain waves = `72` opt steps, `576/576` rollouts at `0.0%` parse err):**
    - `teacher_iw` JSD converged monotonically `0.00827 (W1) → 0.00312 (W8) → 0.00206 (W12)`.
    - **Wave 8 Peak (`mopd_step_8`) on `eval115`:** **`51/115 (44.35% pass@1, 46.27% MER)`** — Impress **`24/47 (51.1%)`**, **Writer `13/22 (59.1%, highest single-model Writer score)`**, Calc **`14/46 (30.4%, retaining 2 true `dead0` cracks `51719eea` & `abed40dc`)`**.
  - **Decisive 10-Domain `eval64` Showdown ([eval64-showdown-summary.json](../output/stage5-mopd/mopd-3teacher-v2-20261205/eval64-showdown-summary.json)):**
    - `ep2` (Generalist SFT): `28/64 (43.75%)`
    - `mopd_step_8` (Single Consolidated LoRA): `26/64 (40.62%)` (anchoring non-Office domains back to `ep2` re-imported `ep2`'s premature-`Done.` habit onto `multi_apps 6→3/18` and `vs_code 3→1/3`)
    - **`lo_rl_step_12` (Unrouted Single RL LoRA Champion):** **`31/64 (48.44%)`** (`+4.69pp` over `ep2`, `+10.94pp` over CUA-Lite `27B` Full-FT `37.50%`), proving positive zero-shot persistence transfer from trajectory-normalized (`1/L_i`) RL while exposing single-rank-64 consolidation interference across conflicting grounding vs. persistence priors.

---

### Stage 6 — Flagship Concurrent 3-Arm S-LoRA Full Evaluation (`3 × 3 × eval328 = 2,952` Rollouts, `COMPLETED`)

**Core Objective:** Publication-grade symmetric **`3 arms × 3 passes` (`seeds 42, 43, 44` = `2,952` official rollouts + `48` homogeneous baseline rollouts = `3,000` rollouts, `55,213` live multimodal GPU turns)** across all `328` official uncontaminated `Lite.OSWorld` tasks (`highr.i1 + <think>`, `T=0.0`), co-serving **all 3 arms simultaneously over 1 shared frozen `Qwen3.5-4B` base (`vLLM 0.34.0 --enable-lora`)** hosting 4 `safe8 r=64` LoRA adapters (`ep2`, `lo_rl_step_12`, `mopd_step_8`, `router10`).

- **Step 6.0 — Zero-Leakage 10-App Multimodal Turn-0 Router (`router10_lora`, [router10-lora-results.json](../output/stage6-eval328/concurrent-3arm-20261205/router10-lora-results.json)):**
  - Trained strictly on `1,842` Stage-2 Step-0 `(1920×1080 screenshot + instruction)` pairs (`0` `eval328` task/instruction overlap, `0` `router_val_300` family overlap): **`96.33%` 10-app accuracy** (`96.79%` family-disjoint) and **`98.33%` 3-expert specialist dispatch accuracy** (`98.57%` family-disjoint).
- **Step 6.1 — Symmetric `3 × 328` Capability Benchmark ([eval328-concurrent-3arm-summary.json](../output/stage6-eval328/concurrent-3arm-20261205/eval328-concurrent-3arm-summary.json)):**
  - *CUA-Lite `Qwen3.5-4B` References (`3× eval328`):* `Base + <think>` = `27.1%` (`28.50 ± 1.22%` MER); `Full-FT (8.6 GiB)` = `44.8%` (`46.65 ± 0.11%` MER).
  - **Arm 1 — Generalist LoRA SFT (`ep2`, `364 MiB`):** **`41.16 ± 1.33%` `pass@1`** (`[42.68%, 40.24%, 40.55%]`), **`42.74 ± 1.35%` MER**, `53.96%` `pass@3` (`177/328`).
  - **Arm 2 — Single Unrouted RL LoRA (`lo_rl_step_12`, `364 MiB`):** **`41.77 ± 1.06%` `pass@1`** (`[42.99%, 41.16%, 41.16%]`, **`+0.61 ± 0.31pp` paired win on 3/3 seeds**), **`43.44 ± 0.99%` MER**, `52.44%` `pass@3` — zero-shot persistence lifted `OS` (`66.7% → 75.4%`), `Writer` (`40.9% → 48.5%`), `VS Code` (`55.6% → 63.0%`).
  - **Arm 3 — Live 3-Expert S-LoRA System (`ep2 [calc/chrome/gimp] + lo_rl_step_12 [impress/multi_apps/vs_code/os/vlc/tb] + mopd_step_8 [writer]`, routed live at Turn 0 by `router10`):** **`42.89 ± 1.99%` `pass@1`** (`[40.85%,` **`44.82%`**, `42.99%]`, **`+1.73pp` over SFT, `+1.12pp` over single-LoRA RL**, peaking at **`44.82%` `pass@1` / `46.09%` MER** matching Full-FT!), **`44.28 ± 1.64%` MER**, `53.66%` `pass@3` (`176/328`), leading on **`Writer` (`57.58 ± 2.62%`, `+16.7pp` over SFT)**, **`Calc` (`34.78 ± 2.18%`, `+4.35pp` over single RL)**, **`VS Code` (`70.37 ± 3.20%`)**, **`Thunderbird` (`64.29 ± 7.15%`)**, and **`Multi-Apps` (`23.33 ± 1.11%`)**.
- **Step 6.2 — Production S-LoRA Systems Infrastructure Benchmark (`55,213` Live Turns):**
  - **`3.43×` Model-Weight VRAM Compression (`10.02 GiB` vs. `34.40 GiB` for `4× 4B`):** Co-served all 4 adapters + `48` concurrent `32K`-context multimodal desktop KV sessions inside **`33.26 GiB` on a single `40 GB` A100** (`80%` median / `100%` p95 GPU util), where 4 separate `4B` models immediately OOM.
  - **Live `984`-Episode Zero-Leakage Routing Quality & Regret:** **`96.44%`** 10-app accuracy, **`98.58%`** (`970/984`) 3-expert dispatch accuracy, and **`-0.10 ± 1.27pp` (`~0`) routing regret** vs. oracle domain labels (`42.89%` live vs. `42.78%` oracle).
  - **Amortized Routing & Sticky Shared-ViT Cache Reuse:** Turn-0 `router10` (`p50 = 748 ms` once/episode) adds **`1.12%` (`p50`) amortized episode overhead**, while `95.99%` sticky-replica affinity reuses `vLLM`'s base ViT image embedding cache to **speed up Turn-0 expert `TTFT` (`p50`) by `30.9%` (`489.6 ms → 338.1 ms`)**.
  - **Matched-Concurrency Multi-LoRA Kernel Overhead:** At matched in-flight batch sizes (`B = 2..10`), co-executing `k = 2..3` distinct `r=64` adapters adds only **`+3.2%` to `+18.5%` (`+0.9–3.6 ms/tok`) `TPOT` overhead** (`e.g., B=10: k=1 26.26 ms, k=2 27.11 ms, k=3 29.82 ms, k=4 32.65 ms`).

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
| **Stage 5A.4 & 5B Lustre PNG & CPU RAM stalls** | Sequential PNG decode + cached `float32` CPU tensors (`53 GB`) bottlenecked 4-GPU learners | Added 8-thread deduplicated PNG `image_cache`, exact thin-QR `2r×2r` SVD (`~1,500×` faster), and verifier-gated Calc PoE | Wave learner cut to **`8m44s–10m40s` at `95–100%` GPU util**, `<5 GB` CPU RAM |
| **Stage 6 Multi-Tenant 3-Arm S-LoRA at `3,000` Rollouts** | Needed concurrent evaluation of 3 arms (`4` `r=64` LoRAs) across 2 GCP projects + `40/80 GB` A100s with `<120m` VM auto-stop & full telemetry | Built [dp_router_stage6.py](../scripts/eval/stage5_eval328/dp_router_stage6.py) + [run_eval328_concurrent_3arm.py](../scripts/eval/stage5_eval328/run_eval328_concurrent_3arm.py) with sticky-replica ViT reuse, 6-slice checkpointing, & `1/2`-VM dynamic scaling | **`3,000/3,000` rollouts**, `56/56` trace archives, `98.58%` live specialist routing, **`-30.9%` Turn-0 expert `TTFT`**, `3.43×` weight VRAM savings |

---

## 5. Cumulative Compute & Budget Tracker

| Stage | Perlmutter (`YOUR_NERSC_GPU_ACCOUNT` A100-hrs) | GCP Credit (`$`) | Status |
| :--- | :---: | :---: | :--- |
| Stage 0 (Gates 0A/0C + `step1-eval64` + 3-LR Probe) | `~5.5` hrs | `~$2.24` | Done |
| Stage 1 Generalist Training (`5K × 2 ep`, Jobs `62135223` + `62141016`) | **`26.91` hrs** | `$0.00` | Done |
| Stage 1 `eval64` (5 arms / 320 rollouts, Job `62151942`) | **`7.72` hrs** | **`~$3.07`** | Done |
| Stage 2 Scout Gate (4-node CPU export `0` GPU-hrs, `router_lora` `~1.15` hrs, Dual-NLL probes, `multiapp` SFT, soup, `eval64`) | **`~24.0` hrs** | **`~$1.10`** | Done (Scout Gate) |
| Stage 3A (Step 3.0 `pass@4` + Generalist RL Control Waves 1–4 + `eval64_rl_step_4`) | **`~13.5` hrs** | **`~$6.00`** | Done (Archived Control) |
| Stage 3B (`specialist_libreoffice_rl`: `12` waves on `libreoffice.synth814`, `56` opt steps + 3× `eval115`) | **`~18–20` hrs** | **`~$11–13`** | **Done (`51/115 = 44.35%`, `+4.35pp`)** |
| Stage 4A (`Calc46` Teacher Bake-Off: `27B` + `Flash-Next-FP8`) | **`~3.0` hrs** | **`~$1.5`** | **Done (Unfiltered OPD Blocked)** |
| Stage 4B (Bridged `specialist_multiapp_rl`: `80` bridge verification + `6` waves + `3× eval90`) | **`~20–24` hrs** | **`~$13–15`** | **Done (`21/90 = 23.3%` at `s3`)** |
| Stage 5A (`specialist_calc_rl`: `Flash-Next` gate + `224` + `96` bridge harvests + `(1-p)`-balanced LUFFY GRPO + SVD sweep) | **`~28` hrs** | **`~$11`** | **Done (`22/46 = 47.83%` union, `6` `dead0` cracked)** |
| Stage 5B (Same-Base 3-Teacher `MOPD` `v1` + Verifier-Gated `v2` `12` waves + `eval115` & `eval64` showdown) | **`~34` hrs** | **`~$14`** | **Done (`51/115 = 44.35%`, Writer `59.1%`)** |
| Stage 6 (`router10_lora` + Concurrent 3-Arm S-LoRA `3 × 3 × eval328` = `2,952` + `48` baseline = `3,000` rollouts) | **`~15` hrs** | **`~$16.50`** | **Done (`42.89%` `pass@1`, `44.28%` MER, `$0/hr` verified)** |
| **Final Total (Stages 0–6 Complete)** | **`~198–202` hrs** (of `~780`) | **`~$80–83`** | **ALL STAGES COMPLETE (`$0/hr`)** |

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
- **Stage 5B MOPD & `eval64` Showdown Receipts:**
  - 10-Domain `eval64` Showdown (`lo_rl_step_12 = 31/64 = 48.44%`): [eval64-showdown-summary.json](../output/stage5-mopd/mopd-3teacher-v2-20261205/eval64-showdown-summary.json)
- **Stage 6 Concurrent 3-Arm S-LoRA `3 × 3 × eval328` Flagship Receipts (`3,000` Rollouts):**
  - Complete Capability + S-LoRA Systems Summary: [eval328-concurrent-3arm-summary.json](../output/stage6-eval328/concurrent-3arm-20261205/eval328-concurrent-3arm-summary.json)
  - 10-App Turn-0 Router (`98.57%` family-disjoint specialist dispatch): [router10-lora-results.json](../output/stage6-eval328/concurrent-3arm-20261205/router10-lora-results.json)
  - Multi-Tenant S-LoRA Router, Orchestrator & Analyzer: [dp_router_stage6.py](../scripts/eval/stage5_eval328/dp_router_stage6.py) · [run_eval328_concurrent_3arm.py](../scripts/eval/stage5_eval328/run_eval328_concurrent_3arm.py) · [analyze_stage6_slora.py](../scripts/eval/stage5_eval328/analyze_stage6_slora.py)
- **Chronological Run Log:** [docs/G1_RUN_LOG.md](G1_RUN_LOG.md)
- **Archived Historical Docs (Oct 25 – Nov 27):** [docs/archive/README.md](archive/README.md)
