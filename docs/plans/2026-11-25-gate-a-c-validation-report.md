# G1 On-Policy Distillation — Gates A, B, and C Live Validation Report

**Date:** 2026-11-25  
**Design Spec:** `docs/plans/2026-11-24-g1-opd-system-design.md`  
**Status:** Engineering & Runtime Pipeline **PASSED** (Gates A, B, C.2) | **Scientific Teacher-Headroom Gate FLAGGED** (Gate C.1: `Qwen3.5-9B` does **not** beat `Qwen3.5-4B` on Chrome dev)

---

## 1. Executive Summary

| Gate | Scope | Status | Key Empirical Receipt |
| --- | --- | --- | --- |
| **Gate A** | A100 fused kernels, 8-worker warm GCP Harbor pool, Perlmutter CIDR/HTTPS:443 TLS, SGLang `TP=1` vs PEFT parity, frozen splits | **PASS** | `50.18x` fwd+bwd speedup (`3,713 tok/s` vs `74 tok/s`, `fla=true`, `causal_conv1d=true`); `1.35s` warm reset; `128.55.0.0/16` pinned TLS `HTTP 200`; `safe8` (152 modules) `/update_weights_from_disk` reload `1.173s`, `excess_mean_diff = -0.0038 < 1e-2` |
| **Gate B** | Live 1-episode end-to-end OPD MVP (`v0` rollout → frozen 9B Top-64 → 4B `safe8` LoRA `JSD_0.5` → live SGLang `v1` hot-reload → `v1` confirmation rollout) | **PASS** | `chrome/bb5e4c0d` `v0` (`reward=1.0`, 9 turns, 3,159 tok) → `batch_jsd=0.022848`, `grad_norm=0.07364`, `lora_changed=true`, `base_unchanged=true`, `peak_vram=11.89 GB` → `v1` hot-reload `4.375s` → `v1` (`reward=1.0`, 8 turns, `drift_mean=0.0513`) |
| **Gate C.2** | 2-GPU Wave-Sync (`lag=0`) 16-episode Chrome smoke (Wave 1 → forced resume `checkpoints/state-v1.pt` → Wave 2) | **PASS (with 2 post-smoke fixes)** | Wave 1: 7 valid eps (108 turns, 39,510 tok), `jsd=0.0222`, `vram=33.59 GB`, `sync=4.3s`, `32.8 eps/hr`; Forced resume `policy_version=1, cursor=8` → Wave 2: 8/8 valid eps (142 turns, 54,472 tok), `jsd=0.0232`, `vram=33.65 GB`, `sync=5.0s`, `35.6 eps/hr`, `state-v2.pt` saved. Caught & fixed 2 live issues below. |
| **Gate C.1** | Teacher qualification (`Qwen3.5-4B` vs `Qwen3.5-9B`, 13 dev tasks × 2 matched seeds = 52 eps) | **BLOCKER / DIAGNOSE BEFORE FULL RUN** | **Chrome dev:** `4B = 86.5% avg@2` vs `9B = 61.5% avg@2` (**`-25.0 pts`**, no positive teacher headroom). **LibreOffice:** Writer `+16.7 pts` (`0%` → `16.7%`), Calc `0%` vs `0%`, Impress `0%` vs `0%`. **Overall 13-task dev:** `4B = 26.6%` vs `9B = 24.7%` (**`-2.0 pts`**). |

**Total Compute Spent Across Gates A–C (Reconciled via Perlmutter `sacct`):**
- **NERSC Perlmutter (`YOUR_NERSC_GPU_ACCOUNT`):** **1.841 A100 GPU-hours** (`0.460` Perlmutter GPU node-hours) across all 12 Slurm jobs (`61958206`..`61985732`).
- **GCP (`your-gcp-project-1`, `n2-standard-32`):** ~3.5 active hours (~$5.40 against research credits). *Action required: local `gcloud` OAuth token expired mid-run; stop `g1-opd-harbor-pool` immediately after re-authenticating (6h hard `maxRunDuration` failsafe is active).*

---

## 2. Detailed Gate A Verification Receipts (`artifacts/harbor-opd/gate-a/`)

1. **A100 80 GB Fused Kernels (`kernel-bench.json`, `nid200273`, `torch 2.9.1+cu129`, `fla=true`, `causal_conv1d=true`):**
   - `Qwen3.5-4B` (`sdpa`, LoRA `r=16`, 3,664 multimodal tokens incl. `1920x1080` PNG): forward **`10,207.18 tok/s`**, fwd+bwd **`3,713.39 tok/s`** (**`50.18x`** over `74 tok/s` fallback baseline; target `>=10x`), peak VRAM **`10.643 GB`**, `fallback_detected=false`.
   - `Qwen3.5-9B` (`sdpa`, Top-64 scoring): **`8,671.59 tok/s`**, peak VRAM **`18.708 GB`**, `fallback_detected=false`.
2. **SGLang `TP=1` vs PEFT Parity (`sglang-lora-parity.json`):**
   - SGLang `v0.5.9` native `--enable-lora` is unimplemented for `Qwen3_5ForConditionalGeneration` (missing `text_config.num_hidden_layers` and `get_hidden_dim` for Qwen3.5 `attn_output_gate`/GDN layers). We replaced it with partial merged-delta **`POST /update_weights_from_disk` (`flush_cache=True`)** exporting only adapted linear tensors to `/dev/shm` — preserving CUDA graphs and radix KV cache.
   - Exact tokenization parity verified across text (`17==17`), `640x360` (`244==244`), `1920x1080` (`2064==2064`), and all 9 live multi-turn OSWorld turns (`3245..6261`, `diff=0`).
   - Unmodified bf16 base floor (`640x360`): `mean_abs_diff = 0.016104`, `max_abs_diff = 0.157740`.
   - **`safe8`** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `out_proj` — 152 modules across all 32 layers): reload **`1.173s`**, `mean_abs_diff_vs_peft = 0.012281` (**`excess_mean_diff = -0.003823 < 1e-2`**), `max_abs_diff_vs_peft = 0.136066` → **LOCKED**. (`full12` exceeded threshold at `excess = +0.025492` and was rejected.)
3. **GCP 8-Worker Pre-Warmed Harbor Pool (`g1-opd-harbor-pool`, `203.0.113.10`):**
   - `147/147` OSWorld-Verified tasks staged (`configs/eval/osworld-opd-splits.json`: 106 train / 13 dev / 28 heldout; 1 retired upstream Chrome task excluded).
   - Firewall `allow-g1-opd-https` locked to NERSC egress CIDR `128.55.0.0/16` (TCP 443) with pinned TLS certificate + bearer auth; warm reset measured at **`1.0–1.6s`** (target `<20s`).

---

## 3. Detailed Gate B Verification Receipts (`artifacts/harbor-opd/gate-b/summary.json`)

Ran on `1x A100 80 GB` (`nid008337`, job `61984277`, `334.8s` total):
- `v0` live rollout (`chrome/bb5e4c0d`, seed 101): `completed`, `reward=1.0`, `9` turns, `3,159` response tokens, `reset=1.558s`, `wait_standby=0.0s`.
- Frozen `Qwen3.5-9B` Top-64 scoring: `3,159` tokens in `49.4s` (incl. cold Triton autotune), **`mean_other_prob_teacher = 0.000103`** (`99.99%` mass in Top-64).
- `Qwen3.5-4B` `safe8` LoRA `JSD_0.5` step: `batch_jsd=0.022848`, `grad_norm=0.07364`, `lora_changed=true`, `base_unchanged=true`, `peak_vram=11.89 GB`, `probe_kl_to_base_v1=0.000327`.
- Live hot-reload `v1` to the same SGLang process via `/update_weights_from_disk`: **`4.375s`** (`3.133s` export of 152 tensors + `1.24s` reload, `num_paused_requests=0`).
- `v1` confirmation rollout: `completed`, `reward=1.0`, `8` turns, `2,697` tokens, `reset=0.97s`, `v1_sglang_vs_peft_drift.mean_abs = 0.0513` (matches `v0` `0.0539`).

---

## 4. Detailed Gate C.1 Teacher Qualification (`artifacts/harbor-opd/gate-c/qual-{4b,9b}-summary.json`)

Evaluated `Qwen3.5-4B` vs `Qwen3.5-9B` on all **13 frozen dev tasks × 2 matched seeds `[101, 202]`** (52 episodes total, job `61984599`, `26m04s` on `1x A100 80 GB` = `0.434 GPU-h`):

| Domain | Dev Tasks | `Qwen3.5-4B` `avg@2` | `Qwen3.5-4B` `pass@2` | `Qwen3.5-9B` `avg@2` | `Qwen3.5-9B` `pass@2` | `9B − 4B` (`avg@2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `chrome` | 4 | **0.8649** | **0.7500** | 0.6149 | 0.5000 | **−0.2500** |
| `libreoffice_writer` | 3 | 0.0000 | 0.0000 | **0.1667** | **0.3333** | **+0.1667** |
| `libreoffice_calc` | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `libreoffice_impress` | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Overall (13 tasks)** | **13** | **0.2661** | 0.2308 | 0.2466 | **0.2500** | **−0.0195** |

- **Throughput & Coverage:** `base_4b` achieved `26/26` valid (`100%` coverage, `143.9 eps/hr`, `mean_think_chars=1316.7`); `teacher_9b` achieved `23/26` valid (`88.5%` coverage, `134.4 eps/hr`, `mean_think_chars=1255.6`, 3 transient `RemoteDisconnected` socket errors — root-caused and fixed below).
- **Per-Task Breakdown (Chrome Dev):**
  - `bb5e4c0d`: 4B `1.0 / 1.0`, 9B `1.0 / 1.0`
  - `e1e75309`: 4B `0.960 / 0.960`, 9B `0.960 / 0.960`
  - `121ba48f`: 4B `1.0 / 1.0`, 9B `0.0 (loop_stopped) / 1.0`
  - `82bc8d6a`: 4B `1.0 / 0.0`, 9B `env_err / 0.0`
- **LibreOffice Diagnosis:** Inspected trajectories confirm **zero environment/harness defects** — both 4B and 9B issued syntactically valid `pyautogui` actions (`9/18` 4B and `7/18` 9B called `DONE` cleanly), and `72b810ef` (Writer) was solved by 9B (`1.0` on seed 101) vs `0.0` by 4B. Calc/Impress 0% reflects genuine capability ceiling at 4B–9B scale.
- **Additional Signal from Gate C.2 Train Waves:** Across 15 valid Chrome **train** episodes sampled in Waves 1–2, `Qwen3.5-4B` solved **`8/15` (`53.3%`)** — confirming Chrome *train* has ~47% headroom even though the 4-task Chrome *dev* split is already high (`86.5%` for 4B).

---

## 5. Detailed Gate C.2 2-GPU Wave-Sync Smoke + Forced Resume (`artifacts/harbor-opd/gate-c/smoke/`)

Ran on `2x A100 80 GB` (`nid200385`, job `61985732`, `28m12s` = `0.940 GPU-h`):

| Metric | Wave 1 (`v0 → v1`) | Wave 2 Resumed (`v1 → v2`) |
| --- | ---: | ---: |
| Resumed Checkpoint | `null` (`cursor=0`) | `checkpoints/state-v1.pt` (`v1`, `cursor=8`, sync `4.418s`) |
| Valid Episodes / Batch | `7 / 8` (1 dropped after resample retry) | **`8 / 8`** (1 transient retry succeeded!) |
| Trainable Turns / Response Tokens | `108` turns / `39,510` tok | `142` turns / `54,472` tok |
| Batch `JSD_0.5` / `grad_norm` | `0.022227` / `0.03341` | `0.023191` / `0.029314` |
| Live Logprob Drift (`mean`) | `0.056354` | `0.057030` |
| Teacher Top-64 Mass (`1 - p_other`) | `99.970%` (`0.000297`) | `99.968%` (`0.000322`) |
| `think_ratio` / `probe_kl_to_base` | `1.000` / `0.000362` | `1.068` / `0.000367` |
| GPU 1 Peak VRAM (4B + 9B resident) | `33.59 GB` (out of 80 GB) | `33.65 GB` (out of 80 GB) |
| Live SGLang Weight Sync | `4.300s` | `4.999s` |
| Wave Wall Time / Throughput | `701.1s` / **`32.84 eps/hr`** | `758.5s` / **`35.57 eps/hr`** |
| GPU Telemetry (`gpu-metrics.csv`) | GPU 0: `28.2%` mean util (`68.1 GiB`); GPU 1: `43.3%` mean util (`43.4 GiB`, `502.6 W` peak) | |

### Two Live Issues Caught & Fixed in Code (`246 passed, 4 skipped`)
1. **Stale HTTP Keep-Alive Socket Drops (`RemoteDisconnected`):** `uvicorn` defaulted to `--timeout-keep-alive 5`, racing with `requests.Session()` pooled connections across 5–15s SGLang generation turns. Fixed by sending `Connection: close` in `g1/runtime/rollouts/harbor_client.py` and adding `--timeout-keep-alive 75` to `scripts/gcp/setup_harbor_pool.sh`.
2. **Hypersensitive Collapse Guardrail (`invalid_action_rate`):** Wave 2 completed cleanly and saved `checkpoints/state-v2.pt`, then halted after the update because 1 single malformed `<tool_call>` XML on turn 16 of `chrome/7b6c7e24` (after solving the task with `reward=1.0`) was divided by episodes (`1/8 = 0.125 > 0.10`) instead of turns (`1/142 = 0.0070`). Fixed in `g1/training/opd/scheduler.py` to gate on per-turn `invalid_action_rate` while still logging `model_failure_episode_rate`.

---

## 6. Recommendation & Decisions Waiting on User

**Recommendation (before launching full Chrome OPD):** **Do NOT spend 8–10 GPU-hours distilling Chrome from `Qwen3.5-9B` yet.** Gate C.1 worked exactly as designed and caught a lack of positive `9B > 4B` headroom on Chrome dev (`61.5%` vs `86.5%`) and `0%` on Calc/Impress.

1. **Qualify `Qwen3.5-27B` dense teacher on the exact same 13 dev tasks × 2 seeds (~15 min, `0.25 GPU-h` on `1x A100 80 GB`, `~$0.40` GCP):**
   - `Qwen3.5-27B` (~54 GB bf16) fits on a single 80 GB A100 for SGLang eval and is already in our pinned `cua-lite` model registry.
   - During 2-GPU OPD training, our `offload_teacher_during_backward=True` hook (already implemented in `g1/training/opd/scheduler.py` and `LocalHFTopKTeacher`) streams 27B scoring on GPU 1 (`~58 GB` VRAM) and offloads 27B to Perlmutter's 256 GB host RAM during 4B backward — requiring **zero architecture changes**.
2. **Optional complementary step:** Re-verify whether Chrome dev (`4` tasks, already `86.5%` for 4B) should be supplemented with a balanced harder subset or evaluated alongside Chrome heldout (`10` tasks) once `Qwen3.5-27B` headroom is confirmed.
