# Codex Handoff: G1 On-Policy Distillation (`Qwen3.5-4B` ← `Qwen3.8-27B`)

**Date:** 2026-11-25  
**Repo:** `/path/to/G1` (`main`)  
**Related Docs:**
- Approved Design Spec: `docs/plans/2026-11-24-g1-opd-system-design.md`
- Gate A–C Validation Report: `docs/plans/2026-11-25-gate-a-c-validation-report.md`
- Frozen Splits Manifest: `configs/eval/osworld-opd-splits.json` (`106` train / `13` dev / `28` heldout = `147` tasks)
- Local Telemetry Receipts: `artifacts/harbor-opd/{gate-a,gate-b,gate-c}/`

---

## 1. Current State & Billing Safety

- **Pipeline Status:** **Gates A, B, and C.2 PASSED live** (`246 passed, 4 skipped` unit tests). Total NERSC spend across all 12 Gate A–C Slurm jobs = **`1.841` A100 GPU-hours** (`0.460` node-hours).
- **Why We Paused Before Gate D:** Gate C.1 (`Qwen3.5-4B` vs `Qwen3.5-9B`, 13 dev tasks × 2 seeds) showed `Qwen3.5-9B` lacks teacher headroom (`24.7%` vs `26.6%` overall; **Chrome dev `61.5%` vs `86.5%` (`-25.0 pts`)**, LibreOffice Calc `0%` vs `0%`, Impress `0%` vs `0%`, only Writer `+16.7 pts`).
- **Agreed Direction (Approved by maintainer):** Replace `Qwen3.5-9B` teacher with **`Qwen/Qwen3.8-27B` (BF16)** (`84.3%` OSWorld-Verified vs `56.2%` for `Qwen3.5-27B`), qualify it on the 13 frozen dev tasks + hard Chrome tasks, and **stop midway if live eval trajectories look wrong**.
- **Active Billing Right Now:**
  - **NERSC Perlmutter (`YOUR_NERSC_USER@perlmutter.nersc.gov`, account `YOUR_NERSC_GPU_ACCOUNT`):** `0` Slurm jobs running (`$0` GPU-h). A login-node background download of `Qwen/Qwen3.8-27B` (BF16, 32 files, ~54 GB) was started into `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B` (0 GPU-h).
  - **GCP (`your-gcp-project-1`, `us-central1-a`):** All VMs **`TERMINATED`** (`$0/hr` compute). Local `gcloud` auth was refreshed at 1:12 PM EST.
    - VM: `g1-opd-harbor-pool` (`n2-standard-32`, `$1.55/hr` when running, 6h `maxRunDuration` failsafe, static IP `203.0.113.10`, 200 GB `pd-balanced` disk with prebuilt `g1-harbor-osworld:39c2219a` + 147 staged tasks).
    - Firewall `allow-g1-opd-https`: TCP 443 locked to NERSC CIDR `128.55.0.0/16`.
    - **HARD RULE:** NEVER leave `g1-opd-harbor-pool` running when no eval/train job is actively hitting it. Always run `.venv/bin/python scripts/gcp/provision_opd_pool.py stop` and verify `"status": "TERMINATED"`.

---

## 2. Verified `Qwen/Qwen3.8-27B` White-Box OPD Compatibility

Directly verified by diffing `Qwen/Qwen3.5-4B` vs `Qwen/Qwen3.8-27B` from Hugging Face:
- **Model Class & Config:** Identical `Qwen3_5ForConditionalGeneration` (`model_type: qwen3_5`, `vocab_size: 248320`, `64` layers, `hidden_size: 5120`, `image_token_id: 248056`, `video_token_id: 248057`). Note `"output_gate_type": "swish"` in `config.json` is descriptive metadata for GDN's SiLU-gated RMSNorm and is ignored by `modeling_qwen3_5.py`.
- **Image/Video Preprocessor:** `preprocessor_config.json` (`sha256=27225450ac9c6529`) is **byte-for-byte identical** to `Qwen/Qwen3.5-4B`.
- **Tokenizer (`tokenizer.json`):** `model.vocab`, `model.merges`, `pre_tokenizer`, `normalizer`, and `decoder` are **100% identical**. Only 7 audio tokens (`248070..248076`) were added; all text/GUI/vision token IDs (`0..248069`) align 1-to-1.
- **Chat Template (`chat_template.jinja`):** Adds a `reasoning_effort` system line for `xhigh`/`low`, and emits **empty (`''`) for `medium`** — matching `Qwen3.5-4B`'s exact system prompt with zero prefix mismatch during teacher scoring.
- **CRITICAL `cua-lite` PROMPT-SPACE NOTE:**
  - In `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/cua-lite/lite/agents/factory.py`:
    - `"Qwen/Qwen3.5-4B"` → `agent_id="qwen3_5"` (18-action `Qwen3_5DesktopActionSpace`).
    - `"Qwen/Qwen3.8-27B"` → `agent_id="qwen3_8"` (19-action `Qwen3_8DesktopActionSpace`, `call_user` replaces `answer`).
  - Because white-box OPD scores **`Qwen3.5-4B`'s rollouts conditioned on `qwen3_5`'s prompt & action space**, qualify `Qwen/Qwen3.8-27B` **first with `--agent-model-id Qwen/Qwen3.5-4B`** (exact prompt/action parity with student!). Monitor the first 3–5 completed episodes live: if `Qwen3.8-27B` emits parse errors or poor rewards under `qwen3_5`'s prompt, stop early and compare against native `--agent-model-id Qwen/Qwen3.8-27B`.

---

## 3. 1-GPU vs 2-GPU Decision (Empirically Reconciled from Gate C.2)

We evaluated whether 1 GPU suffices for `Qwen3.8-27B` teacher OPD. Exact comparison using Gate C.2 measured timings (`rollout ~6m`, `4B bwd ~6m`, projected `27B prefill ~6.5m` per 8-episode wave):

| Mode | Wall / Wave | NERSC GPU-h / 20 Waves | GCP Cost / 20 Waves | Engineering Risk |
| --- | ---: | ---: | ---: | --- |
| **Gate C.1 Eval Only (`1× A100 80 GB`)** | — | **~0.3–0.4 GPU-h** | **~$0.50** | Zero (`54 GB` weights + `~24 GB` KV/Mamba cache fits on 1 A100) |
| **Gate D Train: `2× A100 80 GB` (Recommended)** | **~12.5 min** (`rollout ∥ 27B score` + `4B bwd`) | **~8.3 GPU-h** (4% of 200 GPU-h) | **~$6.50** (fits 1× 6h GCP boot) | **Zero new code** — flip `"offload_teacher_during_backward": true` (already in `scheduler.py` + `LocalHFTopKTeacher.offload_to_cpu()`) |
| **Gate D Train: `1× A100 80 GB` (Sleep/Offload)** | ~18.8 min (serial `rollout → 27B → 4B`) | ~6.3 GPU-h (-25%) | ~$9.75 (+50%, >6h boot cap) | High — requires implementing & testing SGLang `--enable-memory-saver` sleep/wake + `/update_weights_from_disk` |

**Recommendation:** Use **`1× A100 80 GB`** for Gate C.1 qualification, and **`2× A100 80 GB` + `"offload_teacher_during_backward": true`** for Gate D training (protects the tighter `$40` GCP credit cap and avoids SGLang sleep/wake debugging).

---

## 4. Perlmutter & GCP Runtime Reference (Critical Gotchas)

- **Perlmutter paths:**
  - Repo: `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/G1`
  - Pinned `cua-lite` (`2af69268c0573f4c12aac391cc03125e6d5c7974`): `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/cua-lite`
  - Training venv (`torch 2.9.1+cu129`, `transformers 5.24.1`, `peft 0.18.1`, `fla 0.6.0`, `causal-conv1d 1.7.0`): `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv`
  - SGLang image: `docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64` (note: if `v0.5.9` rejects `Qwen3.8-27B`, pull `docker.io/lmsysorg/sglang:latest` / `v0.5.19+` for eval only)
  - Models: `4B` at `/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B`; `9B` at `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.5-9B`; **`27B` at `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B`**
  - TLS & Token: `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/harbor-tls.crt` and `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/.pool.token` (`chmod 600`)
- **Perlmutter Slurm/Podman Gotchas (DO NOT VIOLATE):**
  - Always pass `--account=YOUR_NERSC_GPU_ACCOUNT --qos=shared_interactive --constraint="gpu&hbm80g"`.
  - Perlmutter requires **32 logical CPUs per GPU** (`--cpus-per-task=32` for `--gpus=1`; `--cpus-per-task=64` for `--gpus=2`).
  - NEVER pass `--shm-size` alongside `--ipc=host` in `podman-hpc` (fails immediately).
  - Live policy sync uses partial merged-delta `/update_weights_from_disk` on locked **`safe8`** targets (152 modules, 32 layers) — SGLang `v0.5.9` `--enable-lora` is broken on `Qwen3_5ForConditionalGeneration`.

---

## 5. Step-by-Step Next Actions for Codex

### Step 0: Verify / Resume `Qwen/Qwen3.8-27B` Download on Perlmutter Login Node (`0 GPU-h`, `$0` GCP)
```bash
ssh -o BatchMode=yes YOUR_NERSC_USER@perlmutter.nersc.gov 'du -sh /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B && ls /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B/*.safetensors | wc -l'
```
If incomplete (expect ~54 GB, check `model.safetensors.index.json` shard count), re-run the idempotent `snapshot_download` on a Perlmutter login node (`podman-hpc run --rm -v /pscratch/sd/u/YOUR_NERSC_USER/g1-opd:/work docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64 /work/train-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3.8-27B", local_dir="/work/Qwen3.8-27B", max_workers=8)'`).

### Step 1: 2-Minute `1× A100` Load, SGLang Launch & CPU-Offload Smoke Check (`~0.04 GPU-h`, `$0` GCP!)
Before booting GCP, verify on `1× A100 80 GB` (`--cpus-per-task=32 --time=00:15:00`):
1. `train-venv` (`transformers==5.24.1`, `sdpa`, `fla`, `causal_conv1d`) loads `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B` in `bfloat16`, runs one `LocalHFTopKTeacher` forward pass on a real saved Gate B turn (`/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/gate-b/episodes/...`), checks `mean_other_prob` + tok/s + peak VRAM, and verifies `offload_to_cpu()` → `reload_to_gpu()` latency and zero VRAM leak.
2. `sglang:v0.5.9-cu129-amd64` launches `Qwen/Qwen3.8-27B` on `1× A100 80 GB` (`--tp 1 --mem-fraction-static 0.85 --trust-remote-code`) and returns a clean multimodal `<think>...</think><tool_call>...</tool_call>` response on a single test screenshot. *(If `v0.5.9` fails to load `Qwen3.8-27B`, pull `docker.io/lmsysorg/sglang:latest` on Perlmutter for SGLang eval.)*

### Step 2: Boot GCP Pool & Verify Health
```bash
.venv/bin/python scripts/gcp/provision_opd_pool.py start
# Wait ~60-90s for systemd g1-harbor-pool.service + 4 warm standbys, then verify from Perlmutter:
ssh -o BatchMode=yes YOUR_NERSC_USER@perlmutter.nersc.gov 'TOKEN=$(cat /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/.pool.token); curl -sS --cacert /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/harbor-tls.crt -H "Authorization: Bearer $TOKEN" https://203.0.113.10/health'
```
*(Optional: update remote systemd `ExecStart` with `--timeout-keep-alive 75` via IAP SSH; note client already sends `Connection: close` as of commit `e783340`.)*

### Step 3: Run Gate C.1 (`Qwen/Qwen3.8-27B`) on the 13 Frozen Dev Tasks × 2 Seeds (`~20 min`, `~0.35 GPU-h`)
- Run on `1× A100 80 GB` (`--cpus-per-task=32 --time=00:45:00`) using `scripts/train_opd.py --mode eval --config configs/opd/gate-c-eval.json` pointing at SGLang serving `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B` (`--mem-fraction-static 0.85`), with:
  - `--route-name teacher_38_27b`
  - `--agent-model-id Qwen/Qwen3.5-4B` *(exact `qwen3_5` student prompt/action format!)*
  - Output dir: `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/gate-c/qual-38-27b`
- **Live Early-Stop Rule (Explicitly requested by maintainer):** Watch streamed `[Eval teacher_38_27b]` lines as episodes finish. If the first ~5–6 episodes show parse failures, broken coordinates, or worse rewards than `4B`, **cancel the Slurm job midway** and inspect trajectories before spending the rest of the run (test `--agent-model-id Qwen/Qwen3.8-27B` or check `reasoning_effort` if `qwen3_5` prompt causes mismatches).

### Step 4: Hard-Chrome Calibration Slice (Only if Step 3 Succeeds, ~3–5 min while VM is warm)
Because `Qwen3.5-4B` already scored `86.5%` on the 4-task Chrome dev slice (`bb5e4c0d`, `e1e75309`, `121ba48f`, `82bc8d6a`) vs **`53.3%` (`8/15`)** on Gate C.2 Chrome train tasks, immediately evaluate `Qwen/Qwen3.8-27B` (1–2 seeds) on the **7 unsolved Chrome train tasks from Gate C.2**:
`480bcfea-d68f-4aaa-a0a9-2589ef319381`, `2ae9ba84-3a0d-4d4c-8338-3a1478dc5fe3`, `b4f95342-463e-4179-8c3f-193cd7241fb2`, `cabb3bae-cccb-41bd-9f5d-0f3a9fecd825`, `fc6d8143-9452-4171-9459-7f515143419a`, `f5d96daf-83a8-4c86-9686-bada31fc66ab`, `82279c77-8fc6-46f6-9622-3ba96f61b477`.
- If `Qwen3.8-27B` solves most of those 7 while `4B` solved `0/7`, move 4 of those hard tasks (or stratify 4–6 tasks from the 31-task Chrome train set) into a calibrated Chrome dev split (keeping the 10-task held-out split strictly untouched!) before Gate D.

### Step 5: Stop GCP Immediately & Prepare Gate D Launch
```bash
.venv/bin/python scripts/gcp/provision_opd_pool.py stop && .venv/bin/python scripts/gcp/provision_opd_pool.py status
```
Pull `qual-38-27b` receipts locally into `artifacts/harbor-opd/gate-c/`, compare `4B` vs `9B` vs `3.8-27B` across all 4 domains (`chrome`, `libreoffice_writer`, `libreoffice_calc`, `libreoffice_impress`), update `configs/opd/{chrome,libreoffice}.json` with:
- `"teacher_model_path": "/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B"`
- `"offload_teacher_during_backward": true`
and present the final `4B` vs `3.8-27B` headroom table to maintainer to launch Gate D!
