# G1 LoRA On-Policy Distillation (OPD) System Design

**Status:** Approved & in implementation (Gates A–C validation in progress). Pinned SFT baseline: `6afdfa0`.

Train two separate domain-specialized `Qwen/Qwen3.5-4B` LoRA adapters (**Chrome** and **LibreOffice**) using **Top-$K$ + Tail-Bucket Symmetric $\mathrm{JSD}_{0.5}$ On-Policy Logit Distillation** from a frozen `Qwen/Qwen3.5-9B` teacher, then evaluate both adapters plus the unmodified 4B base through one shared **SGLang (`TP=1`)** multi-LoRA server on held-out OSWorld-Verified tasks.

### Pinned Model Provenance
- **Student base:** `Qwen/Qwen3.5-4B`, pinned revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- **Teacher (frozen):** `Qwen/Qwen3.5-9B`, pinned revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
- **Tokenizer/processor parity:** Verified bit-for-bit identical (SHA-256 match) across `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`, `preprocessor_config.json`, `vocab.json`, and `merges.txt`.

### Scope Summary

| Scope | Configuration | Evidence It Must Produce |
|---|---|---|
| **Gate A: Pre-GPU & Parity** | Rebuild Perlmutter container with fused DeltaNet/attention kernels (`flash-linear-attention`, `causal-conv1d`, `sdpa`), provision GCP Harbor host (`n2-standard-32` Spot, 8 warm desktops, pinned TLS `uvicorn`), verify HTTPS:443 path from Perlmutter, verify SGLang `TP=1` unmerged LoRA + `return_logprob` parity vs PEFT, freeze task-split manifest. | `≥10×` forward/backward speedup over 74 tok/s fallback, `<1e-2` max logprob delta in SGLang vs PEFT, `<20s` warm desktop reset, verified HTTPS reachability, deterministic split hashes. |
| **Gate B: 1-GPU Serial MVP** | One Chrome dev task, one A100 80 GB, one live rollout with `v0`, 9B Top-64 scoring, one 4B $\mathrm{JSD}_{0.5}$ LoRA update, atomic publish to `v1`, and a fresh live confirmation rollout. | Exact token/screenshot alignment, finite gradients, nonzero LoRA delta, unchanged base weights, verified live SGLang `v1` reload, per-stage latency and memory profile. |
| **Gate C: Teacher Qualification & 2-GPU Smoke** | Base 4B vs frozen 9B on the 13 frozen dev tasks × 2 matched seeds (52 eps); 16-episode (2-wave) 2-GPU smoke + 1 forced checkpoint resume. | Confirmed 9B > 4B headroom per domain (Chrome, Writer, Calc, Impress), measured episodes/hour, clean checkpoint resume. |
| **Full Training** | 2× A100 80 GB (`--qos=shared --gpus=2`) + 1× GCP `n2-standard-32` Spot (8 warm workers). Strictly on-policy wave-sync (`lag = 0`) with streaming 9B scoring. Two fresh LoRAs: **Chrome** (`32` tasks × `5` epochs = `160` eps) and **LibreOffice** (`75` tasks × `3` epochs = `225` eps), dynamic resampling after epoch 2. | Up to **385 training episodes** (~48 optimizer updates), per-epoch dev evaluation & checkpoint selection, collapse/drift telemetry, resumable checkpoints, and reconciled GPU/GCP spend. |
| **Final Evaluation** | One SGLang (`TP=1`) server, 3 unmerged routes (`base`, `chrome_lora`, `office_lora`), **28 held-out tasks** (`10` Chrome + `18` LibreOffice `[6/6/6]`), 4 matched stochastic seeds `[101, 202, 303, 404]`. | **336 evaluation episodes**, paired verifier outcomes, **`avg@4` (primary)**, **`pass@4` (secondary)**, own-domain vs cross-domain accuracy, and paired task-macro bootstrap CIs. |

### Confirmed Compute & Budget Envelope
- **NERSC Perlmutter:** **200** confirmed allocation units visible on NERSC IRIS. Conservatively budgeted below as **200 individual A100 GPU-hours** (= 50 four-GPU node-hours); exact IRIS unit confirmed in Gate A via `sqs`/`sacct`.
- **GCP Billing:** **$40** on the existing approved research project/billing account (`your-gcp-project-1`, billing `billingAccounts/YOUR-GCP-BILLING-ACCOUNT-1`, zone `us-central1-a`), with **$140 total** available across 3 accounts. Core-experiment GCP Spot spend (~$15, or ~$27 with full optional reserve) fits inside the primary `$40` account.

---

## 1. What G1 Already Has & Shared Infrastructure Fixes

| Component | Reuse & Remaining Work |
|---|---|
| **PEFT checkpointing & provenance** | Reuse pinned model checks, SHA-256 artifact/config hashing, frozen-base digest checks, and Slurm accounting from `g1/contracts/` and `g1/training/runner.py`. OPD adds its own learner, Top-$K$ JSD objective, and resume state under `g1/training/opd/`. [SFT runner](../../g1/training/runner.py) · [Run log](../G1_RUN_LOG.md) |
| **Native Qwen harness & SGLang client** | Reuse `NativeRenderer` (`image_max=1` latest-screenshot rolling window), action parser, and `LiteFinishToolSet` (`terminate` tool schema already wired in `g1/runtime/runner.py:98-100`). Extend `SGLangClient` (`g1/runtime/serving.py`) to forward `top_p`, `top_k`, `min_p`, `presence_penalty`, `lora_path`, and `return_logprob=True` so every turn captures exact `(output_ids, behavior_logprobs)` directly from SGLang with zero BPE retokenization drift. [Native renderer](../../g1/data/native.py) · [Serving client](../../g1/runtime/serving.py) · [Runtime runner](../../g1/runtime/runner.py) |
| **Harbor on GCP** | Single-desktop smoke on `g1-harbor-cpu` (`n2-standard-4`, `your-gcp-project-1`, `us-central1-a`, Harbor commit `39c2219a41b3caa7a689cef1882263b5a93ae93f`) verified nested KVM, `1920×1080` screenshots, GUI action feedback, and verifier execution. However, `delete: true` caused **1m59s–2m52s** setup overhead per trial and exposed a reset-request staging bug. Upgrade/recreate on the same project as `n2-standard-32` Spot with 8 warm workers and verified snapshot reset. [CPU smoke report](../../artifacts/harbor-opd/gcp-cpu-smoke/RESULT.md) |
| **Evaluation & metrics** | Reuse paired aggregation and task-macro bootstrap CIs in `g1/evaluation/metrics.py` and the full OSWorld task catalog in `configs/eval/osworld-test-all.json` (46 Chrome; 117 LibreOffice = 23 Writer + 47 Calc + 47 Impress). Prior adapter evaluation merged LoRA into BF16; OPD verifies **unmerged** SGLang LoRA parity first. [Metrics](../../g1/evaluation/metrics.py) · [Task catalog](../../configs/eval/osworld-test-all.json) |

### Prerequisite Shared-Infrastructure Fixes (From SFT Audit)
Two infrastructure issues from the pinned SFT run (`6afdfa0`) **directly affect OPD** and are fixed in clean standalone commits before OPD training:
1. **Missing fused Gated DeltaNet & attention kernels (Commit 1 — ~20–30× OPD speedup):** `Qwen3.5-4B` and `Qwen3.5-9B` have 24/32 `linear_attention` (Gated DeltaNet) layers and 8/32 `full_attention` layers. `scripts/nersc/Containerfile` lacked `flash-linear-attention` (`fla`) and `causal-conv1d`, and `g1/training/runner.py:99` hardcoded `attn_implementation="eager"`, triggering the slow torch fallback in `slurm-61788805.log:47` (**74–81 tok/s** on A100). Both the 9B teacher and 4B OPD learner depend on these kernels.
2. **Harbor reset staging & cold-teardown overhead (Commit 2 — rollout throughput):** Replace per-trial `delete: true` (2m52s setup) with warm persistent QEMU desktop workers and explicit reset verification inside the GCP Harbor pool server.

*(SFT-only data/recipe issues—short GPT-5.5 post-hoc CoT collapse, missing `terminate` schema in offline `train.jsonl`, aggressive `lr=1e-4` with `warmup_ratio=0.0`, and `real_cua_sft`'s strict 12-projection check in `g1/training/acceptance.py`—do not affect OPD. The pinned SFT baseline `6afdfa0` stays untouched.)*

---

## 2. Clean Modular Layout & Extensibility Contracts

Keep the codebase lean (~400–600 LOC of new Python) and structured around **three explicit contracts** so MOPD, Async GRPO, new OSWorld domains, or multi-node scaling (`veRL`) plug in cleanly without rewriting rollout or serving code.

```text
G1/
├── g1/
│   ├── contracts/                 # Existing IDs, hashes, run records, budgets
│   ├── data/                      # Existing native Qwen rendering & parser checks
│   ├── runtime/
│   │   ├── rollouts/              # Universal rollout contract (shared by OPD / MOPD / GRPO)
│   │   │   ├── records.py         # Contract 1: EpisodeRecord & TurnRecord (output_ids + behavior_logprobs)
│   │   │   ├── runner.py          # Reset, observe, SGLang sample, act, verify
│   │   │   ├── harbor_client.py   # Multi-URL HTTPS client (supports 1..N GCP pool VMs)
│   │   │   └── harbor_pool.py     # FastAPI + uvicorn TLS 8-worker warm QEMU daemon (runs on GCP)
│   │   └── serving.py             # Extended SGLang client (lora_path, return_logprob, /load_lora_adapter)
│   ├── training/
│   │   ├── runner.py              # Existing SFT entry point (configurable attn_impl)
│   │   └── opd/                   # Lightweight OPD pipeline
│   │       ├── teacher.py         # Contract 2: TeacherScorer protocol + Frozen9BTopKScorer
│   │       ├── objective.py       # Contract 2: Log-space Top-K + Tail-Bucket JSD_0.5 (episode->turn mean)
│   │       ├── learner.py         # 4B PEFT LoRA update, checkpoint, atomic publish
│   │       ├── scheduler.py       # Dynamic task resampling & wave/async batch dispatcher
│   │       └── runner.py          # 1-GPU serial MVP & 2-GPU wave-sync/async orchestrator
│   └── evaluation/                # Existing splits, avg@4 / pass@4, paired bootstrap
├── configs/
│   ├── opd/                       # mvp-chrome.json, chrome.json, libreoffice.json
│   └── eval/                      # Frozen 107/13/28 OSWorld-Verified split manifest
├── scripts/
│   ├── train_opd.py               # Single CLI for gate-a, mvp, train, resume, eval
│   ├── gcp/                       # Idempotent n2-standard-32 Spot + pinned TLS + firewall setup
│   └── nersc/                     # Updated Containerfile (fla + causal-conv1d) + OPD Slurm
└── artifacts/harbor-opd/          # Local run records, traces, dev evals, checkpoints
```

### Three Clean Extension & Scale-Up Seams
1. **Contract 1 — Universal `EpisodeRecord` (`g1/runtime/rollouts/records.py`):** Captures `prompt_ids`, exact `output_ids`, `behavior_logprobs` (free from SGLang `return_logprob=True`), `screenshot_sha256`, `parsed_action`, `verifier_reward`, `status`, and `adapter_sha256`. This single record directly powers **OPD**, **MOPD** (`g1/training/mopd/`), **Async GRPO** (`g1/training/async_grpo/`, which needs `verifier_reward` + `behavior_logprobs`), and live sampler-vs-learner drift monitoring.
2. **Contract 2 — Pluggable `TeacherScorer` & `DistillLoss` (`g1/training/opd/`):** `TeacherScorer.score_turn(turn) -> TopKTarget(indices, log_probs, other_log_prob)` is completely decoupled from `learner.py`. Swapping in a multi-teacher MOPD mixer, a remote teacher server, or a different divergence (`JSD_β`, Forward KL, Reverse KL, mixed RL+OPD) touches only one file.
3. **Contract 3 — Horizontal Scale-Up Path:**
   - **Desktops (`8 → 16 → 32`):** `HarborPoolClient` accepts `pool_urls: list[str]` — spinning up a 2nd `n2-standard-32` Spot VM doubles concurrency via config only.
   - **GPUs (`1 → 2 → 4 → multi-node`):** `1 GPU` (Gate B serial) → `2 GPUs` (default wave-sync `lag=0` with streaming 9B scoring) → `4 GPUs` (toggle `max_policy_lag=1`, dedicated GPU 1 teacher + GPU 2–3 DDP learner) → `32B+ / multi-node` (export the exact same `HarborPool` + `EpisodeRecord` contract to `veRL v0.8+`).

---

## 3. Distillation Objective, Execution & State

### 3.1 Numerically Exact Top-$K$ + Tail-Bucket Symmetric $\mathrm{JSD}_{0.5}$

For every valid episode $e$ with turns $m \in M_e$ and assistant response token positions $t \in T_{e,m}$ (covering `<think>...</think>`, `Action:...`, `<tool_call>...</tool_call>`, and EOS; excluding system/user prompts, tool observations, image placeholders, and padding) at distillation temperature **$\tau = 1.0$**:

1. **Support set ($|S_t| \le K + 1$, $K = 64$):**
   \[
   S_t = \mathrm{TopK}\!\left(p_T(\cdot \mid c_t)\right) \cup \{y_t\}
   \]
2. **Zero-cancellation log-space residual tail bucket ($\text{OTHER}$):** Compute `log_softmax` in **FP32** over response positions only (via `logits_to_keep`, never materializing full-sequence logits), mask indices $S_t$ to $-\infty$, and compute the exact residual log-probability via `logsumexp`:
   \[
   \log p_T(\text{OTHER}) = \operatorname{logsumexp}_{v \notin S_t} \log p_T(v \mid c_t), \qquad
   \log q_S(\text{OTHER}) = \operatorname{logsumexp}_{v \notin S_t} \log q_S(v \mid c_t)
   \]
   *(Avoids `1 - sum(probs)` catastrophic cancellation and preserves exact gradients across all non-Top-$K$ tokens.)*
3. **Log-space symmetric $\mathrm{JSD}_{0.5}$:** With $\log m(v) = \operatorname{logaddexp}(\log p_T(v), \log q_S(v)) - \log 2$:
   \[
   \ell_t = \frac{1}{2}\sum_{v \in S_t \cup \{\text{OTHER}\}}
     \left[p_T(v)(\log p_T(v) - \log m(v)) + q_S(v)(\log q_S(v) - \log m(v))\right]
   \in [0, \log 2]
   \]
4. **Episode-then-turn normalized batch loss:**
   \[
   \mathcal{L}(B) = \frac{1}{|B|}\sum_{e \in B} \frac{1}{|M_e|}\sum_{m \in M_e} \frac{1}{|T_{e,m}|}\sum_{t \in T_{e,m}} \ell_t
   \]
   *(Equal weight per turn within an episode prevents one 2,048-token runaway turn from hijacking 7 normal 150-token turns; equal weight per episode prevents 30-step loops from outweighing 5-step successes.)*

**Empirical & theoretical rationale:**
- **[LiteGUI (arXiv:2605.07505)](https://arxiv.org/html/2605.07505)** (Table 1, `Qwen3-VL-2B` on OSWorld) reproduces our exact SFT regression and validates logit OPD on OSWorld: Base `6.04%` → `+SFT` drops to `3.25%` → `+OPD` jumps to **`9.32%`** (`+3.28pp` over base, ~3× SFT).
- **[MAD-OPD (arXiv:2605.01347v1)](https://arxiv.org/html/2605.01347v1)** (evaluated on **`Qwen3.5 9B/27B → Qwen3.5-4B`** agentic tasks) proves Reverse KL has unbounded logit gradients when $p_T(i) \to 0$ on student errors, whereas $\mathrm{JSD}_{0.5}$ satisfies $\|\nabla_z \mathrm{JSD}_{0.5}\|_\infty \le 2$ uniformly across arbitrary trajectory lengths.
- **[GKD (Agarwal et al., ICLR 2024, arXiv:2306.13649)](https://arxiv.org/abs/2306.13649)** establishes on-policy JSD logit distillation for autoregressive models.
- Top-$64$ + `OTHER` compresses teacher targets from ~149 MB/turn (248K vocab) to **~120 KB/turn** while penalizing any student hallucination outside Top-$K$. Because $\mathrm{JSD}_{0.5}$ evaluates full local distributions on $c_t$, rollouts can use clean structured sampling (`temperature=0.8, top_p=0.95, top_k=20`) with zero off-policy IS distortion.

### 3.2 Wave-Sync (`lag = 0`) + Streaming Teacher Execution Flow

**Simplification over complex async:** Because 8 GCP workers complete one batch of 8 episodes in ~1.5–2.5 min while GPU 1 (with fused kernels) scores finished episodes **on the fly as they arrive** (~1.5s/ep) and executes the 4B LoRA update in **~25–30 seconds**, running **strictly on-policy Wave-Sync (`max_policy_lag = 0`)** eliminates dual-adapter-in-flight tracking, stale-episode rejection, and `/unload_lora_adapter` race conditions—while adding less than ~1.5 GPU-hours across the entire experiment and giving cleaner, strictly on-policy updates. (`max_policy_lag = 1` remains a config switch in `scheduler.py` for future 16+ worker scale-up.)

```mermaid
flowchart LR
    subgraph GCP["GCP n2-standard-32 Standard On-Demand (us-central1-a, Static IP, 200 GB pd-balanced)"]
        P["uvicorn (Pinned TLS + Bearer Auth)\nFastAPI Harbor Pool"]
        W["8× Active + 4× Pre-Warmed Standby OSWorld KVM Workers\n(4 vCPU, 4 GiB each; PREEMPTIBLE_CPUS quota = 0)"]
        P <--> W
    end
    subgraph NERSC["Perlmutter Slurm Job: --qos=shared --constraint=gpu&hbm80g --gpus=2 (2× A100 80 GB)"]
        subgraph GPU0["GPU 0: SGLang Sampler (TP=1)"]
            S["Qwen3.5-4B + Dynamic LoRA\nPOST /load_lora_adapter"]
        end
        subgraph GPU1["GPU 1: PyTorch + fla + sdpa"]
            T["Frozen Qwen3.5-9B Scorer\n(Streams as each ep finishes)"]
            L["Qwen3.5-4B PEFT LoRA Learner\n(JSD_0.5, r=16, 1 step / 8 eps)"]
        end
        C["Atomic Versioned Adapter\nv0 -> v1 -> ..."]
    end
    W <-->|"Direct HTTPS:443\n(NERSC CIDR Allowlist)"| S
    S -->|"Sealed EpisodeRecord\n(output_ids + behavior_logprobs)"| T
    T -->|"Top-64 + y_t + OTHER (~120 KB/turn)"| L
    L -->|"Atomic publish after wave (8 eps)"| C
    C -->|"Hot-swap before next wave (lag=0)"| S
```

1. **Collect Wave (8 episodes in parallel).** Dispatch 8 tasks to the 8 warm GCP workers using active adapter `v_k`. Run the native Qwen loop (`image_max=1`, `terminate` advertised, `max_steps=30`, `loop_detect=5`). Capture exact `prompt_ids`, `output_ids`, and `behavior_logprobs` directly from SGLang. Seal each episode with verifier reward and status (`completed`, `model_action_error`, `model_timeout`, `infra_error`). Keep valid `completed` and `model_action_error` episodes (syntax mistakes are high-value distillation targets); exclude and retry `infra_error` episodes under a bounded retry cap.
2. **Stream-Score (Teacher on GPU 1).** As each episode finishes during the wave, frozen `Qwen3.5-9B` immediately scores its turns in no-grad mode (fused `fla` + `causal-conv1d` + `sdpa`, response-only `logits_to_keep`), caching `TopKTarget` (~120 KB/turn). By the time episode #8 finishes, episodes #1–#7 are already scored.
3. **Update (Learner on GPU 1).** Once all 8 valid episodes in the wave are scored, GPU 1 runs `Qwen3.5-4B` LoRA forward/backward passes (gradient checkpointing + turn microbatching, FP32 response logits), computes episode-then-turn normalized $\mathrm{JSD}_{0.5}$, logs live sampler-vs-learner drift (`mean |behavior_logprob - peft_logprob|`), clips grad norm at `1.0`, and takes one AdamW step.
4. **Publish & Hot-Swap.** Save `v_{k+1}` atomically (adapter safetensors + manifest + SHA-256 + full optimizer/scheduler/RNG/consumed-episode resume checkpoint). Call SGLang `POST /load_lora_adapter` for `v_{k+1}`, unload `v_k` cleanly (safe since zero episodes are in-flight under `lag = 0`), and launch wave `k + 1`.
5. **Prove Reload (Gate B).** Probe identical screenshot/text inputs with `v0` vs `v1`, verify nonzero weight and logprob delta, confirm SGLang matches in-memory PEFT `v1` within `<1e-2`, and confirm the live confirmation episode logs `v1`'s exact checksum.

### 3.3 Record & Recovery Rules

| Record | Minimum Fields |
|---|---|
| **Run** | Git SHA, model/processor revisions, Harbor commit, container digest, task manifest hash, seeds, Slurm job ID, allocated GPUs, QoS, GCP VM instance/machine type |
| **Episode** | Run/task/attempt IDs, fixture hash, worker ID, reset latency, adapter version & SHA-256, policy lag, verifier reward, termination status, ordered turns |
| **Turn** | Screenshot SHA-256 & preprocessing metadata, exact `prompt_ids`, `output_ids`, `behavior_logprobs`, response mask, finish reason, parsed action, execution outcome, latencies |
| **Update** | Parent & published adapter SHA-256s, consumed episode IDs, mean $\mathrm{JSD}_{0.5}$, grad norm, LR, mean `<think>` length, live `|behavior_logp - peft_logp|` drift, probe `KL(student \|\| base)` |

- **Stop conditions:** Halt immediately on token-layout mismatch, nonfinite loss/gradient, base-weight hash drift, or live SGLang-vs-PEFT logprob drift exceeding tolerance (`>5e-2`).
- **Deterministic Spot & Slurm recovery:** Under wave-sync (`lag = 0`), every completed wave is an atomic checkpoint boundary. On Spot preemption or Slurm timeout, restart the GCP VM (same static IP & retained `pd-balanced` disk) and resume the Slurm job from the last committed checkpoint with zero duplicate updates.

---

## 4. Hardware Topology, Network & Stack Decisions

### 4.1 Hardware Topology

| Component | Configuration | Rationale |
|---|---|---|
| **Perlmutter GPU Allocation** | **`--qos=shared --gpus=2`** (2× A100 80 GB) | Perlmutter `shared` QoS bills strictly by GPU fraction (`2 GPUs = 0.5 node-hrs/hr`, [NERSC Policy](https://docs.nersc.gov/jobs/policy/)). GPU 0 (SGLang 4B) stays permanently loaded; GPU 1 holds frozen 9B (18.5 GB) + 4B LoRA (~25 GB peak) ≈ **44 GB / 80 GB** (optional CPU offload of 9B during backward if VRAM ever nears 68 GB). Zero model reload swaps, ~2× better GPU-hour efficiency than a 4-GPU node at 8 desktops. |
| **GCP Harbor Host** | **1× `n2-standard-32` Spot** in `your-gcp-project-1`, `us-central1-a` (32 vCPU, 128 GiB RAM, `pd-balanced` 200 GB disk, nested KVM, **static external IP**) | Runs **8 concurrent warm OSWorld KVM workers** (4 vCPU, 16 GiB RAM each—identical per-worker spec to the verified `n2-standard-4` smoke). Spot cost in `us-central1` is **~$0.90/hr** vs `$1.55/hr` On-Demand. Stop VM whenever inactive. |

### 4.2 GCP Network Path (Zero-Proxy Clean TLS)

**Decision: Direct HTTPS (`TCP 443`) from Perlmutter compute nodes → GCP static external IP served directly by `uvicorn --ssl-certfile --ssl-keyfile`.**
- **TLS & Auth:** Generate one self-signed TLS certificate for the static IP during VM provisioning and **pin its SHA-256 / cert file** in the Perlmutter client (`verify="/path/to/gcp-pool.crt"`), paired with a **Bearer token** header. *(Avoids Caddy, DNS domains, and Let's Encrypt ACME complexity while providing stronger pinned-cert security.)*
- **Firewall:** GCP VPC firewall rule allowing `TCP 443` **only from Perlmutter's outbound CIDR** (verified via `srun ... curl -s ifconfig.me` in Gate A). Keep admin SSH strictly on **GCP IAP** (`--tunnel-through-iap`).

### 4.3 Distributed Stack

**Decision: Custom lightweight G1 pipeline instead of SkyRL or veRL for v1.**

| Criterion | Custom G1 Pipeline (Selected) | SkyRL (`v0.5+`) / veRL (`v0.8+`) |
|---|---|---|
| **Top-$K$ + Tail-Bucket $\mathrm{JSD}_{0.5}$** | Native (~30 LOC PyTorch, zero-cancellation log-space) | SkyRL supports scalar Reverse KL only; veRL supports `forward_kl_topk_tail` or scalar Reverse KL (not $\mathrm{JSD}_{0.5}$) |
| **Rolling `image_max=1` VLM turns** | Native turn-wise scoring reusing `g1/data/native.py` | SkyRL `main_opd` is documented text-only + requires source-cloned vLLM; veRL lacks native Harbor/rolling-image glue |
| **Train-eval serving parity** | **SGLang (`TP=1`)** for both training and final multi-LoRA eval | vLLM during train/teacher vs SGLang during eval |
| **GPU & debug footprint** | **2× A100 80 GB**, zero Ray/FSDP overhead (~15 GPU-h core run) | 3+ GPUs minimum (Ray + FSDP/VeOmni + separate vLLM teacher/rollout engines) |

> **Critical SGLang Qwen3.5 LoRA Gate (Checked in Gate A):**
> SGLang's `python/sglang/srt/lora/lora.py` (`_normalize_in_proj_qkvz`) normalizes 4-way split (`in_proj_q/k/v/z`) or merged (`in_proj_qkvz`), whereas `transformers==5.3` exports Qwen3.5 GDN weights as a **2-way split (`in_proj_qkv` + `in_proj_z`)**, and `TP>1` Qwen3.5 LoRA has open shape fixes ([sglang#24917](https://github.com/sgl-project/sglang/pull/24917)).
> - **Mitigation:** Always serve 4B at **`TP=1`** and run a Gate A logprob parity test (`max |logp_sglang - logp_peft| < 1e-2`). Default to the guaranteed-clean 32-layer target set (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, out_proj`) and include `in_proj_qkv, in_proj_z, in_proj_a, in_proj_b` **only if** the container's SGLang passes exact parity.

---

## 5. Task Splits, Hyperparameters & Evaluation Protocol

### 5.1 Research Backing for Task Diversity vs Epochs
1. **[CUA-Gym (arXiv:2605.25624v2, §4.2)](https://arxiv.org/html/2605.25624v2)** (Qwen3.5 + OSWorld-Verified distillation): At fixed trajectory count (`3K`), *broad* diversity (`80` envs) significantly beats *narrow* repetition (`10` envs), and scaling broad volume (`6K`) compounds gains.
2. **[On Teacher Hacking in Language Model Distillation (arXiv:2502.02671)](https://www.alphaxiv.org/abs/2502.02671):** Repeating an imperfect teacher over many epochs on a narrow prompt set causes U-shaped teacher hacking; prioritizing prompt diversity significantly reduces hacking.
3. **[STEP (arXiv:2511.13091)](https://arxiv.org/html/2511.13091)** & **[Efficient Multi-turn RL for GUI Agents (arXiv:2509.23866)](https://arxiv.org/html/2509.23866)** (OSWorld): Uniformly oversampling easy/narrow train tasks overfits train; dynamic resampling shifts later-epoch rollouts to unsolved tasks.
4. **[GKD (arXiv:2306.13649)](https://arxiv.org/abs/2306.13649):** 2–5 on-policy rounds remain beneficial because fixing early errors exposes deeper GUI states in subsequent epochs.

### 5.2 Frozen OSWorld-Verified Task Splits (`configs/eval/osworld-test-all.json`)
*(Verified catalog: **46 Chrome**; **117 LibreOffice** = 23 Writer + 47 Calc + 47 Impress. Deterministically stratified before any dev run.)*

| Domain | Train | Dev (Qualification & Per-Epoch Selection) | Held-Out Final Eval | Reserve | Epochs & Episode Budget |
|---|---:|---:|---:|---:|---|
| **LibreOffice** | **75** (`14 Writer, 31 Calc, 30 Impress`) | **9** (`3/3/3`) | **18** (`6/6/6`) | 15 (`0/7/8`) | **3 epochs** (~225 eps; dynamic resample in epoch 3) |
| **Chrome** | **32** (all remaining non-eval) | **4** | **10** | 0 | **5 epochs** (~160 eps; dynamic resample in epochs 4–5) |
| **Total** | **107** | **13** | **28** | **15** | **~385 training episodes** (~48 optimizer updates) |

### 5.3 Recommended OPD Hyperparameters

| Category | Parameter | Value | Evidence / Rationale |
|---|---|---|---|
| **Objective** | Divergence, $K$, $\tau$ | **Log-space Top-$K$ + Tail-Bucket $\mathrm{JSD}_{0.5}$**, **`K = 64`** (unioned with $y_t$), **`τ = 1.0`** | Bounded gradients ([MAD-OPD](https://arxiv.org/html/2605.01347v1)); OSWorld logit OPD verified ([LiteGUI](https://arxiv.org/html/2605.07505)) |
| | Reduction & mask | **Episode-then-turn mean** over assistant response tokens (`<think>`, `Action`, `<tool_call>`, EOS) | Prevents both runaway turns and 30-step failure loops from dominating updates |
| **LoRA** | Rank / Alpha / Dropout | **`r = 16`**, **`lora_alpha = 32`**, **`lora_dropout = 0.0`**, `bias = "none"` | **[Simple-OPD (arXiv:2608.06802, §4.1)](https://arxiv.org/html/2608.06802)** found `r = 16` achieves best OOD generalization vs `32/64` |
| | Target modules | Text backbone only (vision frozen): `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, out_proj` *(+ GDN `in_proj_*` only if Gate A SGLang parity passes)* | Full 32-layer coverage with guaranteed SGLang unmerged LoRA parity |
| **Optimizer** | Optimizer & LR | **AdamW**, **`lr = 1.5e-5`**, `betas = (0.9, 0.95)`, `weight_decay = 0.01`, `max_grad_norm = 1.0` | Matches MAD-OPD Qwen3.5-4B scale (`1e-5`); ~7× safer than failed `1e-4` SFT |
| | Schedule | **10% linear warmup** → **cosine decay** to `min_lr_ratio = 0.1` | Eliminates early-step instability (SFT had `warmup_ratio = 0.0`) |
| **Batching** | Wave batch & lag | **`8` episodes / update**, **Wave-Sync (`max_policy_lag = 0`)** with streaming 9B scoring | Matches 8 workers 1:1; strictly on-policy, zero stale-adapter race conditions |
| | Dynamic resampling | After epoch 2, **halve sampling weight or skip tasks already passed `≥ 2×`** | Focuses later epochs on hard/unsolved states ([STEP](https://arxiv.org/html/2511.13091)) |
| **Train Rollouts** | Decoding | `enable_thinking = True`, **`temperature = 0.8`**, `top_p = 0.95`, `top_k = 20`, `presence_penalty = 0.0`, `max_new_tokens = 2048`, `max_steps = 30`, `loop_detect = 5` | Clean XML + trajectory exploration with zero IS distortion |
| **Selection** | Dev eval cadence | Evaluate domain dev split × **2 matched seeds** after **every epoch** (~2.5–5 min on 8 workers); pick **peak dev checkpoint** | Captures exact epoch-by-epoch curve (~0.3 GPU-h total) and stops teacher hacking |

### 5.4 Final Evaluation Protocol

Grounded in the official **[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** structured/precise thinking-mode specification:

| Parameter | Setting | Rationale |
|---|---|---|
| **Server & Routes** | Single **SGLang (`TP=1`)** instance hosting `base`, `chrome_lora`, and `office_lora` unmerged | Proves multi-adapter serving quality from one shared 4B base |
| **Decoding** | `enable_thinking = True`, **`temperature = 0.6`**, **`top_p = 0.95`**, **`top_k = 20`**, **`min_p = 0.0`**, **`presence_penalty = 0.0`**, **`repetition_penalty = 1.0`** | Official Qwen3.5 precise-thinking recipe. Avoids `T=0.0` degenerate 4× duplicates and avoids general-chat `presence_penalty=1.5` (which corrupts repeated XML tags and coordinates) |
| **Caps** | `max_new_tokens = 2048` *(verify in dev; bump to `4096` only if valid thoughts truncate)*, `max_steps = 30`, `loop_detect = 5` | Matches G1 runtime and prevents runaway loops |
| **Evaluation Matrix** | **28 held-out tasks** (`10 Chrome + 18 Office [6/6/6]`) × **3 routes** × **4 matched seeds `[101, 202, 303, 404]`** = **336 episodes** | Measures own-domain lift AND cross-domain retention/interference |
| **Reported Metrics** | **`avg@4` (primary)**, **`pass@4` (secondary)**, own-domain vs cross-domain accuracy, paired task-macro bootstrap 95% CIs, plus explicit infrastructure-failure coverage | Unbiased paired comparison via `g1/evaluation/metrics.py` |

---

## 6. Validation Ladder & Gates

| Gate | Concrete Verification | Pass Criterion / Decision Unlocked |
|---|---|---|
| **A. Pre-GPU, Kernel & Parity** | (1) Build updated container (`fla`, `causal-conv1d`, `sdpa`) and benchmark tok/s on 1× A100 (`--qos=shared_interactive`). (2) Provision `n2-standard-32` Spot + static IP + pinned TLS `uvicorn` + 8 warm desktops on `your-gcp-project-1`; measure warm reset latency. (3) Verify NERSC HTTPS reachability and IRIS unit (`sqs`/`sacct`). (4) Run SGLang `TP=1` vs PEFT unmerged LoRA + `return_logprob` parity check on 4B (`r=16`) to lock target modules. (5) Freeze deterministic 107/13/28 split manifest. | `≥10×` kernel speedup over 74 tok/s, `<20s` warm reset, `HTTP 200` over pinned TLS from Perlmutter, `max \|logp_sglang - logp_peft\| < 1e-2`, frozen split hashes. Unlocks Gate B. |
| **B. 1-GPU Serial MVP** | One Chrome dev task on 1× A100: `v0` live rollout → 9B Top-64 scoring → one 4B $\mathrm{JSD}_{0.5}$ LoRA step → atomic `v1` publish → SGLang `/load_lora_adapter` reload → live `v1` confirmation rollout. | Both episodes sealed with genuine GUI actions, exact `output_ids` + `behavior_logprobs`, finite gradients, nonzero LoRA delta, unchanged base hash, verified SGLang `v1` reload & parity. Unlocks Gate C. |
| **C. Teacher Qualification & 2-GPU Smoke** | (1) Evaluate frozen 9B vs base 4B on the 13 dev tasks × **2 matched seeds** (52 eps). (2) Run a 16-episode (2-wave) 2-GPU smoke on 8 GCP workers including 1 forced checkpoint resume. | Confirmed 9B > 4B headroom per domain (if any domain lacks headroom, diagnose before spending training hours); measured eps/hr and clean deterministic resume. Unlocks Full Training. |
| **D. Full OPD Training** | Train Chrome (`32 × 5 = 160` eps, 20 updates) then LibreOffice (`75 × 3 = 225` eps, 28 updates) sequentially under independent configs/lineages, running 2-seed dev eval after every epoch. | Peak dev-selected `chrome_lora` and `office_lora` checkpoints with zero CoT collapse, clean drift telemetry, and reconciled cost. Unlocks Final Eval. |
| **E. Final Multi-LoRA Eval** | Serve `base`, `chrome_lora`, and `office_lora` on one SGLang (`TP=1`) GPU against 8 GCP workers across the 28 held-out tasks × 4 seeds (336 episodes). | Complete paired results (`avg@4`, `pass@4`, bootstrap CIs, cross-domain table, infra coverage report). |

---

## 7. Throughput Telemetry & Collapse Guardrails

Print one summary line per completed episode and optimizer update. Write timing events to `events.jsonl`, GPU telemetry to `gpu-metrics.csv` (sampled out-of-process), and rollups to `summary.json`.

| Layer | Metrics Tracked | Action Trigger |
|---|---|---|
| **Desktop & Network** | Warm reset latency, PNG transfer bytes/ms, action & verifier latency, worker CPU/RAM/disk I/O, retry/infra-error rates | If sampler idles on resets, tune warm QEMU snapshot reuse before adding GPUs |
| **Sampler (GPU 0)** | TTFT, decode tok/s, turns & tokens/ep, `/load_lora_adapter` latency | Verify GPU 0 stays ahead of 8 workers |
| **Teacher & Learner (GPU 1)** | 9B streaming score tok/s, 4B fwd/bwd tok/s, peak VRAM, $\mathrm{JSD}_{0.5}$, grad norm, live `\|behavior_logp - peft_logp\|` drift | If peak VRAM nears 68 GB on long turns, offload 9B to CPU RAM during 4B backward; halt if live logprob drift `>5e-2` |
| **Collapse & Hacking Guardrails** | Mean `<think>` chars/turn, `KL(student \|\| base)` on fixed 5-turn probe, invalid-action/parse-error %, loop-detect stop rate, per-epoch 2-seed dev pass rate | **Early stop / select earlier checkpoint** if `<think>` drops >40% below base, invalid-action rate spikes >10%, or dev pass rate drops across two consecutive epochs |
| **Cost Accounting** | Incorporated episodes/wall-hr, Slurm allocated GPUs & charged units (`sacct`), GCP Spot hours & disk cost | Reforecast remaining budget after every domain epoch |

---

## 8. Budget, Spending Rules & Implementation Plan

### 8.1 Projected Budget vs Confirmed Allocations

*(Conservatively assuming NERSC IRIS `200` = 200 individual A100 GPU-hours. If IRIS `200` represents 200 four-GPU node-hours = 800 GPU-hours, utilization is 4× lower.)*

| Phase | Workload & Placement | Clean Expected | Safety Cap (incl. debug) | Est. GCP Cost (Standard ~$1.55/hr) |
|---|---|---:|---:|---:|
| **Gate A (Kernel & Parity)** | Container build (0 GPU) + 1× A100 15–20m `--qos=shared_interactive --constraint="gpu&hbm80g"` (kernel bench, CIDR, SGLang parity) | **~0.3 GPU-h** | **1.0 GPU-h** | ~$1.50 |
| **Gate B (1-GPU Serial MVP)** | 1× A100 ~15m (`v0` rollout → 9B score → 1 update → `v1` reload + confirm rollout) | **~0.3 GPU-h** | **1.0 GPU-h** | ~$1.50 |
| **Gate C (Dev Qual + 2-GPU Smoke)** | 1× A100 ~25m (13 dev tasks × 2 seeds × 4B & 9B on 8 workers) + 2× A100 ~15m (16-ep wave smoke + resume) | **~1.0 GPU-h** | **2.0 GPU-h** | ~$3 |
| **Subtotal: Pipeline Validation (A–C)** | | **~1.6 GPU-h** | **4.0 GPU-h** | **~$6** |
| **Chrome OPD** | 32 tasks × 5 epochs = 160 eps + per-epoch dev checks (2× A100, ~2–3h) | **~4.5–6 GPU-h** | **8.0 GPU-h** | ~$4.50 |
| **LibreOffice OPD** | 75 tasks × 3 epochs = 225 eps + per-epoch dev checks (2× A100, ~2.5–3.5h) | **~5.5–7 GPU-h** | **10.0 GPU-h** | ~$5.50 |
| **Final Multi-LoRA Eval** | 3 routes × 28 held-out × 4 seeds = 336 eps (1× A100 + 8 workers, ~2.5–4h) | **~3–4 GPU-h** | **6.0 GPU-h** | ~$6 |
| **Total Core Experiment (A–E)** | | **~15–19 GPU-h** | **28.0 GPU-h** | **~$22** |
| **Optional Ablation / Rerun Reserve** | Second LR/divergence sweep, extra epoch, or 4-GPU scaling check | — | **25.0 GPU-h** | ~$15 |
| **Grand Total (With Full Reserve)** | | **~15–19 GPU-h** | **~53 GPU-h (27% of 204.4)** | **~$22–$37 (inside $40 account)** |

### 8.2 Operational Spending Rules
- **Use short interactive shared allocations for Gates A–C:** Run validation on `--qos=shared_interactive --gpus=1` (or `2`) with 30–60 min limits; Perlmutter bills only actual elapsed time upon exit, keeping Gates A–C near **~1.6 GPU-hours**.
- **Stop GCP VM between runs:** Only run `n2-standard-32` Spot while Perlmutter jobs or Gate A/B tests are active; retain only the 200 GB `pd-balanced` disk (~$20/mo prorated, ~$0.67/day) between active sessions.
- **Protect final eval budget:** Always reserve at least **6–8 GPU-hours** and **$6 GCP** to guarantee completion of the 336-episode paired held-out evaluation matrix.
- **Gate before scaling:** Never launch full training until Gate A confirms fused kernel speedup + SGLang LoRA parity and Gate C confirms 9B > 4B teacher headroom on dev.

### 8.3 Planned Commit Sequence (Once Spec Is Approved)
1. **Commit 1 (Shared Infra — Kernel Fix):** Update `scripts/nersc/Containerfile` (`flash-linear-attention`, `causal-conv1d`), make `attn_implementation` configurable (defaulting to `"sdpa"` for new runs while keeping pinned SFT replay compatibility), and add a 1-minute A100 kernel throughput check.
2. **Commit 2 (Gate A — GCP Pool, Splits & Parity):** Add idempotent `n2-standard-32` Spot + pinned-TLS `uvicorn` 8-worker warm Harbor pool (`scripts/gcp/`, `g1/runtime/rollouts/harbor_pool.py`), freeze the deterministic 107/13/28 OSWorld-Verified manifest (`configs/eval/`), extend `g1/runtime/serving.py` (`lora_path`, `return_logprob`, decoding params), and add the SGLang `TP=1` vs PEFT LoRA parity test.
3. **Commit 3 (Gate B — Serial OPD MVP):** Implement `g1/runtime/rollouts/` (`records.py`, `runner.py`, `harbor_client.py`) and `g1/training/opd/` (`teacher.py`, `objective.py`, `learner.py`, `runner.py`) + `scripts/train_opd.py` for the 1-GPU end-to-end `v0 → v1` confirmation run.
4. **Commit 4 (Gate C–E — Wave-Sync 2-GPU & Eval):** Wire the 2-GPU wave-sync streaming-teacher orchestrator (`scheduler.py`, dynamic resampling, per-epoch dev checks, collapse/drift guardrails) and multi-LoRA final evaluation runner.

### Remaining Runtime Checks Resolved Automatically in Gate A
- `[CHECK: NERSC IRIS unit]` Verify via `sqs` / `sacct` on Perlmutter whether `200` corresponds to GPU-hours or 4-GPU node-hours (plan fits within 200 GPU-hours either way).
- `[CHECK: Perlmutter egress CIDR]` Query actual compute-node outbound IP via `srun ... curl -s ifconfig.me` to populate the GCP TCP 443 firewall allowlist.
- `[CHECK: SGLang GDN LoRA target set & /generate schema]` Confirm in Gate A whether the container's SGLang normalizes HF `in_proj_qkv` + `in_proj_z` and returns exact `output_ids` + `output_token_logprobs` under `lora_path`.
