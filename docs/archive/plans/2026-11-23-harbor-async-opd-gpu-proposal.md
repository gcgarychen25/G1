# Harbor async OPD and adapter quality evaluation

The [OPD system design](2026-11-24-g1-opd-system-design.md) records the current workload, repository layout, and validation plan. The figures below are from an earlier proposal.

**Request: 200 A100 GPU-hours.** Train two domain-specific Qwen3.5-4B LoRA adapters with a frozen Qwen3.5-9B teacher, then evaluate both adapters behind a shared SGLang server. Ask for 80 GB A100s for integration and for the learner. Budget the Harbor desktop host separately.

## Experiment

Start both domain adapters from the same Qwen3.5-4B base. The sampler drives Harbor OSWorld desktops and the frozen teacher scores the sampled tokens. Use teacher-only sampled-token OPD and log verifier rewards. Train a Chrome adapter and a LibreOffice adapter in separate runs that reuse the same three GPU roles.

First compare 12 accepted Chrome episodes with a synchronous batch barrier against the first 12 episodes of the asynchronous Chrome run. Use the same 12 task IDs, episode seeds, worker layout and learner settings. Freeze the async checkpoint after its third update, then continue that run toward the final Chrome adapter. Report the time to collect and train on the matched workload, charged GPU time, invalid rollouts, utilization and policy-version lag. This small comparison checks that the pipeline behaves as expected.

For final evaluation, serve the frozen 4B base and both unmerged adapters from one SGLang endpoint using its S-LoRA-style adapter routing. Verify the intended adapter is active and evaluate task success against the base. The evaluation deliverable is the paired task-quality matrix.

## Existing evidence and gaps

| Component | Observed | Remaining measurement |
|---|---|---|
| 4B sampler | The serial 4B Chrome benchmark took 27m30s for 10 tasks. Its traces contained 111 turns and about 37,171 response tokens retokenized from the archived response text. Summed predict time was 581s, about 64 response tokens/s including per-turn inference overhead. Summed tool/act time was 607s. | Harbor KVM cold/warm setup, action and verifier latency, context lengths by domain, actual sampler token IDs, stochastic rollout lengths, and two-desktop GPU idle time. |
| 9B teacher | The L40S live run scored 9/10 against the archived 4B’s 6/10. Two isolated Chrome desktops shared one server. The 9B run took 19m18s. The archived traces contained about 35,097 retokenized response tokens over 105 turns. A sampled decode log showed about 42 tokens/s with one request and 78 tokens/s aggregate with two. | Measure teacher scoring on exact 4B tokens with screenshots. Forward scoring speed and peak HBM are open. Compare 9B and 4B on Office development tasks and probe recovery from student-visited states in both domains. |
| 4B learner | Chrome reasoning SFT used one A100 80 GB for 2h18m38s, with 25 trajectories, 169 turns and seven optimizer updates. Completed microbatches processed 654,747 input tokens at about 80 tokens/s. Microbatch 2 × accumulation 2 gave four trajectories per full update. Peak PyTorch allocations were 24.6 GiB and sampled device use reached 49.4 GiB. Mean sampled GPU utilization was 51%. | Profile OPD forward/backward, optimizer and checkpoint time separately. Measure cost of an extra policy-scoring pass if the learner needs one and verify adapter reload. |
| Long desktop traces | The prior media SFT run, a proxy for longer histories, processed 1.36M input tokens at about 92 tokens/s. Peak PyTorch allocations were 29.5 GiB and sampled device use reached 72.9 GiB. Mean sampled GPU utilization was 55%. | Measure Office directly. Use total device memory alongside PyTorch metrics. |
| Chrome CPU runtime | Earlier Modal Lite.ScaleCUA ran two isolated desktops on a 4-core, 12 GiB VM. The 9B run averaged 1.92 active tasks during its task window; the successful app billed $0.47 CPU/memory across both workers. | Harbor uses Docker/QEMU with a nested guest. Confirm KVM, per-guest resources, image caching, stable parallel resets, and CPU idle time before forecasting a dollar cost. |

Prior inference used Lite.ScaleCUA, and prior training used teacher-authored SFT. These measurements are planning anchors. Benchmark 9B against the 4B base on the same Harbor development IDs before treating it as the Office teacher. The fixed old Chrome scores establish a useful candidate and belong in the technical background. [G1 run evidence](../G1_RUN_LOG.md) · [Harbor OSWorld adapter and KVM requirements](https://github.com/harbor-framework/harbor/tree/main/adapters/osworld)

## Stack and one-update gate

| Candidate | Evidence | Decision |
|---|---|---|
| G1 Transformers/PEFT + SGLang | Locally verified LoRA updates, frozen weights, checkpoint resume/reload, native Qwen screenshot/action rendering, and BF16 inference of 4B and 9B with SGLang. G1’s async GRPO and MOPD directories currently describe future entry points. | Reuse for a single-GPU reference update, token/vision parity and evaluation. Use the existing Modal artifacts and Slurm worker recipe as measured references. |
| SkyRL FSDP + vLLM | Native Harbor generator and teacher-only sampled-token OPD are documented. SkyRL documents Qwen3.5 and VLM interaction support. Its fully async tutorial currently specifies the chat-completions path. Its external OPD teacher example scores token IDs via the completions endpoint, so image forwarding and alignment have to be checked independently. | First integration candidate. Pin one revision and prove that the same Harbor screenshot reaches the student, the teacher and the learner with matching response positions. Test one adapter refresh in the same pinned stack. |
| veRL FSDP + vLLM | OPD docs include a vision-language example and a separate-async OPD end-to-end test. LoRA sync is documented. The Harbor OSWorld GUI bridge with our Qwen3.5 pair is an integration item. | Fallback if SkyRL’s Harbor/OPD paths fail to compose. Compare against the same one-update gate. Avoid a second production trainer during the pilot. |
| SGLang shared LoRA serving | SGLang documents mixed-adapter batches and Qwen3.5 source has LoRA-aware hybrid-attention paths. Our historical evaluation served a BF16-merged adapter. Published issue history identifies compatibility questions around split GDN targets such as `in_proj_qkv` and `in_proj_z`. | Use SGLang for final quality evaluation after live unmerged-load parity. Verify the actual adapter target list on the chosen release. If needed, test an explicit common serving-compatible target set before either domain training run and hold it fixed. |

[SkyRL OPD](https://docs.skyrl.ai/docs/examples/on_policy_distillation) · [Harbor integration in SkyRL releases](https://github.com/skyrl-project/SkyRL/releases) · [SkyRL vision-language path](https://docs.skyrl.ai/docs/tutorials/vision_language_rl) · [SkyRL async](https://docs.skyrl.ai/docs/tutorials/fully_async) · [veRL OPD](https://verl.readthedocs.io/en/latest/algo/opd.html) · [veRL LoRA sync](https://verl.readthedocs.io/en/latest/advance/ppo_lora.html) · [SGLang multi-LoRA](https://docs.sglang.io/docs/advanced_features/lora) · [SGLang GDN target issue](https://github.com/sgl-project/sglang/issues/30168)

### Worker layout

1. A KVM-capable CPU host runs two Harbor desktop workers with a cached image and isolated per-task overlays. Use the existing Qwen native action grammar and screenshot policy.
2. The sampler loads the 4B base and a versioned LoRA. Pin that version for an entire episode. Log task ID, seed, screenshot and prompt hashes, exact sampled tokens and behavior logprobs, response masks, executable actions and verifier outcome.
3. The frozen 9B teacher runs a forward pass on each exact student prefix with its screenshot. Retain sampled-token logprobs and check their alignment against a direct Transformers reference. Mask prompt, images, environment observations and padding out of the learner loss. Record the tokenizer, teacher model revision and scoring backend. Scoring prefill processes the context even though supervision is on generated tokens.
4. The learner starts from the 4B base and publishes checksummed adapter versions atomically. Give the initial async run a queue of at most two updates and allow at most one learner-version gap when admitting a batch. Log the policy lag and rejected trajectories. Use the selected framework’s supported behavior-policy correction where required and verify sampler/learner logprob agreement. Sync waits at a batch barrier; async overlaps the next batch’s rollout and scoring with the current update. Start with version changes between episodes.

```mermaid
flowchart LR
    E["CPU host: Harbor OSWorld desktops"] <-->|Screenshots and actions| S["GPU 1: 4B sampler"]
    S -->|Student tokens and history| T["GPU 2: frozen 9B teacher"]
    T -->|Teacher scores and sampled trajectory| L["GPU 3: 4B LoRA learner"]
    L -->|Versioned adapter| S
```

### Throughput and run logging

Print one line per completed episode and optimizer update. Save per-turn and per-stage timing in `events.jsonl`, sampled device telemetry in `gpu-metrics.csv`, and totals in `summary.json`. Join records by run, task, episode, worker, update, and adapter version as applicable. Each episode line includes wall time, turns, sampled tokens, verifier reward, and status. Each update line includes episodes consumed, supervised tokens, loss, scoring and training time, peak GPU memory, and the published adapter version. The one-update pilot reports raw timings. Add percentiles and sample counts once the matched runs supply multiple observations.

| Stage | Record |
|---|---|
| Harbor | Cold provision, warm reset, screenshot capture and transfer, action execution, verifier time, and infrastructure failures by cause |
| 4B sampler | Time to first token, decode time, generated tokens per decode second, episode wall time, and wait time for desktops or adapter refresh |
| 9B teacher | Work queue wait, scoring wall time, input positions processed, and sampled response tokens scored per second |
| 4B learner and publish | Wait for scored data, forward/backward, optimizer step, checkpoint write, publish-to-sampler acknowledgment, and supervised tokens per update |
| Resources and async | GPU utilization and peak device memory by role, queue depth and wait time, policy-version lag at admission, and skipped or retried episodes by cause |

Use **episodes consumed by published updates per wall-clock hour** and **allocated GPU-hours per 100 consumed episodes** for the matched sync/async comparison. Measure from the first scheduled reset to the final adapter acknowledgment, and report provisioning time and total charged GPU-hours separately. Keep task IDs, seeds, rollout limits, and hardware matched. Report verifier rewards, invalid-action rates, retry rates, and policy lag alongside speed. Use queue waits and stage timings to choose the next scaling change. For example, add a desktop worker when the sampler spends substantial time waiting for observations, and test teacher batching when its queue grows while the learner waits for scores.

## Dataset and evaluation

The upstream no-Google-Drive index contains 361 unique IDs. Its single-app counts are **46 Chrome**, **23 Writer**, **47 Calc**, and **47 Impress**, for **117 LibreOffice**. These counts come from the checked-out upstream index that the Harbor package describes. Confirm the full ID join with the pinned Harbor export before finalizing the splits. [Upstream OSWorld](https://github.com/xlang-ai/OSWorld/blob/main/evaluation_examples/test_nogdrive.json) · [Published Harbor package](https://hub.harborframework.com/datasets/xlang-ai/osworld-verified)

| Domain | Available | Train IDs | Dev IDs | Final held-out IDs | Reserve |
|---|---:|---:|---:|---:|---:|
| Chrome | 46 | 24 | 4 | 10 | 8 |
| Writer | 23 | 8 | 2 | 4 | 9 |
| Calc | 47 | 8 | 1 | 3 | 35 |
| Impress | 47 | 8 | 1 | 3 | 35 |
| **LibreOffice subtotal** | **117** | **24** | **4** | **10** | **79** |

Freeze task IDs, parent workflow families, and fixture/artifact hashes before pilot rollout. A first UUID overlap audit against the archived 211-trace export, 25+25 selections, and prior Chrome/visual/original evaluation manifests leaves 26 Chrome, 15 Writer, 38 Calc, and 39 Impress IDs without a match in those files. Check the remaining G1 lineage, workflow-level overlap and package availability before freezing the final holdout. Stratify by app and workflow, group near duplicates, and record cold-start/reset or asset failures as infrastructure outcomes. The resulting claim applies to the frozen held-out subset of OSWorld-Verified.

Train on **48 unique task IDs**, 24 per adapter. Give each ID **four fresh student rollouts** across four passes through the domain’s task list. Each pass uses the current adapter to generate new trajectories. This yields **96 accepted episodes and 24 optimizer updates per adapter** at four episodes per update. The first 12 async Chrome episodes count toward its 96. The separate synchronous Chrome control adds 12 episodes and three updates.

The final matrix is **3 model modes × 20 held-out tasks × 2 matched passes = 120 trials**. Run the base, Chrome LoRA, and Office LoRA on the same fixtures with matched settings and seeds. Use fresh reset state on each pass, log per-task rewards, and report within-domain and cross-domain scores. Two passes measure repeatability on 20 unique IDs. The exploratory quality target is a net improvement of at least two solves per ten own-domain tasks on average, with no net loss on the other domain. The 24 development trials cover 4B/9B qualification on eight development tasks and the two matched Chrome checkpoints on four Chrome development tasks.

## GPU calculation

The prior live 4B Chrome evaluation averaged **2m45s per rollout**. The later SFT runs averaged **5m33s** of learner time per stored Chrome trace and **10m03s** per stored visual trace. Use **five minutes per live Harbor rollout** as a planning assumption and measure both domains in the pilot. Carry a provisional 44,000 input positions per episode through teacher and learner calculations, including screenshot and history.

| GPU role | Minutes per episode | Basis |
|---|---:|---|
| 4B sampler | 5.0 | Estimate for a live Harbor episode including desktop reset, model generation, actions and verifier. |
| Frozen 9B teacher | 5.0 | 44,000 positions ÷ 150 positions/s ≈ 4.9 minutes for forward scoring. Rate is provisional. |
| 4B LoRA learner | 10.5 | 44,000 positions ÷ 70 positions/s ≈ 10.5 minutes for the learner. The previous Chrome SFT run measured about 80 positions/s. |

Reserve three GPUs during the training waves. The synchronous control waits for rollout, scoring, and learning in sequence. The async plan uses the slowest stage and adds 20% for partial overlap, queue drain, stragglers and adapter sync. The final contingency covers additional failures, debugging, and checkpoint or export overruns.

| Stage | Calculation | GPU-hours |
|---|---|---:|
| Pilot | One GPU × 3h for isolated profiling + three GPUs × 1h for an integrated update | 6.00 |
| Synchronous Chrome control | 3 GPUs × 12 × (5 + 5 + 10.5) min ÷ 60 | 12.30 |
| Async Chrome LoRA | 3 GPUs × 96 × 10.5 min ÷ 60 × 1.20 | 60.48 |
| Async Office LoRA | 3 GPUs × 96 × 10.5 min ÷ 60 × 1.20 | 60.48 |
| Quality evaluation | One GPU × (144 trials × 5 min ÷ 60 + 2h setup and adapter checks) | 14.00 |
| **Subtotal** | | **153.26** |
| **With 20% contingency** | 153.26 × 1.20 | **183.91** |
| **Requested allocation** | | **200 GPU-hours** |

Three passes yield 72 episodes per adapter and cost **147.6 GPU-hours** under the same three-GPU assumptions. This is the scope to run under a 150 GPU-hour cap. With four passes and a 12-minute learner, the estimate rises to **205.7 GPU-hours**. If three GPU roles require a four-GPU reservation throughout training, count the fourth GPU. In that case, three passes cost **188.8 GPU-hours** at the planning rates. Use the pilot to determine the feasible number of passes and preserve the full evaluation matrix.

### CPU desktop budget

Plan for **about 75 CPU-host hours**, or roughly **600 vCPU-hours** on an 8-vCPU host. Start with 32 GiB RAM and two isolated guests, then size the host using the pilot. The estimate comes from 4h of pilot wall time + 4.1h for sync + 40.32h for both async waves + 14h for evaluation, multiplied by 1.20.

Perlmutter CPU probe `61892592` ran an OCI container via Podman-HPC in a seven-second CPU-only allocation. On the tested node, `/dev/kvm` and the Docker socket were absent. Harbor’s OSWorld adapter requires KVM for practical runtime. Plan to run Harbor desktops on a lab Linux host or a cloud CPU instance with verified KVM support, and keep that desktop cost separate. Perlmutter CPU nodes remain suitable for ordinary containerized preprocessing and orchestration. The learner uses 80 GB initially because the prior run reached 49.4 GiB of sampled device memory. Qualify 40 GB separately for an isolated sampler or teacher. [CPU probe log](../../artifacts/harbor-opd/nersc-cpu-preflight/result-61892592.txt)

[NERSC containers](https://docs.nersc.gov/development/containers/) · [Perlmutter CPU and GPU resources](https://docs.nersc.gov/systems/perlmutter/architecture/) · [Harbor OSWorld KVM requirements](https://github.com/harbor-framework/harbor/tree/main/adapters/osworld#notes--caveats)

## Execution

1. **Pipeline pilot.** On one Chrome and one Office task, verify Harbor reset and verifier behavior, capture the student’s screenshots and exact token IDs, and score them with the frozen 9B. Verify token alignment and masks against Transformers, run a LoRA optimizer update, and republish the adapter to the sampler. Record HBM, per-stage time and GPU idle time. The pilot includes a short check of both unmerged adapter slots on SGLang.
2. **Matched Chrome control.** Run three synchronous updates and the first three async updates on the same scheduled Chrome IDs. Compare progress, runtime and staleness before extending the async run.
3. **Two adapters.** Extend Chrome and run Office separately, each starting from the original 4B base for its first update. Target four passes and 24 updates per adapter. Recalculate the pass count from measured rates and resource placement.
4. **Quality evaluation.** Load both completed adapters on one shared 4B server. Run the paired 20-task quality matrix and report domain-level verifier scores, paired wins/losses, and reset failures.

## Copy-ready GPU request

**Subject: Request for 200 GPU-hours for two async OPD adapters**

We request **200 A100 GPU-hours** to train and evaluate two Qwen3.5-4B LoRA adapters, one for Chrome and one for LibreOffice, using a frozen Qwen3.5-9B teacher. We will train on 48 distinct Harbor OSWorld tasks, with four fresh rollouts per task, for 192 training episodes across both adapters. The asynchronous pipeline uses three GPUs, one each for the student sampler, teacher scoring and LoRA learner. A short integration pilot and matched synchronous Chrome control will verify the pipeline before the two full training runs.

The estimate is **6 GPU-hours** for the pilot, **12.3** for the synchronous control, **121.0** for both async training runs, and **14.0** for evaluation. This uses five-minute live rollouts, five-minute teacher scoring and 10.5-minute learner time per episode. Including 20% contingency brings the estimate to **184 GPU-hours**, rounded to a **200 GPU-hour** request. Final evaluation will serve both adapters from one SGLang base and report task success against the base model on the same 20 held-out tasks. The Harbor desktop runtime has a separate CPU budget.

