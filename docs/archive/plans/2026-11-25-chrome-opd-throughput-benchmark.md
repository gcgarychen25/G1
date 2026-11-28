# Chrome OPD throughput experiment

Compare four versus eight concurrent Harbor desktop sessions with Qwen3.5-4B as the student and Qwen3.8-27B as the frozen teacher. Keep eight episodes per optimizer wave and use the same two A100 80 GB roles, CUA-Lite adapter, objective, and weight reload path as the 27B pilot.

## Hypothesis

Eight concurrent desktops will increase the number of episodes incorporated into published updates per A100-hour. More simultaneous student requests should give SGLang more work while the teacher scores episodes that are already complete. Expect higher overlap between rollout and teacher scoring, and a shorter interval from first rollout admission to weight reload.

Eight sessions can also burden the desktop host or finish episodes faster than GPU 1 can score them. A growing teacher queue, longer reset or action latency, or an unchanged interval from the last rollout to weight reload would distinguish those cases. The first 27B pilot sampled one episode per wave. Its second wave spent 40.3 seconds on the rollout and 41.5 seconds afterward. That leaves the bottleneck at eight episodes open. The pilot traces and telemetry are under `artifacts/harbor-opd/gate-c/opd-pilot-38-27b/`.

## Matched comparison

| Setting | Arm A | Arm B |
|---|---:|---:|
| `batch_size` | 8 | 8 |
| `max_concurrency` | 4 | 8 |
| Maximum optimizer updates | 2 | 2 |
| Student policy at start | Fresh 4B base | Fresh 4B base |
| Teacher CPU offload | Enabled | Enabled |

Start each arm with a fresh SGLang instance and learner so the served weights, optimizer, and schedule cursor start at the same version. Pin both model revisions, the CUA-Lite and Harbor versions, container, sampler settings, action budget, LoRA targets, loss, retry policy, and desktop configuration. Disable epoch-end evaluation for these timing runs. Keep the same fixed sequence of task IDs and seeds in both arms.

Capture Harbor health before the first reset in each arm and begin with four ready standbys. Log startup and first-wave timings in both arms. Use the second wave for the primary warm comparison and both waves for the all-in comparison. Concurrency can change trajectories and therefore the first adapter update. Report differences in response length, verifier outcomes, and work consumed alongside warm wall time. A replay of identical saved turns can isolate scorer or learner speed if the live workloads diverge materially.

Use the first 16 tasks produced by `build_epoch_schedule` with seed 42 after excluding the seven hard-Chrome calibration candidates from a benchmark copy of the frozen train split. Preserve the original manifest and record its SHA-256 (`ba4efd428826800c7d5beb3e2ac12e5d8a0e738b063c8aa62cf9c9862ec05a1d`) with the derived manifest. The plan uses two updates per arm, 32 scheduled episode slots in total, and a proposed 45-minute Slurm cap per arm. At two GPUs per allocation the maximum allocation is 3 A100-hours across both arms. Verify the Harbor VM is stopped after the live work or on failure. [Scheduler](../../g1/training/opd/scheduler.py) · [Frozen splits](../../configs/eval/osworld-opd-splits.json) · [Calibration candidates](2026-11-25-codex-handoff-qwen38-opd.md)

| First wave task | Seed | Second wave task | Seed |
|---|---:|---|---:|
| `9f3f70fc-5afc-4958-a7b7-3bb4fcb01805` | 1042 | `99146c54-4f37-4ab8-9327-5f3291665e1e` | 1050 |
| `2ad9387a-65d8-4e33-ad5b-7580065a27ca` | 1043 | `a728a36e-8bf1-4bb6-9a03-ef039a5233f0` | 1051 |
| `ae78f875-5b98-4907-bbb5-9c737fc68c03` | 1044 | `0d8b7de3-e8de-4d86-b9fd-dd2dce58a217` | 1052 |
| `f79439ad-3ee8-4f99-a518-0eb60e5652b0` | 1045 | `7a5a7856-f1b6-42a4-ade9-1ca81ca0f263` | 1053 |
| `7b6c7e24-c58a-49fc-a5bb-d57b80e5b4c3` | 1046 | `b7895e80-f4d1-4648-bee0-4eb45a6f1fa8` | 1054 |
| `44ee5668-ecd5-4366-a6ce-c1c9b8d4e938` | 1047 | `3299584d-8f11-4457-bf4c-ce98f7600250` | 1055 |
| `a96b564e-dbe9-42c3-9ccf-b4498073438a` | 1048 | `3720f614-37fd-4d04-8a6b-76f54f8c222d` | 1056 |
| `59155008-fe71-45ec-8a8f-dc35497b6aa8` | 1049 | `12086550-11c0-466b-b367-1d9e75b3910e` | 1057 |

## Implementation changes

The scheduler already accepts `batch_size` and `max_concurrency`. Use two benchmark configs and the existing `--max-updates 2` entry point. Base both on the Chrome recipe with the 27B model path, CPU offload, and a benchmark manifest. Save resolved configs, task schedules, and their hashes in each arm's output directory. The comparison exercises the existing wave scheduler and objective. [Training entry point](../../scripts/train_opd.py) · [Chrome recipe](../../configs/opd/chrome.json)

| Code | Change | Verification |
|---|---|---|
| [SGLang client](../../g1/runtime/serving.py) and [rollout runner](../../g1/runtime/rollouts/runner.py) | Time the SGLang request and populate the existing `TurnRecord.gen_wall_seconds`. Keep image encoding and record writing outside that duration. Log desktop slot wait, reset, standby wait, action RPC, verifier, and episode seal. Retain prompt and completion token counts and finish reasons. | Use a timed fake SGLang response to assert nonzero request time, unchanged IDs/logprobs, and preserved legacy record reads. |
| [Wave scheduler](../../g1/training/opd/scheduler.py) | Stamp each attempt when queued, admitted, ready for scoring, and consumed. Record teacher wait and score intervals, queue depth, last rollout completion, CPU offload, learner update, checkpoint save, export, and SGLang acknowledgment. Attach task, seed, wave, attempt, and served policy version to joinable events. | Extend the mocked wave test to show score start before the last rollout seals and the next wave starting after weight acknowledgment. Cover retries so attempts and consumed episodes reconcile. |
| [Teacher scorer](../../g1/training/opd/teacher.py) and [learner](../../g1/training/opd/learner.py) | Break out teacher reload from scoring time. Record scored turns, prompt/response token counts, learner forward/backward and optimizer timing at the available granularity, plus allocated memory peaks. Keep the existing log-probability and loss checks. | The teacher's total time includes reload and scoring. A timing-enabled run preserves the same loss and policy transitions. Keep per-kernel instrumentation to a short follow-up trace if needed. |
| [Perlmutter launcher](../../scripts/nersc/train-opd.slurm) | Collect per-GPU utilization and memory at one-second intervals for the benchmark. Save a UTC wall-clock and local monotonic time pair for alignment with CUDA and Slurm logs. Record GPU identity and role, VM boot/health/stop, and Slurm accounting. | Both GPUs have samples across the timed wave. The report distinguishes startup, allocated time, and the warm wave. |
| Proposed `scripts/summarize_opd_timing.py` | Read each arm's receipts and write an aggregate comparison, a per-task paired table, and an aligned phase timeline. Write `comparison.json`, `paired-tasks.csv`, `review.md`, and a timeline. Report missing timing as missing and compute stage overlap from intervals. Preserve the raw events and episode records. | Reconcile totals with `summary.json`. Exercise overlapping intervals, dropped slots, retries, and missing timestamps on CPU fixtures. |

Use the existing serving and scheduler tests for the preflight.

```bash
.venv/bin/python -m pytest -q tests/runtime/test_serving_opd.py tests/training/test_opd_scheduler.py tests/training/test_opd_core.py tests/evaluation/test_opd_splits.py
```

## Experiment review

Report **episodes incorporated into SGLang-acknowledged updates per allocated A100-hour**. For the warm interval, multiply the seconds from first admitted rollout to policy acknowledgment by two GPUs and convert to hours. For the all-in figure, use Slurm allocation time. Record first launch and model load separately so the cost of a restart is visible. Show numerator and denominator in both arms.

| Review item | Evidence to retain |
|---|---|
| Main comparison | Warm and all-in episodes per A100-hour, response tokens per A100-hour, rollout-to-publish time per wave, and GCP VM minutes. Show raw counts and the change from four to eight sessions. |
| CPU and GPU overlap | One timeline for both GPUs, with startup, live desktops, teacher scoring, CPU transfers, learner work, and SGLang acknowledgment. Report overlapping rollout/scoring seconds, last-rollout-to-publish time, and sampled idle fractions with their sampling interval. |
| Queue and stage latency | Active desktop count, teacher-ready backlog in episodes and tokens, wait before scoring, and time for the queue to drain after the final rollout. Report reset, generation, desktop action, verifier, teacher, reload/offload, learner, checkpoint, and sync durations. Include the slowest task and its phases. |
| Paired task rows | Task ID, seed, wave, policy, attempts, status, verifier reward, action failures, turns, prompt/response tokens, and phase times in both arms. Keep both a per-task view and aggregate quantiles with sample counts. |
| Update integrity | Episodes attempted, sealed, scored, and consumed. Include drops, retries, loss, gradient norm, adapter and frozen-base checks, mean and worst-token log-probability drift, and served weight acknowledgment. Verify all samples used by the wave came from its pre-update policy. |
| Reproduction and cost | Resolved config and split hashes, model revisions, code/container/harness revisions, Slurm job IDs and allocated GPU time, VM lifecycle, and paths to raw receipts. |

Lead the review with the throughput difference, then show which interval changed and whether longer trajectories or failures explain it. Consider an engineering gain of roughly 10% or more worth pursuing if coverage and update integrity are comparable. A close or workload-sensitive result warrants a second matched pair in the opposite arm order. Both comparisons use a small sample, so report raw episode differences and refrain from claiming Chrome reward lift.

## How the review selects the next change

| Observation | Next isolated test |
|---|---|
| Eight sessions improve throughput and preserve coverage | Use eight as the baseline for the next benchmark. |
| Reset or desktop step time rises with eight sessions | Test Harbor capacity or reset warmup with the same learner. |
| Teacher queue grows while the learner waits for targets | Batch compatible teacher turns under a token budget and test logits against the per-turn path. |
| Teacher queue stays empty until late in the wave | Try scoring completed turns before the episode seals, with the same final admission rule and episode weighting. |
| Backward or CPU transfers dominate after scoring | Profile that interval before changing batch scheduling. Compare a shorter compute path or fewer transfers on identical inputs. |
| The update and publish barrier still dominates | Compare bounded one-version-lag sampling against the measured synchronous baseline. Verify episode weight identity and record lag, discards, and throughput. |

Sampled utilization supports the diagnosis. Phase-level MFU would require a model FLOP count and compute timing for the corresponding workload. An annotated short GPU trace can identify transfer and kernel gaps after the stage timings identify a target. [NVIDIA profiling guide](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/best-practices.html)
