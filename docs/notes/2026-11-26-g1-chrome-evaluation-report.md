# G1 Chrome evaluation and post-training decision

November 26, 2026

**Pause Chrome post-training and keep Gate D pending.** Qwen3.8-27B won Ryanair and tied Qwen3.5-4B overall on the travel and shopping baseline. With `xhigh` thinking, it passed Steam and produced malformed tool calls on all three flight tasks. The next investment should be a reproducible evaluation with a working reward signal. That gives us a basis for deciding whether to try verifier-based reinforcement learning or revisit targeted on-policy distillation (OPD).

## What we ran

| Run | Scope and coverage | Result |
| --- | --- | --- |
| Frozen Chrome dev | Four tasks × two seeds. Eight new 27B episodes compared with eight archived 4B episodes. | The 27B earned full verifier credit on **6/8** versus **5/8** for the 4B. Both solved **3/4** distinct tasks. The extra win was Qatar seed 202. On Qatar seed 101, the 27B earned full credit after a malformed final wait call. Among the seven pairs with clean action parsing, the 27B had one win and six ties. |
| Initial travel and shopping launch | Eight tasks planned per model. Stopped after the model-visible resets showed blank Chrome tabs where the task definitions specified starting sites. | Four episode events were logged before cancellation. The starting-state mismatch excludes this launch from capability comparisons. |
| Corrected travel and shopping baseline | Eight tasks checked for access. Five reached model evaluation, with one attempt per model at seed 101. Tripadvisor triggered one same-seed retry for each model. | Four tasks had valid scores for both models. **Each model solved 2/4**. The 27B won Ryanair, the 4B won Steam, and Qatar and Delta tied. |
| 27B thinking probe | Four new episodes at seed 101 on the same four scorable tasks. The comparison uses the archived thinking-off episodes from the corrected baseline. | **Thinking on 1/4, thinking off 2/4.** Thinking on passed Steam and scored zero on all three flight tasks. All four verifier results were valid. |

The three usable runs produced **24 new episode receipts**, including two infrastructure retries. **20 produced valid verifier scores.** These counts include repeated tasks and seeds. The four events from the cancelled launch and the reused 4B dev baseline are outside those totals. The seven harder Gate C.2 calibration tasks remain unevaluated as a group. The existing ten-task Chrome holdout remains reserved for student evaluation.

## Travel and shopping results

The numbers below are full-credit verifier outcomes at seed 101.

| Task | 4B | 27B thinking off | 27B thinking on (`xhigh`) |
| --- | ---: | ---: | ---: |
| Qatar Airways, Mumbai to Stockholm | 1 | 1 | 0 |
| Ryanair, Dublin to Vienna for two adults | 0 | 1 | 0 |
| Delta, JFK to Chicago O’Hare | 0 | 0 | 0 |
| Steam, add Dota 2 DLC to cart | 1 | 0 | 1 |

- **Ryanair is the clearest candidate for a targeted teacher test.** The 27B submitted the required route, date, passenger count, and one-way setting. The 4B ended on a promotion page. A single paired win supports testing whether the 27B can recover from that exact student state. A broader advantage across travel tasks remains open.
- **Thinking mode exposed a tool reliability problem.** With thinking on, Qatar produced a tool wrapper missing `action`, Ryanair produced malformed tool-call XML, and Delta omitted `text` from a typing action. The model generated 3,601 confirmed thinking tokens across the four episodes. All responses stopped within the 2,048-token per-turn cap. Thinking off is the provisional default for this harness.
- **Four planned tasks were unscored.** Macy’s, Kohl’s, and Cars.com blocked the Harbor browser before inference. Their task definitions request a proxy, and the current Harbor setup calls the adapter with its default proxy setting of `None`. The exact blocking rules remain open. Tripadvisor’s date-rule verifier raised `KeyError: 'week after next Saturday'` on both models’ initial runs and retries. Its fallback zero rewards were excluded. The working tasks measured flight search and cart state. [Harbor setup](../../g1/runtime/rollouts/harbor_pool.py)

The corrected baseline used verified starting pages, the same screen size, sampling settings, 30-turn limit, and verifier for each matched task. The 4B and 27B used their native CUA-Lite configurations, with thinking on for the 4B and off for the 27B in the main baseline. The 27B thinking probe and its archived control ran in separate live batches. Across the commercial slice, one seed, four valid pairs, and live-site variability limit the conclusion. Teacher corrections on the 4B’s own observations and post-training improvement on held-out tasks remain unmeasured.

## Proposed direction after the pause

1. **Validate one resettable task family before training.** Use a sandbox for travel search or shopping search and cart actions. Pin the starting page, product or itinerary data, and verifier. Check that an untouched reset and an intentionally wrong result both fail, a known correct result passes, and a fresh reset reproduces those checks. Keep infrastructure failures separate from reward outcomes.
2. **Measure the base 4B’s reward distribution.** Run repeated attempts across task variants and record successes, failure modes, and action-format errors. If the same task groups regularly produce both successes and failures, a small verifier-based RL pilot can use that reward signal. If groups consistently return the same reward, adjust task difficulty or validate intermediate rewards before spending training compute. Evaluate any trained checkpoint on held-out variants against the unchanged base and existing baselines.
3. **Revisit OPD selectively if the teacher provides usable corrections.** A repeatable 27B advantage on the chosen task family and executable recovery actions from saved 4B states would justify a targeted trial. Ryanair is the first case to examine. Broad loss sweeps and larger-teacher serving have lower priority until that evidence exists.

The November 25 smoke and throughput runs demonstrated that the pipeline can score rollouts, update a LoRA adapter, and publish it. They leave the held-out quality question open. The pause applies to training investment. The run configurations and evaluation infrastructure remain useful for diagnosis. [Gate A–C validation](../plans/2026-11-25-gate-a-c-validation-report.md) · [Throughput review](../../artifacts/harbor-opd/gate-c/chrome-throughput-4v8-20261125/review/review.md)

## Compute and receipts

| Slurm job | Chosen task scope | Allocated A100 time | Harbor VM runtime |
| --- | --- | ---: | ---: |
| `62045488` | Frozen dev qualification | 15m 21s | 13m 06s |
| `62046805` | Cancelled reset diagnosis | 8m 33s | 6m 40s |
| `62047512` | Corrected travel and shopping baseline | 24m 57s | 22m 37s |
| `62048935` | 27B thinking probe | 10m 06s | 7m 28s |
| **Total** | | **58m 57s (0.983 A100-hours)** | **49m 51s** |

All four allocations ended, and each launch has a GCP `TERMINATED` receipt. The last verified shutdown was **2:00:49 p.m. ET on November 26**, with the Perlmutter user queue empty. These are runtime measurements from Slurm and GCP instance timestamps.

Run evidence is archived locally. [Frozen dev qualification](../../artifacts/harbor-opd/gate-c/chrome-teacher-native-20261126/review.md) · [Reset diagnosis](../../artifacts/harbor-opd/gate-c/chrome-travel-shopping-baseline-20261126/reset-finding.md) · [Corrected baseline](../../artifacts/harbor-opd/gate-c/chrome-travel-shopping-verified-reset-20261126/review.md) · [Thinking probe](../../artifacts/harbor-opd/gate-c/chrome-travel-shopping-27b-thinking-20261126/review.md) · [Eight-task manifest](../../artifacts/harbor-opd/gate-c/chrome-travel-shopping-20261126/shortlist.json)
