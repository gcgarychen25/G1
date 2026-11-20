# G0 implementation verification — 2026-10-26

The portable implementation is complete and locally verified. Real G0 acceptance remains BLOCKED. No baseline score, trained G1 checkpoint, model improvement or cloud cost measurement is asserted.

## Executed checks

| Command/check | Actual result |
|---|---|
| `G1_RUN_NATIVE_TESTS=1 .venv/bin/python -m pytest -q` | **151 passed in 10.14 seconds** |
| Every `scripts/*.py --help` (10 scripts) | Exit 0 |
| Python compilation of g1/scripts/tests | Exit 0 |
| `scripts/eval.py validate-splits --tasks data/manifests/tasks.jsonl` | 370 structurally eligible records; 369 final + 1 independent dev |
| `scripts/budget.py summary` | $0 actual, $0 outstanding, $100 protected; within $300 cap |
| Real local AutoProcessor + native CUA adapter/export + W4 collator | Passed; fixture inputs only |
| Real Trainer/PEFT API imports | Passed; no optimizer run |
| Both local base-model weight shards | Hashed by W1 preflight; see W1 handoff |
| `scripts/prepare_compatibility.py` | Two native-rendered synthetic examples, explicitly unaccepted for S0 |
| `scripts/train_sft.py --config configs/sft/g0.json` | Expected exit 2: input/dependencies pass, CUDA absent |
| `scripts/check_g0.py --output release/g0.json` | Expected exit 2, accepted=false |
| Local independent-task smoke invocation | Blocked before model/VM execution; prerequisite failure retained |

The aggregate test log and exact tested file hashes are in `results/local-verification-20261026-final/`. CLI/compile results are in `results/local-cli-checks-20261026.json`. Training preflight is `results/training-preflight-20261026.json`. W1 handoff links its runtime preflight and failed smoke records. The test harness uses a real local processor and real upstream CUA code, but fixtures supply model/VM behavior; no fixture score is a benchmark result.

## Integrated fixes and design boundaries

- Reconciled shared record null semantics, configuration hashing, budget settlement and retry accounting.
- Fixed training log API usage and resume identity so a new job/output directory can resume the same recipe/data checkpoint.
- Added independent development tasks to remove the conflict between reserving all official tasks and needing a smoke task.
- Kept all official tasks protected in one conservative source family. Unknown external corpus lineage remains quarantined.
- Separated synthetic G0 optimizer diagnostics from accepted S0 training data/candidates.
- Corrected grounding-versus-workflow adapter history configuration after executing the real exporter/processor integration.
- Preserved weight files, prior specification intent and source inputs; no code was published and no paid job was launched.

## Remaining execution requirements

The host is macOS without CUDA/KVM or a running prepared OSWorld VM. The cloud evaluator dependency environment and SGLang server remain unverified. A pinned project code revision must precede accepted real evidence. The real corpus is unapproved and the evaluation protocol is deliberately DRAFT until measured affordability.

`docs/cloud-options.md` contains the bounded rental proposal, confirmed public-source facts and remaining account/image/watchdog inputs. No local AWS or RunPod CLI/account configuration was found. Obtain exact account quotes and a complete provider shutdown plan before requesting paid-batch authorization. G0 can fail even if all local tests pass; preserve that outcome and its costs honestly.
