# G0 Initial Milestone Implementation Plan

> **Execution:** Use the established workstream assignments with subagent implementation in this chat and coordinator integration checks.

**Goal:** Implement the executable code needed to attempt G0 feasibility, plus the data and SFT preparation needed to verify training compatibility, without claiming unrun experiments.

**Architecture:** Thin Python integration wraps pinned CUA-Lite and the official OSWorld environment. Shared validated records, canonical configuration hashes, a single budget ledger, and explicit evidence gates connect runtime, evaluation, data, and training. Heavy framework imports are lazy so portable checks run locally.

**Tech Stack:** Python, standard-library contracts and CLIs, pytest, upstream CUA-Lite/OSWorld, and a verified training backend selected from source inspection.

## Scope and independent work

| Work | Owner | Paths | Depends on |
|---|---|---|---|
| Shared records/configuration/budget | W7 subagent | `g1/contracts`, `tests/contracts`, root package files, `budget` | Spec |
| Environment, preflight, real smoke runner | W1 subagent | `g1/runtime`, runtime scripts/configs/tests | W7 API |
| Task selection, protocol, attempts, comparison | W2 subagent | `g1/evaluation`, evaluation scripts/configs/tests, task manifest | W7 API; W1 for actual runs |
| Source audit, validation, deterministic export | W3 subagent | `g1/data`, data scripts/configs/tests, training manifest | W2 exclusions for accepted data |
| SFT compatibility, masking, LoRA/save/reload | W4 subagent | `g1/training`, SFT scripts/configs/tests | W3 export contract |
| Integration and evidence report | Coordinator | README, shared status/decisions/stack, integration tests, reports/release | Accepted handoffs |

W7 starts first. W1/W2/source audit proceed independently once the contract is published; the four-agent concurrency limit requires reusing slots. W4 starts after the export interface is defined. Strictly disjoint files are used because this repository has no initial commit; existing reference weights and specification files are preserved.

## Ordered verification

1. Inspect and pin upstream APIs before implementing adapters. Record exact revisions and separate source support from exercised compatibility.
2. Implement and test required record fields, null measurements, deterministic hashes, immutable artifacts, and reservation settlement without double counting.
3. Exercise malformed action, reset failure, model failure, retry, duplicate outcome, missing outcome, zero baseline, and transitive split overlap cases.
4. Exercise missing images, invalid supervision, unknown provenance, source hashes, deterministic exports, and supervised-only loss masking.
5. Run all portable tests, compile Python, and execute every CLI help/preflight command. Validate cross-workstream handoffs and config parsing.
6. Inspect the actual installed processor on a small synthetic image/action example if compatible; identify it as a compatibility check, not training data or benchmark evidence.
7. Generate honest G0 status and report: real GPU training, real OSWorld execution, profiling, and cost feasibility remain unverified until executed.

## Acceptance boundary

Code completion and G0 acceptance are separate. G0 requires a real reset/screenshot/model/action/evaluator loop, cloud trainer compatibility, and an affordable frozen evaluation scope. No paid GPU/API jobs are authorized in this implementation request. A bounded cloud batch must include a real provider quote, pinned image, command, timeout, outputs, teardown and reservation before approval. W5/RL and W6/local deployment remain deferred.
