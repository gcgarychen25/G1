# ScaleCUA task-family overlap decision

**Status:** PROPOSED — requires review and signature before General SFT  
**Date:** 2026-11-20  
**Scope:** policy for Lite.ScaleCUA training tasks that share a task family with the frozen Lite.OSWorld evaluation inventory

## Decision

Select one:

- [ ] `reject` — exclude every training task whose parent/family ID intersects the frozen evaluation inventory.
- [ ] `documented_external_reference_mismatch` — retain overlapping families and record the overlap as an explicit external-paper mismatch.

## Evidence required

- [ ] Frozen Lite.OSWorld inventory path: `configs/eval/lite-osworld-332.json` or `configs/eval/lite-osworld-328.json`
- [ ] Inventory SHA256:
- [ ] Training selection manifest SHA256:
- [ ] Exact task-ID and parent/family-ID intersection count:
- [ ] Reviewed-by:
- [ ] Review date:
- [ ] Rationale for accepting or rejecting overlap:

## Guardrail

Do not use `diagnostic_only` for General SFT. The 10-task and 20-task diagnostic sets are not paper-protocol inventories.
