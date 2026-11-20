# W7 contracts and budget handoff

Status: PARTIAL. Portable contracts are implemented and tested. No model, environment, training, or paid execution has been performed by this workstream.

Owned paths: `g1/contracts/`, `g1/__init__.py`, `tests/contracts/`, `pyproject.toml`, `budget/`, and `scripts/budget.py`.

The public API is exported from `g1.contracts`: `ContractError`, `canonical_json`, `hash_config`, `hash_file`, `load_config`, `validate_record`, `read_jsonl`, `write_json`, `append_jsonl`, and `BudgetLedger`. Configurations use JSON or TOML. Config hashes are SHA256 of canonical UTF-8 JSON; artifact hashes cover exact file bytes. Unknown measurements and provenance stay null; unknown parent lineage is null, while a reviewed empty parent list is `[]`. Structural schema validation does not itself approve data for training.

Budget operations lock the ledger for the complete read/check/append transaction, retain lifecycle events, and replace reservations with actual cost in totals. Cancellation releases a reservation. Duplicate IDs, invalid transitions, nonfinite/negative money, and oversubscribed reservations fail. Actual overruns are recorded honestly and make the summary fail the cap check. A protected $100 evaluation reserve is configured in `budget/policy.json`; changing it requires a recorded coordinator decision. Ledger writes do not launch jobs or supply authorization.

Commands actually run:

```sh
python3 -m pytest -q tests/contracts
# exit 0: 36 passed
python3 scripts/budget.py summary
# exit 0: actual $0, outstanding reservations $0, protected evaluation $100
UV_CACHE_DIR=/private/tmp/g1-uv-cache uv lock --offline
# exit 1: tomli==2.0.1 unavailable in offline index cache
```

The first `uv lock --offline` attempt used the default cache and could not create a cache temporary file; the explicit writable-cache retry above reached resolution. No dependency lock has been fabricated. Python 3.10.9 and pytest 8.3.4 ran the tests; Python 3.10 TOML parsing uses tomli 2.0.1. The root coordinator owns further environment setup and lock resolution.

Evidence: local unit tests only. No experiment run IDs. Cost: $0 incurred by this workstream. Remaining acceptance: real workstream handoffs and run artifacts must validate during integration; G0 remains unaccepted until real model/environment/trainer evidence exists. Next executable check: `python3 scripts/budget.py summary` and the combined test suite after integration.
