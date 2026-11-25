# Local setup

Use Python 3.12 and the locked dependencies. A fresh checkout also needs the pinned model in `Qwen3.5-4B/` and the inputs for the selected experiment under `artifacts/`.

```bash
uv sync --python 3.12 --frozen --extra test --extra sft --extra data --extra native-check
uv run --no-sync python -m pytest -q
```

Clone the native dependencies on a fresh checkout.

```bash
git clone https://github.com/cua-lite/cua-lite.git .upstream/cua-lite
git -C .upstream/cua-lite checkout 2af69268c0573f4c12aac391cc03125e6d5c7974
git clone https://github.com/xlang-ai/OSWorld.git .upstream/OSWorld
git -C .upstream/OSWorld checkout 044bc33901cb893808e3f91ebc9a17ed8e54b44c
G1_RUN_NATIVE_TESTS=1 uv run --no-sync python -m pytest -q
```

For the older compatibility workflow, use the [G0 commands](../stack-runtime.md#g0-compatibility-commands) and [official OSWorld runtime guide](../stack-runtime.md).
