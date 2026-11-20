# G0 stack

This file records integration decisions, not an interoperability certificate.

| Component | Pin | Observed status |
|---|---|---|
| Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Local processor loaded and both weight shards hashed; inference not run |
| CUA-Lite | `2af69268c0573f4c12aac391cc03125e6d5c7974` | Native parser/history/export run with local fixtures |
| Official OSWorld | `044bc33901cb893808e3f91ebc9a17ed8e54b44c` | Source/task hashes checked; official VM not run |
| SGLang | `8ba96460440c6f83ed523b33ed07b05e302ad690` | Upstream pin inspected; serving NOT_VERIFIED |
| Transformers / Torch | `5.3.0` / `2.9.1` | Actual processor/Trainer imports tested on macOS Python 3.12 |
| PEFT / Accelerate | `0.18.1` / `1.12.0` | Actual API imports; CUDA update/reload NOT_VERIFIED |
| Torchvision / Pillow | `0.24.1` / `12.0.0` | Real image processor integration tested |
| Parquet | PyArrow `24.0.0` | Installed; JSON native path exercised; see data tests for format coverage |

`uv.lock` pins the project's optional dependency groups. It is not a validated combined Linux SGLang/OSWorld server lock. The server and environment retain separate upstream installations; cloud preflight must resolve their compatibility.

See `docs/stack-runtime.md` for source links, VM requirements, exact runtime commands and rejected packaging-fork substitution. See `docs/training.md` for the Slime versus PEFT decision. Harbor, Omni, SkyRL and vLLM are not required or integrated for this initial path.
