# Dataset sources

Planned home for dataset adapters and source-specific admission. Each source pins its revision and maps raw traces into canonical task, turn, action, and image records. Admission checks provenance, licensing, source quality, and overlap with frozen evaluation tasks and families.

Reuse the [native renderer](../native.py) when a source targets the same CUA protocol. Keep rendered token boundaries, image integrity, and complete-trajectory checks shared across sources. The first new source should carry a small raw-to-export fixture with accepted and rejected traces.

The active ScaleCUA path is in [scalecua.py](../scalecua.py). Its training admission is currently enforced in [training config](../../training/config.py).
