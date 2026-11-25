"""Tests for deterministic G1 OPD OSWorld-Verified task split manifest."""
import json
from pathlib import Path

from scripts.build_opd_splits import PINNED_DEV_TASKS, build_opd_splits

ROOT = Path(__file__).resolve().parents[2]


def test_opd_splits_exact_counts_disjoint_and_leakage_free():
    manifest = build_opd_splits(
        catalog_path=ROOT / "configs/eval/osworld-test-all.json",
        prior_heldout_paths=[
            ROOT / "configs/eval/osworld-heldout-20.manifest.json",
            ROOT / "configs/eval/lite-osworld-chrome-heldout-5.json",
        ],
    )
    assert manifest["summary"] == {
        "chrome": {"train": 32, "dev": 4, "heldout": 10, "reserve": 0},
        "libreoffice": {"train": 75, "dev": 9, "heldout": 18, "reserve": 15},
    }
    by_app = manifest["splits_by_application"]
    assert len(by_app["libreoffice_writer"]["train"]) == 14
    assert len(by_app["libreoffice_calc"]["train"]) == 31
    assert len(by_app["libreoffice_impress"]["train"]) == 30
    for app in ("libreoffice_writer", "libreoffice_calc", "libreoffice_impress"):
        assert len(by_app[app]["dev"]) == 3
        assert len(by_app[app]["heldout"]) == 6

    # Smoke-verified task is pinned to Chrome dev and excluded from train & heldout.
    smoke_id = PINNED_DEV_TASKS["chrome"][0]
    assert smoke_id in by_app["chrome"]["dev"]
    assert smoke_id not in by_app["chrome"]["train"]
    assert smoke_id not in by_app["chrome"]["heldout"]

    # Prior heldout manifests never leak into train or dev.
    heldout20 = json.loads((ROOT / "configs/eval/osworld-heldout-20.manifest.json").read_text())["tasks_by_category"]
    chrome5 = json.loads((ROOT / "configs/eval/lite-osworld-chrome-heldout-5.json").read_text())["chrome"]
    for tid in heldout20["chrome"] + chrome5:
        assert tid in by_app["chrome"]["heldout"]
        assert tid not in by_app["chrome"]["train"]
    for app in ("libreoffice_writer", "libreoffice_calc", "libreoffice_impress"):
        for tid in heldout20[app]:
            assert tid in by_app[app]["heldout"]
            assert tid not in by_app[app]["train"]

    # Deterministic repeat check.
    again = build_opd_splits(
        catalog_path=ROOT / "configs/eval/osworld-test-all.json",
        prior_heldout_paths=[
            ROOT / "configs/eval/osworld-heldout-20.manifest.json",
            ROOT / "configs/eval/lite-osworld-chrome-heldout-5.json",
        ],
    )
    assert manifest == again
