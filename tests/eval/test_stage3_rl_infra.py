"""Unit tests for Stage 3 RL 3-way split manifest, dynamic vLLM LoRA hot-swap, logprob capture, and wave analyzer."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE3_DIR = REPO_ROOT / "scripts/eval/stage3_rl"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


splits_mod = _load_module("prepare_stage3_splits", STAGE3_DIR / "prepare_stage3_splits.py")
serve_mod = _load_module("serve_rl_vllm", STAGE3_DIR / "serve_rl_vllm.py")
analyze_mod = _load_module("analyze_wave", STAGE3_DIR / "analyze_wave.py")


OFFICIAL_DOMAIN_COUNTS = {
    "chrome": 41,
    "gimp": 16,
    "libreoffice_calc": 46,
    "libreoffice_impress": 47,
    "libreoffice_writer": 22,
    "multi_apps": 90,
    "os": 19,
    "thunderbird": 14,
    "vlc": 15,
    "vs_code": 18,
}


def _make_synthetic_328_strata() -> dict[str, list[dict]]:
    strata: dict[str, list[dict]] = {}
    for dom, count in sorted(OFFICIAL_DOMAIN_COUNTS.items()):
        strata[dom] = [
            {
                "domain": dom,
                "osworld_id": f"{dom}-uuid-{i:04d}",
                "task_id": f"osworld_{dom}_{i:04d}",
                "instruction": f"Do {dom} task {i}",
                "has_chrome_open_tabs": False,
            }
            for i in range(count)
        ]
    return strata


def test_stage3_splits_exact_quotas_disjoint_and_deterministic():
    strata = _make_synthetic_328_strata()
    m1 = splits_mod.build_stage3_splits(strata)
    m2 = splits_mod.build_stage3_splits(strata)
    assert m1 == m2

    assert m1["eligible_total"] == 328
    assert m1["split_sizes"] == {
        "eval64": 64,
        "rl_train164": 164,
        "test100": 100,
        "num_full_waves": 10,
        "wave_size": 16,
        "rl_train_reserve": 4,
    }

    eval_ids = {r["osworld_id"] for r in m1["eval64"]}
    train_ids = {r["osworld_id"] for r in m1["rl_train164"]}
    test_ids = {r["osworld_id"] for r in m1["test100"]}
    assert len(eval_ids) == 64
    assert len(train_ids) == 164
    assert len(test_ids) == 100
    assert eval_ids.isdisjoint(train_ids)
    assert eval_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(test_ids)
    assert len(eval_ids | train_ids | test_ids) == 328

    # Exact expected multi_apps & Office stratification
    assert m1["domain_table"]["multi_apps"] == {"total": 90, "eval64": 18, "rl_train164": 45, "test100": 27}
    assert m1["domain_table"]["libreoffice_calc"] == {"total": 46, "eval64": 9, "rl_train164": 23, "test100": 14}

    # All 10 waves + 4 reserve partition rl_train164 with zero duplicates
    wave_ids: list[str] = []
    for w in m1["waves"]:
        assert w["size"] == 16
        wave_ids.extend(r["osworld_id"] for r in w["tasks"])
    reserve_ids = [r["osworld_id"] for r in m1["rl_train_reserve"]]
    assert len(wave_ids) == 160
    assert len(reserve_ids) == 4
    assert set(wave_ids) | set(reserve_ids) == train_ids
    assert len(set(wave_ids)) == 160

    # wave_00 (Step 3.0 diagnostic) covers all 10 domains and schedules heavy domains first
    w0 = m1["waves"][0]
    assert set(w0["domain_counts"].keys()) == set(OFFICIAL_DOMAIN_COUNTS.keys())
    tiers = [0 if splits_mod.DOMAIN_WAVE_PRIORITY[r["domain"]] <= 4 else 1 for r in w0["tasks"]]
    assert tiers == sorted(tiers)


def test_dynamic_adapter_registry_hotswap_and_mtime_refresh(tmp_path: Path):
    ep2_dir = tmp_path / "ep2"
    ep2_dir.mkdir()
    (ep2_dir / "adapter_model.safetensors").write_bytes(b"ep2-v1")

    rl1_dir = tmp_path / "rl_step_1"
    rl1_dir.mkdir()
    (rl1_dir / "adapter_model.safetensors").write_bytes(b"rl1-v1")

    active_file = tmp_path / "active-adapter.txt"
    active_file.write_text("ep2\n", encoding="utf-8")

    reg = serve_mod.DynamicAdapterRegistry([f"ep2={ep2_dir}"], active_file)
    a0 = reg.resolve()
    assert a0.name == "ep2"
    assert a0.lora_int_id == 1

    # Base resolves cleanly
    ab = reg.resolve("base")
    assert ab.name == "base" and ab.lora_request is None

    # Dynamic 0s hot-swap via active-adapter.txt name=/path
    active_file.write_text(f"rl_step_1={rl1_dir}\n", encoding="utf-8")
    a1 = reg.resolve()
    assert a1.name == "rl_step_1"
    assert a1.lora_int_id == 2
    assert a1.path == str(rl1_dir.resolve())

    # Repeated resolve without file change keeps identical lora_int_id (no cache churn)
    a1_again = reg.resolve()
    assert a1_again.lora_int_id == 2

    # Overwriting safetensors with newer mtime bumps lora_int_id automatically
    time.sleep(0.01)
    (rl1_dir / "adapter_model.safetensors").write_bytes(b"rl1-v2-updated")
    a1_refreshed = reg.resolve()
    assert a1_refreshed.lora_int_id == 3

    # Unknown bare adapter fails fast
    with pytest.raises(KeyError):
        reg.resolve("nonexistent")

    # Missing safetensors fails fast
    empty_dir = tmp_path / "broken_adapter"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        reg.resolve(f"broken={empty_dir}")


def test_extract_token_logprobs_and_recorder_dedup(tmp_path: Path):
    @dataclass
    class FakeLogprob:
        logprob: float

    raw = [{101: FakeLogprob(-0.25), 999: FakeLogprob(-2.1)}, {"202": FakeLogprob(-0.75)}]
    lps = serve_mod.extract_token_logprobs([101, 202], raw)
    assert lps == pytest.approx([-0.25, -0.75])

    with pytest.raises(ValueError):
        serve_mod.extract_token_logprobs([101, 202], raw[:1])

    rec = serve_mod.RLTurnRecorder(tmp_path / "cap", replica_tag="gpu0")
    img_bytes = b"\x89PNG\r\n\x1a\nfake-screenshot-bytes"
    h1 = rec.store_images([img_bytes])
    h2 = rec.store_images([img_bytes])
    assert h1 == h2
    assert len(list((tmp_path / "cap/images").glob("*.png"))) == 1

    rec.record_turn({"wave_tag": "wave_00", "request_id": "req-1", "output_logprobs": lps})
    lines = rec.turns_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["wave_tag"] == "wave_00"


def test_analyze_wave_group_partition_and_capture_join(tmp_path: Path):
    # Build 4 tasks x G=4 rollouts:
    #   task A (multi_apps): 2/4 solved -> active
    #   task B (libreoffice_calc): 1/3 solved + 1 container flake -> active (neutral infra masking!)
    #   task C (gimp): 0/4 solved (2 premature Done., 2 max_steps) -> dead_0
    #   task D (os): 4/4 solved -> saturated all_solved
    files: dict[str, bytes] = {}
    cap_records: list[dict] = []

    def add_episode(task_id: str, sidx: int, ret: float | None, resp: str, n_turns: int, truncated: bool = False, err: str = ""):
        prefix = f"rollout/wave_00/{task_id}/sample_{sidx:02d}"
        if err:
            files[f"{prefix}/error.txt"] = err.encode("utf-8")
            return
        files[f"{prefix}/summary.json"] = json.dumps({
            "n_turns": n_turns,
            "episode_return": ret,
            "terminated": not truncated,
            "truncated": truncated,
        }).encode("utf-8")
        prompt = f"prompt-{task_id}-s{sidx}-t0"
        files[f"{prefix}/turn_0000/01_prompt.txt"] = prompt.encode("utf-8")
        files[f"{prefix}/turn_0000/02_response.txt"] = resp.encode("utf-8")
        act_name = "response" if "Done." in resp else "computer"
        files[f"{prefix}/turn_0000/03_actions.json"] = json.dumps({
            "executed_actions": [{"name": act_name}] if resp.strip() != "broken garbage" else []
        }).encode("utf-8")
        cap_records.append({
            "ts": 1000.0 + len(cap_records),
            "wave_tag": "wave_00_t07",
            "request_id": f"req-{len(cap_records)}",
            "adapter": "ep2",
            "adapter_path": "/pscratch/ep2",
            "adapter_int_id": 1,
            "image_sha256s": ["deadbeef"],
            "prompt_sha256": analyze_mod.sha256_text(prompt),
            "response_sha256": analyze_mod.sha256_text(resp),
            "prompt_text": prompt,
            "response_text": resp,
            "prompt_token_ids": [1, 2, 3],
            "output_token_ids": [10, 11],
            "output_logprobs": [-0.1, -0.2],
            "finish_reason": "stop",
        })

    # Task A: 2/4 (uses Qwen3.5 prompt-opened "...reasoning...\n</think>" format!)
    add_episode("osworld_multi_apps_aaaa", 0, 1.0, "Verify file saved.\n</think>\nDone.", 10)
    add_episode("osworld_multi_apps_aaaa", 1, 1.0, "<think>ok</think> Done.", 12)
    add_episode("osworld_multi_apps_aaaa", 2, 0.0, "<think>early</think> Done.", 8)
    add_episode("osworld_multi_apps_aaaa", 3, 0.0, "<think>click</think><tool_call>x</tool_call>", 30, truncated=True)

    # Task B: 1/3 + 1 infra flake
    add_episode("osworld_libreoffice_calc_bbbb", 0, 1.0, "<think>ok</think> Done.", 9)
    add_episode("osworld_libreoffice_calc_bbbb", 1, 0.0, "<think>early</think> Done.", 7)
    add_episode("osworld_libreoffice_calc_bbbb", 2, 0.0, "broken garbage", 30, truncated=True)
    add_episode("osworld_libreoffice_calc_bbbb", 3, None, "", 0, err="TrueInfraFailure: container reset failed")

    # Task C: 0/4 dead
    add_episode("osworld_gimp_cccc", 0, 0.0, "<think>early</think> Done.", 14)
    add_episode("osworld_gimp_cccc", 1, 0.0, "<think>early</think> Done.", 15)
    add_episode("osworld_gimp_cccc", 2, 0.0, "<think>loop</think><tool_call>x</tool_call>", 30, truncated=True)
    add_episode("osworld_gimp_cccc", 3, 0.0, "<think>loop</think><tool_call>x</tool_call>", 30, truncated=True)

    # Task D: 4/4 saturated
    for s in range(4):
        add_episode("osworld_os_dddd", s, 1.0, "<think>done</think> Done.", 5)

    rollouts = analyze_mod.extract_rollouts_from_files(files)
    summary = analyze_mod.summarize_wave(rollouts)

    assert summary["n_tasks"] == 4
    assert summary["n_rollouts_total"] == 16
    assert summary["n_rollouts_valid"] == 15
    assert summary["pass_at_g_pct"] == pytest.approx(75.0)
    assert summary["rl_group_partition"]["active_nonzero_var"] == 2
    assert summary["rl_group_partition"]["dead_zero_solves"] == 1
    assert summary["rl_group_partition"]["saturated_all_solved"] == 1
    assert summary["behavioral_canaries"]["premature_done_count"] == 4
    assert summary["behavioral_canaries"]["max_steps_loop_count"] == 4
    assert summary["behavioral_canaries"]["parse_error_turns"] == 1

    # Verify 100% exact join with Perlmutter capture JSONL
    cap_path = tmp_path / "turns-gpu0.jsonl"
    cap_path.write_text("\n".join(json.dumps(r) for r in cap_records) + "\n", encoding="utf-8")
    joined, report = analyze_mod.join_wave_with_capture(
        rollouts, [cap_path], wave_tag="wave_00_t07", expected_adapter="ep2"
    )
    assert report["match_rate_pct"] == 100.0
    assert report["missing_turns"] == 0
    assert report["zero_stale_policy_mixing"] is True
    assert len(joined) == 16

    # Verify stale-adapter detection triggers if an unexpected adapter is mixed in
    cap_records[0]["adapter"] = "rl_step_99_stale"
    cap_path.write_text("\n".join(json.dumps(r) for r in cap_records) + "\n", encoding="utf-8")
    _, stale_report = analyze_mod.join_wave_with_capture(
        rollouts, [cap_path], wave_tag="wave_00_t07", expected_adapter="ep2"
    )
    assert stale_report["stale_adapter_turns"] == 1
    assert stale_report["zero_stale_policy_mixing"] is False
