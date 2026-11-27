"""Unit tests for 2-GPU Wave-Sync scheduler, streaming teacher scoring, resume, guardrails, and eval metrics."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch
import torch.nn as nn

from g1.runtime.rollouts.records import EpisodeRecord, TurnRecord, save_episode_record
from g1.training.opd.learner import OPDLoRALearner
from g1.training.opd.objective import pack_teacher_topk
from g1.training.opd.scheduler import build_epoch_schedule, run_eval_matrix, run_wave_sync


class _TinyProc:
    def __call__(self, text, images=None, return_tensors="pt", **_kw):
        ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        for p in self.emb.parameters():
            p.requires_grad_(False)
        self.l1 = nn.Linear(dim, 4, bias=False)
        self.l2 = nn.Linear(4, vocab, bias=False)
        nn.init.normal_(self.l2.weight, std=0.02)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=None, **_kw):
        logits = self.l2(self.l1(self.emb(input_ids)))
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, path: str):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        torch.save({"l1": self.l1.state_dict(), "l2": self.l2.state_dict()}, p / "adapter_model.bin")


class _FakeRolloutRunner:
    def __init__(self, fail_once: bool = False):
        self.calls = 0
        self.fail_once = fail_once

    async def run_episode(self, *, run_id, application, task_id, split, seed, policy_version, lora_path, output_dir, **_kw):
        self.calls += 1
        ep_dir = Path(output_dir)
        ep_dir.mkdir(parents=True, exist_ok=True)
        if self.fail_once and self.calls == 1:
            return EpisodeRecord(
                episode_id=f"fail-{self.calls}", run_id=run_id, task_id=task_id, application=application,
                split=split, seed=seed, policy_version=policy_version, lora_path=lora_path,
                status="environment_error", reward=None, success=None, instruction="x", turns=[], episode_dir=str(ep_dir),
            )
        turn = TurnRecord(
            turn_index=1, prompt_text="p", image_paths=[], response_text="<think>abcde</think>done",
            output_ids=[4, 5, 6], behavior_logprobs=[-2.7, -2.7, -2.7], finish_reason="stop", think_chars=5,
        )
        ep = EpisodeRecord(
            episode_id=f"ep-{self.calls}", run_id=run_id, task_id=task_id, application=application,
            split=split, seed=seed, policy_version=policy_version, lora_path=lora_path,
            status="completed", reward=1.0 if (seed % 2 == 0) else 0.0, success=(seed % 2 == 0),
            instruction="Solve", turns=[turn], episode_dir=str(ep_dir),
        )
        save_episode_record(ep, ep_dir / "episode.json")
        return ep


class _FakeTeacher:
    def score_episode(self, episode: EpisodeRecord):
        tgts = []
        for t in episode.trainable_turns:
            logits = torch.randn(len(t.output_ids), 16)
            tgts.append(pack_teacher_topk(logits, torch.tensor(t.output_ids), k=4))
        return tgts, {"wall_seconds": 0.01, "scored_tokens": episode.total_output_tokens}


class _FakeSGLangAdmin:
    def __init__(self):
        self.loaded = []
        self.unloaded = []
        self.disk_updates = []

    def load_lora_adapter(self, name, path):
        self.loaded.append((name, path))
        return {"status": "ok"}

    def unload_lora_adapter(self, name):
        self.unloaded.append(name)
        return {"status": "ok"}

    async def update_weights_from_disk(self, model_path, *, flush_cache=True, weight_version=None):
        self.disk_updates.append((model_path, flush_cache, weight_version))
        return {"success": True, "message": "ok"}


def test_wave_sync_streaming_resample_and_checkpoint_resume(tmp_path, monkeypatch):
    splits = {
        "splits_by_application": {
            "chrome": {"train": ["t1", "t2", "t3", "t4"], "dev": ["d1", "d2"], "heldout": []}
        }
    }
    splits_path = tmp_path / "splits.json"
    import json
    splits_path.write_text(json.dumps(splits))

    sched = build_epoch_schedule([{"application": "chrome", "task_id": f"t{i}"} for i in range(1, 5)], epochs=1, seed=42)
    assert len(sched) == 4

    cfg = {
        "run_id": "test-wave",
        "splits_path": str(splits_path),
        "domains": ["chrome"],
        "epochs": 1,
        "batch_size": 2,
        "max_concurrency": 2,
        "max_updates": 1,
        "max_resample_attempts": 1,
        "drift_halt_threshold": 5.0,
        "weight_sync_mode": "lora_adapter",
        "eval_every_epoch": False,
        "seed": 42,
        "server": {"base_url": "http://127.0.0.1:30000"},
    }

    proc = _TinyProc()
    admin = _FakeSGLangAdmin()
    learner = OPDLoRALearner(
        model_path="x", processor=proc, target_modules=["l1", "l2"],
        output_dir=tmp_path / "run", device="cpu", lr=1e-2, total_updates=2, model=_TinyModel(),
    )
    runner = _FakeRolloutRunner(fail_once=True)
    res1 = asyncio.run(run_wave_sync(cfg, tmp_path / "run", rollout_runner=runner, teacher=_FakeTeacher(), learner=learner, sglang_admin=admin))
    assert res1["passed"] is True
    assert res1["final_policy_version"] == 1
    assert res1["final_cursor"] == 2
    assert runner.calls == 3  # 1 infra failure resampled + 2 valid episodes!
    assert admin.loaded[0][0] == "opd_v0" and admin.loaded[1][0] == "opd_v1"

    # Resume with fake set_peft_model_state_dict for tiny model.
    ckpt_path = res1["updates"][0]["checkpoint"]
    learner2 = OPDLoRALearner(
        model_path="x", processor=proc, target_modules=["l1", "l2"],
        output_dir=tmp_path / "run", device="cpu", lr=1e-2, total_updates=2, model=_TinyModel(),
    )
    orig_load = learner2.load_checkpoint

    def _tiny_load(p):
        st = torch.load(p, map_location="cpu", weights_only=False)
        w = torch.load(Path(st["adapter_dir"]) / "adapter_model.bin", map_location="cpu", weights_only=True)
        learner2.model.l1.load_state_dict(w["l1"])
        learner2.model.l2.load_state_dict(w["l2"])
        learner2.optimizer.load_state_dict(st["optimizer"])
        learner2.policy_version = int(st["policy_version"])
        return st["extra_state"]

    monkeypatch.setattr(learner2, "load_checkpoint", _tiny_load)
    cfg2 = {**cfg, "resume_checkpoint": ckpt_path}
    res2 = asyncio.run(run_wave_sync(cfg2, tmp_path / "run", rollout_runner=_FakeRolloutRunner(), teacher=_FakeTeacher(), learner=learner2, sglang_admin=admin))
    assert res2["passed"] is True
    assert res2["final_policy_version"] == 2
    assert res2["final_cursor"] == 4

    # Verify eval matrix aggregation.
    eval_cfg = {
        "run_id": "test-eval",
        "splits_path": str(splits_path),
        "domains": ["chrome"],
        "split": "dev",
        "eval_seeds": [101, 202],
        "routes": [{"name": "base", "lora_path": None}, {"name": "opd_v2", "lora_path": "opd_v2"}],
        "max_concurrency": 2,
    }
    ev = asyncio.run(run_eval_matrix(eval_cfg, tmp_path / "eval", rollout_runner=_FakeRolloutRunner()))
    assert ev["metrics"]["base"]["total_episodes"] == 4
    assert ev["metrics"]["base"]["avg_at_k"] == 0.5
    assert ev["metrics"]["base"]["pass_at_k"] == 1.0


def test_wave_sync_update_weights_from_disk_mode(tmp_path, monkeypatch):
    import json
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps({
        "splits_by_application": {"chrome": {"train": ["t1", "t2"], "dev": [], "heldout": []}}
    }))
    cfg = {
        "run_id": "test-wave-disk",
        "splits_path": str(splits_path),
        "domains": ["chrome"],
        "epochs": 1,
        "batch_size": 2,
        "max_concurrency": 2,
        "max_updates": 1,
        "drift_halt_threshold": 5.0,
        "weight_sync_mode": "update_weights_from_disk",
        "eval_every_epoch": False,
        "record_phase_timing": True,
        "seed": 42,
        "server": {"base_url": "http://127.0.0.1:30000"},
    }
    proc = _TinyProc()
    admin = _FakeSGLangAdmin()
    learner = OPDLoRALearner(
        model_path="x", processor=proc, target_modules=["l1", "l2"],
        output_dir=tmp_path / "run_disk", device="cpu", lr=1e-2, total_updates=1, model=_TinyModel(),
    )
    exported = []
    def _fake_export(out_dir):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        exported.append(str(out_dir))
        return {"path": str(out_dir), "num_tensors": 2, "export_seconds": 0.01}
    monkeypatch.setattr(learner, "export_merged_delta_shard", _fake_export)
    res = asyncio.run(run_wave_sync(cfg, tmp_path / "run_disk", rollout_runner=_FakeRolloutRunner(), teacher=_FakeTeacher(), learner=learner, sglang_admin=admin))
    assert res["passed"] is True
    assert len(exported) == 1
    assert len(admin.disk_updates) == 1
    assert admin.disk_updates[0][1] is True and admin.disk_updates[0][2] == "v1"
    phases = [json.loads(line) for line in (tmp_path / "run_disk" / "phase-timings.jsonl").read_text().splitlines()]
    reload = next(row for row in phases if row["phase"] == "weight_reload")
    wave = next(row for row in phases if row["phase"] == "wave")
    assert reload["acknowledged"] and reload["ended_monotonic"] <= wave["ended_monotonic"]
    assert wave["episodes_in_batch"] == 2
    assert {row["episode_id"] for row in phases if row["phase"] == "teacher_score"} == set(wave["episode_ids"])
    assert all(row["ended_utc"] >= row["started_utc"] for row in phases)


def test_wave_sync_invalid_action_rate_is_per_turn(tmp_path):
    import json
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps({
        "splits_by_application": {"chrome": {"train": [f"t{i}" for i in range(8)], "dev": [], "heldout": []}}
    }))

    class _OneBadEpRunner:
        def __init__(self):
            self.calls = 0

        async def run_episode(self, *, run_id, application, task_id, split, seed, policy_version, lora_path, output_dir, **_kw):
            self.calls += 1
            ep_dir = Path(output_dir)
            ep_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                TurnRecord(
                    turn_index=i + 1, prompt_text="p", image_paths=[], response_text="<think>abcde</think>done",
                    output_ids=[4, 5, 6], behavior_logprobs=[-2.7, -2.7, -2.7], finish_reason="stop", think_chars=5,
                )
                for i in range(4)
            ]
            status = "model_failure" if self.calls == 1 else "completed"
            ep = EpisodeRecord(
                episode_id=f"ep-{self.calls}", run_id=run_id, task_id=task_id, application=application,
                split=split, seed=seed, policy_version=policy_version, lora_path=lora_path,
                status=status, reward=1.0, success=True, instruction="Solve", turns=turns, episode_dir=str(ep_dir),
            )
            save_episode_record(ep, ep_dir / "episode.json")
            return ep

    cfg = {
        "run_id": "test-invalid-turn-rate",
        "splits_path": str(splits_path),
        "domains": ["chrome"],
        "epochs": 1,
        "batch_size": 8,
        "max_concurrency": 4,
        "max_updates": 1,
        "drift_halt_threshold": 5.0,
        "weight_sync_mode": "lora_adapter",
        "eval_every_epoch": False,
        "seed": 42,
        "server": {"base_url": "http://127.0.0.1:30000"},
    }
    learner = OPDLoRALearner(
        model_path="x", processor=_TinyProc(), target_modules=["l1", "l2"],
        output_dir=tmp_path / "run_inv", device="cpu", lr=1e-2, total_updates=1, model=_TinyModel(),
    )
    res = asyncio.run(run_wave_sync(cfg, tmp_path / "run_inv", rollout_runner=_OneBadEpRunner(), teacher=_FakeTeacher(), learner=learner, sglang_admin=_FakeSGLangAdmin()))
    # 1 model_failure out of 8 episodes (32 turns) => 1/32 = 0.0312 <= 0.10 => must NOT false-positive halt!
    assert res["passed"] is True
    assert res["updates"][0]["invalid_action_rate"] == round(1 / 32, 4)
    assert res["updates"][0]["model_failure_episode_rate"] == 0.125


