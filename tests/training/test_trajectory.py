"""Small CPU arithmetic tests do not claim model/CUDA acceptance."""
from contextlib import nullcontext
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from g1.contracts import ContractError, hash_config, hash_file, load_config
from g1.training.config import accepted_inputs, validate_config
from g1.training.trajectory import group_trajectories, expected_updates, trajectory_training_step, trajectory_collator


def config(stage="smoke"):
    return load_config(Path(__file__).parents[2] / f"configs/sft/real_cua_{stage}.json")


def row(key="a", index=0, count=1, tokens=2):
    return {"trajectory_id": key, "trajectory_step_index": index, "trajectory_step_count": count,
            "supervised_tokens": tokens, "image_paths": ["image"], "sample_id": f"{key}:{index}"}


def test_groups_complete_trajectories_and_counts_partial_epoch():
    groups = group_trajectories([row("b"), row("a", 1, 2), row("a", 0, 2, 3)])
    assert [g["trajectory_id"] for g in groups] == ["b", "a"]
    assert groups[1]["supervised_tokens"] == 5
    assert groups[1]["steps"][0]["trajectory_step_index"] == 0
    assert expected_updates(5000, 2, 32) == 314


@pytest.mark.parametrize("rows", [[row("a", 1, 2)], [row(), row()], [row(tokens=0)], [row("a", 0, 2), row("a", 1, 3)]])
def test_rejects_incomplete_duplicate_and_unverified_trajectories(rows):
    with pytest.raises(ContractError):
        group_trajectories(rows)


@pytest.mark.parametrize("stage", ["smoke", "overfit", "pilot", "general"])
def test_revised_configs_valid(stage):
    validate_config(config(stage))


@pytest.mark.parametrize("change", [{"lora_target_modules": ["q_proj", "v_proj"]}, {"gradient_accumulation_steps": 32}, {"max_steps": 2}, {"num_train_epochs": 0}])
def test_smoke_constraints(change):
    with pytest.raises(ContractError):
        validate_config({**config(), **change})


def export(tmp_path):
    cfg = config()
    image = tmp_path / "frame.png"
    image.write_bytes(b"image hash fixture; CPU processor coverage is a separate test")
    item = {**row(), "prompt": "prompt", "response": "response", "image_paths": [str(image)], "image_hashes": [hash_file(image)],
            "tokenization": "native_prompt_response_concat_v1", "response_tokens": [4, 5],
            "parser_surface": {"dims": ["desktop", "use"], "extra_tool_schemas": [], "valid_actions": None}}
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(item) + "\n")
    meta = {"input_kind": "real_cua_sft", "dataset_id": "cua-lite/Lite.ScaleCUA", "teacher_id": "gpt5_5",
            "source_revision": "40c2acc496df283f175929313686255b2baa6869", "shard_pattern": "desktop/use/train/desktop.use.train.gpt5_5/*",
            "native_renderer": True, "accepted": True, "synthetic_input": False, "training_eligible": True,
            "processor_revision": cfg["model_revision"], "cua_revision": cfg["cua_revision"],
            "protocol": {"reasoning_supervision": True, "student_thinking_mode": True, "image_policy": "latest",
                         "history_policy": "full_text", "renderer_config": {}, "renderer_config_hash": hash_config({})}, "sample_count": 1,
            "trajectory_count": 1, "selected_trajectory_ids": ["a"], "data_manifest_hash": "a" * 64,
            "adapter_config_hash": "b" * 64, "selected_manifest_hash": "c" * 64, "export_hash": hash_file(path)}
    selected = tmp_path / "selected-trajectories.json"
    selected.write_text(json.dumps({"source_revision": meta["source_revision"], "selected": [{"trajectory_id": "a"}]}))
    meta.update(selected_manifest_path=selected.name, selected_manifest_hash=hash_file(selected), data_manifest_hash=hash_file(selected))
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text(json.dumps(meta))
    cfg.update(export_path=str(path), export_metadata_path=str(sidecar))
    return cfg, meta


def test_real_sidecar_bypasses_legacy_g0_but_checks_provenance(tmp_path):
    cfg, meta = export(tmp_path)
    rows, _ = accepted_inputs(cfg)
    assert len(rows) == 1
    assert "protocol_hash" not in meta
    for key, value in [("teacher_id", "different"), ("source_revision", "a" * 40), ("synthetic_input", True), ("selected_trajectory_ids", ["different"])]:
        Path(cfg["export_metadata_path"]).write_text(json.dumps({**meta, key: value}))
        with pytest.raises(ContractError):
            accepted_inputs(cfg)


def setup_arithmetic():
    torch = pytest.importorskip("torch")
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
        def forward(self, input_ids=None, labels=None, target=None, **kwargs):
            return SimpleNamespace(loss=(self.weight - target).square())
    def collate(items):
        item = items[0]
        return {"input_ids": torch.ones((1, item["supervised_tokens"] + 2), dtype=torch.long),
                "labels": torch.tensor([[-100, -100] + [1] * item["supervised_tokens"]]),
                "target": torch.tensor(item["target"])}
    return torch, Tiny, collate


@pytest.mark.parametrize("configured_ga,actual_group", [(1, 1), (3, 3), (3, 2)])
def test_real_accelerator_gradients_match_trajectory_reference(configured_ga, actual_group):
    pytest.importorskip("accelerate")
    from accelerate import Accelerator
    torch, Tiny, collate = setup_arithmetic()
    model = Tiny()
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=configured_ga)
    counts = dict.fromkeys(["supervised_tokens", "input_tokens", "visual_inputs", "turns", "trajectories"], 0)
    trainer = SimpleNamespace(optimizer=None, accelerator=accelerator, current_gradient_accumulation_steps=actual_group,
                              g1_started=time.monotonic(), g1_max_seconds=100, g1_step_collator=collate,
                              _prepare_inputs=lambda value: value, compute_loss_context_manager=nullcontext, g1_counts=counts)
    groups = group_trajectories([{**row(str(i), j, 2, j + 1), "target": float(i + j + 2)} for i in range(actual_group) for j in range(2)])
    for group in groups:
        trajectory_training_step(trainer, model, {"trajectory": group})
    reference = Tiny()
    loss = sum(sum((reference.weight - step["target"]).square() * step["supervised_tokens"] / group["supervised_tokens"] for step in group["steps"]) for group in groups) / actual_group
    loss.backward()
    assert torch.allclose(model.weight.grad, reference.weight.grad)
    assert counts["trajectories"] == actual_group
    assert counts["supervised_tokens"] == actual_group * 3


def test_real_trainer_two_epochs_preserves_last_partial_trajectory_batch(tmp_path):
    pytest.importorskip("transformers")
    torch, Tiny, collate = setup_arithmetic()
    from transformers import TrainingArguments
    from g1.training.trajectory import make_trajectory_trainer_class
    groups = group_trajectories([{**row(str(i)), "target": float(i + 2)} for i in range(5)])
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, per_device_train_batch_size=1,
                             gradient_accumulation_steps=3, num_train_epochs=2, learning_rate=.01,
                             save_strategy="no", report_to=[], remove_unused_columns=False, disable_tqdm=True)
    trainer = make_trajectory_trainer_class()(model=Tiny(), args=args, train_dataset=groups, data_collator=trajectory_collator)
    trainer.g1_step_collator = collate
    trainer.g1_counts = dict.fromkeys(["supervised_tokens", "input_tokens", "visual_inputs", "turns", "trajectories"], 0)
    trainer.g1_started, trainer.g1_max_seconds = time.monotonic(), 100
    trainer.train()
    assert trainer.state.global_step == 4
    assert trainer.g1_counts["trajectories"] == 10
    assert trainer.g1_counts["turns"] == 10
    assert trainer.g1_counts["supervised_tokens"] == 20
