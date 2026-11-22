"""Small CPU arithmetic tests do not claim model/CUDA acceptance."""
from contextlib import nullcontext
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from g1.contracts import ContractError, hash_config, hash_file, load_config
from g1.training.config import accepted_inputs, resume_identity, validate_config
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
    groups = group_trajectories([{**row(str(i)), "target": float(i + 2), "prompt_tokens": 2} for i in range(5)])
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, per_device_train_batch_size=1,
                             gradient_accumulation_steps=3, num_train_epochs=2, learning_rate=.01,
                             save_strategy="no", report_to=[], remove_unused_columns=False, disable_tqdm=True)
    trainer = make_trajectory_trainer_class()(model=Tiny(), args=args, train_dataset=groups, data_collator=trajectory_collator)
    trainer.g1_step_collator = collate
    trainer.g1_counts = dict.fromkeys(["supervised_tokens", "input_tokens", "visual_inputs", "turns", "trajectories"], 0)
    trainer.g1_started, trainer.g1_max_seconds = time.monotonic(), 100
    progress = []
    trainer.log_microbatch = progress.append
    trainer.train()
    assert trainer.state.global_step == 4
    assert trainer.g1_counts["trajectories"] == 10
    assert trainer.g1_counts["turns"] == 10
    assert trainer.g1_counts["supervised_tokens"] == 20
    assert [(r["optimizer_step"], r["microbatch"], r["microbatches_in_update"])
            for r in progress if r["event"] == "start"] == [
                (1, 1, 3), (1, 2, 3), (1, 3, 3), (2, 1, 2), (2, 2, 2),
                (3, 1, 3), (3, 2, 3), (3, 3, 3), (4, 1, 2), (4, 2, 2),
            ]
    assert sum(r["input_tokens"] for r in progress if r["event"] == "completed") == 40


def test_batched_gradients_match_sequential_with_unequal_and_partial_trajectories():
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from g1.training.data import ActionCollator

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4) / 8)

        def forward(self, input_ids, labels=None, logits_to_keep=0, **kwargs):
            logits = self.weight[input_ids][:, -logits_to_keep:]
            loss = None if labels is None else torch.nn.functional.cross_entropy(
                logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
            return SimpleNamespace(loss=loss, logits=logits)

    class Collator(ActionCollator):
        def __call__(self, rows):
            item = rows[0]
            ids = [0] * item["prompt_tokens"] + item["target_ids"]
            return {"input_ids": torch.tensor([ids]),
                    "labels": torch.tensor([[-100] * item["prompt_tokens"] + item["target_ids"]]),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}

    groups = group_trajectories([
        {**row("a", 0, 2, 2), "target_ids": [1, 2], "prompt_tokens": 2},
        {**row("a", 1, 2, 1), "target_ids": [1], "prompt_tokens": 3},
        {**row("b", 0, 1, 1), "target_ids": [2], "prompt_tokens": 4},
        {**row("c", 0, 1, 1), "target_ids": [1], "prompt_tokens": 2},
    ])
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))

    def train(microbatches, batched):
        model = Tiny()
        trainer = SimpleNamespace(
            optimizer=None, accelerator=Accelerator(cpu=True, gradient_accumulation_steps=5),
            current_gradient_accumulation_steps=len(groups),
            g1_started=time.monotonic(), g1_max_seconds=100,
            g1_step_collator=Collator(processor),
            _prepare_inputs=lambda batch: batch, compute_loss_context_manager=nullcontext,
            g1_counts=dict.fromkeys(["supervised_tokens", "input_tokens", "visual_inputs", "turns", "trajectories"], 0),
        )
        loss = sum(trajectory_training_step(trainer, model, trajectory_collator(batch),
                                           len(groups) if batched else None) for batch in microbatches)
        return model.weight.grad, loss, trainer.g1_counts

    sequential = train([[group] for group in groups], False)
    batched = train([groups[:2], groups[2:]], True)
    torch.testing.assert_close(sequential[0], batched[0])
    torch.testing.assert_close(sequential[1], batched[1])
    assert sequential[2] == batched[2]


def test_length_grouping_keeps_partial_batch_and_resumes_in_epoch_order(tmp_path):
    torch = pytest.importorskip("torch")
    from accelerate import skip_first_batches
    from transformers import TrainingArguments
    from g1.training.trajectory import make_trajectory_trainer_class

    lengths = [6, 1, 5, 2, 7, 3, 4]
    groups = group_trajectories([
        {**row(str(length), index, length), "prompt_tokens": 10 + length}
        for length in lengths for index in range(length)
    ])
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, data_seed=42,
                             per_device_train_batch_size=2, remove_unused_columns=False)
    trainer = make_trajectory_trainer_class()(
        model=torch.nn.Linear(1, 1), args=args, train_dataset=groups,
        data_collator=trajectory_collator)
    trainer.group_trajectories_by_length = True

    def batches(loader, epoch):
        loader.set_epoch(epoch)
        return [tuple(len(item["steps"]) for item in batch["trajectories"])
                if "trajectories" in batch else (len(batch["trajectory"]["steps"]),)
                for batch in loader]

    first = batches(trainer.get_train_dataloader(), 0)
    second = batches(trainer.get_train_dataloader(), 1)
    assert set(first[:-1]) == set(second[:-1]) == {(1, 2), (3, 4), (5, 6)}
    assert first[-1] == second[-1] == (7,)
    assert first != second
    assert batches(skip_first_batches(trainer.get_train_dataloader(), 2), 1) == second[2:]

    cfg = {**config("pilot"), "microbatch_size": 2}
    grouped = validate_config({**cfg, "trajectory_grouping": "length"})
    assert resume_identity(cfg, "export") == resume_identity({**cfg, "trajectory_grouping": "random"}, "export")
    assert resume_identity(grouped, "export") != resume_identity(cfg, "export")
