"""A thin Transformers Trainer + PEFT LoRA entry point, never a cloud launcher."""
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import time

from g1.contracts import ContractError, append_jsonl, hash_config, hash_file, load_config, write_json
from .config import accepted_inputs, model_source, require_reservation, resume_identity, validate_config
from .data import ActionCollator


def directory_hash(path):
    root = Path(path)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ContractError("Cannot hash an empty checkpoint")
    return hash_config({p.relative_to(root).as_posix(): hash_file(p) for p in files})


def detect_fast_kernels(attn_implementation: str) -> dict:
    """Report installed Qwen3.5 Gated DeltaNet and attention fast-path kernels."""
    import importlib.util

    return {
        "attn_implementation": attn_implementation,
        "flash_linear_attention": importlib.util.find_spec("fla") is not None,
        "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
    }


def train(config, resume_from=None):
    invoked_at = time.monotonic()
    validate_config(config)
    real = config["mode"] == "real_cua_sft"
    rows, metadata = accepted_inputs(config)
    from .pilot import require_lr_decision
    lr_decision = require_lr_decision(config, metadata)
    require_reservation(config)
    if config["mode"] == "s0":
        gate = load_config(config.get("g0_acceptance_path", "release/g0.json"))
        if gate.get("accepted") is not True or gate.get("protocol_hash") != metadata["protocol_hash"]:
            raise ContractError("S0 requires accepted G0 evidence for this protocol")
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments, set_seed
    if not torch.cuda.is_available():
        raise ContractError("SFT execution requires the authorized cloud CUDA host")
    if not torch.cuda.is_bf16_supported():
        raise ContractError("Selected recipe requires CUDA bfloat16 support")
    if real and (int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1):
        raise ContractError("Trajectory trainer currently supports one visible CUDA device and one process")
    identity = resume_identity(config, metadata["export_hash"])
    trajectories_per_update = config["microbatch_size"] * config["gradient_accumulation_steps"]
    stop_step = config.get("stop_after_step") if config.get("stage") == "manifest_pilot" else None
    resumed_steps = resumed_trajectories = 0
    if resume_from:
        saved = load_config(Path(resume_from) / "g1-resume.json")
        if saved != identity:
            raise ContractError("Resume checkpoint identity differs from accepted inputs/config")
        for filename in ("optimizer.pt", "scheduler.pt", "trainer_state.json"):
            if not (Path(resume_from) / filename).is_file():
                raise ContractError("Resume requires a full Trainer checkpoint, not a final adapter")
        if config.get("stage") == "manifest_pilot":
            state = load_config(Path(resume_from) / "trainer_state.json")
            resumed_steps = state["global_step"]
            resumed_trajectories = resumed_steps * trajectories_per_update
            if not 0 < resumed_trajectories < config["expected_trajectories"]:
                raise ContractError("Resume checkpoint must be within the incomplete pilot epoch")
            epoch_microbatches = math.ceil(config["expected_trajectories"] / config["microbatch_size"])
            resumed_microbatches = resumed_steps * config["gradient_accumulation_steps"]
            if not math.isclose(state["epoch"], resumed_microbatches / epoch_microbatches):
                raise ContractError("Resume checkpoint has inconsistent epoch progress")
    if stop_step is not None and stop_step <= resumed_steps:
        raise ContractError("Pilot stop must follow the resume checkpoint")
    output = Path(config["output_dir"]) / config["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    now = lambda: datetime.now(timezone.utc).isoformat()
    run = {"schema_version": 1, "run_id": config["run_id"], "kind": "sft_compatibility" if config["mode"] == "compatibility" else "sft",
           "status": "RUNNING", "code_revision": config.get("code_revision"), "model_revision": config["model_revision"],
           "checkpoint_uri": None, "checkpoint_hash": None, "data_manifest_hash": metadata["data_manifest_hash"],
           "protocol_hash": metadata.get("protocol_hash"), "config_hash": hash_config(config), "seed": config["seed"],
           "started_at": now(), "ended_at": None, "artifact_uris": [], "execution_mode": "real",
           "parent_checkpoint_hash": directory_hash(resume_from) if resume_from else None}
    origin = {"input_kind": metadata.get("input_kind", "audited_demonstrations"),
              "synthetic_input": metadata.get("synthetic_input", False),
              "training_eligible": config["mode"] in {"s0", "real_cua_sft"} and metadata.get("accepted") is True,
              "eligible_for_candidate": (config["mode"] == "s0" or real and config["stage"] == "general") and metadata.get("accepted") is True}
    run.update(origin)
    write_json(output / "run-start.json", run)
    write_json(output / "config.json", config)
    write_json(output / "export-metadata.json", metadata)
    write_json(output / "lr-decision-evidence.json", lr_decision)
    trainer = None
    try:
        set_seed(config["seed"])
        source = model_source(config)
        processor = AutoProcessor.from_pretrained(source, revision=config["model_revision"], trust_remote_code=False,
                                                  local_files_only=config.get("local_files_only", False))
        collator = ActionCollator(processor, config["max_length"])
        # Validate every example before expensive model loading/optimization.
        for row in (rows[:1] if real else rows):
            collator([row])
        collator.supervised_tokens = collator.visual_inputs = 0
        attn_impl = config.get("attn_implementation", "sdpa")
        base = AutoModelForImageTextToText.from_pretrained(source, revision=config["model_revision"],
                                                         torch_dtype=torch.bfloat16, trust_remote_code=False,
                                                         local_files_only=config.get("local_files_only", False),
                                                         attn_implementation=attn_impl)
        base.config.use_cache = False
        # Restrict adaptation to the text backbone; never accidentally adapt vision qkv layers.
        from .acceptance import target_modules, parameter_report, frozen_digest, generation_diagnostics
        module_names = target_modules(base, config)
        model = get_peft_model(base, LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"],
                                               lora_dropout=config["lora_dropout"], target_modules=module_names,
                                               bias="none", task_type="CAUSAL_LM"))
        if resume_from:
            set_peft_model_state_dict(model, load_peft_weights(resume_from, device="cpu"))
        def adapter_digest():
            digest = hashlib.sha256()
            for name, tensor in sorted(get_peft_model_state_dict(model).items()):
                digest.update(name.encode())
                digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return digest.hexdigest()
        before = adapter_digest()
        parameters = parameter_report(model)
        frozen_before = frozen_digest(model) if real else None
        write_json(output / "parameters.json", parameters)
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        evidence = {"nonzero_gradient_observed": False, "finite_loss_observed": False,
                    "changed_adapter_weights": False, "adapter_reload_equal": False,
                    "execution_mode": "real", "supervised_tokens": 0, "visual_inputs": 0,
                    "kernels": detect_fast_kernels(attn_impl)}
        evidence.update(origin)
        counts = {"supervised_tokens": 0, "input_tokens": 0, "visual_inputs": 0, "turns": 0, "trajectories": 0}
        class EvidenceCallback(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
                for parameter in model.parameters():
                    if parameter.requires_grad and parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all():
                            raise ContractError("Nonfinite gradient")
                        if torch.count_nonzero(parameter.grad).item():
                            evidence["nonzero_gradient_observed"] = True
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    loss = float(logs["loss"])
                    if not math.isfinite(loss):
                        raise ContractError("Nonfinite loss")
                    evidence["finite_loss_observed"] = True
                    append_jsonl(output / "training.jsonl", {
                        "step": state.global_step, "loss": loss, "learning_rate": logs.get("learning_rate"),
                        "supervised_tokens": counts["supervised_tokens"] if real else collator.supervised_tokens,
                        "elapsed_seconds": time.monotonic() - started,
                        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}, kind="training")
            def on_save(self, args, state, control, **kwargs):
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                write_json(checkpoint / "g1-resume.json", identity)
                if config.get("stage") == "manifest_pilot":
                    if state.global_step == config["early_checkpoint_step"]:
                        from shutil import copytree
                        copytree(checkpoint, checkpoint.parent / "checkpoint-early")
                    print(f"Saved resumable checkpoint at step {state.global_step}", flush=True)
            def on_step_end(self, args, state, control, **kwargs):
                if config.get("stage") == "manifest_pilot":
                    if (state.global_step == config["early_checkpoint_step"]
                            or state.global_step % config["save_steps"] == 0):
                        control.should_save = True
                if stop_step is not None and state.global_step == stop_step:
                    control.should_save = True
                    control.should_training_stop = True
                if time.monotonic() - started > config.get("max_seconds", 1800):
                    raise TimeoutError("Training wall-time limit reached")
        extra_arguments = {}
        dataset, trainer_class, data_collator = rows, Trainer, collator
        if real:
            from .trajectory import group_trajectories, trajectory_collator, make_trajectory_trainer_class, LOSS_OBJECTIVE, expected_updates
            dataset = group_trajectories(rows)
            trainer_class, data_collator = make_trajectory_trainer_class(), trajectory_collator
            extra_arguments = dict(num_train_epochs=config["num_train_epochs"],
                                   adam_beta1=config["adam_beta1"], adam_beta2=config["adam_beta2"],
                                   weight_decay=config["weight_decay"], warmup_ratio=config["warmup_ratio"],
                                   lr_scheduler_type="cosine_with_min_lr",
                                   lr_scheduler_kwargs={"min_lr_rate": config["min_lr_ratio"]},
                                   optim="adamw_torch", dataloader_drop_last=False)
            evidence.update(loss_objective=LOSS_OBJECTIVE, batch_unit="trajectory",
                            global_batch_trajectories=trajectories_per_update,
                            microbatch_trajectories=config["microbatch_size"],
                            trajectory_grouping=config.get("trajectory_grouping", "random"),
                            partial_epoch_batch="retained_and_normalized_by_actual_trajectory_count",
                            paper_loss_weighting="NOT_VERIFIED", trajectory_count=len(dataset),
                            expected_optimizer_steps=config["max_steps"] if config["max_steps"] > 0 else expected_updates(len(dataset), config["num_train_epochs"], trajectories_per_update),
                            protocol=metadata["protocol"], base_hash_before=frozen_before)
        arguments = TrainingArguments(
            output_dir=str(output / "checkpoints"), max_steps=config["max_steps"],
            per_device_train_batch_size=config["microbatch_size"], gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"], seed=config["seed"], data_seed=config["seed"],
            bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1, logging_nan_inf_filter=False, save_steps=config["save_steps"],
            save_total_limit=None if stop_step is not None else 3 if config.get("stage") == "manifest_pilot" else 2, report_to=[], remove_unused_columns=False, dataloader_num_workers=0, **extra_arguments)
        trainer = trainer_class(model=model, args=arguments, train_dataset=dataset,
                                data_collator=data_collator, callbacks=[EvidenceCallback()])
        if real:
            def log_microbatch(progress):
                record = {
                    "timestamp": now(),
                    "elapsed_seconds": time.monotonic() - started,
                    "gpu_allocated_bytes": torch.cuda.memory_allocated(),
                    "gpu_reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                    **progress,
                }
                append_jsonl(output / "microbatches.jsonl", record)
                print(f"microbatch {record}", flush=True)

            trainer.log_microbatch = log_microbatch
            trainer.group_trajectories_by_length = config.get("trajectory_grouping") == "length"
            trainer.g1_step_collator, trainer.g1_counts = collator, counts
            trainer.g1_started, trainer.g1_max_seconds = started, config["max_seconds"]
        trainer.train(resume_from_checkpoint=resume_from)
        evidence["changed_adapter_weights"] = adapter_digest() != before
        if real:
            evidence["base_hash_after"] = frozen_digest(model)
            evidence["frozen_base_unchanged"] = evidence["base_hash_after"] == frozen_before
        checkpoint = output / "adapter"
        model.save_pretrained(checkpoint, safe_serialization=True)
        processor.save_pretrained(checkpoint)
        write_json(checkpoint / "g1-resume.json", identity)
        write_json(checkpoint / "g1-training-origin.json", origin)
        expected = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        # Match the training adapter's initialization and dtype before copying
        # saved weights. Loading into base-dtype slots can round FP32 LoRA weights.
        from copy import deepcopy
        reload_config = deepcopy(model.peft_config["default"])
        reload_config.inference_mode = True
        model.add_adapter("reload_check", reload_config)
        for name, parameter in model.named_parameters():
            if ".reload_check." in name:
                original = model.get_parameter(name.replace(".reload_check.", ".default."))
                parameter.data = parameter.data.to(dtype=original.dtype)
        saved_weights = load_peft_weights(checkpoint, device="cpu")
        set_peft_model_state_dict(model, saved_weights, adapter_name="reload_check")
        actual = get_peft_model_state_dict(model, adapter_name="reload_check")
        evidence["adapter_reload_equal"] = expected.keys() == saved_weights.keys() == actual.keys() and all(
            torch.equal(expected[k], saved_weights[k]) and torch.equal(expected[k], actual[k].detach().cpu())
            for k in expected
        )
        if real and config["stage"] != "manifest_pilot":
            model.set_adapter("reload_check")
            generation = generation_diagnostics(model, processor, dataset, config, max_samples=16)
            write_json(output / "reload-generation.json", generation)
            evidence["reload_generated_valid_action"] = (
                generation["samples"] > 0 and generation["valid_native_action_rate"] == 1.0
            )
            evidence["reload_generation"] = generation
            model.set_adapter("default")
        model.delete_adapter("reload_check")
        evidence.update(supervised_tokens=collator.supervised_tokens, visual_inputs=collator.visual_inputs,
                        optimizer_steps=trainer.state.global_step, lora_modules=module_names,
                        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), wall_seconds=time.monotonic() - started)
        if real:
            evidence.update(counts)
            evidence["gpu_hours"] = evidence["wall_seconds"] / 3600
            evidence["billed_cost_usd"] = None
            evidence["billing_status"] = "UNKNOWN_UNTIL_RECONCILED_WITH_PROVIDER"
            evidence["target_optimizer_steps"] = stop_step or evidence["expected_optimizer_steps"]
            evidence["optimizer_steps_match"] = evidence["optimizer_steps"] == evidence["target_optimizer_steps"]
        if config.get("stage") == "manifest_pilot":
            evidence.update(resumed_optimizer_steps=resumed_steps, resumed_trajectories=resumed_trajectories,
                            total_epoch_trajectories=counts["trajectories"] + resumed_trajectories)
        write_json(output / "compatibility.json", evidence)
        required = ["nonzero_gradient_observed", "finite_loss_observed", "changed_adapter_weights", "adapter_reload_equal"]
        if real:
            required.extend(["frozen_base_unchanged", "optimizer_steps_match"])
            if config["stage"] == "manifest_pilot":
                target_trajectories = min(len(dataset), evidence["target_optimizer_steps"] * trajectories_per_update)
                if counts["trajectories"] + resumed_trajectories != target_trajectories:
                    raise ContractError("Manifest pilot did not consume the expected trajectory count")
                if not resumed_steps and target_trajectories == len(dataset) and counts["turns"] != len(rows):
                    raise ContractError("Manifest pilot did not consume all supervised turns")
            else:
                required.append("reload_generated_valid_action")
        if not all(evidence[k] for k in required):
            raise ContractError("Training compatibility evidence incomplete")
        run.update(status="PASS", checkpoint_uri=str(checkpoint), checkpoint_hash=directory_hash(checkpoint),
                   artifact_uris=[str(output / "training.jsonl"), str(output / "compatibility.json"), str(checkpoint)])
    except BaseException as exc:
        run.update(status="BLOCKED" if isinstance(exc, (ImportError, ModuleNotFoundError)) else "failed", error_type=type(exc).__name__)
        if trainer is not None:
            try:
                trainer.save_model(str(output / "partial-adapter"))
                run["artifact_uris"].append(str(output / "partial-adapter"))
            except Exception:
                pass
        raise
    finally:
        run["ended_at"] = now()
        run["invocation_wall_seconds"] = time.monotonic() - invoked_at
        run["optimizer_steps"] = trainer.state.global_step if trainer is not None else 0
        run["training_executed"] = run["optimizer_steps"] > 0
        for name in ("parameters.json", "training.jsonl", "compatibility.json", "reload-generation.json",
                     "lr-decision-evidence.json", "export-metadata.json", "microbatches.jsonl"):
            artifact = str(output / name)
            if Path(artifact).is_file() and artifact not in run["artifact_uris"]:
                run["artifact_uris"].append(artifact)
        write_json(output / "run.json", run)
    return run
