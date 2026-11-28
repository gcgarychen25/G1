"""A thin Transformers Trainer + PEFT LoRA entry point, never a cloud launcher."""
from datetime import datetime, timezone
import hashlib
import inspect
import logging
import math
import os
from pathlib import Path
import time

from g1.contracts import ContractError, append_jsonl, hash_config, hash_file, load_config, write_json
from .config import accepted_inputs, model_source, require_reservation, resume_identity, validate_config
from .data import ActionCollator


class _FallbackLogCapture(logging.Handler):
    """Capture transformers warnings indicating pure-PyTorch DeltaNet fallback."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        low = text.lower()
        if "fast path is not available" in low or "falling back to torch" in low:
            self.messages.append(text)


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
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (rank == 0)
    if not real and (world_size != 1 or torch.cuda.device_count() != 1):
        raise ContractError("Legacy SFT compatibility mode requires one visible CUDA device and one process")
    if world_size > 1:
        torch.cuda.set_device(local_rank)
    identity = resume_identity(config, metadata["export_hash"])
    trajectories_per_update = config["microbatch_size"] * config["gradient_accumulation_steps"] * world_size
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
    if is_main:
        output.mkdir(parents=True, exist_ok=False)
    now = lambda: datetime.now(timezone.utc).isoformat()
    init_adapter_path = config.get("init_adapter_path")
    run = {"schema_version": 1, "run_id": config["run_id"], "kind": "sft_compatibility" if config["mode"] == "compatibility" else "sft",
           "status": "RUNNING", "code_revision": config.get("code_revision"), "model_revision": config["model_revision"],
           "checkpoint_uri": None, "checkpoint_hash": None, "data_manifest_hash": metadata["data_manifest_hash"],
           "protocol_hash": metadata.get("protocol_hash"), "config_hash": hash_config(config), "seed": config["seed"],
           "world_size": world_size, "started_at": now(), "ended_at": None, "artifact_uris": [], "execution_mode": "real",
           "parent_checkpoint_hash": directory_hash(resume_from) if resume_from else None,
           "init_adapter_hash": directory_hash(init_adapter_path) if init_adapter_path else None}
    origin = {"input_kind": metadata.get("input_kind", "audited_demonstrations"),
              "synthetic_input": metadata.get("synthetic_input", False),
              "training_eligible": config["mode"] in {"s0", "real_cua_sft"} and metadata.get("accepted") is True,
              "eligible_for_candidate": (config["mode"] == "s0" or real and config["stage"] in {"general", "slora"}) and metadata.get("accepted") is True}
    run.update(origin)
    if is_main:
        write_json(output / "run-start.json", run)
        write_json(output / "config.json", config)
        write_json(output / "export-metadata.json", metadata)
        write_json(output / "lr-decision-evidence.json", lr_decision)
    trainer = None
    fallback_capture = _FallbackLogCapture()
    tf_logger = logging.getLogger("transformers")
    tf_logger.addHandler(fallback_capture)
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
        kernels = detect_fast_kernels(attn_impl)
        if config.get("require_fast_kernels"):
            if not kernels["flash_linear_attention"] or not kernels["causal_conv1d"] or attn_impl == "eager":
                raise ContractError(f"Fast kernels required but unavailable: {kernels}")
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
        elif init_adapter_path:
            set_peft_model_state_dict(model, load_peft_weights(init_adapter_path, device="cpu"))
        def adapter_digest():
            digest = hashlib.sha256()
            for name, tensor in sorted(get_peft_model_state_dict(model).items()):
                digest.update(name.encode())
                digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return digest.hexdigest()
        before = adapter_digest() if is_main else None
        parameters = parameter_report(model) if is_main else None
        frozen_before = frozen_digest(model) if (real and is_main) else None
        if is_main:
            write_json(output / "parameters.json", parameters)
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        evidence = {"nonzero_gradient_observed": False, "finite_loss_observed": False,
                    "changed_adapter_weights": False, "adapter_reload_equal": False,
                    "execution_mode": "real", "supervised_tokens": 0, "visual_inputs": 0,
                    "world_size": world_size, "kernels": kernels,
                    "fallback_detected": False, "fallback_messages": []}
        evidence.update(origin)
        counts = {"supervised_tokens": 0, "input_tokens": 0, "visual_inputs": 0, "turns": 0, "trajectories": 0}
        last_log = {"time": started, "input_tokens": 0, "supervised_tokens": 0}
        graceful_stop_seconds = config.get("graceful_stop_seconds")
        graceful_stopped = {"triggered": False}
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
                    if args.should_log:
                        now_t = time.monotonic()
                        step_dt = max(now_t - last_log["time"], 1e-6)
                        cur_in = counts["input_tokens"] if real else 0
                        cur_sup = counts["supervised_tokens"] if real else collator.supervised_tokens
                        step_in = cur_in - last_log["input_tokens"]
                        last_log["time"] = now_t
                        last_log["input_tokens"] = cur_in
                        last_log["supervised_tokens"] = cur_sup
                        raw_gn = logs.get("grad_norm")
                        grad_norm = None
                        if raw_gn is not None:
                            try:
                                gn_val = float(raw_gn.item() if hasattr(raw_gn, "item") else raw_gn)
                                if math.isfinite(gn_val):
                                    grad_norm = round(gn_val, 6)
                            except (TypeError, ValueError):
                                pass
                        raw_ep = logs.get("epoch")
                        epoch_val = round(float(raw_ep), 4) if raw_ep is not None and math.isfinite(float(raw_ep)) else None
                        append_jsonl(output / "training.jsonl", {
                            "step": state.global_step, "epoch": epoch_val,
                            "loss": loss, "grad_norm": grad_norm,
                            "learning_rate": logs.get("learning_rate"),
                            "supervised_tokens": cur_sup, "input_tokens": cur_in,
                            "step_seconds": round(step_dt, 3),
                            "step_input_tokens_per_second": round(step_in / step_dt, 2) if real else None,
                            "est_aggregate_tok_per_second": round((step_in * world_size) / step_dt, 2) if real else None,
                            "world_size": world_size,
                            "elapsed_seconds": now_t - started,
                            "gpu_allocated_bytes": torch.cuda.memory_allocated(),
                            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}, kind="training")
            def on_save(self, args, state, control, **kwargs):
                if not args.should_save:
                    return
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
                elif config.get("stage") == "slora" and real:
                    steps_per_epoch = math.ceil(len(dataset) / trajectories_per_update)
                    if steps_per_epoch > 0 and state.global_step > 0 and state.global_step % steps_per_epoch == 0:
                        control.should_save = True
                if stop_step is not None and state.global_step == stop_step:
                    control.should_save = True
                    control.should_training_stop = True
                if graceful_stop_seconds is not None and (time.monotonic() - started) >= graceful_stop_seconds:
                    graceful_stopped["triggered"] = True
                    control.should_save = True
                    control.should_training_stop = True
                if time.monotonic() - started > config.get("max_seconds", 1800):
                    raise TimeoutError("Training wall-time limit reached")
        extra_arguments = {}
        dataset, trainer_class, data_collator = rows, Trainer, collator
        if real:
            from .trajectory import group_trajectories, trajectory_collator, make_trajectory_trainer_class, LOSS_OBJECTIVE, TOKEN_LOSS_OBJECTIVE, expected_updates
            dataset = group_trajectories(rows)
            trainer_class, data_collator = make_trajectory_trainer_class(), trajectory_collator
            loss_obj = config.get("loss_objective", LOSS_OBJECTIVE)
            ta_params = inspect.signature(TrainingArguments.__init__).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ta_params.values())
            warmup_key = "warmup_ratio" if ("warmup_ratio" in ta_params or has_var_kw) else "warmup_steps"
            extra_arguments = dict(num_train_epochs=config["num_train_epochs"],
                                   adam_beta1=config["adam_beta1"], adam_beta2=config["adam_beta2"],
                                   weight_decay=config["weight_decay"], **{warmup_key: config["warmup_ratio"]},
                                   lr_scheduler_type="cosine_with_min_lr",
                                   lr_scheduler_kwargs={"min_lr_rate": config["min_lr_ratio"]},
                                   optim="adamw_torch", dataloader_drop_last=False)
            if world_size > 1:
                extra_arguments["ddp_find_unused_parameters"] = False
            evidence.update(loss_objective=loss_obj, batch_unit="trajectory",
                            global_batch_trajectories=trajectories_per_update,
                            microbatch_trajectories=config["microbatch_size"],
                            trajectory_grouping=config.get("trajectory_grouping", "random"),
                            partial_epoch_batch="retained_and_normalized_by_actual_trajectory_count",
                            paper_loss_weighting="MATCHED_TOKEN_MEAN" if loss_obj == TOKEN_LOSS_OBJECTIVE else "NOT_VERIFIED",
                            trajectory_count=len(dataset),
                            expected_optimizer_steps=config["max_steps"] if config["max_steps"] > 0 else expected_updates(len(dataset), config["num_train_epochs"], trajectories_per_update),
                            protocol=metadata["protocol"], base_hash_before=frozen_before)
        grad_ckpt = config.get("gradient_checkpointing", True)
        arguments = TrainingArguments(
            output_dir=str(output / "checkpoints"), max_steps=config["max_steps"],
            per_device_train_batch_size=config["microbatch_size"], gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"], seed=config["seed"], data_seed=config["seed"],
            bf16=True, gradient_checkpointing=grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
            logging_steps=1, logging_nan_inf_filter=False, save_steps=config["save_steps"],
            save_total_limit=(
                config["save_total_limit"] if "save_total_limit" in config
                else None if stop_step is not None
                else 3 if config.get("stage") in {"manifest_pilot", "slora"} else 2
            ),
            report_to=[], remove_unused_columns=False, dataloader_num_workers=config.get("dataloader_num_workers", 0),
            **extra_arguments)
        trainer = trainer_class(model=model, args=arguments, train_dataset=dataset,
                                data_collator=data_collator, callbacks=[EvidenceCallback()])
        if real:
            def log_microbatch(progress):
                if not is_main:
                    return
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
            trainer.g1_domain_annealing = config.get("domain_annealing")
            trainer.g1_step_collator, trainer.g1_counts = collator, counts
            trainer.g1_started, trainer.g1_max_seconds = started, config["max_seconds"]
            trainer.g1_loss_objective = config.get("loss_objective", LOSS_OBJECTIVE)
            trainer.g1_use_logits_to_keep = True
            if is_main and config.get("domain_annealing") is not None:
                sched_summary = trainer._get_train_sampler().schedule_summary()
                write_json(output / "annealing-schedule.json", sched_summary)
                evidence["domain_annealing"] = {
                    "target_domains": config["domain_annealing"]["target_domains"],
                    "phases": config["domain_annealing"]["phases"],
                    "visit_count_histogram": sched_summary["visit_count_histogram"],
                }
        trainer.train(resume_from_checkpoint=resume_from)
        if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
            dev = torch.device(f"cuda:{local_rank}")
            keys = ("supervised_tokens", "input_tokens", "visual_inputs", "turns", "trajectories")
            vec = torch.tensor([counts[k] for k in keys], dtype=torch.long, device=dev)
            torch.distributed.all_reduce(vec, op=torch.distributed.ReduceOp.SUM)
            for idx, k in enumerate(keys):
                counts[k] = int(vec[idx].item())
            torch.distributed.barrier()
        evidence["fallback_messages"] = list(fallback_capture.messages)
        evidence["fallback_detected"] = bool(fallback_capture.messages)
        if config.get("require_fast_kernels") and evidence["fallback_detected"]:
            raise ContractError(f"Gated DeltaNet fell back to pure PyTorch: {evidence['fallback_messages']}")
        if not is_main:
            if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            run.update(status="PASS")
            return run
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
        run_reload_gen = (
            real
            and config["stage"] != "manifest_pilot"
            and not config.get("skip_reload_generation", False)
            and not graceful_stopped["triggered"]
        )
        if run_reload_gen:
            model.set_adapter("reload_check")
            generation = generation_diagnostics(model, processor, dataset, config, max_samples=16)
            write_json(output / "reload-generation.json", generation)
            evidence["reload_generated_valid_action"] = (
                generation["samples"] > 0 and generation["valid_native_action_rate"] == 1.0
            )
            evidence["reload_generation"] = generation
            model.set_adapter("default")
        model.delete_adapter("reload_check")
        wall_seconds = time.monotonic() - started
        evidence.update(supervised_tokens=collator.supervised_tokens, visual_inputs=collator.visual_inputs,
                        optimizer_steps=trainer.state.global_step, lora_modules=module_names,
                        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), wall_seconds=wall_seconds)
        if real:
            evidence.update(counts)
            evidence["aggregate_input_tokens_per_second"] = round(counts["input_tokens"] / wall_seconds, 2) if wall_seconds > 0 else 0.0
            evidence["gpu_hours"] = (wall_seconds * world_size) / 3600
            evidence["billed_cost_usd"] = None
            evidence["billing_status"] = "UNKNOWN_UNTIL_RECONCILED_WITH_PROVIDER"
            evidence["target_optimizer_steps"] = stop_step or evidence["expected_optimizer_steps"]
            evidence["optimizer_steps_match"] = evidence["optimizer_steps"] == evidence["target_optimizer_steps"]
            evidence["graceful_stop_triggered"] = graceful_stopped["triggered"]
            if graceful_stopped["triggered"]:
                evidence["resume_checkpoint_uri"] = str(output / "checkpoints" / f"checkpoint-{trainer.state.global_step}")
        if config.get("stage") == "manifest_pilot":
            evidence.update(resumed_optimizer_steps=resumed_steps, resumed_trajectories=resumed_trajectories,
                            total_epoch_trajectories=counts["trajectories"] + resumed_trajectories)
        write_json(output / "compatibility.json", evidence)
        required = ["nonzero_gradient_observed", "finite_loss_observed", "changed_adapter_weights", "adapter_reload_equal"]
        if real:
            required.append("frozen_base_unchanged")
            if not graceful_stopped["triggered"]:
                required.append("optimizer_steps_match")
            if config["stage"] == "manifest_pilot":
                target_trajectories = min(len(dataset), evidence["target_optimizer_steps"] * trajectories_per_update)
                if counts["trajectories"] + resumed_trajectories != target_trajectories:
                    raise ContractError("Manifest pilot did not consume the expected trajectory count")
                if not resumed_steps and target_trajectories == len(dataset) and counts["turns"] != len(rows):
                    raise ContractError("Manifest pilot did not consume all supervised turns")
            elif run_reload_gen and not graceful_stopped["triggered"]:
                required.append("reload_generated_valid_action")
        if not all(evidence[k] for k in required):
            raise ContractError("Training compatibility evidence incomplete")
        if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        final_status = "PARTIAL" if graceful_stopped["triggered"] else "PASS"
        run.update(status=final_status, checkpoint_uri=str(checkpoint), checkpoint_hash=directory_hash(checkpoint),
                   artifact_uris=[str(output / "training.jsonl"), str(output / "compatibility.json"), str(checkpoint)])
    except BaseException as exc:
        if is_main:
            run.update(status="BLOCKED" if isinstance(exc, (ImportError, ModuleNotFoundError)) else "failed", error_type=type(exc).__name__)
            if trainer is not None:
                try:
                    trainer.save_model(str(output / "partial-adapter"))
                    run["artifact_uris"].append(str(output / "partial-adapter"))
                except Exception:
                    pass
        raise
    finally:
        tf_logger.removeHandler(fallback_capture)
        if is_main:
            run["ended_at"] = now()
            run["invocation_wall_seconds"] = time.monotonic() - invoked_at
            run["optimizer_steps"] = trainer.state.global_step if trainer is not None else 0
            run["training_executed"] = run["optimizer_steps"] > 0
            for name in ("parameters.json", "training.jsonl", "compatibility.json", "reload-generation.json",
                         "lr-decision-evidence.json", "export-metadata.json", "microbatches.jsonl",
                         "annealing-schedule.json"):
                artifact = str(output / name)
                if Path(artifact).is_file() and artifact not in run["artifact_uris"]:
                    run["artifact_uris"].append(artifact)
            write_json(output / "run.json", run)
    return run
