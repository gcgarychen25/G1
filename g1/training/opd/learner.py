"""Student Qwen3.5-4B LoRA OPD learner with episode-then-turn updates, drift & KL monitors, and atomic publishing."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

import torch
import torch.nn.functional as F

from g1.runtime.rollouts.records import EpisodeRecord
from .objective import DistillLoss, TeacherTopKTargets, build_distill_loss
from .teacher import build_turn_model_inputs, forward_response_logits


def _lora_state_digest(model: torch.nn.Module) -> dict[str, Any]:
    """Compute SHA-256 and L2 norm over trainable LoRA parameters + frozen base sentinel hash."""
    lora_hasher = hashlib.sha256()
    base_hasher = hashlib.sha256()
    lora_sq_norm = 0.0
    lora_tensors = 0
    base_sampled = 0
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            arr = p.detach().float().cpu().numpy()
            lora_hasher.update(name.encode())
            lora_hasher.update(arr.tobytes())
            lora_sq_norm += float((arr * arr).sum())
            lora_tensors += 1
        elif base_sampled < 8:
            # Sample first 8 frozen base weights (deterministically sorted) to prove base immutability.
            arr = p.detach().float().cpu().view(-1)[:256].numpy()
            base_hasher.update(name.encode())
            base_hasher.update(arr.tobytes())
            base_sampled += 1
    return {
        "lora_sha256": lora_hasher.hexdigest(),
        "lora_l2_norm": round(math.sqrt(lora_sq_norm), 6),
        "lora_tensors": lora_tensors,
        "base_sentinel_sha256": base_hasher.hexdigest(),
    }


def cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.1, min_ratio: float = 0.1) -> float:
    total = max(int(total_steps), 1)
    warmup = max(1, int(round(total * warmup_ratio))) if total > 1 else 0
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total <= warmup:
        return base_lr
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(total - warmup, 1))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


class OPDLoRALearner:
    """Manages Qwen3.5-4B + PEFT LoRA optimization, drift monitoring, atomic publishing, and resume."""

    def __init__(
        self,
        model_path: str | Path,
        processor: Any,
        target_modules: list[str],
        output_dir: str | Path,
        *,
        device: str = "cuda:0",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.0,
        lr: float = 1.5e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
        total_updates: int = 20,
        warmup_ratio: float = 0.1,
        min_lr_ratio: float = 0.1,
        loss_name: str = "jsd_0.5",
        attn_implementation: str = "sdpa",
        gradient_checkpointing: bool = True,
        seed: int = 42,
        model: Any | None = None,
    ):
        self.model_path = str(model_path)
        self.processor = processor
        self.target_modules = list(target_modules)
        self.output_dir = Path(output_dir)
        self.adapters_dir = self.output_dir / "adapters"
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.adapters_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(device)
        self.base_lr = float(lr)
        self.grad_clip = float(grad_clip)
        self.total_updates = int(total_updates)
        self.warmup_ratio = float(warmup_ratio)
        self.min_lr_ratio = float(min_lr_ratio)
        self.distill_loss: DistillLoss = build_distill_loss(loss_name)
        self.policy_version = 0

        torch.manual_seed(seed)
        random.seed(seed)

        if model is not None:
            self.model = model
        else:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForImageTextToText

            base = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_implementation,
                local_files_only=True,
                trust_remote_code=False,
            )
            if gradient_checkpointing:
                base.config.use_cache = False
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=self.target_modules,
            )
            self.model = get_peft_model(base, lora_cfg)
            if gradient_checkpointing and hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            self.model.to(self.device)

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("OPDLoRALearner found zero trainable parameters")
        self.optimizer = torch.optim.AdamW(trainable, lr=self.base_lr, betas=betas, weight_decay=weight_decay)
        self.initial_digest = _lora_state_digest(self.model)

    def _set_lr(self, step: int) -> float:
        lr = cosine_warmup_lr(step, self.total_updates, self.base_lr, self.warmup_ratio, self.min_lr_ratio)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def update_on_batch(
        self,
        episodes: list[EpisodeRecord],
        teacher_targets_per_episode: list[list[TeacherTopKTargets]],
    ) -> dict[str, Any]:
        """Run one exact episode-then-turn normalized LoRA optimizer step."""
        if len(episodes) != len(teacher_targets_per_episode):
            raise ValueError("Mismatch between episodes and teacher target lists")

        valid_pairs = [
            (ep, tgts)
            for ep, tgts in zip(episodes, teacher_targets_per_episode)
            if ep.trainable_turns and len(ep.trainable_turns) == len(tgts)
        ]
        if not valid_pairs:
            raise ValueError("No trainable episodes in batch")

        t0 = time.monotonic()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        lr = self._set_lr(self.policy_version)

        B = len(valid_pairs)
        ep_jsds: list[float] = []
        drifts: list[float] = []
        max_drift = 0.0
        total_tokens = 0
        total_turns = 0
        other_t_list: list[float] = []
        other_s_list: list[float] = []

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        for ep, tgts in valid_pairs:
            turns = ep.trainable_turns
            M_e = len(turns)
            scale = 1.0 / float(B * M_e)
            turn_jsds: list[float] = []
            for turn, tgt in zip(turns, tgts):
                inputs, _ = build_turn_model_inputs(self.processor, turn, ep.episode_dir)
                logits = forward_response_logits(self.model, inputs, len(turn.output_ids), self.device)
                out = self.distill_loss.compute_turn_loss(logits, tgt)
                (out.loss * scale).backward()

                turn_jsds.append(out.mean_jsd)
                other_t_list.append(out.mean_other_prob_teacher)
                other_s_list.append(out.mean_other_prob_student)
                total_tokens += out.num_tokens
                total_turns += 1

                if turn.behavior_logprobs and len(turn.behavior_logprobs) == len(turn.output_ids):
                    beh = torch.tensor(turn.behavior_logprobs, dtype=torch.float32)
                    peft_lp = out.student_target_logprobs.cpu()
                    diff = (beh - peft_lp).abs()
                    drifts.append(float(diff.mean().item()))
                    max_drift = max(max_drift, float(diff.max().item()))
            ep_jsds.append(sum(turn_jsds) / len(turn_jsds))

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip).item())
        if not math.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Non-finite gradient norm detected: {grad_norm}")

        optimizer_started = time.monotonic()
        before_digest = _lora_state_digest(self.model)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.policy_version += 1
        after_digest = _lora_state_digest(self.model)
        optimizer_and_digest_seconds = time.monotonic() - optimizer_started

        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 2)
            if self.device.type == "cuda"
            else 0.0
        )
        wall = time.monotonic() - t0
        return {
            "policy_version": self.policy_version,
            "lr": lr,
            "episodes_in_batch": B,
            "turns_in_batch": total_turns,
            "tokens_in_batch": total_tokens,
            "batch_jsd": round(sum(ep_jsds) / len(ep_jsds), 6),
            "grad_norm": round(grad_norm, 6),
            "mean_logprob_drift": round(sum(drifts) / len(drifts), 6) if drifts else None,
            "max_logprob_drift": round(max_drift, 6) if drifts else None,
            "mean_other_prob_teacher": round(sum(other_t_list) / len(other_t_list), 6),
            "mean_other_prob_student": round(sum(other_s_list) / len(other_s_list), 6),
            "lora_changed": before_digest["lora_sha256"] != after_digest["lora_sha256"],
            "base_unchanged": self.initial_digest["base_sentinel_sha256"] == after_digest["base_sentinel_sha256"],
            "lora_l2_norm": after_digest["lora_l2_norm"],
            "peak_vram_gb": peak_vram_gb,
            "wall_seconds": round(wall, 3),
            "forward_backward_seconds": optimizer_started - t0,
            "optimizer_and_digest_seconds": optimizer_and_digest_seconds,
            "tokens_per_sec": round(total_tokens / max(wall, 1e-6), 1),
        }

    @torch.inference_mode()
    def compute_probe_kl_to_base(self, probe_turns: list[tuple[TurnRecord, str | Path]]) -> float:
        """Compute mean KL(student || base) across fixed probe turns using PEFT disable_adapter()."""
        if not probe_turns or not hasattr(self.model, "disable_adapter"):
            return 0.0
        self.model.eval()
        kls: list[float] = []
        for turn, ep_dir in probe_turns:
            inputs, _ = build_turn_model_inputs(self.processor, turn, ep_dir)
            s_logits = forward_response_logits(self.model, inputs, len(turn.output_ids), self.device).float()
            with self.model.disable_adapter():
                b_logits = forward_response_logits(self.model, inputs, len(turn.output_ids), self.device).float()
            log_q = F.log_softmax(s_logits, dim=-1)
            log_b = F.log_softmax(b_logits, dim=-1)
            kl = (torch.exp(log_q) * (log_q - log_b)).sum(dim=-1).mean()
            kls.append(float(kl.item()))
        return round(sum(kls) / len(kls), 6)

    def export_merged_delta_shard(self, out_dir: str | Path) -> dict[str, Any]:
        """Export ONLY LoRA-adapted merged linear weights to a single safetensors shard without mutating self.model."""
        from peft.tuners.lora import LoraLayer
        from safetensors.torch import save_file

        t0 = time.monotonic()
        dst = Path(out_dir)
        tmp = dst.parent / f".tmp-{dst.name}-{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for mod_name, mod in self.model.named_modules():
                if not isinstance(mod, LoraLayer):
                    continue
                active = mod.active_adapters[0] if isinstance(mod.active_adapters, (list, tuple)) else mod.active_adapters
                base_w = mod.base_layer.weight.detach()
                delta_w = mod.get_delta_weight(active).detach()
                merged = (base_w.float() + delta_w.float()).to(torch.bfloat16).cpu().contiguous()
                hf_key = mod_name.removeprefix("base_model.model.") + ".weight"
                tensors[hf_key] = merged
        save_file(tensors, str(tmp / "model.safetensors"))
        base_cfg = Path(self.model_path) / "config.json"
        if base_cfg.is_file():
            (tmp / "config.json").symlink_to(base_cfg)
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(tmp, dst)
        return {
            "path": str(dst),
            "num_tensors": len(tensors),
            "export_seconds": round(time.monotonic() - t0, 3),
        }

    def publish_adapter(self, version: int | None = None) -> Path:
        """Atomically save PEFT adapter to adapters/v{version} via temp dir + os.replace."""
        ver = self.policy_version if version is None else int(version)
        final_dir = self.adapters_dir / f"v{ver}"
        tmp_dir = self.adapters_dir / f".tmp-v{ver}-{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(tmp_dir))
        meta = {
            "policy_version": ver,
            "target_modules": self.target_modules,
            "digest": _lora_state_digest(self.model),
        }
        (tmp_dir / "g1_adapter_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(tmp_dir, final_dir)
        return final_dir

    def save_checkpoint(self, extra_state: dict[str, Any] | None = None) -> Path:
        """Atomically save full resumable learner + adapter checkpoint."""
        adapter_dir = self.publish_adapter(self.policy_version)
        ckpt_path = self.checkpoints_dir / f"state-v{self.policy_version}.pt"
        tmp_path = ckpt_path.with_suffix(".pt.tmp")
        state = {
            "policy_version": self.policy_version,
            "adapter_dir": str(adapter_dir),
            "optimizer": self.optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "py_rng": random.getstate(),
            "initial_digest": self.initial_digest,
            "extra_state": extra_state or {},
        }
        torch.save(state, tmp_path)
        os.replace(tmp_path, ckpt_path)
        latest_link = self.checkpoints_dir / "latest.json"
        latest_tmp = latest_link.with_suffix(".json.tmp")
        latest_tmp.write_text(
            json.dumps({"policy_version": self.policy_version, "checkpoint": str(ckpt_path), "adapter_dir": str(adapter_dir)}, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(latest_tmp, latest_link)
        return ckpt_path

    def load_checkpoint(self, checkpoint_path: str | Path) -> dict[str, Any]:
        """Restore exact LoRA weights, AdamW state, RNG state, and policy_version."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        adapter_dir = Path(state["adapter_dir"])
        sf = adapter_dir / "adapter_model.safetensors"
        if sf.is_file():
            adapter_weights = load_file(str(sf))
        else:
            adapter_weights = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
        set_peft_model_state_dict(self.model, adapter_weights)
        self.optimizer.load_state_dict(state["optimizer"])
        self.policy_version = int(state["policy_version"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["py_rng"])
        return state.get("extra_state", {})
