"""Pinned CUA-Lite adapter/export integration; no replicated prompt templates."""

from __future__ import annotations

import importlib
import copy
import re
import subprocess
import sys
from pathlib import Path

from g1.contracts import ContractError, hash_config, hash_file

CUA_REVISION = "2af69268c0573f4c12aac391cc03125e6d5c7974"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def validate_render_config(config):
    """Validate explicit supervision choices without loading heavyweight deps.

    Upstream's native tokenizer supports these two paired modes. Recording
    teacher supervision and student thinking separately prevents a thinking
    toggle from silently discarding teacher text.
    """
    mode = config.get("teacher_reasoning")
    if mode is not None and mode not in {"include", "omit"}:
        raise ContractError("teacher_reasoning must be include or omit")
    student = config.get("student_thinking")
    if student is not None and type(student) is not bool:
        raise ContractError("student_thinking must be boolean")
    if mode is not None and student is None:
        raise ContractError("explicit teacher_reasoning requires student_thinking")
    if mode is not None and student != (mode == "include"):
        raise ContractError("native tokenizer requires include/true or omit/false reasoning mode")
    policy = config.get("screenshot_policy")
    if policy not in {None, "latest"}:
        raise ContractError("screenshot_policy must be latest when explicit")
    expected = config.get("expected_image_size")
    if expected is not None and (not isinstance(expected, list) or len(expected) != 2
                                or any(type(x) is not int or x <= 0 for x in expected)):
        raise ContractError("expected_image_size must be [width, height]")


def prepare_upstream(checkout, revision=CUA_REVISION):
    checkout = Path(checkout).resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ContractError("CUA-Lite revision must be an exact commit SHA")
    try:
        head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    except subprocess.CalledProcessError:
        raise ContractError("CUA-Lite checkout is unavailable") from None
    if head != revision or dirty:
        raise ContractError("CUA-Lite checkout must match the clean pinned revision")
    prior = sys.modules.get("lite")
    if prior is not None and not Path(prior.__file__).resolve().is_relative_to(checkout):
        raise ContractError("A different CUA-Lite installation is already imported")
    sys.path.insert(0, str(checkout))
    return checkout


class NativeRenderer:
    """Real processor + upstream native validators, adapter and SFT boundary."""

    is_native = True

    def __init__(self, config):
        validate_render_config(config)
        self.config = copy.deepcopy(config)
        self.cua_revision = config["cua_revision"]
        self.processor_revision = config["processor_revision"]
        prepare_upstream(config["cua_checkout"], self.cua_revision)
        if not re.fullmatch(r"[0-9a-f]{40}", self.processor_revision):
            raise ContractError("Processor revision must be an exact commit SHA")
        model_path = Path(config["processor_path"])
        if model_path.exists():
            pin = model_path / "revision.txt"
            if not pin.is_file() or pin.read_text().strip() != self.processor_revision:
                raise ContractError("Local processor revision.txt does not match configured revision")
        from transformers import AutoProcessor
        from lite.data.utils.rows import validate_canonical_rows
        from lite.agents.core.adapter import AgentAdapterRegistry
        from lite.core.samples import LiteSample
        from lite.core.metadata import metadata_from_dict
        from lite.train.export.sft_tokenize import agent_step_to_rl_step
        from lite.utils.registry import compose_key
        from lite.core.messages.turns import truncate_to_observation, truncate_to_turn
        from lite.core.messages.image_refs import referenced_image_indices_in_message_order

        # Import only the selected, upstream-owned family registrations.
        if config.get("agent_id", "qwen3_5") != "qwen3_5":
            raise ContractError("G0 export supports only the pinned qwen3_5 adapter")
        importlib.import_module("lite.agents.models.qwen3_5.adapter")
        self.processor = AutoProcessor.from_pretrained(
            config["processor_path"], revision=self.processor_revision,
            local_files_only=config.get("local_files_only", True), trust_remote_code=False)
        self._validate = validate_canonical_rows
        self._registry = AgentAdapterRegistry
        self._sample_cls = LiteSample
        self._metadata = metadata_from_dict
        self._tokenize = agent_step_to_rl_step
        self._key = compose_key
        self._observation = truncate_to_observation
        self._turn = truncate_to_turn
        self._image_refs = referenced_image_indices_in_message_order
        self.adapter_config_hash = hash_config({"agent_id": "qwen3_5", "agent_kwargs": config.get("agent_kwargs", {}),
                                                "agent_kwargs_by_task_type": config.get("agent_kwargs_by_task_type", {}),
                                                **{key: config[key] for key in ("teacher_reasoning", "student_thinking",
                                                   "screenshot_policy", "expected_image_size", "require_full_text_history")
                                                   if key in config}})
        files = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")
        self.processor_files = {name: hash_file(model_path / name) for name in files if (model_path / name).is_file()}

    def validate(self, row):
        self._validate([row], "g1-audited-export")
        self._sample_cls.from_dict(row)

    def render(self, row):
        self.validate(row)
        metadata = self._metadata(row["metadata"])
        kwargs = dict(self.config.get("agent_kwargs", {}))
        kwargs.update(self.config.get("agent_kwargs_by_task_type", {}).get(metadata.dims[1], {}))
        if any(key in kwargs for key in ("metadata", "valid_actions", "extra_tool_schemas")):
            raise ContractError("Environment tool surface must come from original row metadata")
        kwargs.pop("sampling_kwargs", None)
        kwargs["metadata"] = metadata
        adapter = self._registry.get(self._key("qwen3_5", *metadata.dims), **kwargs)
        thinking = bool(getattr(adapter, "enable_thinking", False))
        if "student_thinking" in self.config and self.config["student_thinking"] != thinking:
            raise ContractError("student_thinking disagrees with native adapter enable_thinking")
        mode = self.config.get("teacher_reasoning", "include" if thinking else "omit")
        assistants = [m for m in row["messages"] if m["role"] == "assistant"]
        if mode == "include" and not any(m.get("reasoning_content") for m in assistants):
            raise ContractError("teacher_reasoning_requested_but_unavailable")
        protocol = adapter.protocol
        if self.config.get("screenshot_policy") == "latest" and (
                getattr(protocol, "image_max", None) != 1 or getattr(protocol, "fold_size", None) != 1):
            raise ContractError("latest_screenshot_requires_image_max_and_fold_size_one")
        if self.config.get("require_full_text_history") and len(assistants) > getattr(protocol, "history_n", 0):
            raise ContractError("trajectory_exceeds_native_full_history_window")
        if expected := self.config.get("expected_image_size"):
            for index in set(self._image_refs(row["messages"])):
                if list(row["images"][index].size) != expected:
                    raise ContractError("source_screenshot_resolution_mismatch")
        rendered = adapter.unroll(self._sample_cls.from_dict(row))
        steps = []
        for turn, messages in enumerate(rendered.steps, 1):
            step = self._tokenize(copy.deepcopy(messages), self.processor, thinking)
            if step is None:
                continue
            if not step.response or not step.response_tokens:
                raise ContractError("empty_supervision")
            if not step.image_indices:
                raise ContractError("visual_step_has_no_image")
            available = self._image_refs(self._observation(row["messages"], turn))
            if any(index not in available for index in step.image_indices):
                raise ContractError("future_observation_image_leak")
            if self.config.get("screenshot_policy") == "latest" and list(step.image_indices) != list(available[-1:]):
                raise ContractError("latest_screenshot_not_selected")
            if step.prompt.count("<|image_pad|>") != len(step.image_indices):
                raise ContractError("image_placeholder_count_mismatch")
            target = self._turn(row["messages"], turn)[-1]
            reasoning = target.get("reasoning_content") or ""
            if mode == "include" and reasoning and reasoning not in step.response:
                raise ContractError("teacher_reasoning_missing_from_supervised_response")
            if mode == "include" and self.config.get("require_full_text_history"):
                for prior in self._observation(row["messages"], turn):
                    prior_reasoning = prior.get("reasoning_content") or ""
                    if prior_reasoning and prior_reasoning not in step.prompt:
                        raise ContractError("teacher_reasoning_missing_from_full_history")
            images = [rendered.processed_images[index] for index in step.image_indices]
            if any(image is None for image in images):
                raise ContractError("missing_processed_image")
            # Match upstream rollout/core/segmenter.py: process the prompt's
            # images, then append the separately encoded native response IDs.
            # Re-tokenizing prompt+response can merge the open <think> newline
            # with an empty-reasoning target's newline, moving the loss boundary.
            common = dict(images=images, return_tensors="pt", padding=False,
                          truncation=False, add_special_tokens=False)
            prefix = self.processor(text=[step.prompt], **common)
            prefix_ids = prefix["input_ids"][0].tolist()
            response_ids = list(step.response_tokens)
            if self.processor.tokenizer.decode(response_ids, skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False) != step.response:
                raise ContractError("native_response_token_decode_mismatch")
            if len(prefix_ids) + len(response_ids) > self.config.get("max_sequence_length", 8192):
                raise ContractError("sequence_exceeds_limit_no_truncation")
            steps.append({"prompt": step.prompt, "response": step.response,
                          "response_tokens": response_ids,
                          "tokenization": "native_prompt_response_concat_v1",
                          "images": images, "image_indices": list(step.image_indices),
                          "source_turn_index": turn - 1, "teacher_reasoning": mode,
                          "student_thinking": thinking,
                          "reasoning_characters": len(reasoning) if mode == "include" else 0,
                          "source_image_sizes": [list(row["images"][i].size) for i in step.image_indices],
                          "processed_image_sizes": [list(image.size) for image in images],
                          "supervised_tokens": len(response_ids),
                          "prompt_tokens": len(prefix_ids)})
        if not steps:
            raise ContractError("no_supervisable_native_steps")
        return steps
