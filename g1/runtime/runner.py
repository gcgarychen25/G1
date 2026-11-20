"""Executable official OSWorld loop with native CUA-Lite traces."""
from __future__ import annotations

import asyncio
import dataclasses
import importlib
import logging
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from g1.contracts import ContractError, append_jsonl, validate_record, write_json
from .bridge import OfficialBridge
from .preflight import doctor, load_task, validate_config
from .serving import EnvironmentError, InfrastructureError, ModelActionError, SGLangClient, redact, safe_value


class TraceHook:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.model_errors = []
        self.steps = 0

    def on_step(self, data):
        self.steps += 1
        error = data.predict_result.model_output_error
        if error:
            self.model_errors.append(error)
        append_jsonl(self.output_dir / "steps.jsonl", safe_value({
            "step_index": data.step_idx,
            "native_step": dataclasses.asdict(data.predict_result.step),
            "parsed_message": data.predict_result.lite_message,
            "model_output_error": error, "actions": data.actions,
            "reward": data.step_result.reward, "terminated": data.step_result.terminated,
            "truncated": data.step_result.truncated, "info": data.step_result.info,
            "timings": data.timings}))

    def on_complete(self, sample):
        if sample is None:
            write_json(self.output_dir / "trajectory-status.json", {"status": "PARTIAL",
                       "detail": "Sampling failed; preserved requests, observations and actions are partial evidence."})
            return
        native = sample.lite_sample.to_dict()
        images = []
        image_dir = self.output_dir / "native-images"
        image_dir.mkdir(exist_ok=True)
        for i, image in enumerate(native["images"]):
            name = f"native-images/{i:05d}.png"
            image.save(self.output_dir / name)
            images.append(name)
        native["images"] = images
        write_json(self.output_dir / "lite-sample.json", safe_value(native))
        write_json(self.output_dir / "trajectory-status.json", {
            "status": "completed", "episode_return": sample.episode_return,
            "terminated": sample.terminated, "truncated": sample.truncated,
            "image_encoding": "relative PNG paths in native LiteSample images order"})


class _RedactedLogHandler(logging.Handler):
    def __init__(self, path):
        super().__init__()
        self.file = Path(path).open("x", encoding="utf-8")
        self.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))

    def emit(self, record):
        if record.name.startswith(("desktop_env", "desktopenv", "lite", "g1")):
            self.file.write(redact(self.format(record)) + "\n")
            self.file.flush()

    def close(self):
        self.file.close()
        super().close()


def _import_bindings(config, task):
    for key in ("cua_lite_path", "osworld_path"):
        path = str(Path(config["upstream"][key]).resolve())
        if path not in sys.path:
            sys.path.insert(0, path)
    from lite.agents import make
    from lite.core.metadata import LiteCUAMetadata
    from lite.core.tools.extra_tools import LiteFinishToolSet
    from lite.core.tools.calls import runtime_rejected_reason
    from lite.core.tools.results import LiteToolResult
    from lite.gym.envs.osworld.main import to_pyautogui
    from lite.gym.types import LiteEnvObservation, LiteEnvStepResult
    from lite.gym.utils.feedback.ingress import prepare_env_tool_calls
    from desktop_env.desktop_env import DesktopEnv
    from transformers import AutoProcessor
    # Refuse an already-imported implementation from a different checkout.
    for module, key in (("lite", "cua_lite_path"), ("desktop_env", "osworld_path")):
        loaded = importlib.import_module(module)
        root = Path(config["upstream"][key]).resolve()
        if not Path(loaded.__file__).resolve().is_relative_to(root):
            raise InfrastructureError(f"{module} imported from a different checkout")
    metadata = LiteCUAMetadata(dims=("desktop", "use"),
        extra_tool_schemas=LiteFinishToolSet.get_tool_schemas(include=["terminate"]),
        others={"env_id": "osworld", "task_id": task["task_id"], "domain": task["application"]})
    return SimpleNamespace(make_agent=make, desktop_class=DesktopEnv, processor_class=AutoProcessor,
         metadata=metadata, observation=LiteEnvObservation, step_result=LiteEnvStepResult,
         tool_result=LiteToolResult, prepare=prepare_env_tool_calls,
         rejected_reason=runtime_rejected_reason, to_pyautogui=to_pyautogui)


async def _execute(task, task_config, config, output_dir, run_id, attempt_id, seed, bindings=None):
    execution_mode = "fixture" if bindings is not None else "real"
    started = time.monotonic()
    hook = TraceHook(output_dir)
    client = SGLangClient(config["server"], output_dir, seed)
    bridge = None
    status, reward, success, error_type = "infrastructure_error", None, None, None
    stage = "dependencies"
    try:
        bindings = bindings or _import_bindings(config, task)
        stage = "processor"
        processor = bindings.processor_class.from_pretrained(
            config["model"]["checkpoint_path"], local_files_only=True, trust_remote_code=False)
        stage = "server_identity"
        await client.verify_model(config["server"].get("served_checkpoint_path") or config["model"]["checkpoint_path"])
        stage = "environment_create"
        env_config = config["environment"]
        desktop = await asyncio.to_thread(bindings.desktop_class,
            provider_name="docker", path_to_vm=env_config.get("path_to_vm"),
            action_space="pyautogui", screen_size=(env_config["screen_width"], env_config["screen_height"]),
            headless=True, require_a11y_tree=False, require_terminal=False,
            recording_update="off", cache_dir=str(Path(output_dir) / "osworld-cache"))
        container = getattr(getattr(desktop, "provider", None), "container", None)
        write_json(Path(output_dir) / "environment-resource.json", {
            "provider": "docker", "container_id": getattr(container, "id", None),
            "docker_image": env_config["docker_image"], "vm_sha256": env_config.get("vm_sha256")})
        bridge = OfficialBridge(desktop, task_config, env_config, output_dir, bindings, seed)
        agent = bindings.make_agent(config["model"]["id"], env=bridge,
             processor=processor, generate_fn=client,
             enable_thinking=config["agent"]["enable_thinking"],
             protocol_kwargs={key: config["agent"][key] for key in ("history_n", "image_max", "fold_size")})
        stage = "rollout"
        await agent.sample(bridge, max_steps=env_config["max_steps"], hooks=[hook])
        if bridge.close_error:
            raise InfrastructureError("environment teardown failed; inspect teardown.json")
        if hook.model_errors:
            status, reward, success, error_type = "model_failure", bridge.reward, False, "malformed_action"
        elif bridge.reward is None:
            raise EnvironmentError("loop ended without an official evaluator result")
        else:
            status, reward, success = "completed", bridge.reward, bridge.reward >= 1.0
    except ModelActionError as exc:
        status, success, error_type = "model_failure", False, type(exc).__name__
        write_json(Path(output_dir) / "error.json", safe_value({"stage": stage, "error_type": error_type, "detail": str(exc)}))
    except Exception as exc:
        status = "environment_error" if isinstance(exc, EnvironmentError) or stage == "environment_create" else "infrastructure_error"
        error_type = type(exc).__name__
        write_json(Path(output_dir) / "error.json", safe_value({"stage": stage, "error_type": error_type, "detail": str(exc)}))
    finally:
        if bridge is not None and not bridge.closed:
            try:
                await bridge.close()
            except Exception:
                status, reward, success, error_type = "infrastructure_error", None, None, "teardown_failed"
    if bridge is not None and bridge.close_error:
        status, reward, success, error_type = "infrastructure_error", None, None, "teardown_failed"
    attempt = {"execution_mode": execution_mode, "run_id": run_id, "task_id": task["task_id"], "attempt_id": attempt_id,
        "seed": seed, "status": status, "reward": reward, "success": success,
        "steps": bridge.steps if bridge is not None else None,
        "input_tokens": client.input_tokens if client.turn else None,
        "output_tokens": client.output_tokens if client.turn else None,
        "wall_seconds": time.monotonic() - started,
        "trace_uri": str(Path(output_dir) / "trajectory-status.json") if (Path(output_dir) / "trajectory-status.json").exists() else str(Path(output_dir)),
        "error_type": error_type}
    validate_record("attempt", attempt)
    write_json(Path(output_dir) / "attempt.json", attempt)
    return attempt


def run_task(task_record, config, output_dir, run_id, attempt_id, seed):
    """Run one attempt; caller owns attempts.jsonl and retry policy.

    output_dir is the exact immutable per-attempt directory. No automatic
    retries, provisioning, SGLang launch, or model downloads occur here.
    """
    validate_config(config)
    for name, value in (("run_id", run_id), ("attempt_id", attempt_id)):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
            raise ContractError(f"invalid {name}")
    if type(seed) is not int or seed < 0:
        raise ContractError("seed must be a nonnegative integer")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "task.json", task_record)
    preflight = doctor(config, verify_weights=True)
    write_json(output_dir / "preflight.json", preflight)
    if preflight["status"] != "PASS":
        failures = [c["name"] for c in preflight["checks"] if not c["ok"]]
        raise ContractError("runtime prerequisites failed: " + ", ".join(failures))
    task_config = load_task(task_record, config)
    handler = _RedactedLogHandler(output_dir / "environment.log")
    logger = logging.getLogger()
    logger.addHandler(handler)
    try:
        return asyncio.run(_execute(task_record, task_config, config, output_dir, run_id, attempt_id, seed))
    finally:
        logger.removeHandler(handler)
        handler.close()
