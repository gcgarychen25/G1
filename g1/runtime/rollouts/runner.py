"""Live Harbor OSWorld rollout runner using native Qwen3.5 CUA-Lite protocol."""
from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any
import uuid

from g1.contracts import append_jsonl, write_json
from g1.runtime.bridge import GUI_ACTIONS
from g1.runtime.serving import (
    EnvironmentError,
    InfrastructureError,
    ModelActionError,
    SGLangClient,
    safe_value,
)
from .harbor_client import HarborPoolClient, HarborPoolError, HarborSessionHandle
from .records import EpisodeRecord, TurnRecord, extract_think_chars, save_episode_record


def import_cua_bindings(cua_lite_path: str | Path, task_id: str, application: str):
    """Import pinned CUA-Lite agent/tool bindings (no local OSWorld DesktopEnv required)."""
    root = Path(cua_lite_path).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from lite.agents import make
    from lite.core.metadata import LiteCUAMetadata
    from lite.core.tools.calls import runtime_rejected_reason
    from lite.core.tools.extra_tools import LiteFinishToolSet
    from lite.core.tools.results import LiteToolResult
    from lite.gym.envs.osworld.main import to_pyautogui
    from lite.gym.types import LiteEnvObservation, LiteEnvStepResult
    from lite.gym.utils.feedback.ingress import prepare_env_tool_calls

    loaded = importlib.import_module("lite")
    if not Path(loaded.__file__).resolve().is_relative_to(root):
        raise InfrastructureError("lite imported from a different checkout")

    metadata = LiteCUAMetadata(
        dims=("desktop", "use"),
        extra_tool_schemas=LiteFinishToolSet.get_tool_schemas(include=["terminate"]),
        others={"env_id": "osworld", "task_id": task_id, "domain": application},
    )
    return SimpleNamespace(
        make_agent=make,
        metadata=metadata,
        observation=LiteEnvObservation,
        step_result=LiteEnvStepResult,
        tool_result=LiteToolResult,
        prepare=prepare_env_tool_calls,
        rejected_reason=runtime_rejected_reason,
        to_pyautogui=to_pyautogui,
    )


class HarborBridge:
    """Structural LiteBaseEnv backed by a remote GCP HarborSessionHandle."""

    def __init__(
        self,
        pool_client: HarborPoolClient,
        application: str,
        task_id: str,
        output_dir: Path,
        bindings: Any,
        *,
        screen_width: int = 1920,
        screen_height: int = 1080,
        max_steps: int = 30,
        post_action_delay: float = 0.5,
        loop_detect_n: int = 5,
    ):
        self.pool_client = pool_client
        self.application = application
        self.task_id = task_id
        self.output_dir = Path(output_dir)
        self.bindings = bindings
        self.metadata = bindings.metadata
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.max_steps = max_steps
        self.post_action_delay = post_action_delay
        self.loop_detect_n = loop_detect_n

        self.session: HarborSessionHandle | None = None
        self.instruction = ""
        self.steps = 0
        self.reward: float | None = None
        self.verify_seconds = 0.0
        self.reset_seconds = 0.0
        self.wait_standby_seconds = 0.0
        self.loop_stopped = False
        self.closed = False
        self.recent_commands: list[tuple[str, ...]] = []
        self.recent_hashes: list[str] = []
        self.step_actions: list[list[str]] = []
        self.step_wall_seconds: list[float] = []
        self.step_rpc_seconds: list[float] = []

    def _save_png(self, raw: bytes, label: str) -> bytes:
        path = self.output_dir / "observations" / f"{label}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return raw

    async def reset(self):
        try:
            self.session = await self.pool_client.create_session(self.application, self.task_id)
        except HarborPoolError as exc:
            raise EnvironmentError(f"Harbor reset failed: {exc}") from exc
        self.instruction = self.session.instruction
        self.reset_seconds = self.session.reset_seconds
        self.wait_standby_seconds = self.session.wait_standby_seconds
        self.recent_hashes.append(self.session.initial_screenshot_sha256)
        raw = self._save_png(self.session.initial_screenshot_bytes, "reset")
        write_json(
            self.output_dir / "reset.json",
            {
                "status": "completed",
                "session_id": self.session.session_id,
                "container_id": self.session.container_id,
                "wait_standby_seconds": self.wait_standby_seconds,
                "reset_seconds": self.reset_seconds,
                "instruction": self.instruction,
            },
        )
        return self.bindings.observation(image=raw, text=self.instruction)

    def _is_looping(self) -> bool:
        n = self.loop_detect_n
        if n <= 1:
            return False
        if len(self.recent_commands) >= n and len(set(self.recent_commands[-n:])) == 1:
            return True
        if len(self.recent_hashes) >= n + 1 and len(set(self.recent_hashes[-(n + 1):])) == 1:
            return True
        return False

    async def _verify_and_close(self) -> float:
        assert self.session is not None
        t0 = time.monotonic()
        try:
            ver = await self.session.verify_and_close()
        except HarborPoolError as exc:
            raise EnvironmentError(f"Harbor verify failed: {exc}") from exc
        self.closed = True
        self.verify_seconds = float(ver.get("verify_seconds", time.monotonic() - t0))
        self.reward = float(ver["reward"])
        write_json(self.output_dir / "evaluation.json", safe_value(ver))
        return self.reward

    async def step(self, calls):
        assert self.session is not None
        t0 = time.monotonic()
        index = self.steps
        self.steps += 1
        append_jsonl(self.output_dir / "actions.jsonl", safe_value({"step": index, "tool_calls": calls}))
        try:
            actions, errors = self.bindings.prepare(calls, self.metadata, validate_top_level_action=True)
        except (ValueError, TypeError, KeyError) as exc:
            raise ModelActionError("malformed canonical action") from exc
        if errors or not actions:
            raise ModelActionError("model action failed the CUA-Lite schema")

        commands: list[str] = []
        call_ids: list[str] = []
        terminated = False
        for action, call_id in actions:
            if self.bindings.rejected_reason(action):
                raise ModelActionError("action rejected by CUA-Lite action-space validation")
            name, arguments = action["name"], action["arguments"]
            if name in {"terminate", "response", "report_infeasible"}:
                failed = name == "report_infeasible" or (name == "terminate" and arguments.get("status") == "failure")
                commands.append("FAIL" if failed else "DONE")
                call_ids.append(call_id)
                terminated = True
                break
            elif name in GUI_ACTIONS:
                try:
                    cmd = self.bindings.to_pyautogui(name, arguments, self.screen_width, self.screen_height)
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    raise ModelActionError(f"invalid {name} arguments") from exc
                commands.append(cmd if cmd is not None else "WAIT")
                call_ids.append(call_id)
            else:
                raise ModelActionError(f"unsupported canonical action: {name}")

        rpc_started = time.monotonic()
        try:
            res = await self.session.step(commands, pause=self.post_action_delay)
        except HarborPoolError as exc:
            raise EnvironmentError(f"Harbor step failed: {exc}") from exc
        self.step_rpc_seconds.append(time.monotonic() - rpc_started)

        raw = self._save_png(res["screenshot_bytes_raw"], f"{index:04d}")
        self.recent_commands.append(tuple(commands))
        self.recent_hashes.append(res["screenshot_sha256"])
        self.step_actions.append(commands)
        self.step_wall_seconds.append(round(time.monotonic() - t0, 3))

        terminated = terminated or bool(res.get("terminated", False))
        self.loop_stopped = (not terminated) and self._is_looping()
        truncated = (self.steps >= self.max_steps or self.loop_stopped) and not terminated

        reward = await self._verify_and_close() if (terminated or truncated) else None
        results: dict[str, list[bytes]] = {}
        for cid in call_ids:
            results.setdefault(cid, []).append(raw)
        return self.bindings.step_result(
            results=[self.bindings.tool_result(tool_call_id=cid, images=imgs) for cid, imgs in results.items()],
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={"executed_actions": commands, "loop_stopped": self.loop_stopped},
        )

    async def close(self):
        if self.closed:
            return
        self.closed = True
        if self.session is not None:
            await self.session.abort()


class _OPDTraceHook:
    def __init__(self) -> None:
        self.model_errors: dict[int, str] = {}

    def on_step(self, data) -> None:
        err = data.predict_result.model_output_error
        if err:
            self.model_errors[data.step_idx + 1] = str(err)

    def on_complete(self, _sample) -> None:
        return None


class HarborRolloutRunner:
    """Executes live episodes on GCP Harbor pool + SGLang and seals immutable EpisodeRecords."""

    def __init__(
        self,
        pool_client: HarborPoolClient,
        processor: Any,
        cua_lite_path: str | Path,
        server_base_config: dict[str, Any],
        agent_config: dict[str, Any],
        env_config: dict[str, Any],
        bindings_factory=None,
    ):
        self.pool_client = pool_client
        self.processor = processor
        self.cua_lite_path = Path(cua_lite_path)
        self.server_base_config = dict(server_base_config)
        self.agent_config = dict(agent_config)
        self.env_config = dict(env_config)
        self._bindings_factory = bindings_factory or (
            lambda tid, app: import_cua_bindings(self.cua_lite_path, tid, app)
        )

    async def run_episode(
        self,
        *,
        run_id: str,
        application: str,
        task_id: str,
        split: str,
        seed: int,
        policy_version: int,
        lora_path: str | None,
        output_dir: str | Path,
        sampling_overrides: dict[str, Any] | None = None,
        return_logprob: bool = True,
    ) -> EpisodeRecord:
        ep_dir = Path(output_dir)
        ep_dir.mkdir(parents=True, exist_ok=True)
        ep_id = f"{application}__{task_id}__v{policy_version}__s{seed}__{uuid.uuid4().hex[:6]}"
        t0 = time.monotonic()

        srv_cfg = dict(self.server_base_config)
        if sampling_overrides:
            srv_cfg.update(sampling_overrides)
        srv_cfg["return_logprob"] = return_logprob
        if lora_path is not None:
            srv_cfg["lora_path"] = lora_path
        else:
            srv_cfg.pop("lora_path", None)

        client = SGLangClient(srv_cfg, ep_dir, seed)
        hook = _OPDTraceHook()
        bridge: HarborBridge | None = None
        status = "infrastructure_error"
        error_type = None
        error_detail = None
        try:
            bindings = self._bindings_factory(task_id, application)
            bridge = HarborBridge(
                self.pool_client,
                application,
                task_id,
                ep_dir,
                bindings,
                screen_width=int(self.env_config.get("screen_width", 1920)),
                screen_height=int(self.env_config.get("screen_height", 1080)),
                max_steps=int(self.env_config.get("max_steps", 30)),
                post_action_delay=float(self.env_config.get("post_action_delay", 0.5)),
                loop_detect_n=int(self.env_config.get("loop_detect_n", 5)),
            )
            agent = bindings.make_agent(
                self.agent_config.get("model_id", "Qwen/Qwen3.5-4B"),
                env=bridge,
                processor=self.processor,
                generate_fn=client,
                enable_thinking=bool(self.agent_config.get("enable_thinking", True)),
                protocol_kwargs={
                    "history_n": int(self.agent_config.get("history_n", 30)),
                    "image_max": int(self.agent_config.get("image_max", 1)),
                    "fold_size": int(self.agent_config.get("fold_size", 1)),
                },
            )
            await agent.sample(bridge, max_steps=bridge.max_steps, hooks=[hook])
            if hook.model_errors:
                status = "model_failure"
                error_type = "malformed_action"
            elif bridge.loop_stopped:
                status = "loop_stopped"
            elif bridge.reward is None:
                # Ensure verifier runs if agent terminated early without hitting bridge.step verify.
                await bridge._verify_and_close()
                status = "completed"
            else:
                status = "completed"
        except ModelActionError as exc:
            status = "model_failure"
            error_type = type(exc).__name__
            error_detail = str(exc)
            if bridge is not None and not bridge.closed and bridge.session is not None:
                try:
                    await bridge._verify_and_close()
                except Exception:
                    await bridge.close()
        except EnvironmentError as exc:
            status = "environment_error"
            error_type = type(exc).__name__
            error_detail = str(exc)
        except Exception as exc:
            status = "infrastructure_error"
            error_type = type(exc).__name__
            error_detail = str(exc)
        finally:
            if bridge is not None and not bridge.closed:
                await bridge.close()

        turns: list[TurnRecord] = []
        for idx, rec in enumerate(client.turn_records):
            t_idx = rec["turn_index"]
            turns.append(
                TurnRecord(
                    turn_index=t_idx,
                    prompt_text=rec["prompt_text"],
                    image_paths=rec["image_paths"],
                    response_text=rec["response_text"],
                    output_ids=rec["output_ids"],
                    behavior_logprobs=rec["behavior_logprobs"],
                    finish_reason=rec["finish_reason"],
                    think_chars=extract_think_chars(rec["response_text"]),
                    parsed_actions=bridge.step_actions[idx] if (bridge and idx < len(bridge.step_actions)) else [],
                    model_output_error=hook.model_errors.get(t_idx),
                    prompt_tokens=rec.get("prompt_tokens"),
                    completion_tokens=rec.get("completion_tokens"),
                    gen_wall_seconds=rec.get("gen_wall_seconds", 0.0),
                    step_wall_seconds=bridge.step_wall_seconds[idx] if (bridge and idx < len(bridge.step_wall_seconds)) else 0.0,
                    step_rpc_seconds=bridge.step_rpc_seconds[idx] if (bridge and idx < len(bridge.step_rpc_seconds)) else None,
                )
            )

        reward = bridge.reward if bridge is not None else None
        success = (reward >= 1.0) if (reward is not None and status in {"completed", "loop_stopped"}) else (False if status == "model_failure" else None)

        episode = EpisodeRecord(
            episode_id=ep_id,
            run_id=run_id,
            task_id=task_id,
            application=application,
            split=split,
            seed=seed,
            policy_version=policy_version,
            lora_path=lora_path,
            status=status,
            reward=reward,
            success=success,
            instruction=bridge.instruction if bridge is not None else "",
            turns=turns,
            reset_seconds=bridge.reset_seconds if bridge is not None else 0.0,
            wait_standby_seconds=bridge.wait_standby_seconds if bridge is not None else 0.0,
            verify_seconds=bridge.verify_seconds if bridge is not None else 0.0,
            wall_seconds=round(time.monotonic() - t0, 3),
            error_type=error_type,
            error_detail=error_detail,
            episode_dir=str(ep_dir),
            loop_stopped=bridge.loop_stopped if bridge is not None else False,
        )
        save_episode_record(episode, ep_dir / "episode.json")
        return episode
