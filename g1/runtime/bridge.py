"""CUA-Lite agent environment boundary over official OSWorld DesktopEnv.

Only tool translation is adapted. Task reset, VM actions, and evaluation are
executed by the pinned official DesktopEnv implementation.
"""
from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

from g1.contracts import append_jsonl, write_json
from .serving import EnvironmentError, ModelActionError, safe_value

GUI_ACTIONS = frozenset({"click", "mouse_move", "mouse_down", "mouse_up", "drag", "scroll",
                        "type", "key", "key_down", "key_up", "hold_key", "wait",
                        "screenshot", "cursor_position"})


class OfficialBridge:
    """Structural LiteBaseEnv implementation; bindings are upstream types/functions."""
    def __init__(self, desktop, task_config, config, output_dir, bindings, seed):
        self.desktop, self.task_config, self.config = desktop, task_config, config
        self.output_dir, self.bindings, self.seed = Path(output_dir), bindings, seed
        self.metadata = bindings.metadata
        self.steps = 0
        self.reward = None
        self.closed = False
        self.close_error = None
        self.last_observation = None

    def _save_observation(self, observation, label):
        screenshot = observation.get("screenshot")
        if not isinstance(screenshot, bytes) or not screenshot:
            raise EnvironmentError("OSWorld returned no screenshot")
        path = self.output_dir / "observations" / f"{label}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(screenshot)
        return screenshot

    async def reset(self):
        started = time.monotonic()
        try:
            observation = await asyncio.to_thread(self.desktop.reset, task_config=self.task_config, seed=self.seed)
            screenshot = self._save_observation(observation, "reset")
            instruction = observation.get("instruction")
            if not isinstance(instruction, str) or not instruction:
                raise EnvironmentError("OSWorld reset returned no task instruction")
            self.last_observation = observation
            write_json(self.output_dir / "reset.json", {"status": "completed", "wall_seconds": time.monotonic() - started,
                       "instruction": instruction, "screenshot": "observations/reset.png"})
            return self.bindings.observation(image=screenshot, text=instruction)
        except Exception as exc:
            write_json(self.output_dir / "reset.json", safe_value({"status": "environment_error",
                       "wall_seconds": time.monotonic() - started, "error_type": type(exc).__name__, "detail": str(exc)}))
            raise EnvironmentError("official OSWorld reset failed") from exc

    async def _evaluate(self):
        started = time.monotonic()
        try:
            reward = await asyncio.to_thread(self.desktop.evaluate)
            if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError("official evaluator returned a non-finite or out-of-range reward")
            self.reward = float(reward)
            write_json(self.output_dir / "evaluation.json", {"reward": self.reward,
                       "wall_seconds": time.monotonic() - started, "evaluator": "official DesktopEnv.evaluate"})
            return self.reward
        except Exception as exc:
            write_json(self.output_dir / "evaluation.json", safe_value({"reward": None,
                       "wall_seconds": time.monotonic() - started, "error_type": type(exc).__name__, "detail": str(exc)}))
            raise EnvironmentError("official OSWorld evaluator failed") from exc

    async def step(self, calls):
        index = self.steps
        self.steps += 1
        append_jsonl(self.output_dir / "actions.jsonl", safe_value({"step": index, "tool_calls": calls}))
        try:
            actions, errors = self.bindings.prepare(calls, self.metadata, validate_top_level_action=True)
        except (ValueError, TypeError, KeyError) as exc:
            raise ModelActionError("malformed canonical action") from exc
        if errors or not actions:
            raise ModelActionError("model action failed the CUA-Lite schema")
        results = {}
        executed = []
        terminated = False
        for action, call_id in actions:
            if self.bindings.rejected_reason(action):
                raise ModelActionError("action rejected by CUA-Lite action-space validation")
            name, arguments = action["name"], action["arguments"]
            if name in {"terminate", "response", "report_infeasible"}:
                failed = name == "report_infeasible" or (name == "terminate" and arguments.get("status") == "failure")
                command = "FAIL" if failed else "DONE"
                terminated = True
            elif name in GUI_ACTIONS:
                try:
                    command = self.bindings.to_pyautogui(name, arguments,
                              self.config["screen_width"], self.config["screen_height"])
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    raise ModelActionError(f"invalid {name} arguments") from exc
            else:
                raise ModelActionError(f"unsupported canonical action: {name}")
            try:
                if command is None:
                    # Observation-only actions use the official observation method.
                    observation = await asyncio.to_thread(self.desktop._get_obs)
                    done = False
                else:
                    observation, _, done, _ = await asyncio.to_thread(
                        self.desktop.step, command, pause=self.config["post_action_delay"])
                screenshot = self._save_observation(observation, f"{index:04d}-{len(executed):03d}")
            except Exception as exc:
                raise EnvironmentError("official OSWorld step failed") from exc
            self.last_observation = observation
            executed.append({"call": command or name})
            results.setdefault(call_id, []).append(screenshot)
            terminated = terminated or done
            if terminated:
                break
        truncated = self.steps >= self.config["max_steps"] and not terminated
        reward = await self._evaluate() if terminated or truncated else None
        return self.bindings.step_result(
            results=[self.bindings.tool_result(tool_call_id=call_id, images=images)
                     for call_id, images in results.items()],
            reward=reward, terminated=terminated, truncated=truncated,
            info={"executed_actions": executed})

    async def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            await asyncio.to_thread(self.desktop.close)
            write_json(self.output_dir / "teardown.json", {"status": "completed"})
        except Exception as exc:
            self.close_error = type(exc).__name__
            write_json(self.output_dir / "teardown.json", safe_value({"status": "infrastructure_error",
                       "error_type": type(exc).__name__, "detail": str(exc)}))
            raise
