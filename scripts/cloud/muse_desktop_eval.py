#!/usr/bin/env python3
"""Run one Muse endpoint against a frozen Lite.OSWorld task CSV."""

import argparse
import asyncio
import csv
import json
import os
import runpy
from pathlib import Path

from lite.gym import make
from lite.core.tools.extra_tools import LiteFinishToolSet
from lite.core.tools.action_space.base import LiteDesktopActionSet
from lite.agents.core.action_space.utils.geometry import PIXELS_PER_CLICK


def desktop_call(action):
    name = action["action"]
    point = action.get("coordinate")
    click = {
        "left_click": ("left", 1), "double_click": ("left", 2),
        "triple_click": ("left", 3), "right_click": ("right", 1),
        "middle_click": ("middle", 1),
    }
    if name in click:
        button, count = click[name]
        return LiteDesktopActionSet.click(point, button, count)
    if name == "left_click_drag":
        if point is None:
            raise ValueError("Drag requires a destination")
        return LiteDesktopActionSet.drag(point)
    if name == "mouse_move":
        return LiteDesktopActionSet.mouse_move(action["coordinate"])
    if name == "key":
        return LiteDesktopActionSet.key(action["keys"])
    if name == "type":
        return LiteDesktopActionSet.type(action["text"])
    if name == "wait":
        return LiteDesktopActionSet.wait(action.get("time", 1))
    if name in {"scroll", "hscroll"}:
        pixels = action["pixels"]
        positive, negative = ("up", "down") if name == "scroll" else ("right", "left")
        return LiteDesktopActionSet.scroll(
            positive if pixels > 0 else negative,
            max(1, round(abs(pixels) / PIXELS_PER_CLICK)),
            point,
        )
    raise ValueError(f"Unsupported desktop action: {name}")


async def episode(task, args, transport, template):
    task_id = task["task_id"]
    folder = args.output / task_id
    folder.mkdir()
    env = None
    record = {"task_id": task_id, "valid": False, "return": None}
    try:
        env = make(f"lite.osworld@{task_id}", max_steps=30, loop_detect=5)
        observation = await env.reset()
        image = observation.image
        history = []
        for step in range(1, 31):
            if not image:
                raise ValueError("Desktop returned no screenshot")
            (folder / f"{step:02d}.png").write_bytes(image)
            payload = transport["request_payload"](
                args.model, observation.text, image, history, template
            )
            response = await asyncio.to_thread(
                transport["infer"], payload, os.environ["FIREWORKS_API_KEY"]
            )
            (folder / f"{step:02d}.response.json").write_text(json.dumps(response))
            actions = transport["parse_actions"](response, template["tools"][0])
            # An empty or length-capped reply ends the agent episode. The
            # official evaluator still scores the desktop it left behind.
            if not actions:
                record["finish_reason"] = response["choices"][0].get("finish_reason")
            calls = [desktop_call(action) for action in actions]
            if not calls:
                calls = [LiteFinishToolSet.terminate("success")]
            result = await env.step(calls)
            (folder / f"{step:02d}.step.json").write_text(json.dumps({
                "actions": actions, "reward": result.reward, "terminated": result.terminated,
                "truncated": result.truncated,
                "feedback": [{"text": item.text, "error": item.error} for item in result.results],
            }))
            history.extend(actions)
            if result.terminated or result.truncated:
                break
            image = next(
                (frame for item in reversed(result.results) for frame in reversed(item.images)),
                None,
            )
        if not (result.terminated or result.truncated):
            result = await env.step([LiteFinishToolSet.terminate("success")])
            (folder / "final-verifier.json").write_text(json.dumps({"reward": result.reward}))
        if result.reward is None:
            raise ValueError("No verifier reward")
        record.update(valid=True, steps=step, **{"return": result.reward})
    except Exception as exc:
        import traceback
        (folder / "error.log").write_text(traceback.format_exc())
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else ""
    finally:
        try:
            if env is not None:
                await env.close()
        finally:
            (folder / "result.json").write_text(json.dumps(record, indent=2))
    return record


async def main(args):
    transport = runpy.run_path(str(args.transport))
    with args.template.open() as stream:
        template = json.loads(next(stream))
    with args.tasks.open() as stream:
        tasks = list(csv.DictReader(stream))
    if len(tasks) != 10 or len({task["task_id"] for task in tasks}) != 10:
        raise ValueError("Expected the ten unique archived task IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    slots = asyncio.Semaphore(args.concurrency)

    async def worker(task):
        async with slots:
            result = await episode(task, args, transport, template)
            print(json.dumps(result), flush=True)
            return result

    results = await asyncio.gather(*(worker(task) for task in tasks))
    (args.output / "per-task.json").write_text(json.dumps(results, indent=2))
    return all(row["valid"] for row in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tasks", "template", "transport", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 3), default=2)
    raise SystemExit(0 if asyncio.run(main(parser.parse_args())) else 1)
