#!/usr/bin/env python3
"""Export complete selected trajectories as size-capped Fireworks step JSONL."""
import argparse
import base64
from collections import Counter, defaultdict
import json
from pathlib import Path

import fsspec
from pyarrow.parquet import ParquetFile


def render_action(action):
    if action.get("action") != "click":
        return action
    button = action.get("button", "left")
    clicks = action.get("clicks", 1)
    if set(action) - {"action", "button", "clicks", "coordinate"}:
        raise ValueError("unsupported click arguments")
    if button == "left" and clicks in (1, 2, 3):
        name = {1: "left_click", 2: "double_click", 3: "triple_click"}[clicks]
    elif button in ("right", "middle") and clicks == 1:
        name = f"{button}_click"
    else:
        raise ValueError("unsupported mouse button or click count")
    result = {"action": name}
    if action.get("coordinate") is not None:
        result["coordinate"] = action["coordinate"]
    return result


def export_steps(raw, tool):
    messages = json.loads(raw["messages"])
    history = []
    instruction = ""
    image_index = None
    tool_name = tool["function"]["name"]
    properties = tool["function"]["parameters"]["properties"]
    steps = []
    for message in messages:
        role = message["role"]
        parts = message.get("content") or []
        if not isinstance(parts, list):
            raise ValueError("unexpected content")
        if role in ("user", "tool"):
            for part in parts:
                if part["type"] == "image":
                    image_index = part["index"]
                elif role == "user" and part["type"] == "text":
                    instruction = part["text"]
            continue
        if role != "assistant":
            continue
        if image_index is None or not instruction:
            raise ValueError("missing screenshot or instruction")
        image = raw["images"][image_index]["bytes"]
        if image.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "png"
        elif image.startswith(b"\xff\xd8"):
            mime = "jpeg"
        else:
            raise ValueError("unsupported screenshot format")
        text = "\n".join(p["text"] for p in parts if p["type"] in ("text", "action_description"))
        calls = []
        actions = []
        for call in message.get("tool_calls", []):
            fn = call["function"]
            if fn["name"] != "computer":
                raise ValueError("unsupported source tool")
            args = fn["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            for source_action in args["actions"]:
                action = render_action(source_action)
                if (set(action) - properties.keys()
                    or action.get("action") not in properties["action"]["enum"]):
                    raise ValueError(f"unsupported action: {action.get('action')}")
                actions.append(action)
                calls.append({"id": f"call_{len(calls)+1}", "type": "function",
                              "function": {"name": tool_name, "arguments": json.dumps(action)}})
        if not text and not calls:
            raise ValueError("empty assistant target")
        target = {"role": "assistant"}
        if text:
            target["content"] = text
        if calls:
            target["tool_calls"] = calls
        if message.get("reasoning_content"):
            target["reasoning_content"] = message["reasoning_content"]
        previous = json.dumps(history, ensure_ascii=False) if history else "None"
        uri = f"data:image/{mime};base64," + base64.b64encode(image).decode("ascii")
        steps.append({"tools": [tool], "messages": [
            {"role": "system", "content": "You are a desktop computer-use agent. Use the tool to perform the next step. Coordinates are normalized to the 1000×1000 grid. Report completion only when the task is done."},
            {"role": "user", "content": [
                {"type": "text", "text": f"Task: {instruction}\n\nPrevious actions: {previous}\n\nUse the screenshot to choose the next action or report completion."},
                {"type": "image_url", "image_url": {"url": uri}}]},
            target,
        ]})
        history.extend(actions)
    if not steps:
        raise ValueError("no assistant steps")
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=Path("artifacts/scalecua-return-audit-5000/selection.json"))
    parser.add_argument("--max-bytes", type=int, default=950_000_000)
    parser.add_argument("--max-traces", type=int, default=1000)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    catalog = json.loads(Path("configs/data/scalecua-source.json").read_text())
    assert (selection["dataset_id"], selection["source_revision"]) == (catalog["dataset_id"], catalog["source_revision"])
    sizes = {s["path"]: s["size"] for s in catalog["shards"]}
    with Path("artifacts/fireworks-muse/muse-cua-upload-smoke.jsonl").open() as sample:
        tool, = json.loads(next(sample))["tools"]
    # Keep the selection's first-seen shard order and read each shard at most once.
    groups = defaultdict(dict)
    for entry in selection["candidates"][:args.max_traces]:
        groups[entry["shard"]][entry["row"]] = entry
    fs = fsspec.filesystem("https")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".jsonl.partial")
    kept, rejected = [], Counter()
    bytes_written = examples = 0
    with pending.open("xb") as output:
        for shard, indices in groups.items():
            url = f"https://huggingface.co/datasets/{catalog['dataset_id']}/resolve/{catalog['source_revision']}/{shard}"
            with fs.open(url, "rb", size=sizes[shard], block_size=512 * 1024) as handle:
                file = ParquetFile(handle)
                offset = 0
                for group in range(file.num_row_groups):
                    end = offset + file.metadata.row_group(group).num_rows
                    wanted = [i for i in indices if offset <= i < end]
                    if wanted:
                        table = file.read_row_group(group, columns=["metadata", "messages", "images"], use_threads=False)
                        for index in wanted:
                            raw, = table.slice(index-offset, 1).to_pylist()
                            entry = indices[index]
                            meta = json.loads(raw["metadata"])["others"]
                            if meta["task_id"] != entry["task_id"] or meta["episode_return"] != 1 or meta.get("exclude_reason"):
                                raise ValueError("selection does not match source row")
                            try:
                                steps = export_steps(raw, tool)
                            except (KeyError, TypeError, ValueError) as error:
                                rejected[str(error)] += 1
                                continue
                            payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in steps).encode()
                            if bytes_written + len(payload) > args.max_bytes:
                                rejected["size_cap"] += 1
                                continue
                            output.write(payload)
                            bytes_written += len(payload)
                            examples += len(steps)
                            kept.append({**entry, "examples": len(steps)})
                    offset = end
                    if bytes_written >= args.max_bytes * .995:
                        break
            if len(kept) and len(kept) % 25 == 0:
                print(f"{len(kept)} trajectories, {examples} examples, {bytes_written} bytes", flush=True)
            if bytes_written >= args.max_bytes * .995:
                break
    if examples < 3:
        raise ValueError("fewer than 3 valid examples")
    manifest = {"source_revision": catalog["source_revision"], "examples": examples,
                "trajectories": len(kept), "bytes": bytes_written, "rejected": dict(rejected),
                "heldout_overlap_checked": False, "selected": kept}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pending.rename(args.output)
    print({k: v for k, v in manifest.items() if k != "selected"})


if __name__ == "__main__":
    main()
