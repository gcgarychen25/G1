"""Fireworks chat transport for the Muse screenshot/action training format."""

import base64
import json
import urllib.error
import urllib.request


def request_payload(model, instruction, screenshot, history, template):
    mime = "png" if screenshot.startswith(b"\x89PNG\r\n\x1a\n") else "jpeg"
    image = base64.b64encode(screenshot).decode("ascii")
    previous = json.dumps(history, ensure_ascii=False) if history else "None"
    return {
        "model": model,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 2048,
        "tools": template["tools"],
        "messages": [
            template["messages"][0],
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": (
                        f"Task: {instruction}\n\nPrevious actions: {previous}\n\n"
                        "Use the screenshot to choose the next action or report completion."
                    )},
                    {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{image}"}},
                ],
            },
        ],
    }


def infer(payload, api_key):
    request = urllib.request.Request(
        "https://api.fireworks.ai/inference/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read(8192).decode(errors="replace").lower()
        fields = ("reasoning_effort", "max_tokens", "image_url", "tool_calls", "deployment", "model")
        related = ", ".join(field for field in fields if field in body)
        detail = f" (response mentions {related})" if related else ""
        raise RuntimeError(f"Fireworks inference returned HTTP {exc.code}{detail}") from None


def parse_actions(response, tool):
    message = response["choices"][0]["message"]
    function = tool["function"]
    properties = function["parameters"]["properties"]
    actions = []
    for call in message.get("tool_calls") or []:
        target = call["function"]
        if target["name"] != function["name"]:
            raise ValueError("Unknown Muse tool")
        action = json.loads(target["arguments"])
        if (
            not isinstance(action, dict)
            or set(action) - properties.keys()
            or action.get("action") not in properties["action"]["enum"]
        ):
            raise ValueError("Invalid Muse action")
        point = action.get("coordinate")
        if point is not None and (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(value) is not int or not 0 <= value <= 1000 for value in point)
        ):
            raise ValueError("Muse coordinates must be integers in [0, 1000]")
        actions.append(action)
    return actions
