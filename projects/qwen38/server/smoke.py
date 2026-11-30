"""Smoke test for the Qwen3.8 server: image, text, thinking and a tool call.

Usage: smoke.py OUT_DIR [BASE_URL]. Writes one JSON file per case into OUT_DIR.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

MODEL = "Qwen3.8-Flash-Next"
QUESTION = "What is 17 * 23 + 19? Reply with the number only."
COMMON: dict[str, Any] = {
    "model": MODEL,
    "max_tokens": 4096,
    "temperature": 0.6,
    "top_p": 0.95,
}
Message = dict[str, Any]


def post(url: str, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """POST one chat completion; return the response and its wall time."""
    start = time.time()
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=180) as reply:
        response: dict[str, Any] = json.load(reply)
    return response, time.time() - start


def answer(message: Message) -> str:
    """The final answer; non-thinking replies must land in content."""
    return str(message.get("content") or "")


def reasoning(message: Message) -> str:
    """The reasoning text, under either field name."""
    return str(message.get("reasoning") or message.get("reasoning_content") or "")


def run(
    url: str,
    out: Path,
    name: str,
    body: dict[str, Any],
    check: Callable[[Message], bool],
) -> bool:
    """Send one case, save request and response, print a one-line verdict."""
    response, seconds = post(url, body)
    message: Message = response["choices"][0]["message"]
    passed = check(message)
    record = {"request": body, "response": response, "seconds": seconds}
    (out / f"{name}.json").write_text(
        json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    tokens = response.get("usage", {}).get("completion_tokens")
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {seconds:.1f}s, tokens={tokens}")
    print("  content:", answer(message)[:300].replace("\n", " "))
    print("  reasoning chars:", len(reasoning(message)))
    if message.get("tool_calls"):
        print("  tool_calls:", json.dumps(message["tool_calls"])[:300])
    return passed


def image_url(out: Path) -> str:
    """Three red squares and one blue circle on white, as a data URL."""
    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    for x in (40, 170, 300):
        draw.rectangle((x, 60, x + 100, 160), fill="red")
    draw.ellipse((160, 260, 290, 390), fill="blue")
    image.save(out / "test-image.png")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def image_ok(message: Message) -> bool:
    """Both counts appear in the answer."""
    text = answer(message).replace(" ", "")
    return "red=3" in text and "blue=1" in text


def tool_ok(message: Message) -> bool:
    """One add_integers call with a=17, b=19."""
    calls = message.get("tool_calls") or []
    if not calls:
        return False
    function = calls[0]["function"]
    arguments = json.loads(function["arguments"])
    return bool(function["name"] == "add_integers" and arguments == {"a": 17, "b": 19})


def main() -> int:
    """Run every case; exit 0 only when all pass."""
    out = Path(sys.argv[1])
    base = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
    url = base.rstrip("/") + "/v1/chat/completions"
    out.mkdir(parents=True, exist_ok=True)
    tool = {
        "type": "function",
        "function": {
            "name": "add_integers",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        },
    }
    image_prompt = (
        "How many red squares and how many blue circles are in this image? "
        "Answer as: red=N, blue=M."
    )
    image_content = [
        {"type": "image_url", "image_url": {"url": image_url(out)}},
        {"type": "text", "text": image_prompt},
    ]
    cases: list[tuple[str, dict[str, Any], Callable[[Message], bool]]] = [
        ("image", {"messages": [{"role": "user", "content": image_content}]}, image_ok),
        (
            "text",
            {"messages": [{"role": "user", "content": QUESTION}]},
            lambda m: "410" in answer(m) and not reasoning(m),
        ),
        (
            "thinking",
            {
                "chat_template_kwargs": {"enable_thinking": True},
                "messages": [{"role": "user", "content": QUESTION}],
            },
            lambda m: "410" in answer(m) and bool(reasoning(m)),
        ),
        (
            "tool_call",
            {
                "tools": [tool],
                "tool_choice": "auto",
                "messages": [
                    {"role": "user", "content": "Use add_integers to add 17 and 19."}
                ],
            },
            tool_ok,
        ),
    ]
    results = [run(url, out, name, {**COMMON, **body}, ok) for name, body, ok in cases]
    print("ALL PASS" if all(results) else "SOME FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
