"""Measure natural chat completions, including structured reasoning stream timing.

Shared by every model: the model name comes from the server's /v1/models, and the
GPU sampler is whichever of mx-smi (MetaX) or ppu-smi (PPU) is installed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

BASE = os.environ.get("SERVING_BASE_URL", "http://127.0.0.1:8000")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DEVICE_QUERIES = (
    ["mx-smi"],
    [
        "ppu-smi",
        "--query-ppu=index,memory.used,memory.total,utilization.ppu,"
        "utilization.core,utilization.memory,power.draw,temperature.ppu",
        "--format=csv,noheader,nounits",
    ],
)


def fetch(path: str, payload: dict[str, Any] | None = None) -> str:
    """Call the loopback API without using a proxy."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    with HTTP.open(request, timeout=120) as response:
        return str(response.read().decode())


@functools.cache
def served_model() -> str:
    """The name of the one model the server reports."""
    return str(json.loads(fetch("/v1/models"))["data"][0]["id"])


def metrics() -> str:
    """Preserve a clear record when the server has metrics disabled."""
    try:
        return fetch("/metrics")
    except urllib.error.HTTPError as error:
        return f"# metrics unavailable: HTTP {error.code}\n"


def stream_text(event: dict[str, Any]) -> tuple[str, str]:
    """Recognize reasoning, final content, and empty usage chunks separately."""
    choices = event.get("choices", [])
    delta = choices[0].get("delta", {}) if choices else {}
    return str(delta.get("reasoning") or delta.get("reasoning_content") or ""), str(
        delta.get("content") or ""
    )


@dataclass(frozen=True)
class Sampling:
    """How one case samples and caps every request it sends."""

    effort: str
    max_output: int | None = None
    temperature: float = 1.0


@dataclass
class Capture:
    """Accumulate structured stream content and observable text arrival times."""

    events: list[float] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    content: list[str] = field(default_factory=list)
    first_answer: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    finish: str = ""
    done: bool = False

    def consume(self, event: dict[str, Any], elapsed: float) -> None:
        """Ignore role-only chunks when timing the first generated text."""
        thought, answer = stream_text(event)
        if thought or answer:
            self.events.append(elapsed)
        if thought:
            self.reasoning.append(thought)
        if answer:
            self.content.append(answer)
            if self.first_answer is None:
                self.first_answer = elapsed
        choices = event.get("choices", [])
        if choices and choices[0].get("finish_reason"):
            self.finish = choices[0]["finish_reason"]
        if event.get("usage"):
            self.usage = event["usage"]


def request_body(
    prompt: str,
    effort: str,
    max_output_tokens: int | None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Chat request; temperature 0 is greedy; without a cap both limits are null."""
    body: dict[str, Any] = {
        "model": served_model(),
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_output_tokens,
    }
    if max_output_tokens is None:
        body["max_completion_tokens"] = None
    body.update(
        temperature=temperature,
        top_p=1.0,
        seed=42,
        chat_template_kwargs={"thinking": True, "reasoning_effort": effort},
    )
    return body


def accepted(finish: str, max_output_tokens: int | None) -> bool:
    """Reaching the output cap is a valid end only when a cap was requested."""
    return finish == "stop" or (finish == "length" and max_output_tokens is not None)


def request_one(
    index: int,
    prompt: str,
    effort: str,
    max_output_tokens: int | None = None,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Record generated text and observable stream timings, uncapped by default."""
    request = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(
            request_body(prompt, effort, max_output_tokens, temperature)
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    capture = Capture()
    with HTTP.open(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                capture.done = True
                break
            capture.consume(json.loads(line[6:]), time.monotonic() - started)
    result = {
        "index": index,
        "prompt": prompt,
        "reasoning": "".join(capture.reasoning),
        "content": "".join(capture.content),
        "usage": capture.usage,
        "finish_reason": capture.finish,
        "done": capture.done,
        "elapsed_seconds": time.monotonic() - started,
        "first_generated_text_seconds": capture.events[0] if capture.events else None,
        "first_answer_seconds": capture.first_answer,
        "text_event_seconds": capture.events,
    }
    if (
        not capture.done
        or not accepted(capture.finish, max_output_tokens)
        or not capture.usage.get("completion_tokens")
    ):
        raise RuntimeError("Incomplete natural completion: " + json.dumps(result))
    return result


def record(
    futures: list[concurrent.futures.Future[dict[str, Any]]], log: TextIO
) -> list[dict[str, Any]]:
    """Write each finished request to LOG as one JSON line, in completion order."""
    rows = []
    for future in concurrent.futures.as_completed(futures):
        row = future.result()
        rows.append(row)
        log.write(json.dumps(row) + "\n")
        log.flush()
    return rows


def percentile(values: list[float], fraction: float) -> float:
    """Return a linearly interpolated percentile for a nonempty sample."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def finish_count(rows: list[dict[str, Any]], reason: str) -> int:
    """Count requests with the stated completion reason."""
    return sum(row.get("finish_reason") == reason for row in rows)


def additional_latency(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Report answer timing and estimated per-output-token intervals."""
    answers = [
        float(row["first_answer_seconds"])
        for row in rows
        if row.get("first_answer_seconds") is not None
    ]
    intervals = []
    for row in rows:
        events = row["text_event_seconds"]
        count = int(row["usage"]["completion_tokens"])
        if len(events) > 1 and count > 1:
            intervals.append((float(events[-1]) - float(events[0])) / (count - 1))
    return {
        "first_answer_p50_seconds": percentile(answers, 0.5) if answers else None,
        "estimated_tpot_p50_seconds": percentile(intervals, 0.5) if intervals else None,
        "estimated_tpot_p95_seconds": percentile(intervals, 0.95)
        if intervals
        else None,
    }


def summary(rows: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    """Keep generated-token throughput distinct from answer-only throughput."""
    tokens = sum(row["usage"]["completion_tokens"] for row in rows)
    first = [float(row["first_generated_text_seconds"]) for row in rows]
    latencies = [float(row["elapsed_seconds"]) for row in rows]
    prompt_tokens = sum(row["usage"].get("prompt_tokens", 0) for row in rows)
    gaps = [
        later - earlier
        for row in rows
        for earlier, later in zip(
            row["text_event_seconds"], row["text_event_seconds"][1:], strict=False
        )
    ]
    return {
        "completed": len(rows),
        "stopped_naturally": finish_count(rows, "stop"),
        "output_limit_reached": finish_count(rows, "length"),
        "elapsed_seconds": elapsed,
        "completion_tokens_including_reasoning": tokens,
        "prompt_tokens": prompt_tokens,
        "request_throughput_per_second": len(rows) / elapsed,
        "input_tokens_per_second": prompt_tokens / elapsed,
        "output_tokens_per_second": tokens / elapsed,
        "total_tokens_per_second": (tokens + prompt_tokens) / elapsed,
        "first_generated_text_p50_seconds": percentile(first, 0.5),
        "first_generated_text_p95_seconds": percentile(first, 0.95),
        "first_generated_text_p99_seconds": percentile(first, 0.99),
        "request_latency_p50_seconds": percentile(latencies, 0.5),
        "request_latency_p95_seconds": percentile(latencies, 0.95),
        "request_latency_p99_seconds": percentile(latencies, 0.99),
        "text_event_gap_p50_seconds": percentile(gaps, 0.5) if gaps else None,
        "text_event_gap_p95_seconds": percentile(gaps, 0.95) if gaps else None,
        "text_event_gap_p99_seconds": percentile(gaps, 0.99) if gaps else None,
        **additional_latency(rows),
        "timing_note": (
            "Text-event gaps are not guaranteed one-token ITL; TPOT is estimated "
            "from usage and first/last text events."
        ),
    }


def device_queries() -> list[list[str]]:
    """The first installed GPU sampler, or none."""
    return [args for args in DEVICE_QUERIES if shutil.which(args[0])][:1]


def monitor(stop: threading.Event, destination: Path) -> None:
    """Preserve resource samples and metrics without failing silently."""
    devices = device_queries()
    with destination.open("x", encoding="utf-8") as log:
        if not devices:
            log.write("DEVICE_QUERY none of mx-smi, ppu-smi is installed\n")
        while not stop.is_set():
            log.write("\nUNIX_TIME " + str(time.time()) + "\n")
            try:
                log.write(metrics())
                for args in (
                    *devices,
                    ["ps", "-eo", "pid,pcpu,pmem,rss,comm", "--sort=-pcpu"],
                    ["free", "-b"],
                ):
                    subprocess.run(
                        args,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=15,
                        check=True,
                    )
            except (OSError, subprocess.SubprocessError) as error:
                log.write("MONITOR_ERROR " + repr(error) + "\n")
            log.flush()
            stop.wait(10)


def run_case(
    output: Path,
    prompts: list[str],
    concurrency: int,
    sampling: Sampling,
) -> dict[str, Any]:
    """Run identical requests at one finite concurrency and retain partial results."""
    prefix = output / ("c" + str(concurrency))
    Path(str(prefix) + "-before.prom").write_text(metrics(), encoding="utf-8")
    started = time.monotonic()
    with Path(str(prefix) + "-requests.jsonl").open("x", encoding="utf-8") as log:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows = record(
                [
                    pool.submit(
                        request_one,
                        index,
                        prompt,
                        sampling.effort,
                        sampling.max_output,
                        temperature=sampling.temperature,
                    )
                    for index, prompt in enumerate(prompts)
                ],
                log,
            )
    result = summary(rows, time.monotonic() - started)
    Path(str(prefix) + "-summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    Path(str(prefix) + "-after.prom").write_text(metrics(), encoding="utf-8")
    return result


def main() -> None:
    """Run a finite sweep; a substantive failure stops the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", default="1,2,3,4,8")
    parser.add_argument("--effort", choices=("low", "high", "max"), default="low")
    parser.add_argument(
        "--max-output-tokens", type=int, help="output cap; default: no cap"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="sampling temperature; 0 is greedy and skips the top-p kernels",
    )
    args = parser.parse_args()
    levels = [int(value) for value in args.concurrency.split(",")]
    prompts = [
        str(json.loads(line)["prompt"])
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
    ]
    if not prompts or not levels or min(levels) < 1 or max(levels) > len(prompts):
        raise ValueError("Concurrency must fit the nonempty request corpus")
    if args.max_output_tokens is not None and args.max_output_tokens < 1:
        raise ValueError("--max-output-tokens must be at least 1")
    if args.temperature < 0.0:
        raise ValueError("--temperature must not be negative")
    sampling = Sampling(args.effort, args.max_output_tokens, args.temperature)
    model = served_model()  # fails before anything is written if the server is down
    args.output.mkdir(exist_ok=False)
    state: dict[str, Any] = {
        "phase": "running",
        "started_unix": time.time(),
        "model": model,
        "effort": args.effort,
        "requests_per_case": len(prompts),
        "concurrency": levels,
        "output_limit": args.max_output_tokens,
        "temperature": args.temperature,
        "cases": {},
    }
    stop = threading.Event()
    worker = threading.Thread(
        target=monitor, args=(stop, args.output / "telemetry.log"), daemon=True
    )
    worker.start()
    try:
        for level in levels:
            state["current_concurrency"] = level
            (args.output / "status.json").write_text(
                json.dumps(state), encoding="utf-8"
            )
            result = run_case(args.output, prompts, level, sampling)
            state["cases"][str(level)] = result
            print("COMPLETED", level, json.dumps(result), flush=True)
        state["phase"] = "complete"
    except (OSError, ValueError, RuntimeError) as error:
        state.update(phase="stopped", error=repr(error))
        raise
    finally:
        state["updated_unix"] = time.time()
        (args.output / "status.json").write_text(json.dumps(state), encoding="utf-8")
        stop.set()
        worker.join(timeout=50)


if __name__ == "__main__":
    main()
