"""Run a short-prompt concurrency sweep and a long-context matrix against one server.

Model agnostic. Requests, summaries and telemetry come from serving_sweep; long
prompts come from prepare_context_cases, measured with the server's tokenizer.
Every prompt starts with a distinct line, so the prefix cache never serves one
request from another. Writes only under --output, which must not exist yet.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import serving_sweep

HERE = Path(__file__).resolve().parent
TOPICS = (
    "TCP slow start",
    "the TCP three-way handshake",
    "TCP congestion avoidance",
    "TCP fast retransmit",
    "the TCP sliding window",
    "TCP keepalive",
    "Nagle's algorithm",
    "TCP selective acknowledgment",
    "how a B-tree index works",
    "copy-on-write file systems",
    "the Raft consensus algorithm",
    "garbage collection in the JVM",
    "how HTTPS certificates are validated",
    "virtual memory and page tables",
    "the CAP theorem",
    "how a hash map resizes",
)
CODING_TASKS = (
    "a Python function that merges overlapping intervals",
    "a Python LRU cache with a size limit, without functools",
    "a Python generator that walks a directory tree breadth first",
    "a Python context manager that retries a flaky call with backoff",
    "a Python dataclass for a TCP connection and its state transitions",
    "a Python function that parses an HTTP chunked-transfer body",
    "a Python binary search over a rotated sorted list",
    "a Python async worker pool with a bounded queue",
)
AGENTIC_PREAMBLE = (
    "You are a coding agent working in a repository. Tools available: "
    "read_file(path), write_file(path, text), list_dir(path), grep(pattern), "
    "run_tests(target), git_diff(). Call one tool per step, wait for its "
    "result, then decide the next step. Keep every answer under 60 words and "
    "state the next tool call explicitly. "
)
AGENTIC_STEPS = (
    "The suite fails with ImportError on module config. Find where config is defined.",
    "grep found three matches for parse_args. Decide which file to open first.",
    "read_file returned a 200-line module with no main guard. Say what to change.",
    "run_tests reported 2 failures in test_cache.py. Decide the next step.",
    "git_diff shows an unrelated formatting change. Decide whether to keep it.",
    "list_dir shows src/, tests/ and a stale build/ directory. Pick the next move.",
    "write_file worked but run_tests still fails the same way. Decide what to check.",
    "The task is done and tests pass. Say how you would verify nothing else broke.",
)


def numbers(text: str) -> list[int]:
    """Parse '1,2,4'; an empty string means the stage is skipped."""
    return [int(value) for value in text.split(",") if value]


def short_prompts(
    level: int, count: int, words: int, profile: str = "essay"
) -> list[str]:
    """Distinct short prompts that each ask for a long answer.

    The profile picks the kind of traffic. "essay" and "coding" give every
    request its own subject, so no request shares a prefix with another.
    "agentic" puts one tool preamble in front of every request, the way a real
    agent loop repeats its system prompt, so the prefix cache can serve it.
    """
    if profile == "coding":
        bodies = [
            f"Write {CODING_TASKS[k % len(CODING_TASKS)]}. "
            "Include docstrings, type hints and a short test."
            for k in range(count)
        ]
    elif profile == "agentic":
        # The preamble goes in front of the per-request marker, not behind it,
        # so every request really does share it and the prefix cache can hit.
        return [
            f"{AGENTIC_PREAMBLE}Run c{level}, request {k + 1} of {count}. "
            f"{AGENTIC_STEPS[k % len(AGENTIC_STEPS)]}"
            for k in range(count)
        ]
    else:
        bodies = [
            f"Explain {TOPICS[k % len(TOPICS)]} in about {words} words."
            for k in range(count)
        ]
    return [
        f"Run c{level}, request {k + 1} of {count}. {bodies[k]}" for k in range(count)
    ]


def context_prompts(base: str, level: int, count: int) -> list[str]:
    """COUNT copies of one long prompt, each behind its own first line."""
    return [f"Run c{level}, request {k + 1} of {count}. {base}" for k in range(count)]


def tool_commit() -> str | None:
    """Git commit of these tools, or None outside a git checkout (as on a server)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def server_version() -> str:
    """The server's /version answer, or the error when it has none."""
    try:
        return serving_sweep.fetch("/version")
    except OSError as error:
        try:
            info = json.loads(serving_sweep.fetch("/get_server_info"))
            if isinstance(info, dict) and isinstance(info.get("version"), str):
                return json.dumps({"server": "SGLang", "version": info["version"]})
        except (OSError, ValueError):
            pass
        return repr(error)


def run_stage(
    output: Path,
    prompts_for: dict[int, list[str]],
    effort: str,
    max_output: int,
) -> dict[str, Any]:
    """One run_case per concurrency level; summaries land in OUTPUT/c<N>-*."""
    output.mkdir()
    results = {}
    for level, prompts in prompts_for.items():
        result = serving_sweep.run_case(
            output, prompts, level, serving_sweep.Sampling(effort, max_output)
        )
        results[str(level)] = result
        print(output.name, "c" + str(level), json.dumps(result), flush=True)
    return results


def prepare_contexts(output: Path, source: Path, targets: list[int]) -> dict[int, str]:
    """Build one measured retrieval prompt per target with the shared tool."""
    subprocess.run(
        [
            sys.executable,
            str(HERE / "prepare_context_cases.py"),
            "--source",
            str(source),
            "--output",
            str(output),
            "--targets",
            ",".join(map(str, targets)),
        ],
        check=True,
    )
    return {
        target: str(
            json.loads(
                (output / f"context-{target}.jsonl").read_text(encoding="utf-8")
            )["prompt"]
        )
        for target in targets
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Defaults reproduce the 13 November 2026 DeepSeek V4 Flash run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--effort", choices=("low", "high", "max"), default="low")
    parser.add_argument(
        "--short-levels", default="1,2,4,8,16,32,64,128,256,384", help="'' skips"
    )
    parser.add_argument(
        "--short-waves", type=int, default=2, help="requests per level = waves x level"
    )
    parser.add_argument("--short-min-requests", type=int, default=16)
    parser.add_argument("--short-words", type=int, default=400)
    parser.add_argument(
        "--short-profile",
        choices=("essay", "coding", "agentic"),
        default="essay",
        help="kind of short-prompt traffic; agentic shares one tool preamble",
    )
    parser.add_argument("--short-max-output", type=int, default=512)
    parser.add_argument("--context-source", type=Path)
    parser.add_argument("--context-targets", default="", help="token counts; '' skips")
    parser.add_argument("--context-levels", default="1,2,4")
    parser.add_argument("--context-requests", type=int, default=4)
    parser.add_argument(
        "--context-max-batch-tokens",
        type=int,
        default=1_048_576,
        help="skip a target x level pair above this many prompt tokens",
    )
    parser.add_argument("--context-max-output", type=int, default=256)
    args = parser.parse_args(argv)
    if numbers(args.context_targets) and args.context_source is None:
        parser.error("--context-targets needs --context-source")
    if min([args.short_waves, args.short_min_requests, args.context_requests]) < 1:
        parser.error("request counts must be at least 1")
    return args


def main(argv: list[str] | None = None) -> None:
    """Short sweep, then the context matrix; a failed request stops the run."""
    args = parse_args(argv)
    manifest: dict[str, Any] = {
        "argv": sys.argv,
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "model": serving_sweep.served_model(),  # fails before writing if server down
        "server_version": server_version(),
        "tool_commit": tool_commit(),
        "started_unix": time.time(),
        "stages": {},
    }
    args.output.mkdir(exist_ok=False)
    path = args.output / "manifest.json"
    stop = threading.Event()
    worker = threading.Thread(
        target=serving_sweep.monitor,
        args=(stop, args.output / "telemetry.log"),
        daemon=True,
    )
    worker.start()
    try:
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if levels := numbers(args.short_levels):
            plan = {
                level: short_prompts(
                    level,
                    max(args.short_min_requests, args.short_waves * level),
                    args.short_words,
                    args.short_profile,
                )
                for level in levels
            }
            manifest["stages"]["short"] = run_stage(
                args.output / "short", plan, args.effort, args.short_max_output
            )
        if targets := numbers(args.context_targets):
            bases = prepare_contexts(args.output / "ctx", args.context_source, targets)
            for target, base in bases.items():
                plan = {
                    level: context_prompts(
                        base, level, max(level, args.context_requests)
                    )
                    for level in numbers(args.context_levels)
                    if target * level <= args.context_max_batch_tokens
                }
                manifest["stages"][f"ctx-{target}"] = run_stage(
                    args.output / f"ctx-{target}",
                    plan,
                    args.effort,
                    args.context_max_output,
                )
        manifest["phase"] = "complete"
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        manifest.update(phase="stopped", error=repr(error))
        raise
    finally:
        manifest["finished_unix"] = time.time()
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stop.set()
        worker.join(timeout=50)


if __name__ == "__main__":
    main()
