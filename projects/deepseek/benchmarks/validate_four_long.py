"""Validate four simultaneously resident near-300K requests after the main suite."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from prepare_context_cases import measured_prompt
from serving_sweep import fetch, monitor, record, request_one


def expected(index: int) -> dict[str, str]:
    """Use different retrieval records in each request."""
    return {
        "alpha": "RIVER-8427-" + str(index),
        "beta": "CEDAR-5193-" + str(index),
        "gamma": "ORBIT-2068-" + str(index),
    }


def prepare(source: Path, output: Path) -> list[str]:
    """Leave generation headroom within a300000 total-token ceiling."""
    base, _ = measured_prompt(source.read_text(encoding="utf-8"), 295000)
    prompts = []
    manifest = []
    for index in range(4):
        prompt = base
        for value in expected(index).values():
            prompt = prompt.replace(value.rsplit("-", 1)[0], value)
        tokens = len(json.loads(fetch("/tokenize", {"prompt": prompt}))["tokens"])
        if not 290000 <= tokens <= 299000:
            raise ValueError("Unexpected measured prompt size: " + str(tokens))
        prompts.append(prompt)
        manifest.append({"index": index, "raw_prompt_tokens": tokens})
    (output / "dataset.json").write_text(json.dumps(prompts), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return prompts


def aligned_request(
    barrier: threading.Barrier, index: int, prompt: str
) -> dict[str, Any]:
    """Start requests together and preserve absolute stream-event times."""
    barrier.wait(timeout=30)
    started = time.time()
    result = request_one(index, prompt, "low")
    result["started_unix"] = started
    return result


def counter(metrics: str, name: str) -> float:
    """Require the actual server counter rather than treating missing data as zero."""
    values = re.findall(r"^vllm:" + name + r"\{[^\n]*\} ([\d.e+]+)$", metrics, re.M)
    if not values:
        raise ValueError("Required server metric missing: " + name)
    return sum(float(value) for value in values)


def audit(rows: list[dict[str, Any]], before: str, after: str) -> dict[str, Any]:
    """Require correct answers and overlapping decode intervals for all four."""
    answers_correct = []
    for row in rows:
        match = re.search(r"\{[^{}]*\}", row["content"])
        answer = json.loads(match.group()) if match else None
        answers_correct.append(answer == expected(row["index"]))
    latest_first = max(
        row["started_unix"] + row["first_generated_text_seconds"] for row in rows
    )
    earliest_last = min(
        row["started_unix"] + row["text_event_seconds"][-1] for row in rows
    )
    preemptions = counter(after, "num_preemptions_total") - counter(
        before, "num_preemptions_total"
    )
    generated = sum(row["usage"]["completion_tokens"] for row in rows)
    server_generated = counter(after, "generation_tokens_total") - counter(
        before, "generation_tokens_total"
    )
    return {
        "requests": len(rows),
        "answers_correct": answers_correct,
        "all_four_decode_overlap_seconds": earliest_last - latest_first,
        "preemptions": preemptions,
        "generated_tokens": generated,
        "server_generated_tokens": server_generated,
        "passed": len(rows) == 4
        and all(answers_correct)
        and earliest_last > latest_first
        and preemptions == 0
        and server_generated == generated,
    }


def run_round(output: Path, prompts: list[str], number: int) -> dict[str, Any]:
    """Preserve each response and require simultaneous near-full prompt residency."""
    before = fetch("/metrics")
    counter(before, "num_preemptions_total")
    prefix = output / ("round-" + str(number))
    Path(str(prefix) + "-before.prom").write_text(before, encoding="utf-8")
    barrier = threading.Barrier(5)
    with Path(str(prefix) + "-requests.jsonl").open("x", encoding="utf-8") as log:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(aligned_request, barrier, index, prompt)
                for index, prompt in enumerate(prompts)
            ]
            barrier.wait(timeout=30)
            rows = record(futures, log)
    after = fetch("/metrics")
    Path(str(prefix) + "-after.prom").write_text(after, encoding="utf-8")
    result = audit(rows, before, after)
    Path(str(prefix) + "-audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if not result["passed"]:
        raise RuntimeError(
            "Four-request validation did not pass: " + json.dumps(result)
        )
    return result


def main() -> None:
    """Run cold and warm rounds with unchanged uncapped request semantics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    state: dict[str, Any] = {"phase": "preparing", "rounds": []}
    stop = threading.Event()
    worker = threading.Thread(
        target=monitor, args=(stop, args.output / "telemetry.log"), daemon=True
    )
    try:
        prompts = prepare(args.source, args.output)
        worker.start()
        for number in (1, 2):
            state.update(phase="running", current_round=number)
            (args.output / "status.json").write_text(
                json.dumps(state), encoding="utf-8"
            )
            result = run_round(args.output, prompts, number)
            state["rounds"].append(result)
            print("ROUND_PASSED", number, json.dumps(result), flush=True)
        state["phase"] = "complete"
    except (OSError, ValueError, RuntimeError, threading.BrokenBarrierError) as error:
        state.update(phase="stopped", error=repr(error))
        raise
    finally:
        (args.output / "status.json").write_text(json.dumps(state), encoding="utf-8")
        stop.set()
        if worker.ident is not None:
            worker.join(timeout=50)


if __name__ == "__main__":
    main()
