"""Run official vLLM serving benchmarks and record MetaX GPU telemetry."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path("/root/deepseek-w8a8")
RESULTS = ROOT / os.environ.get("BENCHMARK_RUN", "benchmarks-real-queries-20261027")
MODEL = os.environ.get("MODEL_STORE", "") + "/deepseek-v4-flash-preview-w8a8"


@dataclass(frozen=True)
class Case:
    """One real-query workload with natural completion."""

    name: str
    requests: int
    concurrency: int


CASES = (
    Case("sequential", 4, 1),
    Case("concurrent-c8", 16, 8),
)


def command(case: Case) -> list[str]:
    """Build an official benchmark command without shell interpolation."""
    if not 1 <= case.concurrency <= case.requests:
        raise ValueError("Concurrency must be positive and no greater than requests")
    options = {
        "backend": "openai-chat",
        "base-url": "http://127.0.0.1:8000",
        "endpoint": "/v1/chat/completions",
        "model": MODEL,
        "served-model-name": "deepseek-v4-flash-w8a8",
        "tokenizer": MODEL,
        "tokenizer-mode": "deepseek_v4",
        "dataset-name": "custom",
        # Dataset API requires an estimate; extra-body removes the HTTP output cap.
        "custom-output-len": "4096",
        "extra-body": '{"max_tokens":null,"max_completion_tokens":null}',
        "dataset-path": str(ROOT / "scripts" / "real_queries_20261027.jsonl"),
        "num-prompts": str(case.requests),
        "max-concurrency": str(case.concurrency),
        "request-rate": "inf",
        "seed": "20261027",
        "result-dir": str(RESULTS),
        "result-filename": case.name + ".json",
        "percentile-metrics": "ttft,tpot,itl,e2el",
        "metric-percentiles": "50,90,95,99",
    }
    args = ["vllm", "bench", "serve"]
    for key, value in options.items():
        args.extend(["--" + key, value])
    return args + [
        "--skip-chat-template",
        "--disable-shuffle",
        "--save-result",
        "--save-detailed",
    ]


def environment() -> dict[str, str]:
    """Keep benchmark traffic local and prevent model downloads."""
    return dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        HF_HOME="/root/.cache/huggingface",
        TMPDIR="/root/.cache/tmp",
    )


def save_status(state: dict[str, Any]) -> None:
    """Persist progress for reconnecting clients."""
    (RESULTS / "status.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def monitor(stop: threading.Event) -> None:
    """Sample utilization, memory, temperature, and board power."""
    args = [
        "mx-smi",
        "--show-usage",
        "--show-memory",
        "--show-temperature",
        "--show-board-power",
    ]
    with (RESULTS / "telemetry.log").open("a", encoding="utf-8") as log:
        while not stop.is_set():
            log.write("\nUNIX_TIME " + str(time.time()) + "\n")
            log.flush()
            subprocess.run(
                args, stdout=log, stderr=subprocess.STDOUT, timeout=20, check=True
            )
            stop.wait(5)


def run_case(case: Case) -> dict[str, Any]:
    """Run one workload and reject incomplete results."""
    args = command(case)
    (RESULTS / (case.name + "-command.json")).write_text(
        json.dumps(args, indent=2), encoding="utf-8"
    )
    started = time.monotonic()
    with (RESULTS / (case.name + ".log")).open("x", encoding="utf-8") as log:
        subprocess.run(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment(),
            timeout=21600,
            check=True,
        )
    result: dict[str, Any] = json.loads(
        (RESULTS / (case.name + ".json")).read_text(encoding="utf-8")
    )
    if result["completed"] != case.requests:
        raise RuntimeError("Incomplete workload: " + case.name)
    return {
        "name": case.name,
        "elapsed_seconds": time.monotonic() - started,
        "result": result,
    }


def run_suite(state: dict[str, Any]) -> None:
    """Record each completed case without rerunning failed workloads."""
    for case in CASES:
        state.update(phase="running", current_case=case.name)
        save_status(state)
        result = run_case(case)
        state["cases"].append(result)
        save_status(state)
        print("COMPLETED", case.name, json.dumps(result), flush=True)
    state["phase"] = "complete"
    save_status(state)


def main() -> None:
    """Run a finite suite while preserving evidence on interruption."""
    RESULTS.mkdir(exist_ok=False)
    state: dict[str, Any] = {
        "phase": "starting",
        "server_max_num_seqs": int(os.environ.get("BENCHMARK_SERVER_MAX_SEQS", "1")),
        "workload": "written queries; default thinking; natural EOS; max_tokens=null",
        "cases": [],
        "started_unix": time.time(),
    }
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop,), daemon=True)
    worker.start()
    try:
        run_suite(state)
    except (
        KeyboardInterrupt,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        state.update(phase="stopped", error=repr(error))
        save_status(state)
        raise
    finally:
        stop.set()
        worker.join(timeout=25)


if __name__ == "__main__":
    main()
