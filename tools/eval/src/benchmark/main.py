# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["beautifulsoup4"]
# ///
"""Run EvalScope zero-judge, zero-sandbox benchmarks smallest to largest."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

from bs4 import BeautifulSoup

MODEL = os.environ.get("EVAL_MODEL", "glm-5.3-flash")
API_URL = os.environ["EVAL_BASE_URL"]
API_KEY = os.environ["EVAL_API_KEY"]
OUT_ROOT = Path(os.environ.get("EVAL_OUT_DIR", "eval_out"))
PARALLEL_DATASETS = int(os.environ.get("EVAL_PARALLEL_DATASETS", 8))
EVAL_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", 8))
REPEATS = int(os.environ.get("EVAL_REPEATS", "1"))
DISCOVERY_WORKERS = 16
FETCH_TIMEOUT_SEC = 20

BASE_URL = "https://evalscope.readthedocs.io/en/latest"
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0"}
SKIP_CATEGORIES = frozenset(
    {"Coding", "Agent", "Arena", "Audio", "MultiModal", "Custom", "FunctionCalling"},
)
SKIP_NAMES = frozenset({"hellaswag"})  # requires logits, unsupported on openai_api
JUDGE_OR_SANDBOX_RE = re.compile(
    r"judge_model|sandbox_config|use_sandbox",
    re.IGNORECASE,
)
TOTAL_SAMPLES_RE = re.compile(r"Total Samples[^0-9]*([0-9,]+)")

JUDGE_CONFIG = json.dumps({"strategy": "rule"})
GENERATION_CONFIG = json.dumps(
    {
        "max_tokens": int(os.environ.get("EVAL_MAX_TOKENS", "131072")),
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": True,
        "timeout": int(os.environ.get("EVAL_TIMEOUT", "3600")),
        "retries": int(os.environ.get("EVAL_RETRIES", "2")),
        "extra_body": {"reasoning_effort": os.environ.get("EVAL_REASONING", "max")},
    },
)


def fetch_text(url: str) -> str:
    """Fetch UTF-8 HTML text from an HTTP(S) URL."""
    request = urllib.request.Request(url, headers=REQUEST_HEADERS)
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_SEC) as response:
        data: bytes = response.read()
    return data.decode("utf-8", errors="ignore")


def parse_candidates(index_html: str) -> list[str]:
    """Extract candidate dataset names from the EvalScope LLM catalog table."""
    soup = BeautifulSoup(index_html, "html.parser")
    candidates: list[str] = []
    for row in soup.select("table tr"):
        cols = [cell.get_text(" ", strip=True) for cell in row.find_all("td")]
        if len(cols) < 3:
            continue
        name = cols[0]
        categories = {cat.strip() for cat in cols[2].split(",")}
        if name in SKIP_NAMES or (categories & SKIP_CATEGORIES):
            continue
        candidates.append(name)
    return candidates


def inspect_dataset(name: str) -> tuple[str, int] | None:
    """Return (name, sample_count) if the dataset needs no judge or sandbox."""
    try:
        html = fetch_text(f"{BASE_URL}/benchmarks/{name}.html")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    text = BeautifulSoup(html, "html.parser").get_text(" ")
    # shortcut: doc text-match filter; runtime judge config enforces rule-only
    if JUDGE_OR_SANDBOX_RE.search(text):
        return None
    match = TOTAL_SAMPLES_RE.search(text)
    if not match:
        return None
    count = int(match.group(1).replace(",", ""))
    return (name, count) if count > 0 else None


def discover_datasets() -> list[tuple[str, int]]:
    """Fetch, filter, and sort zero-judge/zero-sandbox datasets smallest first."""
    index_html = fetch_text(f"{BASE_URL}/get_started/supported_dataset/llm.html")
    candidates = parse_candidates(index_html)
    with concurrent.futures.ThreadPoolExecutor(max_workers=DISCOVERY_WORKERS) as pool:
        discovered = [
            item for item in pool.map(inspect_dataset, candidates) if item is not None
        ]
    if not discovered:
        msg = "No datasets discovered; verify the EvalScope docs URL."
        raise RuntimeError(msg)
    return sorted(discovered, key=lambda item: item[1])


def build_eval_command(dataset: str, out_dir: Path, API_KEY: str) -> list[str]:
    """Build the evalscope CLI command for a single dataset."""
    return [
        "evalscope",
        "eval",
        "--model",
        MODEL,
        "--api-url",
        API_URL,
        "--api-key",
        API_KEY,
        "--eval-type",
        "openai_api",
        "--judge",
        JUDGE_CONFIG,
        "--datasets",
        dataset,
        "--eval-batch-size",
        str(EVAL_BATCH_SIZE),
        "--repeats",
        str(REPEATS),
        "--work-dir",
        str(out_dir),
        "--generation-config",
        GENERATION_CONFIG,
    ]


def run_one(item: tuple[str, int], API_KEY: str) -> None:
    """Run one dataset and write its output to a per-dataset log file."""
    name, count = item
    out_dir = OUT_ROOT / name
    done_flag = out_dir / "done.flag"
    if done_flag.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[START] {name} ({count:,} samples)", flush=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log:
        res = subprocess.run(
            build_eval_command(name, out_dir, API_KEY),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if res.returncode == 0:
        done_flag.touch()
    status = "DONE" if res.returncode == 0 else "FAIL"
    print(f"[{status}] {name}", flush=True)


def main() -> None:
    """Run discovered datasets in parallel, smallest first."""
    datasets = discover_datasets()
    total_concurrency = PARALLEL_DATASETS * EVAL_BATCH_SIZE
    print(
        f"Discovered {len(datasets)} datasets "
        f"({PARALLEL_DATASETS} parallel x batch {EVAL_BATCH_SIZE} "
        f"= {total_concurrency}).",
    )
    worker = partial(run_one, API_KEY=API_KEY)
    with concurrent.futures.ThreadPoolExecutor(max_workers=PARALLEL_DATASETS) as pool:
        list(pool.map(worker, datasets))


if __name__ == "__main__":
    main()