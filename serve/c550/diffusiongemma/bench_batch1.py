"""Measure single-request tokens per second against a served diffusion LLM.

``lib/serving_sweep.py`` does not fit this model. It times a streamed response
token by token, and a block-diffusion decoder has no per-token stream: a
streamed reply arrives as three chunks -- the role, the whole answer in one
delta, and the terminator -- so its time to first token equals its total time
and its inter-token latency is undefined. The server also rejects
``temperature``, ``min_p``, ``seed``, ``min_tokens``, ``logit_bias``,
``bad_words`` and ``allowed_token_ids`` for diffusion models, which that tool
always sends.

So the figure here is the one that means something: completion tokens divided
by wall clock for one request at a time, with nothing else in flight. Each
prompt is sent twice and only the second timing is kept, so the first pass pays
for any prefix-cache and kernel warmup and the reported figure does not.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from typing import Any

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ask(base: str, model: str, prompt: str, max_tokens: int) -> tuple[int, float]:
    """Send one non-streamed request; return its completion tokens and seconds."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
    ).encode()
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with OPENER.open(request, timeout=600) as response:
        payload = json.load(response)
    elapsed = time.monotonic() - started
    return int(payload["usage"]["completion_tokens"]), elapsed


def measure(
    base: str, model: str, prompts: list[str], max_tokens: int
) -> dict[str, Any]:
    """Run every prompt twice and keep the warm pass of each."""
    rows: list[dict[str, Any]] = []
    for prompt in prompts:
        ask(base, model, prompt, max_tokens)  # warmup, discarded
        tokens, elapsed = ask(base, model, prompt, max_tokens)
        rows.append(
            {
                "prompt": prompt[:60],
                "completion_tokens": tokens,
                "seconds": round(elapsed, 3),
                "tokens_per_second": round(tokens / elapsed, 2),
            }
        )
        print(f"{rows[-1]['tokens_per_second']:8.2f} tok/s  {tokens:4d} tokens")
    rates = [row["tokens_per_second"] for row in rows]
    return {
        "requests": rows,
        "median_tokens_per_second": round(statistics.median(rates), 2),
        "mean_tokens_per_second": round(statistics.fmean(rates), 2),
        "total_tokens": sum(row["completion_tokens"] for row in rows),
        "total_seconds": round(sum(row["seconds"] for row in rows), 3),
    }


def main() -> int:
    """Measure batch-1 throughput and write the result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="JSONL file whose lines hold a prompt key")
    parser.add_argument("output", help="where to write the result JSON")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    with open(args.dataset, encoding="utf-8") as handle:
        prompts = [str(json.loads(line)["prompt"]) for line in handle if line.strip()]
    if not prompts:
        raise ValueError("the dataset holds no prompts")

    result = measure(args.base, args.model, prompts, args.max_tokens)
    with open(args.output, "w", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(f"median {result['median_tokens_per_second']} tok/s -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
