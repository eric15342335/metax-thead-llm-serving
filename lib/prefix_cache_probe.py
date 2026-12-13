"""Evidence for or against SGLang's host (CPU) tier of the hierarchical prefix cache.

Sends one long retrieval prompt cold, then again while its pages are still on
the GPU, then fills the device pool with other prompts so the first one's pages
can only survive in host RAM, then sends it a third time. A host tier that works
shows a much lower time to first token on that third request than on the cold
one, together with a non-zero `sglang:hicache_host_used_tokens`.

Needs a server started with the profile's HICACHE_RATIO set. Run it from this
folder:
    python prefix_cache_probe.py --target 256000 \
      --filler-targets 250000,252000,254000,258000
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.error
from pathlib import Path
from typing import Any

from prepare_context_cases import measured_prompt
from serving_sweep import fetch, metrics, request_one

NEWLINE = chr(10)
COUNTERS = (
    "sglang:cached_tokens_total",
    "sglang:hicache_host_used_tokens",
    "sglang:hicache_host_total_tokens",
    "sglang:hicache_backup_tokens_total",
    "sglang:hicache_dropped_tokens_total",
)


def counter(text: str, name: str) -> float:
    """Sum one Prometheus series across labels; 0.0 when it is not exported."""
    pattern = rf"^{re.escape(name)}(?:\{{[^}}]*\}})? ([0-9.e+-]+)$"
    found = re.findall(pattern, text, re.MULTILINE)
    return sum(float(value) for value in found)


def device_pool_tokens() -> int:
    """The device KV pool in tokens, or 0 when the server does not report it."""
    try:
        info = json.loads(fetch("/get_server_info"))
    except (urllib.error.URLError, ValueError):
        return 0
    for key in ("max_total_num_tokens", "max_total_tokens"):
        if isinstance(info.get(key), int):
            return int(info[key])
    return 0


def filler_lengths(spec: str, target: int) -> list[int]:
    """Prompt lengths that together overflow the device pool, so the probed
    prompt's pages cannot still be on the GPU. "auto" asks the server how big
    the pool is, because it changes with the memory fraction and with
    speculative decoding."""
    if spec != "auto":
        return [int(part) for part in spec.split(",") if part]
    pool = device_pool_tokens()
    if not pool:
        raise RuntimeError("Server did not report its KV pool size; pass lengths")
    # 1.15 so the overflow is not marginal, and each length differs so that every
    # filler is a different prompt rather than a cache hit on the previous one.
    count = max(4, math.ceil(pool * 1.15 / target))
    # The spread shrinks when many fillers are needed, so none of them turns negative.
    spread = max(1, min(2000, target // (2 * count)))
    return [target - spread * (index + 1) for index in range(count)]


def ask(prompt: str, step: str, effort: str = "max") -> dict[str, Any]:
    """One greedy request with a short answer, with the cache counters around it."""
    before = metrics()
    row = request_one(0, prompt, effort, 16, temperature=0.0)
    after = metrics()
    usage = row["usage"] or {}
    result: dict[str, Any] = {
        "step": step,
        "prompt_tokens": usage.get("prompt_tokens"),
        "first_generated_text_seconds": row["first_generated_text_seconds"],
        "elapsed_seconds": row["elapsed_seconds"],
        "content": row["content"][:120],
    }
    for name in COUNTERS:
        short = name.removeprefix("sglang:")
        result[short] = counter(after, name)
        if name.endswith("_total"):
            result[f"{short}_delta"] = counter(after, name) - counter(before, name)
    return result


def report(rows: list[dict[str, Any]], output: Path) -> None:
    """Write every step and a verdict, and print both."""
    cold = rows[0]["first_generated_text_seconds"]
    evicted = rows[-1]["first_generated_text_seconds"]
    host_used = max(float(row["hicache_host_used_tokens"]) for row in rows)
    verdict = {
        "cold_seconds": cold,
        "warm_device_seconds": rows[1]["first_generated_text_seconds"],
        "after_eviction_seconds": evicted,
        "host_used_tokens_peak": host_used,
        "host_tier_used": host_used > 0,
        # Prefill dominates these prompts, so a reread that skips it is plain.
        "after_eviction_faster_than_cold": bool(
            cold and evicted and evicted < cold * 0.8
        ),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (output / "steps.jsonl").write_text(
        "".join(json.dumps(row) + NEWLINE for row in rows), encoding="utf-8"
    )
    (output / "verdict.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )
    for row in rows:
        print(
            f"{row['step']:>18}  {row['prompt_tokens']} tokens  "
            f"ttft={row['first_generated_text_seconds']}  "
            f"cached+{row['cached_tokens_total_delta']:.0f}  "
            f"host_used={row['hicache_host_used_tokens']:.0f}",
            flush=True,
        )
    print(json.dumps(verdict, indent=2), flush=True)


def main() -> None:
    """Run the four steps and write every measurement next to a verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", default="rfc9293.txt", help="context text in this folder"
    )
    parser.add_argument(
        "--target", type=int, default=256000, help="tokens in the probed prompt"
    )
    parser.add_argument(
        "--filler-targets",
        default="auto",
        help="prompt lengths sent between the warm and the evicted read, or "
        'the word "auto" to size them from the KV pool the server reports',
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="folder for the results"
    )
    parser.add_argument(
        "--effort", default="max", help="reasoning_effort passed to request_one"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    source = Path(args.source).read_text(encoding="utf-8", errors="replace")
    prompt, tokens = measured_prompt(source, args.target)
    print(f"probed prompt: {tokens} tokens", flush=True)

    rows = [ask(prompt, "cold", args.effort), ask(prompt, "warm-device", args.effort)]
    fillers = filler_lengths(args.filler_targets, args.target)
    print(f"fillers: {fillers}", flush=True)
    for target in fillers:
        filler, filler_tokens = measured_prompt(source, target)
        rows.append(ask(filler, f"filler-{filler_tokens}", args.effort))
    rows.append(ask(prompt, "after-eviction", args.effort))

    report(rows, args.output)


if __name__ == "__main__":
    main()
