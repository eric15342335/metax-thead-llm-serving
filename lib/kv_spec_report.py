"""Collect the KV cache tiers and speculative decoding figures an SGLang server reports.

Runs on the serving host, where the log and `127.0.0.1:8000` are local. It reads
the server's `/metrics` once for the live gauges and the whole server log once
for the per-batch-size decode statistics and the prefill cache hits, then writes
one JSON object on stdout. `tools/kv_spec_report.ps1` calls it per SSH port and
renders the two Markdown tables; run it alone to keep the JSON:

    python3 /root/deepseek-w8a8/kv_spec_report.py > kv-spec.json

Every figure comes from the running server and its log, so no model profile is
needed. A figure the engine does not export comes back as `null`, which keeps
the tool usable when an engine version renames or drops a metric.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import stat
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeAlias

# One Prometheus sample: its name, its labels and its value.
Sample: TypeAlias = tuple[str, dict[str, str], float]

DEFAULT_BASE = "http://127.0.0.1:8000"
DEFAULT_LOGS = "/root/deepseek-w8a8/logs"
SERIES = re.compile(
    r"^([a-zA-Z_:][^\s{]*)(?:\{([^}]*)\})? ([0-9.eE+-]+)$", re.MULTILINE
)
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')
L1_POOL = re.compile(
    r"KV Cache is allocated\. dtype: ([^,]+), #tokens: (\d+), KV size: ([0-9.]+) GB"
)
L2_POOL = re.compile(
    r"Allocating kv hierarchical KV host pool: (\d+) tokens, ([0-9.]+) GB host memory"
)
L3_INIT = re.compile(
    r"Initialized SharedRAMHiCache \([^)]*\): max_kv_gb=([0-9.]+), "
    r"extra_shared_gb=([0-9.]+), rank_local_gb=([0-9.]+), workers=(\d+), shm_dir=(\S+)"
)
L3_POOL = re.compile(r"pool kv needs ([0-9.]+) GiB shared \+ ([0-9.]+) GiB local")
GRAPH_BS = re.compile(r"'cuda_graph_bs_decode': \[([0-9, ]*)\]")
SPEC_ARG = re.compile(
    r"'(speculative_(?:algorithm|num_steps|num_draft_tokens|eagle_topk|adaptive))': "
    r"([^,}]+)"
)
BATCH = re.compile(r"(Decode|Prefill) batch, (.*)$", re.MULTILINE)


@dataclass(slots=True)
class DecodeBucket:  # pylint: disable=too-many-instance-attributes
    """Running totals for one `#running-req` value across a whole log."""

    samples: int = 0
    accept_len: float = 0.0
    accept_len_samples: int = 0
    accept_rate: float = 0.0
    accept_rate_samples: int = 0
    graph_logged: int = 0
    graph_samples: int = 0
    throughput: float = 0.0
    peak: float = 0.0


@dataclass(slots=True)
class LogFacts:  # pylint: disable=too-many-instance-attributes
    """Everything one pass over the server log yields."""

    l1_pools: list[dict[str, Any]] = field(default_factory=list)
    l2_tokens: int | None = None
    l2_host_gb: float | None = None
    l3_config: dict[str, Any] | None = None
    l3_shared_gib: float | None = None
    graph_bs: list[int] = field(default_factory=list)
    spec_args: dict[str, str] = field(default_factory=dict)
    decode: dict[int, DecodeBucket] = field(default_factory=dict)
    prefill_batches: int = 0
    new_tokens: int = 0
    cached_tokens: int = 0


def read_metrics(base: str) -> str:
    """Scrape /metrics without a proxy; a disabled metrics endpoint is not fatal."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base}/metrics", timeout=30) as response:
            return str(response.read().decode())
    except urllib.error.HTTPError as error:
        return f"# metrics unavailable: HTTP {error.code}\n"
    except urllib.error.URLError as error:
        return f"# metrics unavailable: {error.reason}\n"


def read_model(base: str) -> str | None:
    """The served model name, or None when the server does not answer /v1/models."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base}/v1/models", timeout=30) as response:
            return str(json.loads(response.read().decode())["data"][0]["id"])
    except (urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError):
        return None


def parse_series(text: str) -> list[Sample]:
    """Every sample as (name, labels, value); histograms included, comments not."""
    return [
        (name, dict(LABEL.findall(labels)), float(value))
        for name, labels, value in SERIES.findall(text)
    ]


def _matching(
    samples: list[Sample], name: str, want: dict[str, str]
) -> Iterator[float]:
    """The values of every sample of `name` whose labels contain all of `want`."""
    return (
        value
        for series, labels, value in samples
        if series == name and want.items() <= labels.items()
    )


def pick(samples: list[Sample], name: str, **want: str) -> float | None:
    """The first matching sample's value, in scrape order; None when there is none."""
    return next(_matching(samples, name, want), None)


def total(samples: list[Sample], name: str, **want: str) -> float | None:
    """A counter summed across the matching label sets; None when it is not exported."""
    found = list(_matching(samples, name, want))
    return sum(found) if found else None


def fields(tail: str) -> dict[str, str]:
    """Split one `key: value, key: value` batch line into its fields."""
    out: dict[str, str] = {}
    for part in tail.split(", "):
        key, sep, value = part.partition(": ")
        if sep:
            out[key.strip()] = value.strip()
    return out


def number(text: str | None) -> float | None:
    """A field's numeric value, or None when it is absent or not a number."""
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def newest_log(logs: Path) -> Path:
    """The log the live server writes, which is the one of its newest start."""
    found = sorted(logs.glob("sglang-*.log"), key=lambda path: path.stat().st_mtime)
    if not found:
        raise SystemExit(f"No sglang-*.log in {logs}")
    return found[-1]


def scan_log(path: Path) -> LogFacts:
    """One pass over the log for the pools, the launch settings and every batch line."""
    facts = LogFacts()
    seen_l1: set[tuple[str, int, float]] = set()
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            _scan_pools(line, facts, seen_l1)
            _scan_launch(line, facts)
            _scan_batch(line, facts)
    return facts


def _scan_pools(
    line: str, facts: LogFacts, seen_l1: set[tuple[str, int, float]]
) -> None:
    """Record each distinct device pool and the first host and shared-RAM pool."""
    l1 = L1_POOL.search(line)
    if l1:
        key = (l1.group(1), int(l1.group(2)), float(l1.group(3)))
        if key not in seen_l1:
            seen_l1.add(key)
            facts.l1_pools.append(
                {"dtype": key[0], "tokens": key[1], "size_gb": key[2]}
            )
    l2 = L2_POOL.search(line)
    if l2 and facts.l2_tokens is None:
        facts.l2_tokens = int(l2.group(1))
        facts.l2_host_gb = float(l2.group(2))
    l3i = L3_INIT.search(line)
    if l3i and facts.l3_config is None:
        facts.l3_config = {
            "max_kv_gb": float(l3i.group(1)),
            "extra_shared_gb": float(l3i.group(2)),
            "rank_local_gb": float(l3i.group(3)),
            "workers": int(l3i.group(4)),
            "shm_dir": l3i.group(5),
        }
    l3p = L3_POOL.search(line)
    if l3p and facts.l3_shared_gib is None:
        facts.l3_shared_gib = float(l3p.group(1))


def _scan_launch(line: str, facts: LogFacts) -> None:
    """Take the resolved graph and speculation settings from the server_args dump."""
    graph = GRAPH_BS.search(line)
    if graph and not facts.graph_bs:
        facts.graph_bs = [
            int(part) for part in graph.group(1).split(",") if part.strip()
        ]
    for key, value in SPEC_ARG.findall(line):
        facts.spec_args.setdefault(key, value.strip().strip("'"))


def _scan_batch(line: str, facts: LogFacts) -> None:
    """Fold one Decode or Prefill batch line into the totals."""
    match = BATCH.search(line)
    if not match:
        return
    data = fields(match.group(2))
    if match.group(1) == "Prefill":
        facts.prefill_batches += 1
        facts.new_tokens += int(number(data.get("#new-token")) or 0)
        facts.cached_tokens += int(number(data.get("#cached-token")) or 0)
        return
    running = number(data.get("#running-req"))
    if running is None:
        return
    bucket = facts.decode.setdefault(int(running), DecodeBucket())
    throughput = number(data.get("gen throughput (token/s)")) or 0.0
    bucket.samples += 1
    accept_len = number(data.get("accept len"))
    if accept_len is not None:
        bucket.accept_len += accept_len
        bucket.accept_len_samples += 1
    accept_rate = number(data.get("accept rate"))
    if accept_rate is not None:
        bucket.accept_rate += accept_rate
        bucket.accept_rate_samples += 1
    graph = data.get("cuda graph")
    if graph is not None:
        bucket.graph_logged += 1
        bucket.graph_samples += graph == "True"
    bucket.throughput += throughput
    bucket.peak = max(bucket.peak, throughput)


def shm_bytes(shm_dir: str | None) -> int | None:
    """What the shared-RAM tier holds now, counted the way `du` counts it."""
    folder = Path(shm_dir) if shm_dir else None
    if folder is None or not folder.is_dir():
        return None
    used = 0
    for path in folder.rglob("*"):
        try:
            info = path.stat()
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        # An arena is preallocated, so st_size reports its whole length while
        # only the touched blocks sit in RAM. Linux alone counts blocks.
        blocks = getattr(info, "st_blocks", None)
        used += int(blocks) * 512 if blocks is not None else info.st_size
    return used


def spec_rows(facts: LogFacts) -> list[dict[str, Any]]:
    """Per-batch-size decode statistics, smallest batch first."""
    rows: list[dict[str, Any]] = []
    for size in sorted(facts.decode):
        bucket = facts.decode[size]
        # The batch line says whether each step replayed a graph; a log without
        # that field falls back to the largest captured size.
        in_graph = (
            bucket.graph_samples == bucket.graph_logged
            if bucket.graph_logged
            else not facts.graph_bs or size <= max(facts.graph_bs)
        )
        rows.append(
            {
                "batch_size": size,
                "samples": bucket.samples,
                "accept_len": (
                    bucket.accept_len / bucket.accept_len_samples
                    if bucket.accept_len_samples
                    else None
                ),
                "accept_rate": (
                    bucket.accept_rate / bucket.accept_rate_samples
                    if bucket.accept_rate_samples
                    else None
                ),
                "mean_throughput": bucket.throughput / bucket.samples,
                "peak_throughput": bucket.peak,
                "graph_samples": (
                    bucket.graph_samples if bucket.graph_logged else None
                ),
                "in_cuda_graph": in_graph,
            }
        )
    return rows


def report(base: str, logs: Path, log: Path | None) -> dict[str, Any]:
    """Everything the two tables need, from the live server and its log."""
    path = log or newest_log(logs)
    facts = scan_log(path)
    samples = parse_series(read_metrics(base))
    shm_dir = (facts.l3_config or {}).get("shm_dir")
    seen = facts.new_tokens + facts.cached_tokens
    return {
        "host": socket.gethostname(),
        "collected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": read_model(base),
        "log": str(path),
        "l1": {
            "pools": facts.l1_pools,
            "used_tokens": pick(samples, "sglang:num_used_tokens", tp_rank="0"),
            "memory_gb": pick(samples, "sglang:kv_cache_memory_usage_gb", tp_rank="0"),
            "token_usage": pick(samples, "sglang:token_usage", tp_rank="0"),
        },
        "l2": {
            "tokens": facts.l2_tokens,
            "host_gb": facts.l2_host_gb,
            "used_tokens": pick(
                samples, "sglang:hicache_host_used_tokens", tp_rank="0"
            ),
            "total_tokens": pick(
                samples, "sglang:hicache_host_total_tokens", tp_rank="0"
            ),
            "mamba_used_states": pick(
                samples, "sglang:hicache_host_mamba_used_states", tp_rank="0"
            ),
            "mamba_total_states": pick(
                samples, "sglang:hicache_host_mamba_total_states", tp_rank="0"
            ),
        },
        "l3": {
            "config": facts.l3_config,
            "shared_gib": facts.l3_shared_gib,
            "shm_dir": shm_dir,
            "shm_bytes": shm_bytes(shm_dir),
        },
        "prefill": {
            "batches": facts.prefill_batches,
            "new_tokens": facts.new_tokens,
            "cached_tokens": facts.cached_tokens,
            "hit_rate": (facts.cached_tokens / seen) if seen else None,
            "cache_hit_rate_gauge": pick(samples, "sglang:cache_hit_rate", tp_rank="0"),
            "load_back_tokens": total(
                samples, "sglang:load_back_tokens_total", pool="kv", tp_rank="0"
            ),
            "backup_tokens": total(
                samples, "sglang:hicache_backup_tokens_total", pool="kv", tp_rank="0"
            ),
            "evicted_tokens": total(
                samples, "sglang:evicted_tokens_total", tp_rank="0"
            ),
            "dropped_host_pressure": total(
                samples,
                "sglang:hicache_dropped_tokens_total",
                reason="host_pressure",
                tp_rank="0",
            ),
            "dropped_unbacked_eviction": total(
                samples,
                "sglang:hicache_dropped_tokens_total",
                reason="write_through_unbacked_eviction",
                tp_rank="0",
            ),
            "prefetch_already_cached": total(
                samples,
                "sglang:storage_prefetch_unfulfilled_tokens_total",
                reason="already_cached",
                tp_rank="0",
            ),
        },
        "spec": {
            "launch_args": facts.spec_args,
            "cuda_graph_bs_decode": facts.graph_bs,
            "num_steps": pick(samples, "sglang:spec_num_steps", tp_rank="0"),
            "num_draft_tokens": pick(
                samples, "sglang:spec_num_draft_tokens", tp_rank="0"
            ),
            "verify_calls_total": total(samples, "sglang:spec_verify_calls_total"),
            "gauge_accept_length": pick(
                samples, "sglang:spec_accept_length", tp_rank="0"
            ),
            "gauge_accept_rate": pick(samples, "sglang:spec_accept_rate", tp_rank="0"),
            "rows": spec_rows(facts),
        },
        "live": {
            "running_reqs": pick(samples, "sglang:num_running_reqs", tp_rank="0"),
            "queue_reqs": pick(samples, "sglang:num_queue_reqs", tp_rank="0"),
        },
    }


def main() -> None:
    """Write the collected figures as one JSON object on stdout."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base", default=os.environ.get("SERVING_BASE_URL", DEFAULT_BASE)
    )
    parser.add_argument("--logs", type=Path, default=Path(DEFAULT_LOGS))
    parser.add_argument(
        "--log", type=Path, help="One log file instead of the newest start"
    )
    args = parser.parse_args()
    print(json.dumps(report(args.base, args.logs, args.log), indent=2))


if __name__ == "__main__":
    main()
