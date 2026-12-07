"""Measure inter-GPU bandwidth and collective latency on a MetaX C550 node.

Two modes:

``p2p``
    Single process. Times a device-to-device ``copy_`` for every ordered pair of
    cards and reports a bandwidth matrix in decimal GB/s. Counts the payload once,
    so an entry is one direction of one MetaXLink port.

``allreduce``
    Ranks under ``torchrun``. Times ``dist.all_reduce`` over a list of payload
    sizes, both eager and inside a captured CUDA graph, and reports per-call
    latency (median and p95, in microseconds) alongside algorithm and bus
    bandwidth with the nccl-tests definitions: ``algbw = bytes / time`` and
    ``busbw = algbw * 2 * (n - 1) / n``.

    Latency comes from CUDA events around each call, not host wall clock, because
    at a few kilobytes a host synchronize costs as much as the collective. The
    batched mean (one event pair around the whole loop) is reported next to it as
    a cross-check: where the two disagree, per-call launch overhead is the gap.

This uses only the stock ``nccl``-named backend, which on MACA is MCCL. It never
touches custom all-reduce or IPC handles. The transport is chosen from outside
with MCCL's own environment variables, so the script does not need to know which
one it is measuring: run it once per leg, e.g. with and without
``MCCL_P2P_DISABLE_METAXLINK=1``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import torch
import torch.distributed as dist

WARMUPS = 5
ITERS = 20
P2P_BYTES = 256 * 1024 * 1024
LATENCY_PAYLOADS = [8 * 1024, 24 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024]
DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _time_ms(fn: Any, device: torch.device) -> float:
    """Median host wall time of `fn` in ms, synchronizing the device after each call."""
    for _ in range(WARMUPS):
        fn()
    torch.cuda.synchronize(device)
    samples: list[float] = []
    for _ in range(ITERS):
        started = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - started) * 1e3)
    return statistics.median(samples)


def _event() -> Any:
    """A timing-enabled CUDA event."""
    return torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]


def _latency_us(
    fn: Callable[[], Any], device: torch.device, iters: int
) -> dict[str, float]:
    """Per-call latency of `fn` in microseconds, timed with CUDA events."""
    for _ in range(max(WARMUPS, 20)):
        fn()
    torch.cuda.synchronize(device)

    start, end = _event(), _event()
    samples: list[float] = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        samples.append(start.elapsed_time(end) * 1e3)

    batch_start, batch_end = _event(), _event()
    batch_start.record()
    for _ in range(iters):
        fn()
    batch_end.record()
    torch.cuda.synchronize(device)
    batched = batch_start.elapsed_time(batch_end) * 1e3 / iters

    samples.sort()
    return {
        "median_us": statistics.median(samples),
        "p95_us": samples[min(len(samples) - 1, int(0.95 * len(samples)))],
        "min_us": samples[0],
        "batched_mean_us": batched,
    }


def _capture(fn: Callable[[], Any], device: torch.device) -> Callable[[], Any]:
    """Capture `fn` into a CUDA graph and return a callable that replays it."""
    side = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay


def run_p2p() -> dict[str, Any]:
    """Bandwidth of a device-to-device copy for every ordered pair of cards."""
    n = torch.cuda.device_count()
    elems = P2P_BYTES // 4
    matrix: list[list[float]] = [[0.0] * n for _ in range(n)]
    for src in range(n):
        a = torch.ones(elems, dtype=torch.float32, device=f"cuda:{src}")
        for dst in range(n):
            if dst == src:
                continue
            b = torch.empty(elems, dtype=torch.float32, device=f"cuda:{dst}")
            ms = _time_ms(partial(b.copy_, a), torch.device(f"cuda:{dst}"))
            matrix[src][dst] = P2P_BYTES / (ms / 1e3) / 1e9
            if not bool(torch.all(b == 1).item()):
                raise RuntimeError(f"copy {src}->{dst} produced wrong data")
            del b
        del a
        torch.cuda.empty_cache()
    return {"mode": "p2p", "bytes": P2P_BYTES, "gpus": n, "gbps": matrix}


def _check_allreduce(device: torch.device, world: int, dtype: torch.dtype) -> None:
    """Fail unless a small eager all-reduce sums the ranks exactly."""
    rank = dist.get_rank()
    probe = torch.full((8,), float(rank + 1), dtype=dtype, device=device)
    dist.all_reduce(probe)
    expected = float(world * (world + 1) // 2)
    if not bool(torch.all(probe == expected).item()):
        got = probe[0].item()
        raise RuntimeError(f"all_reduce returned {got}, expected {expected}")


def _measure_payload(
    buf: torch.Tensor,
    size: int,
    device: torch.device,
    iters: int,
    graph_error: str,
) -> tuple[dict[str, Any], str]:
    """Time one payload eager and, unless capture has already failed, graphed."""
    eager = partial(dist.all_reduce, buf)
    row: dict[str, Any] = {"bytes": size, "eager": _latency_us(eager, device, iters)}
    dist.barrier()
    if not graph_error:
        try:
            row["graph"] = _latency_us(_capture(eager, device), device, iters)
        except RuntimeError as exc:
            graph_error = f"{type(exc).__name__}: {exc}"
    dist.barrier()
    return row, graph_error


def _add_bandwidth(row: dict[str, Any], size: int, world: int) -> None:
    """Derive algbw and busbw from each leg's median latency, in place."""
    for leg in ("eager", "graph"):
        if leg in row:
            algbw = size / (row[leg]["median_us"] / 1e6) / 1e9
            row[leg]["algbw_gbps"] = algbw
            row[leg]["busbw_gbps"] = algbw * 2 * (world - 1) / world


def run_allreduce(payloads: list[int], dtype_name: str, iters: int) -> dict[str, Any]:
    """All-reduce latency and bandwidth, eager and graph-replayed."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    dtype = DTYPES[dtype_name]
    itemsize = torch.empty((), dtype=dtype).element_size()

    _check_allreduce(device, world, dtype)

    rows: list[dict[str, Any]] = []
    graph_error = ""
    for size in payloads:
        buf = torch.full((size // itemsize,), 1.0 / world, dtype=dtype, device=device)
        row, graph_error = _measure_payload(buf, size, device, iters, graph_error)
        _add_bandwidth(row, size, world)
        rows.append(row)
        del buf
        torch.cuda.empty_cache()

    _check_allreduce(device, world, dtype)
    result: dict[str, Any] = {
        "mode": "allreduce",
        "world_size": world,
        "dtype": dtype_name,
        "iters": iters,
        "rows": rows,
    }
    if graph_error:
        result["graph_error"] = graph_error
    dist.destroy_process_group()
    return result if rank == 0 else {}


def main() -> int:
    """Run the requested mode and emit its result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("p2p", "allreduce"), required=True)
    parser.add_argument("--output", help="write JSON here instead of stdout")
    parser.add_argument(
        "--payloads",
        default=",".join(str(b) for b in LATENCY_PAYLOADS),
        help="comma-separated all-reduce payload sizes in bytes",
    )
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bfloat16")
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    if args.mode == "p2p":
        result = run_p2p()
    else:
        sizes = [int(p) for p in args.payloads.split(",") if p]
        result = run_allreduce(sizes, args.dtype, args.iters)
    if not result:
        return 0
    result["mccl_env"] = {
        k: v for k, v in sorted(os.environ.items()) if k.startswith(("MCCL_", "NCCL_"))
    }
    text = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
