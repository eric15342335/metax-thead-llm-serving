"""Bounded CPU and GPU microbenchmarks; never modifies or deletes existing files."""
import argparse
import datetime
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch


def timed(fn, repeat=5, warmup=2, sync=lambda: None):
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(repeat):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        samples.append(time.perf_counter() - start)
    return {"median_s": statistics.median(samples), "samples_s": samples}


def gemm(device, dtype, size, repeat=5):
    a = torch.ones((size, size), dtype=dtype, device=device)
    b = torch.ones_like(a)
    c = torch.empty_like(a)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    result = timed(lambda: torch.mm(a, b, out=c), repeat=repeat, sync=sync)
    assert bool(torch.isfinite(c).all()), "nonfinite GEMM output"
    assert float((c.float() - size).abs().max()) < 0.01, "GEMM numerical check failed"
    result.update(dtype=str(dtype), n=size, tflops=2 * size**3 / result["median_s"] / 1e12,
                  correctness="all entries equal matrix dimension", bytes_per_matrix=a.numel() * a.element_size())
    return result


def gpu(index):
    torch.set_num_threads(8)
    device = torch.device("cuda", index)
    torch.cuda.set_device(index)
    torch.backends.cuda.matmul.allow_tf32 = False
    sync = lambda: torch.cuda.synchronize(device)
    result = {"index": index, "name": torch.cuda.get_device_name(index), "tests": {}, "errors": {}}
    props = torch.cuda.get_device_properties(index)
    result["total_memory_bytes"] = props.total_memory
    count = 256 * 1024 * 1024
    src = torch.ones(count, dtype=torch.uint8, device=device)
    dst = torch.empty_like(src)
    for name, fn, byte_count in [
        ("device_copy", lambda: dst.copy_(src), count * 2),
        ("device_fill", lambda: dst.fill_(7), count),
    ]:
        try:
            measured = timed(fn, repeat=7, sync=sync)
            measured.update(buffer_bytes=count, counted_bytes=byte_count,
                            gbps=byte_count / measured["median_s"] / 1e9)
            assert int(dst[0]) == (1 if name == "device_copy" else 7)
            result["tests"][name] = measured
        except Exception as exc:
            result["errors"][name] = repr(exc)
    try:
        host = torch.ones(count, dtype=torch.uint8, pin_memory=True)
        returned = torch.empty_like(host, pin_memory=True)
        h2d = timed(lambda: dst.copy_(host, non_blocking=True), repeat=7, sync=sync)
        d2h = timed(lambda: returned.copy_(dst, non_blocking=True), repeat=7, sync=sync)
        assert torch.equal(host, returned), "PCIe copy numerical check failed"
        for name, measured in [("pinned_h2d", h2d), ("pinned_d2h", d2h)]:
            measured.update(buffer_bytes=count, counted_bytes=count,
                            gbps=count / measured["median_s"] / 1e9)
            result["tests"][name] = measured
    except Exception as exc:
        result["errors"]["host_device_copy"] = repr(exc)
    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        try:
            result["tests"][str(dtype)] = gemm(device, dtype, 4096, repeat=7)
        except Exception as exc:
            result["errors"][str(dtype)] = repr(exc)
    result["allocated_peak_bytes"] = torch.cuda.max_memory_allocated(index)
    return result


def cpu():
    result = {"gemm": [], "sha256": {}}
    for threads in [1, 8, 32, 64]:
        torch.set_num_threads(threads)
        measured = gemm(torch.device("cpu"), torch.float32, 4096)
        measured.update(threads=threads)
        result["gemm"].append(measured)
    data = b"a" * (64 * 1024 * 1024)
    expected = hashlib.sha256(data).digest()
    measured = timed(lambda: hashlib.sha256(data).digest(), repeat=7)
    assert hashlib.sha256(data).digest() == expected
    measured.update(buffer_bytes=len(data), gbps=len(data) / measured["median_s"] / 1e9,
                    digest=expected.hex(), threads=1)
    result["sha256"] = measured
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "torch": torch.__version__, "python_threads": torch.get_num_threads(),
              "flops_convention": "2*N**3 for square GEMM", "tf32_allowed": False}
    try:
        result["cpu" if args.cpu else "gpu"] = cpu() if args.cpu else gpu(args.gpu)
    except Exception as exc:
        result["fatal_error"] = repr(exc)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
