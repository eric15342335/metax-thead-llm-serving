"""Bounded CPU and GPU microbenchmarks; never modifies or deletes existing files.

Defaults reproduce the 24 October audit (4096-square FP32/FP16/BF16 GEMM,
256 MiB copy and fill, pinned host copies). Optional flags add INT8 GEMM
(torch._int_mm), decode-shaped skinny GEMMs whose weight is larger than the
L2 cache, larger buffers and device-to-device copies.
"""

import argparse
import datetime
import hashlib
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch  # type: ignore[import-not-found,unused-ignore]  # pylint: disable=import-error

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
}


def timed(
    fn: Callable[[], object],
    repeat: int = 5,
    warmup: int = 2,
    sync: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Median wall time of fn, synchronizing before and after each sample."""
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


def matmul_fn(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> Callable[[], object]:
    """Matrix product into out; INT8 uses torch._int_mm with INT32 output."""
    if a.dtype == torch.int8:
        return lambda: out.copy_(torch._int_mm(a, b))  # pylint: disable=protected-access
    return lambda: torch.mm(a, b, out=out)


def gemm(
    device: torch.device, dtype: torch.dtype, size: int, repeat: int = 5
) -> dict[str, Any]:
    """Square all-ones GEMM; every output entry must equal size."""
    a = torch.ones((size, size), dtype=dtype, device=device)
    b = torch.ones_like(a)
    out_dtype = torch.int32 if dtype == torch.int8 else dtype
    c = torch.empty((size, size), dtype=out_dtype, device=device)
    sync = make_sync(device)
    result = timed(matmul_fn(a, b, c), repeat=repeat, sync=sync)
    assert bool(torch.isfinite(c.float()).all()), "nonfinite GEMM output"
    assert float((c.float() - size).abs().max()) < 0.01, "GEMM numerical check failed"
    result.update(
        dtype=str(dtype),
        n=size,
        tflops=2 * size**3 / result["median_s"] / 1e12,
        correctness="all entries equal matrix dimension",
        bytes_per_matrix=a.numel() * a.element_size(),
    )
    return result


def skinny(
    device: torch.device, dtype: torch.dtype, shape: tuple[int, int, int], repeat: int
) -> dict[str, Any]:
    """rows x k activations times a k x n weight, as in batched decoding."""
    rows, n, k = shape
    a = torch.ones((rows, k), dtype=dtype, device=device)
    weight = torch.ones((n, k), dtype=dtype, device=device).t()
    out_dtype = torch.int32 if dtype == torch.int8 else dtype
    c = torch.empty((rows, n), dtype=out_dtype, device=device)
    result = timed(matmul_fn(a, weight, c), repeat=repeat, sync=make_sync(device))
    assert float((c.float() - k).abs().max()) < 0.01, (
        "skinny GEMM numerical check failed"
    )
    weight_bytes = n * k * weight.element_size()
    result.update(
        dtype=str(dtype),
        rows=rows,
        n=n,
        k=k,
        weight_bytes=weight_bytes,
        weight_gbps=weight_bytes / result["median_s"] / 1e9,
        tflops=2 * rows * n * k / result["median_s"] / 1e12,
    )
    return result


def make_sync(device: torch.device) -> Callable[[], None]:
    """Device synchronization for CUDA-like devices; no-op on CPU."""
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    return lambda: None


def bandwidth(
    result: dict[str, Any], device: torch.device, count: int, repeat: int
) -> None:
    """On-device copy and fill, then pinned host copies."""
    sync = make_sync(device)
    src = torch.ones(count, dtype=torch.uint8, device=device)
    dst = torch.empty_like(src)

    def copy() -> object:
        return dst.copy_(src)

    def fill() -> object:
        return dst.fill_(7)

    for name, fn, byte_count, expected in [
        ("device_copy", copy, count * 2, 1),
        ("device_fill", fill, count, 7),
    ]:
        try:
            measured = timed(fn, repeat=repeat, sync=sync)
            measured.update(
                buffer_bytes=count,
                counted_bytes=byte_count,
                gbps=byte_count / measured["median_s"] / 1e9,
            )
            assert int(dst[0]) == expected
            result["tests"][name] = measured
        except Exception as exc:  # pylint: disable=broad-exception-caught
            result["errors"][name] = repr(exc)
    host_copies(result, dst, repeat, sync)


def host_copies(
    result: dict[str, Any],
    dst: torch.Tensor,
    repeat: int,
    sync: Callable[[], None],
) -> None:
    """Pinned host-to-device and device-to-host copies of dst's size."""
    count = dst.numel()
    try:
        host = torch.ones(count, dtype=torch.uint8, pin_memory=True)
        returned = torch.empty_like(host, pin_memory=True)
        h2d = timed(
            lambda: dst.copy_(host, non_blocking=True), repeat=repeat, sync=sync
        )
        d2h = timed(
            lambda: returned.copy_(dst, non_blocking=True), repeat=repeat, sync=sync
        )
        assert torch.equal(host, returned), "PCIe copy numerical check failed"
        for name, measured in [("pinned_h2d", h2d), ("pinned_d2h", d2h)]:
            measured.update(
                buffer_bytes=count,
                counted_bytes=count,
                gbps=count / measured["median_s"] / 1e9,
            )
            result["tests"][name] = measured
    except Exception as exc:  # pylint: disable=broad-exception-caught
        result["errors"]["host_device_copy"] = repr(exc)


def peer_copies(result: dict[str, Any], index: int, count: int, repeat: int) -> None:
    """Copy count bytes from this device to every other device."""
    src = torch.ones(count, dtype=torch.uint8, device=torch.device("cuda", index))
    for peer in range(torch.cuda.device_count()):
        if peer == index:
            continue
        name = f"copy_to_{peer}"
        try:
            dst = torch.empty(
                count, dtype=torch.uint8, device=torch.device("cuda", peer)
            )

            def sync(peer: int = peer) -> None:
                torch.cuda.synchronize(index)
                torch.cuda.synchronize(peer)

            def copy(dst: torch.Tensor = dst) -> object:
                return dst.copy_(src)

            measured = timed(copy, repeat=repeat, sync=sync)
            assert int(dst[-1]) == 1
            measured.update(
                buffer_bytes=count,
                can_access_peer=torch.cuda.can_device_access_peer(index, peer),
                gbps=count / measured["median_s"] / 1e9,
            )
            result["peer"][name] = measured
            del dst
        except Exception as exc:  # pylint: disable=broad-exception-caught
            result["errors"][name] = repr(exc)


def gpu(index: int, args: argparse.Namespace) -> dict[str, Any]:
    """All requested GPU tests for one device."""
    torch.set_num_threads(8)
    device = torch.device("cuda", index)
    torch.cuda.set_device(index)
    torch.backends.cuda.matmul.allow_tf32 = False
    result: dict[str, Any] = {
        "index": index,
        "name": torch.cuda.get_device_name(index),
        "tests": {},
        "errors": {},
        "skinny": [],
        "peer": {},
    }
    props = torch.cuda.get_device_properties(index)
    result["total_memory_bytes"] = props.total_memory
    count = args.buffer_mib * 1024 * 1024
    bandwidth(result, device, count, args.repeat)
    for name in args.gemm_dtypes.split(","):
        try:
            result["tests"][str(DTYPES[name])] = gemm(
                device, DTYPES[name], args.gemm_size, repeat=args.repeat
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            result["errors"][str(DTYPES[name])] = repr(exc)
    for name in args.skinny_dtypes.split(",") if args.skinny_rows else []:
        for rows in (int(value) for value in args.skinny_rows.split(",")):
            try:
                result["skinny"].append(
                    skinny(
                        device,
                        DTYPES[name],
                        (rows, args.skinny_n, args.skinny_k),
                        args.repeat,
                    )
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                result["errors"][f"skinny_{name}_{rows}"] = repr(exc)
    if args.peer:
        peer_copies(result, index, count, args.repeat)
    result["allocated_peak_bytes"] = torch.cuda.max_memory_allocated(index)
    return result


def cpu() -> dict[str, Any]:
    """CPU FP32 GEMM at several thread counts and single-thread SHA-256."""
    result: dict[str, Any] = {"gemm": [], "sha256": {}}
    for threads in [1, 8, 32, 64]:
        torch.set_num_threads(threads)
        measured = gemm(torch.device("cpu"), torch.float32, 4096)
        measured.update(threads=threads)
        result["gemm"].append(measured)
    data = b"a" * (64 * 1024 * 1024)
    expected = hashlib.sha256(data).digest()
    measured = timed(lambda: hashlib.sha256(data).digest(), repeat=7)
    measured.update(
        buffer_bytes=len(data),
        gbps=len(data) / measured["median_s"] / 1e9,
        digest=expected.hex(),
        threads=1,
    )
    result["sha256"] = measured
    return result


def main() -> None:
    """Parse arguments, run one CPU or GPU benchmark, write JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--buffer-mib", type=int, default=256)
    parser.add_argument("--gemm-size", type=int, default=4096)
    parser.add_argument("--gemm-dtypes", default="float32,float16,bfloat16")
    parser.add_argument("--skinny-rows", default="", help="e.g. 1,8,32,128,256")
    parser.add_argument("--skinny-dtypes", default="bfloat16,int8")
    parser.add_argument("--skinny-n", type=int, default=16384)
    parser.add_argument("--skinny-k", type=int, default=8192)
    parser.add_argument(
        "--peer", action="store_true", help="copy to every other device"
    )
    args = parser.parse_args()
    result: dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "torch": torch.__version__,
        "python_threads": torch.get_num_threads(),
        "flops_convention": "2*M*N*K (2*N**3 for square GEMM)",
        "tf32_allowed": False,
        "arguments": vars(args),
    }
    try:
        result["cpu" if args.cpu else "gpu"] = (
            cpu() if args.cpu else gpu(args.gpu, args)
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        result["fatal_error"] = repr(exc)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
