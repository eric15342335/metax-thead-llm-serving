"""All-reduce check across local devices, with an optional latency/bandwidth sweep.

Run with torch.distributed.run, one process per device. Without --sizes it is
the 24 October 1 MiB correctness check. --sizes adds timed BF16 all-reduces;
bus bandwidth uses the NCCL convention algbw * 2 * (n - 1) / n.
"""

import argparse
import datetime
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch  # type: ignore[import-not-found,unused-ignore]  # pylint: disable=import-error
import torch.distributed as dist  # type: ignore[import-not-found,unused-ignore]  # pylint: disable=import-error


def sweep(rank: int, sizes: list[int], iters: int) -> list[dict[str, Any]]:
    """Median all-reduce time per message size (bytes, BF16)."""
    world = dist.get_world_size()
    rows = []
    for size in sizes:
        tensor = torch.ones(
            size // 2, dtype=torch.bfloat16, device=torch.device("cuda", rank)
        )
        for _ in range(5):
            dist.all_reduce(tensor)
        torch.cuda.synchronize(rank)
        samples = []
        for _ in range(iters):
            dist.barrier()
            torch.cuda.synchronize(rank)
            start = time.perf_counter()
            dist.all_reduce(tensor)
            torch.cuda.synchronize(rank)
            samples.append(time.perf_counter() - start)
        median = statistics.median(samples)
        algbw = size / median / 1e9
        rows.append(
            {
                "bytes": size,
                "median_us": median * 1e6,
                "min_us": min(samples) * 1e6,
                "algbw_gbps": algbw,
                "busbw_gbps": algbw * 2 * (world - 1) / world,
            }
        )
    return rows


def main() -> None:
    """Correctness check, then the optional sweep; one JSON per rank."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes", default="", help="message sizes in bytes, comma-separated"
    )
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    result: dict[str, Any] = {"rank": rank, "backend": "nccl", "tensor_bytes": 1048576}
    try:
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
        tensor = torch.full(
            (262144,), float(rank + 1), device=torch.device("cuda", rank)
        )
        dist.all_reduce(tensor)
        torch.cuda.synchronize(rank)
        world = dist.get_world_size()
        expected = float(world * (world + 1) // 2)
        assert bool((tensor == expected).all()), "all-reduce numerical check failed"
        result.update(
            world_size=world, expected=expected, value=float(tensor[0]), passed=True
        )
        if args.sizes:
            sizes = [int(value) for value in args.sizes.split(",")]
            result["sweep"] = sweep(rank, sizes, args.iters)
        dist.barrier()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        result.update(passed=False, error=repr(exc))
    output = Path(args.output_dir) / f"collective-rank-{rank}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
