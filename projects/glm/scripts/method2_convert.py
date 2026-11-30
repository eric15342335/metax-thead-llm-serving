"""Convert finalized GLM FP8 shards to reference-compatible W8A8."""

import argparse
import importlib
import json
import os
import re
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

SCALE = ".weight_scale"
INVERSE = ".weight_scale_inv"
LINEAR = re.compile(
    r"model\.language_model\.layers\.\d+\."
    r"(?:mlp\.(?:(?:experts\.\d+|shared_experts)\.)?"
    r"(?:gate_proj|up_proj|down_proj)|"
    r"self_attn\.(?:q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj))"
)
SHARDS = tuple(f"model-{number:05d}-of-00062.safetensors" for number in range(1, 63))
# The checkpoint folder on the server (MODEL_STORE in server.env).
BASE = Path(os.environ.get("MODEL_STORE", "MODEL_STORE-not-set"))
SOURCE = BASE / "orca-glm-5.3-flash-fp8"
TARGET = BASE / "orca-glm-5.3-flash-w8a8-int8"
FP8 = {"F8_E4M3", "F8_E5M2"}


WORKER_LOCATIONS: dict[str, str] = {}
WORKER_IGNORE: set[str] = set()


class SafetensorEntry(TypedDict):
    """Tensor metadata stored in a safetensors header."""

    dtype: str
    shape: list[int]
    data_offsets: list[int]


class PoolSettings(NamedTuple):
    """Process and Torch thread limits."""

    workers: int
    threads: int


class ShardResult(NamedTuple):
    """Small result passed back to the coordinator."""

    shard: str
    keys: tuple[str, ...]
    size: int
    converted: int
    skipped: int
    wall: float
    cpu: float
    rss: int


def read_json(path: Path) -> dict[str, Any]:
    """Read a metadata object."""
    return dict(json.loads(path.read_text(encoding="utf-8")))


def header(path: Path) -> dict[str, SafetensorEntry]:
    """Read only the safetensors header."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000:
            raise ValueError(f"Invalid header length: {path}")
        entries: dict[str, SafetensorEntry] = json.loads(stream.read(size))
    entries.pop("__metadata__", None)
    return entries


def quantized(key: str, ignore: set[str]) -> bool:
    """Select supported linear modules outside the reference exclusions."""
    module, _, suffix = key.rpartition(".")
    return (
        suffix == "weight" and module not in ignore and bool(LINEAR.fullmatch(module))
    )


def reference(path: Path) -> tuple[dict[str, Any], set[str], set[str]]:
    """Verify classification independently against reference index keys."""
    config = read_json(path / "config.json")["quantization_config"]
    keys = set(read_json(path / "model.safetensors.index.json")["weight_map"])
    ignore = set(config["ignore"])
    actual = {key for key in keys if key.endswith(SCALE)}
    predicted = {
        key.removesuffix(".weight") + SCALE for key in keys if quantized(key, ignore)
    }
    excluded = {name for name in ignore if f"{name}{SCALE}" not in actual}
    misses, extras = actual - predicted, predicted - actual
    print(
        f"scales={len(actual & predicted)}/{len(actual)} misses={len(misses)} "
        f"false_positives={len(extras)} exclusions={len(excluded)}/{len(ignore)}"
    )
    if misses or extras or len(actual) != 37338 or len(excluded) != 676:
        raise ValueError(
            f"Reference mismatch: {sorted(misses)[:5]} {sorted(extras)[:5]}"
        )
    return config, keys, ignore


def transform(weight: Any, inverse: Any, quantize: bool) -> tuple[Any, Any]:
    """Decode the FP8 grid in bounded FP32 row blocks."""
    torch = importlib.import_module("torch")
    rows, cols = weight.shape
    expected = ((rows + 127) // 128, (cols + 127) // 128)
    if tuple(inverse.shape) != expected:
        raise ValueError(f"Expected scale grid {expected}, got {inverse.shape}")
    dtype = torch.int8 if quantize else torch.bfloat16
    result = torch.empty((rows, cols), dtype=dtype, device="cpu")
    scale = torch.empty((rows, 1), dtype=torch.float32) if quantize else None
    for start in range(0, rows, 128):
        stop = min(start + 128, rows)
        factor = inverse[start // 128].float().repeat_interleave(128)[:cols]
        block = weight[start:stop].float().mul_(factor)
        if scale is None:
            result[start:stop] = block
        else:
            channel = (block.abs().amax(dim=1, keepdim=True) / 127).clamp_min_(1e-12)
            result[start:stop] = block.div_(channel).round_().clamp_(-127, 127)
            scale[start:stop] = channel
    return result, scale


def inverse_scale(shard: str, source: Any, key: str, location: str) -> Any:
    """Read a local inverse scale or open its shard from the source index."""
    if location not in SHARDS:
        raise ValueError(f"Invalid scale location for {key}: {location}")
    if location == shard:
        return source.get_tensor(key)
    safe_open = importlib.import_module("safetensors").safe_open
    with safe_open(SOURCE / location, framework="pt", device="cpu") as scale_shard:
        return scale_shard.get_tensor(key)


def convert_shard(
    shard: str,
    dry_run: bool,
) -> tuple[dict[str, Any], int, int]:
    """Build one output shard in RAM, reading adjacent scales by index as needed."""
    safe_open = importlib.import_module("safetensors").safe_open
    path = SOURCE / shard
    output = {}
    converted = skipped = 0
    with safe_open(path, framework="pt", device="cpu") as source:
        for key, entry in header(path).items():
            if key.endswith(INVERSE):
                continue
            eligible = quantized(key, WORKER_IGNORE)
            inverse_key = key.removesuffix(".weight") + INVERSE
            if entry["dtype"] in FP8:
                scale_shard = WORKER_LOCATIONS.get(inverse_key)
                if scale_shard is None and dry_run:
                    skipped += 1
                    continue
                if scale_shard is None:
                    raise ValueError(f"Missing scale for {key}")
                result, scale = transform(
                    source.get_tensor(key),
                    inverse_scale(shard, source, inverse_key, scale_shard),
                    eligible,
                )
                converted += 1
            else:
                if eligible:
                    raise ValueError(f"Expected FP8 source weight: {key}")
                result, scale = source.get_tensor(key), None
            output[key] = result
            if scale is not None:
                output[key.removesuffix(".weight") + SCALE] = scale
    return output, converted, skipped


def source_map() -> dict[str, str]:
    """Require the complete finalized source and its index."""
    if not all((SOURCE / shard).is_file() for shard in SHARDS):
        raise ValueError("Source gate closed")
    config = read_json(SOURCE / "config.json")
    if config["quantization_config"]["weight_block_size"] != [128, 128]:
        raise ValueError("Unsupported source FP8 block size")
    locations: dict[str, str] = read_json(SOURCE / "model.safetensors.index.json")[
        "weight_map"
    ]
    if set(locations.values()) != set(SHARDS):
        raise ValueError("Source index does not cover all finalized shards")
    return locations


def initialize_worker(
    locations: dict[str, str],
    ignore: set[str],
    threads: int,
) -> None:
    """Install read-only conversion metadata and cap Torch CPU threads."""
    WORKER_LOCATIONS.update(locations)
    WORKER_IGNORE.update(ignore)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    importlib.import_module("torch").set_num_threads(threads)


def run_shard(shard: str, *, dry_run: bool) -> ShardResult:
    """Return small metadata to the parent. Keep tensor buffers in the worker."""
    start = time.perf_counter()
    cpu = time.process_time()
    output, converted, skipped = convert_shard(shard, dry_run)
    size = sum(value.numel() * value.element_size() for value in output.values())
    if not dry_run:
        save_file = importlib.import_module("safetensors.torch").save_file
        save_file(output, TARGET / f"{shard}.part", metadata={"format": "pt"})
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    rss = next(
        int(line.split()[1])
        for line in status.splitlines()
        if line.startswith("VmHWM:")
    )
    return ShardResult(
        shard,
        tuple(output),
        size,
        converted,
        skipped,
        time.perf_counter() - start,
        time.process_time() - cpu,
        rss,
    )


def run_pool(
    shards: tuple[str, ...],
    locations: dict[str, str],
    ignore: set[str],
    settings: PoolSettings,
    *,
    dry_run: bool,
) -> Iterator[ShardResult]:
    """Yield metadata in shard order while limiting active tensor buffers."""
    with ProcessPoolExecutor(
        max_workers=min(settings.workers, len(shards)),
        mp_context=get_context("spawn"),
        initializer=initialize_worker,
        initargs=(locations, ignore, settings.threads),
    ) as pool:
        yield from pool.map(partial(run_shard, dry_run=dry_run), shards)


def publish(keys: set[str], ignore: set[str], settings: PoolSettings) -> None:
    """Publish complete shard files in numeric order, with the index last."""
    locations = source_map()
    if not TARGET.is_dir() or any(TARGET.iterdir()):
        raise ValueError("Expected an empty tenant-share destination")
    predicted = {key for key in locations if not key.endswith(INVERSE)}
    predicted |= {
        key.removesuffix(".weight") + SCALE
        for key in predicted
        if quantized(key, ignore)
    }
    if predicted != keys:
        raise ValueError(
            f"Source/reference tensor mismatch: missing={len(keys - predicted)} "
            f"extra={len(predicted - keys)}"
        )
    with (TARGET / ".method2.lock").open("x", encoding="utf-8"):
        weight_map = {}
        size = 0
        for result in run_pool(SHARDS, locations, ignore, settings, dry_run=False):
            (TARGET / f"{result.shard}.part").rename(TARGET / result.shard)
            weight_map.update(dict.fromkeys(result.keys, result.shard))
            size += result.size
        if weight_map.keys() != keys:
            raise ValueError("Converted tensor keys differ from reference")
        temporary = TARGET / "model.safetensors.index.json.part"
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(
                {"metadata": {"total_size": size}, "weight_map": weight_map},
                stream,
                sort_keys=True,
            )
        temporary.rename(TARGET / "model.safetensors.index.json")
    (TARGET / ".method2.lock").unlink()


def benchmark(
    shards: tuple[str, ...], ignore: set[str], settings: PoolSettings
) -> None:
    """Read only the selected finalized files and write no checkpoint bytes."""
    locations = {key: shard for shard in shards for key in header(SOURCE / shard)}
    start = time.perf_counter()
    peaks = []
    for result in run_pool(shards, locations, ignore, settings, dry_run=True):
        print(
            f"shard={result.shard} seconds={result.wall:.3f} "
            f"cpu_seconds={result.cpu:.3f} peak_rss_kib={result.rss} "
            f"converted_fp8={result.converted} skipped_cross_shard={result.skipped} "
            f"output_tensors={len(result.keys)}"
        )
        peaks.append(result.rss)
    print(
        f"shards={len(shards)} workers={min(settings.workers, len(shards))} "
        f"threads={settings.threads} wall_seconds={time.perf_counter() - start:.3f} "
        f"sum_shard_peak_rss_kib={sum(peaks)} checkpoint_bytes_written=0"
    )


def main() -> None:
    """Validate reference, benchmark shards, or publish after the gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=Path(__file__).parent / "thead_ref"
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--verify-reference", action="store_true")
    modes.add_argument("--dry-run", choices=SHARDS, nargs="+")
    modes.add_argument("--convert", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    _, keys, ignore = reference(args.reference)
    if args.verify_reference:
        return
    settings = PoolSettings(args.workers, args.threads)
    if args.dry_run:
        benchmark(tuple(sorted(set(args.dry_run))), ignore, settings)
    else:
        publish(keys, ignore, settings)


if __name__ == "__main__":
    main()
