"""Audit the converted GLM W8A8 checkpoint on the tenant share."""

import argparse
import importlib
from pathlib import Path
from typing import Any

from method2_convert import (
    SCALE,
    SHARDS,
    TARGET,
    SafetensorEntry,
    header,
    read_json,
    reference,
)


def verify_tensor(
    key: str, entry: SafetensorEntry, allowed: set[str], stored: Any, torch: Any
) -> None:
    """Validate storage dtype and finite values for one tensor."""
    dtype = entry["dtype"]
    if dtype not in allowed:
        raise ValueError(f"Bad dtype: {key} {dtype}")
    if dtype != "I8" and not torch.isfinite(stored.get_tensor(key)).all():
        raise ValueError(f"Nonfinite values: {key}")


def inspect_shards(
    scales: set[str],
    weights: set[str],
) -> tuple[dict[str, str], dict[str, list[int]], int]:
    """Inspect tensor values and collect the complete output inventory."""
    safe_open = importlib.import_module("safetensors").safe_open
    torch = importlib.import_module("torch")
    found = {}
    shapes = {}
    total = 0
    for shard in SHARDS:
        path = TARGET / shard
        with safe_open(path, framework="pt", device="cpu") as stored:
            for key, entry in header(path).items():
                allowed = {"I8"} if key in weights else {"F32", "BF16"}
                if key in scales:
                    allowed = {"F32"}
                if key in found:
                    raise ValueError(f"Duplicate tensor: {key}")
                verify_tensor(key, entry, allowed, stored, torch)
                if key in scales or key in weights:
                    shapes[key] = entry["shape"]
                total += entry["data_offsets"][1] - entry["data_offsets"][0]
                found[key] = shard
    return found, shapes, total


def verify_shapes(scales: set[str], shapes: dict[str, list[int]]) -> None:
    """Match one FP32 scale per output channel."""
    for key in scales:
        weight = key.removesuffix(SCALE) + ".weight"
        if shapes[key] != [shapes[weight][0], 1]:
            raise ValueError(f"Wrong scale shape: {key}")


def audit(reference_dir: Path) -> None:
    """Check exact keys, dtypes, scale shapes, index and finite values."""
    config, expected, _ = reference(reference_dir)
    if read_json(TARGET / "config.json")["quantization_config"] != config:
        raise ValueError("Target quantization configuration differs from reference")
    index = read_json(TARGET / "model.safetensors.index.json")
    scales = {key for key in expected if key.endswith(SCALE)}
    weights = {key.removesuffix(SCALE) + ".weight" for key in scales}
    if {path.name for path in TARGET.glob("*.safetensors")} != set(SHARDS):
        raise ValueError("Unexpected output shard set")
    found, shapes, total = inspect_shards(scales, weights)
    verify_shapes(scales, shapes)
    if (set(found), index["weight_map"]) != (expected, found):
        raise ValueError("Tensor/index/reference coverage mismatch")
    if total != index["metadata"]["total_size"]:
        raise ValueError("Payload size differs from index")
    print(
        f"shards={len(SHARDS)} tensors={len(found)} scales={len(scales)} "
        f"payload_bytes={total} float8=0 nonfinite=0"
    )


def main() -> None:
    """Run the read-only output audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=Path(__file__).parent / "thead_ref"
    )
    audit(parser.parse_args().reference)


if __name__ == "__main__":
    main()
