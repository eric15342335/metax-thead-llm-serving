"""Exact KDA tensor payload arithmetic; not a production VRAM sizing promise."""

import json
import struct
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, cast


def checkpoint_payload(directory: Path) -> dict[str, int]:
    """Count tensor payload from RAM-file headers, excluding container headers."""
    totals: dict[str, int] = {}
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if length > 64 * 1024**2:
                raise ValueError("Unexpected safetensors header size")
            header = cast(dict[str, Any], json.loads(stream.read(length)))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            group = "mtp" if ".layers.45." in name else "other"
            totals[group] = totals.get(group, 0) + int(end) - int(start)
    return totals


def state_bytes(slots: int) -> dict[str, int]:
    """Calculate this checkpoint's TP8 FP32 state and BF16 convolution payloads."""
    layers, heads, ranks, dimension, kernel = 34, 64, 8, 128, 4
    temporal = layers * slots * (heads // ranks) * dimension**2 * 4
    convolution = layers * slots * (kernel - 1) * 3 * (heads // ranks) * dimension * 2
    return {
        "slots": slots,
        "temporal_bytes_per_rank": temporal,
        "convolution_bytes_per_rank": convolution,
        "total_bytes_per_rank": temporal + convolution,
        "total_bytes_tp8": (temporal + convolution) * ranks,
    }


def main() -> None:
    """Print exact fractions and byte counts for explicitly defined slot budgets."""
    one = state_bytes(1)
    assert one["temporal_bytes_per_rank"] == 17_825_792
    assert one["convolution_bytes_per_rank"] == 626_688
    assert (
        state_bytes(1010)["total_bytes_per_rank"] == one["total_bytes_per_rank"] * 1010
    )
    results = []
    for slots in (1, 2, 6, 1010):
        result: dict[str, int | str] = dict(state_bytes(slots))
        result["exact_gib_per_rank"] = str(
            Fraction(state_bytes(slots)["total_bytes_per_rank"], 1024**3)
        )
        results.append(result)
    print(json.dumps(results, indent=2))
    tokens, layers, page, width, index_width, pooling = 1_048_576, 11, 256, 512, 128, 4
    logical_kv = layers * tokens * width * 2
    logical_index = layers * (tokens // pooling) * (index_width + 4)
    physical_kv = layers * (tokens + page) * width * 2
    physical_index = layers * ((tokens + page + 1) // page) * (page // pooling) * 132
    print(
        json.dumps(
            {
                "logical_kv_bytes_per_rank": logical_kv,
                "logical_index_bytes_per_rank": logical_index,
                "logical_cache_plus_one_state_per_rank": (
                    logical_kv + logical_index + one["total_bytes_per_rank"]
                ),
                "padded_main_and_index_bytes_per_rank": physical_kv + physical_index,
                "padded_cache_plus_six_states_per_rank": (
                    physical_kv
                    + physical_index
                    + state_bytes(6)["total_bytes_per_rank"]
                ),
                "deepseek_prior_physical_cache_bytes_per_rank": 5786 * 1_594_624,
                "deepseek_prior_estimator_bytes_per_rank": 5786 * 1_672_704,
            },
            indent=2,
        )
    )
    if len(sys.argv) == 2:
        print(json.dumps(checkpoint_payload(Path(sys.argv[1])), indent=2))


if __name__ == "__main__":
    main()
