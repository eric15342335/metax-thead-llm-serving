"""Estimate DeepSeek V4.1 Flash weights and KV cache per GPU on PPU and C550.

Every input is a constant below with its source; change one and rerun. The
output is an estimate for planning, not a measurement: the KV figures are about
+-30 percent (see README.md).

Usage: python -I memory_estimate.py
"""

GIB = 2**30

# Measured from the checkpoint headers (checkpoint_sizes.py).
CHECKPOINT_BYTES = 510_286_023_000
ENGRAM_TABLE_BYTES = 202_760_000_000

# GPU budget at --mem-fraction-static 0.90, GiB as SGLang prints it.
# PPU: weights 69.06 + KV 16.63 on the 15 November DeepSeek V4 0731 PPU run.
# C550: 0.90 x 60.71 GiB free before weight loading (27 November GLM C550 logs).
BUDGET_GIB = {"PPU": 69.06 + 16.63, "C550": 0.90 * 60.71}
GPU_TOTAL_GIB = {"PPU": 96.0, "C550": 63.59}
# Assumption: vision tower, norms and small dense parts are copied to every GPU.
REPLICATED_GIB = 3.0
GRAPHS_GIB = 0.5  # decode CUDA graphs, as on the V4 0731 PPU run

# Bytes per cache entry when SGLang falls back to the V4 layout (non-Blackwell GPUs):
# 448 FP8 nope + 64 BF16 rope + scales = 584; FP8 indexer key 128 + 4 = 132.
MAIN_ENTRY, INDEX_ENTRY, SWA_RATIO = 584, 132, 0.1


def v41_bytes_per_token() -> float:
    """Cache bytes per context token per GPU for V4.1, before calibration.

    Compressed KV is stored only by kv_source layers 2, 8, 14 (ratio 2) and 20
    (ratio 1); indexer keys by layers 2, 8, 14 (ratio 2) and 20, 24, 28, 32, 36
    (ratio 1); the sliding-window pool is SWA_RATIO of the context over 40 layers.
    """
    compressed = (3 * 0.5 + 1) * MAIN_ENTRY
    index = (3 * 0.5 + 5) * INDEX_ENTRY
    swa = SWA_RATIO * 40 * MAIN_ENTRY
    return compressed + index + swa


def v4_calibration() -> float:
    """Measured / computed bytes per token for V4 0731 on PPU (same pool logic)."""
    computed = SWA_RATIO * 44 * MAIN_ENTRY + 21 * 0.25 * (MAIN_ENTRY + INDEX_ENTRY)
    computed += 20 / 128 * MAIN_ENTRY
    # KV GiB / max_total_num_tokens, both from the server log.
    measured = 16.63 * GIB / 2_035_712
    return measured / computed


def main() -> None:
    """Print the per-GPU table."""
    engram = ENGRAM_TABLE_BYTES / GIB
    rest = (CHECKPOINT_BYTES - ENGRAM_TABLE_BYTES) / GIB
    low_per_token = v41_bytes_per_token()
    high_per_token = low_per_token * v4_calibration()
    total = CHECKPOINT_BYTES / GIB
    print(f"checkpoint {total:.1f} GiB = engram {engram:.1f} + rest {rest:.1f}")
    print(f"cache per token per GPU: {low_per_token:.0f} to {high_per_token:.0f} bytes")
    for gpu, cards in (("PPU", 8), ("PPU", 4), ("C550", 8), ("C550", 4)):
        for on_host in (False, True):
            where = "host RAM" if on_host else "GPU"
            weights = (
                rest / cards + REPLICATED_GIB + (0.0 if on_host else engram / cards)
            )
            kv = BUDGET_GIB[gpu] - weights - GRAPHS_GIB
            label = f"{cards}x {gpu}, engram on {where}:"
            if kv <= 0:
                print(f"{label:30s} weights {weights:5.1f} GiB, does not fit")
                continue
            low = kv * GIB / high_per_token / 1e6
            high = kv * GIB / low_per_token / 1e6
            used = (weights + kv + GRAPHS_GIB) / GPU_TOTAL_GIB[gpu]
            print(
                f"{label:30s} weights {weights:5.1f} GiB, KV {kv:5.1f} GiB, "
                f"context {low:.1f}-{high:.1f} M tokens, memory used {used:.0%}"
            )
    print(f"host RAM: engram table {engram:.1f} GiB + RAM copy {total:.1f} GiB")


if __name__ == "__main__":
    main()
