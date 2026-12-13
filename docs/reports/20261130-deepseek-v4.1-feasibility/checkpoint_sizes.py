"""Measure a safetensors checkpoint on ModelScope without downloading its weights.

Fetches only each shard's header (an 8-byte length, then a JSON table of tensor
names, dtypes, shapes and byte offsets) with HTTP range requests, then sums the
bytes per tensor group.

Usage:
  python -I checkpoint_sizes.py --headers DIR
      [--repo ORG/NAME --revision SHA --shards N]
With --repo, missing headers are downloaded into DIR first; without it, DIR is
only read.
"""

import argparse
import json
import struct
import urllib.request
from collections import Counter
from pathlib import Path

GIB = 2**30


def fetch_header(url: str, dest: Path) -> None:
    """Save the JSON header of the safetensors file at url."""

    def read_range(start: int, end: int) -> bytes:
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data: bytes = response.read()
            return data

    (length,) = struct.unpack("<Q", read_range(0, 7))
    dest.write_bytes(read_range(8, 8 + length - 1))


def group_of(name: str) -> str:
    """Name of the size group a tensor belongs to."""
    if "engram.embed" in name:
        group = "engram_table"
    elif "engram" in name:
        group = "engram_other"
    elif name.startswith("mtp") or "dspark" in name:
        group = "mtp_dspark"
    elif "vision" in name or name.startswith("visual") or "aligner" in name:
        group = "vision"
    elif ".experts." in name:
        group = "routed_experts"
    elif name.startswith(("embed", "head")) or "lm_head" in name:
        group = "embed_head"
    else:
        group = "other_dense"
    return group


def summarize(header_dir: Path) -> dict[str, int]:
    """Bytes per group over every header in header_dir."""
    totals: Counter[str] = Counter()
    for path in sorted(header_dir.glob("*.safetensors.json")):
        for name, info in json.loads(path.read_text(encoding="utf-8")).items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            totals[group_of(name)] += end - start
    return dict(totals)


def main() -> None:
    """Parse the arguments and print the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers", type=Path, required=True)
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--shards", type=int, default=48)
    args = parser.parse_args()
    args.headers.mkdir(parents=True, exist_ok=True)
    if args.repo:
        base = f"https://modelscope.cn/models/{args.repo}/resolve/{args.revision}"
        for index in range(1, args.shards + 1):
            shard = f"model-{index:05d}-of-{args.shards:05d}.safetensors"
            dest = args.headers / f"{shard}.json"
            if not dest.exists():
                fetch_header(f"{base}/{shard}", dest)
    totals = summarize(args.headers)
    grand = sum(totals.values())
    print(f"{'total':16s} {grand / 1e9:9.2f} GB {grand / GIB:9.2f} GiB")
    for group, size in sorted(totals.items(), key=lambda item: -item[1]):
        print(f"{group:16s} {size / 1e9:9.2f} GB {size / GIB:9.2f} GiB")
    print(json.dumps({"total_bytes": grand, "bytes_by_group": totals}))


if __name__ == "__main__":
    main()
