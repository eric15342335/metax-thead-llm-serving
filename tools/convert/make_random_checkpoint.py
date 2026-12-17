"""Build a random safetensors checkpoint with the tensor layout of a W4A8 index.

The output has the same tensor names, dtypes and shapes as the source checkpoint, split
into the same shards, so a loader can be smoke-tested without the real weights. The
values are random bytes: the output is for smoke tests only and has no meaning as a
model.

Inputs:
  --index    the index JSON of the source checkpoint; its "weight_map" maps each tensor
             name to the shard file that holds it.
  --headers  a JSON object that maps each readable shard file to its safetensors header
             (tensor name -> dtype, shape, data_offsets).

A tensor whose shard header was unreadable has no entry in --headers. Its dtype and
shape come from the tensor with the same name template in the nearest layer. The
template replaces every digit except digits right after a "w", so w1, w2 and w3 stay
distinct.

Usage (run on the node with python3 -I):
  python3 -I make_random_checkpoint.py --index INDEX.json --headers HEADERS.json \
      --out OUT_DIR [--workers 32]

The defaults are the paths used for the DeepSeek-V4.1-Flash-1214-W4A8 run. --out is an
example: point it at any writable directory, such as a RAM filesystem for a smoke test.

Known limit, not fixed: the total bytes do not match the official index total. The run
with the official W4A8 index wrote 500,847,746,408 bytes, which is 28,139,251 bytes
short of the official 500,875,885,659. The gap is probably caused by the tensors whose
shapes were inferred for the eight shards with unreadable headers. Those inferred
shapes have not been checked against the real files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
from collections import defaultdict
from collections.abc import Mapping, Sequence
from multiprocessing import Pool
from typing import Any

DEFAULT_INDEX = "/root/_w4a8.index.json"
DEFAULT_HEADERS = "/root/_ds41_w4a8_headers.json"
DEFAULT_OUT = "/dev/shm/dsv41-random/DeepSeek-V4.1-Flash-1214-W4A8"
DEFAULT_WORKERS = 32
OFFICIAL_TOTAL = 500_875_885_659
CHUNK = 256 << 20
ITEM = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "I32": 4,
}


def tmpl(name: str) -> str:
    """The name template: digits become '#', except digits right after a w."""
    return re.sub(r"(?<![wW])\d+", "#", name)


def layer(name: str) -> int:
    """The layer number in a tensor name, or -1 when the name has none."""
    match = re.search(r"layers\.(\d+)\.", name)
    return int(match.group(1)) if match else -1


def nearest_name(candidates: list[str], own: int) -> str:
    """The candidate in the layer closest to own; the first one when own is -1."""
    return min(candidates, key=lambda x: abs(layer(x) - own) if own >= 0 else 0)


def infer_info(
    weight_map: Mapping[str, str], have: Mapping[str, Any]
) -> dict[str, Any]:
    """The dtype and shape of every tensor in weight_map.

    A tensor missing from have takes the info of the tensor with the same template in
    the nearest layer.
    """
    by_template: defaultdict[str, list[str]] = defaultdict(list)
    for name in have:
        by_template[tmpl(name)].append(name)

    info: dict[str, Any] = {}
    cache: dict[tuple[str, int], Any] = {}
    for name in weight_map:
        if name in have:
            info[name] = have[name]
            continue
        key = (tmpl(name), layer(name))
        if key not in cache:
            candidates = by_template.get(tmpl(name))
            if not candidates:
                raise SystemExit(f"no shape for {name}")
            cache[key] = have[nearest_name(candidates, layer(name))]
        info[name] = cache[key]
    return info


def nbytes(info: Mapping[str, Any]) -> int:
    """The data size of a tensor in bytes."""
    size: int = math.prod(info["shape"]) * ITEM[info["dtype"]]
    return size


def fill(dtype: str, n: int) -> bytes:
    """n bytes of finite random data for dtype (C-speed byte ops only)."""
    if dtype in ("BF16", "F16", "F32"):
        data = bytearray(os.urandom(n))
        if dtype == "BF16":  # hi byte at odd offsets: exponent ~2^-7, positive
            data[1::2] = b"\x3c" * (n // 2)
        elif dtype == "F16":  # hi byte: exponent ~2^-4, positive
            data[1::2] = b"\x2c" * (n // 2)
        else:  # F32: top byte, exponent ~2^-7
            data[3::4] = b"\x3c" * (n // 4)
        return bytes(data)
    if dtype == "F8_E4M3":  # avoid NaN encodings 0x7f / 0xff
        return os.urandom(n).translate(bytes.maketrans(b"\x7f\xff", b"\x7e\xfe"))
    if dtype == "F8_E8M0":  # scale exponent byte 127 = 1.0
        return b"\x7f" * n
    return os.urandom(n)  # I8 / U8 / I32 packed bit patterns


def write_shard(job: tuple[str, dict[str, Any], str]) -> int:
    """Write one shard: a safetensors header, then random data. Return its data bytes.

    The job holds the shard file name, its tensors (name -> info) and the output
    folder. Passing them in keeps the function usable in a spawned worker process.
    """
    shard, tensors, out_dir = job
    header: dict[str, Any] = {}
    offset = 0
    for name in sorted(tensors):
        info = tensors[name]
        size = nbytes(info)
        header[name] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [offset, offset + size],
        }
        offset += size
    header["__metadata__"] = {"format": "pt"}
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    with open(os.path.join(out_dir, shard), "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for name in sorted(tensors):
            info = tensors[name]
            left = nbytes(info)
            while left:
                k = min(CHUNK, left)
                f.write(fill(info["dtype"], k))
                left -= k
    print(shard, len(tensors), offset, flush=True)
    return offset


def load_inputs(
    index_path: str, headers_path: str
) -> tuple[dict[str, str], dict[str, Any]]:
    """The weight_map of the index, and the tensor infos of every readable header."""
    with open(index_path, encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    with open(headers_path, encoding="utf-8") as f:
        headers: dict[str, dict[str, Any]] = json.load(f)
    have: dict[str, Any] = {}
    for shard_header in headers.values():
        have.update(shard_header)
    return weight_map, have


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments, write the shards in parallel and write the index."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", default=DEFAULT_INDEX, help="source index JSON")
    parser.add_argument("--headers", default=DEFAULT_HEADERS, help="header JSON")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args(argv)

    weight_map, have = load_inputs(args.index, args.headers)
    info = infer_info(weight_map, have)
    groups: defaultdict[str, dict[str, Any]] = defaultdict(dict)
    for name, shard in weight_map.items():
        groups[shard][name] = info[name]

    os.makedirs(args.out, exist_ok=True)
    jobs = [(shard, groups[shard], args.out) for shard in sorted(groups)]
    with Pool(args.workers) as pool:
        total = sum(pool.map(write_shard, jobs, chunksize=1))

    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    with open(
        os.path.join(args.out, "model.safetensors.index.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(index, f, indent=2)
    print("TOTAL_BYTES", total, "official 1214 index total", OFFICIAL_TOTAL, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
