"""Test the random checkpoint generator on a tiny synthetic index and header."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any

import make_random_checkpoint as mrc

INDEX_WEIGHT_MAP = {
    "layers.0.ffn.w1.weight": "model-00001.safetensors",
    "layers.0.ffn.w2.weight": "model-00001.safetensors",
    "layers.1.ffn.w1.weight": "model-00002.safetensors",
    "layers.1.ffn.w2.weight": "model-00002.safetensors",
    "layers.1.ffn.w1.scale": "model-00002.safetensors",
}

# Shard model-00001 is readable; its tensors are the only ones with known shapes.
HEADERS = {
    "model-00001.safetensors": {
        "layers.0.ffn.w1.weight": {
            "dtype": "F8_E4M3",
            "shape": [4, 2],
            "data_offsets": [0, 8],
        },
        "layers.0.ffn.w2.weight": {
            "dtype": "BF16",
            "shape": [3, 5],
            "data_offsets": [8, 38],
        },
        "layers.0.ffn.w1.scale": {
            "dtype": "F8_E8M0",
            "shape": [4, 1],
            "data_offsets": [38, 42],
        },
    },
}

# Expected (dtype, shape) per tensor: layer 1 takes the same-template tensor of layer 0,
# and w2 never takes w1's shape.
EXPECTED = {
    "layers.0.ffn.w1.weight": ("F8_E4M3", [4, 2]),
    "layers.0.ffn.w2.weight": ("BF16", [3, 5]),
    "layers.1.ffn.w1.weight": ("F8_E4M3", [4, 2]),
    "layers.1.ffn.w2.weight": ("BF16", [3, 5]),
    "layers.1.ffn.w1.scale": ("F8_E8M0", [4, 1]),
}


SHARDS = ("model-00001.safetensors", "model-00002.safetensors")


def read_header(path: Path) -> dict[str, Any]:
    """The JSON header of a safetensors file, without the __metadata__ entry."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header: dict[str, Any] = json.loads(f.read(size))
    header.pop("__metadata__")
    return header


def generate(root: Path) -> Path:
    """Run the generator on the fixtures under root and return its output folder."""
    index = root / "index.json"
    headers = root / "headers.json"
    out = root / "out"
    index.write_text(json.dumps({"weight_map": INDEX_WEIGHT_MAP}), encoding="utf-8")
    headers.write_text(json.dumps(HEADERS), encoding="utf-8")
    status = mrc.main(
        [
            "--index",
            str(index),
            "--headers",
            str(headers),
            "--out",
            str(out),
            "--workers",
            "1",
        ]
    )
    if status != 0:
        raise AssertionError(f"generator exited with {status}")
    return out


def check_contiguous(
    test: unittest.TestCase, path: Path, header: dict[str, Any]
) -> None:
    """The offsets of one shard are contiguous from 0 and the file holds its data."""
    offsets = sorted(v["data_offsets"] for v in header.values())
    test.assertEqual(offsets[0][0], 0)
    for (_, end), (start, _) in zip(offsets, offsets[1:], strict=False):
        test.assertEqual(end, start)
    data_size = offsets[-1][1]
    # 8-byte length prefix, then the padded JSON header, then the data.
    header_size = path.stat().st_size - data_size - 8
    test.assertGreaterEqual(header_size, 0)
    test.assertEqual(header_size % 8, 0)


class TemplateTest(unittest.TestCase):
    """The name template keeps w1, w2 and w3 apart and replaces other digits."""

    def test_w_digits_are_kept(self) -> None:
        """Digits after a w stay in the template; other digits become '#'."""
        self.assertEqual(mrc.tmpl("layers.3.ffn.w1.weight"), "layers.#.ffn.w1.weight")
        self.assertNotEqual(mrc.tmpl("layers.3.ffn.w1"), mrc.tmpl("layers.3.ffn.w2"))
        self.assertNotEqual(mrc.tmpl("a.w3"), mrc.tmpl("a.w2"))
        self.assertEqual(mrc.tmpl("layers.10.attn.kv2"), "layers.#.attn.kv#")

    def test_layer_number(self) -> None:
        """The layer number is read from layers.N, and -1 when there is none."""
        self.assertEqual(mrc.layer("layers.12.ffn.w1"), 12)
        self.assertEqual(mrc.layer("embed.weight"), -1)


class WriteCheckpointTest(unittest.TestCase):
    """A synthetic index and header produce shards whose headers match."""

    def test_headers_match_expected_layout(self) -> None:
        """Names, dtypes, shapes and offsets match; the index total is right."""
        with tempfile.TemporaryDirectory() as tmp:
            out = generate(Path(tmp))
            written: dict[str, Any] = {}
            for shard in SHARDS:
                header = read_header(out / shard)
                check_contiguous(self, out / shard, header)
                written.update(header)
            self.assertEqual(set(written), set(EXPECTED))
            for name, (dtype, shape) in EXPECTED.items():
                self.assertEqual(written[name]["dtype"], dtype, name)
                self.assertEqual(written[name]["shape"], shape, name)

            index_out = json.loads(
                (out / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            expected_total = sum(
                mrc.nbytes({"dtype": d, "shape": s}) for d, s in EXPECTED.values()
            )
            self.assertEqual(index_out["metadata"]["total_size"], expected_total)
            self.assertEqual(index_out["weight_map"], INDEX_WEIGHT_MAP)


if __name__ == "__main__":
    unittest.main()
