"""Test the W8A8 converter offline, with fake hubs serving small local checkpoints."""

import ast
import contextlib
import io
import json
import os
import shutil
import struct
import tempfile
import unittest
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import hf_to_ms_w8a8 as conv
import torch
from huggingface_hub import RepoFile
from safetensors import safe_open
from safetensors.torch import save_file

# compressed-tensors' settings for per-channel symmetric INT8 weights, as both
# references write them.
GROUPS = {
    "group_0": {
        "targets": ["Linear"],
        "weights": {
            "num_bits": 8,
            "type": "int",
            "symmetric": True,
            "strategy": "channel",
            "dynamic": False,
        },
    }
}
QUANTIZATION = {"format": "int-quantized", "config_groups": GROUPS}
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _e8m0(exponents: list[list[int]]) -> torch.Tensor:
    return torch.tensor(exponents, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def _header(path: Path) -> dict[str, SimpleNamespace]:
    """The tensors of a safetensors file, as get_safetensors_metadata reports them."""
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    return {
        key: SimpleNamespace(
            dtype=info["dtype"],
            shape=info["shape"],
            data_offsets=tuple(info["data_offsets"]),
        )
        for key, info in header.items()
    }


def _tensors(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(path, framework="pt") as file:
        return {key: file.get_tensor(key) for key in file.keys()}


class FakeHub:
    """HuggingFaceBackend and its HfApi, serving the files of one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.api = self

    def model_info(self, *_: Any, **__: Any) -> None:
        """Accept every revision."""

    def list_repo_tree(self, *_: Any, **__: Any) -> list[RepoFile]:
        """List the folder."""
        # RepoFile takes its fields as **kwargs, which mypy cannot check.
        repo_file: Any = RepoFile
        return [
            repo_file(path=path.name, size=path.stat().st_size, oid="x", lfs=None)
            for path in self.folder.iterdir()
        ]

    def get_safetensors_metadata(self, *_: Any, **__: Any) -> SimpleNamespace:
        """Read the headers of the folder's shards."""
        files = {
            path.name: SimpleNamespace(tensors=_header(path))
            for path in sorted(self.folder.glob("*.safetensors"))
        }
        weight_map = {key: name for name, file in files.items() for key in file.tensors}
        return SimpleNamespace(weight_map=weight_map, files_metadata=files)

    def download_file(self, *args: Any) -> Path:
        """Copy a file of the folder to the requested folder."""
        name, folder = args[3], Path(args[4])
        folder.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(self.folder / name, folder / name))


class FakeModelScope:
    """ModelScopeBackend: the reference's files, and an in-memory target."""

    def __init__(self, reference: Path, target: dict[str, bytes]) -> None:
        self.reference = reference
        self.target = target

    def download_file(self, *args: Any) -> Path:
        """Serve the reference's files."""
        return self.reference / str(args[3])

    def upload_file(self, *args: Any) -> None:
        """Keep the uploaded bytes."""
        self.target[args[2]] = Path(args[3]).read_bytes()

    def create_repo(self, *_: Any, **__: Any) -> None:
        """Accept the repository."""

    def list_files(self, *_: Any) -> list[SimpleNamespace]:
        """List the target."""
        return [SimpleNamespace(path=name) for name in self.target]


def _write_reference(folder: Path, weight_map: Mapping[str, str], config: Any) -> Path:
    folder.mkdir()
    index = {"metadata": {}, "weight_map": dict(weight_map)}
    (folder / conv.INDEX).write_text(json.dumps(index), encoding="utf-8")
    (folder / conv.CONFIG).write_text(json.dumps(config), encoding="utf-8")
    return folder


def _write_source(
    folder: Path, shards: list[dict[str, torch.Tensor]], config: Any
) -> Path:
    folder.mkdir()
    weight_map: dict[str, str] = {}
    for name, tensors in zip(SHARDS, shards, strict=True):
        save_file(tensors, folder / name)
        weight_map |= dict.fromkeys(tensors, name)
    (folder / conv.INDEX).write_text(json.dumps({"weight_map": weight_map}))
    (folder / conv.CONFIG).write_text(json.dumps(config), encoding="utf-8")
    card = "---\ntags:\n- BF16\n- fp8\n- FP4\n- chat\n---\n\nThe source card.\n"
    (folder / conv.README).write_text(card, encoding="utf-8")
    return folder


def _deepseek_source() -> list[dict[str, torch.Tensor]]:
    """A DeepSeek-V4-shaped checkpoint, cut down to one tensor of each kind."""
    torch.manual_seed(0)
    fp8 = torch.float8_e4m3fn
    return [
        {
            "embed.weight": torch.randn(16, 8).bfloat16(),
            "layers.0.attn.wq_a.weight": torch.randn(256, 130).to(fp8),
            "layers.0.attn.wq_a.scale": _e8m0([[120, 121], [122, 119]]),
            "layers.0.attn.wo_a.weight": torch.randn(128, 128).to(fp8),
            "layers.0.attn.wo_a.scale": _e8m0([[118]]),
            "layers.0.attn.attn_sink": torch.randn(4),
            "layers.0.ffn.gate.tid2eid": torch.arange(16).reshape(8, 2),
        },
        {
            "layers.0.ffn.experts.0.w1.weight": torch.randint(
                -128, 128, (64, 32), dtype=torch.int8
            ),
            "layers.0.ffn.experts.0.w1.scale": _e8m0([[124, 126]] * 64),
            "layers.0.ffn.gate.weight": torch.randn(4, 8).bfloat16(),
        },
    ]


def _deepseek_reference_map() -> dict[str, str]:
    first, second = SHARDS
    return {
        "embed.weight": first,
        "layers.0.attn.wq_a.weight": first,
        "layers.0.attn.wq_a.weight_scale": first,
        "layers.0.attn.wo_a.weight": first,
        "layers.0.attn.attn_sink": first,
        "layers.0.ffn.gate.tid2eid": first,
        "layers.0.ffn.experts.0.w1.weight": second,
        "layers.0.ffn.experts.0.w1.weight_scale": second,
        "layers.0.ffn.gate.weight": second,
    }


DEEPSEEK_SOURCE_CONFIG = {
    "model_type": "deepseek_v4",
    "expert_dtype": "fp4",
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    "vocab_size": 16,
}
DEEPSEEK_REFERENCE_CONFIG = {
    "model_type": "deepseek_v4",
    "expert_dtype": "int8",
    "vocab_size": 16,
    "compression_config": {"quant_method": "compressed-tensors", **QUANTIZATION},
}


@contextlib.contextmanager
def _offline(
    source: Path, reference: Path, target: dict[str, bytes], model: str
) -> Iterator[Path]:
    """Point the script at the fakes, as Colab would run it."""
    hub, ms = FakeHub(source), FakeModelScope(reference, target)
    with (
        tempfile.TemporaryDirectory() as work,
        mock.patch.multiple(
            conv,
            HuggingFaceBackend=lambda token: hub,
            ModelScopeBackend=lambda token: ms,
            sync_repositories=lambda **_: [],
            MODEL=model,
            WORK_DIR=Path(work) / "sync",
            DOWNLOAD_BYTES=1_000_000,
        ),
        mock.patch.dict(os.environ, {"HF_TOKEN": "x", "MS_TOKEN": "x"}),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        yield Path(work)


def _info(dtype: str, shape: list[int], size: int = 0) -> SimpleNamespace:
    return SimpleNamespace(dtype=dtype, shape=shape, data_offsets=(0, size))


def _plan(tensors: dict[str, SimpleNamespace], **fields: Any) -> conv.Plan:
    values: dict[str, Any] = {
        "weight_map": dict.fromkeys(tensors, "s"),
        "quantized": frozenset(),
        "config": {"quantization_config": QUANTIZATION},
        "shard_sizes": {"s": sum(info.data_offsets[1] for info in tensors.values())},
        "source_files": frozenset(),
        "tensors": tensors,
        "scales": {},
    }
    return conv.Plan(**(values | fields))


class DecodeTests(unittest.TestCase):
    """Decode FP8 and FP4 weights as DeepSeek's convert.py defines them."""

    def test_e8m0_scale(self) -> None:
        """torch reads E8M0 as 2 ** (e - 127)."""
        scale = _e8m0([[127, 128, 120, 130]]).float()
        self.assertEqual(scale.tolist(), [[1.0, 2.0, 2.0**-7, 8.0]])

    def test_fp8_blocks(self) -> None:
        """128 x 128 blocks, the last ones short when a size is not a multiple."""
        weight = (torch.randn(130, 260) * 100).to(torch.float8_e4m3fn)
        exponents = [[120, 121, 122], [123, 124, 125]]
        expected = weight.float()
        for row, scales in enumerate(exponents):
            for col, exponent in enumerate(scales):
                block = expected[
                    row * 128 : (row + 1) * 128, col * 128 : (col + 1) * 128
                ]
                block *= 2.0 ** (exponent - 127)
        decoded = conv.decode(weight, _e8m0(exponents))
        self.assertEqual(decoded.dtype, torch.float32)
        self.assertTrue(torch.equal(decoded, expected))

    def test_fp4_groups(self) -> None:
        """Two values per byte, low nibble first, one scale per 32 inputs."""
        codes = torch.zeros(2, 32, dtype=torch.uint8)
        codes[0, :2] = torch.tensor([0x21, 0xF8], dtype=torch.uint8)
        codes[1, 16] = 0x7C
        decoded = conv.decode(codes.view(torch.int8), _e8m0([[128, 127], [127, 126]]))
        self.assertEqual(decoded.shape, (2, 64))
        self.assertEqual(decoded[0, :4].tolist(), [1.0, 2.0, -0.0, -12.0])
        # 0x7C: -2 then 6, in the second group of row 1, scaled by 0.5.
        self.assertEqual(decoded[1, 32:34].tolist(), [-1.0, 3.0])
        self.assertEqual(int(decoded.count_nonzero()), 5)


class QuantizeTests(unittest.TestCase):
    """Round to nearest with the per-row scales compressed-tensors computes."""

    def test_matches_absmax(self) -> None:
        """INT8 weights and FP32 [out, 1] scales equal absmax / 127.5 rounding."""
        quantize = conv.make_quantizer({"quantization_config": QUANTIZATION})
        weight = (torch.randn(300, 260) * 0.02).bfloat16()
        weight[11] = 0
        packed, scale, error = quantize(weight)
        expected_scale = weight.float().abs().amax(dim=1, keepdim=True) / 127.5
        expected_scale[11] = torch.finfo(torch.float32).eps
        self.assertTrue(torch.allclose(scale, expected_scale))
        rounded = torch.round(weight.float() / expected_scale).clamp(-128, 127)
        self.assertTrue(torch.equal(packed, rounded.to(torch.int8)))
        self.assertLess(error, 0.02)

    def test_config_styles(self) -> None:
        """Either key describes the quantization, but exactly one must."""
        for key in ("quantization_config", "compression_config"):
            conv.make_quantizer({key: QUANTIZATION})
        for config in ({}, dict.fromkeys(conv.QUANTIZATION_KEYS[:2], QUANTIZATION)):
            with self.assertRaisesRegex(ValueError, "Expected one of"):
                conv.make_quantizer(config)


class ConfigTests(unittest.TestCase):
    """Copy the reference's description of the quantization into the source's."""

    def test_glm_reference(self) -> None:
        """A BF16 source gains quantization_config at the end, as before."""
        source = {"model_type": "glm", "torch_dtype": "bfloat16"}
        reference = {**source, "quantization_config": QUANTIZATION}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            merged = conv.merge_config(source, reference)
        self.assertEqual(
            json.dumps(merged, indent=2),
            json.dumps(source | {"quantization_config": QUANTIZATION}, indent=2),
        )
        self.assertEqual(out.getvalue(), "")

    def test_deepseek_reference(self) -> None:
        """The source's FP8 keys go; the reference's keys replace them."""
        source = DEEPSEEK_SOURCE_CONFIG | {"rope_theta": 1}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            merged = conv.merge_config(source, DEEPSEEK_REFERENCE_CONFIG)
        self.assertEqual(
            merged,
            {
                "model_type": "deepseek_v4",
                "vocab_size": 16,
                "rope_theta": 1,
                "compression_config": DEEPSEEK_REFERENCE_CONFIG["compression_config"],
                "expert_dtype": "int8",
            },
        )
        self.assertIn("['rope_theta']", out.getvalue())


class PlanTests(unittest.TestCase):
    """Refuse sources that the script cannot convert like the reference."""

    def test_unknown_model(self) -> None:
        """An unknown MODEL names the known ones."""
        with mock.patch.object(conv, "MODEL", "Qwen"):
            with self.assertRaisesRegex(
                ValueError, r"\['DeepSeek-V4-Flash-0731', 'GLM-5.3-Flash'\]"
            ):
                conv.load_plan(cast(Any, FakeHub(Path())), cast(Any, None), Path())

    def test_default_destination(self) -> None:
        """DST names the source, without a BF16 suffix."""
        module = ast.parse(Path(conv.__file__).read_text(encoding="utf-8"))
        (expression,) = [
            node.value
            for node in module.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "DST" for t in node.targets)
        ]
        code = compile(ast.Expression(expression), "DST", "eval")
        sources = {
            "Blackfrost-AI/GLM-5.3-Flash-Derisked-BF16": (
                "u/Blackfrost-AI-GLM-5.3-Flash-Derisked-W8A8-INT8"
            ),
            conv.SRC: "u/prem-research-DeepSeek-V4-Flash-0731-abliterated-W8A8-INT8",
        }
        for source, destination in sources.items():
            names = {"MS_USER": "u", "SRC": source}
            self.assertEqual(eval(code, names), destination)  # pylint: disable=eval-used

    def test_key_mismatch(self) -> None:
        """A source whose tensors differ from the reference's is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            source = _write_source(
                Path(tmp) / "src", _deepseek_source(), DEEPSEEK_SOURCE_CONFIG
            )
            reference_map = _deepseek_reference_map() | {"mtp.0.weight": SHARDS[0]}
            reference = _write_reference(
                Path(tmp) / "ref", reference_map, DEEPSEEK_REFERENCE_CONFIG
            )
            with (
                _offline(source, reference, {}, "DeepSeek-V4-Flash-0731"),
                self.assertRaisesRegex(ValueError, r"missing \['mtp.0.weight'\]"),
            ):
                conv.load_plan(
                    cast(Any, FakeHub(source)),
                    cast(Any, FakeModelScope(reference, {})),
                    Path(tmp),
                )

    def test_undecodable(self) -> None:
        """A stored weight that decode cannot read is refused in the plan."""
        cases = {
            "Cannot decode w.weight, a BF16": {
                "w.weight": _info("BF16", [128, 128]),
                "w.scale": _info("F8_E8M0", [1, 1]),
            },
            "Cannot decode w.weight, a F8_E4M3 \\[200, 128\\]": {
                "w.weight": _info("F8_E4M3", [200, 128]),
                "w.scale": _info("F8_E8M0", [3, 1]),
            },
        }
        for message, tensors in cases.items():
            plan = _plan(tensors, scales={"w.weight": "w.scale"})
            with self.assertRaisesRegex(ValueError, message):
                conv._check_decodable(plan)  # pylint: disable=protected-access
        plan = _plan({"w.weight": _info("I32", [4, 4])}, quantized={"w.weight"})
        with self.assertRaisesRegex(ValueError, "Cannot quantize w.weight, a I32"):
            conv._check_decodable(plan)  # pylint: disable=protected-access

    def test_capacity_fp4(self) -> None:
        """An FP4 shard's output is about twice its size on disk and in RAM."""
        tensors = {
            "e.weight": _info("I8", [8192, 32768], 8192 * 32768),
            "e.scale": _info("F8_E8M0", [8192, 2048], 8192 * 2048),
        }
        plan = _plan(
            tensors, quantized=frozenset({"e.weight"}), scales={"e.weight": "e.scale"}
        )
        output = 8192 * 65536 + 4 * 8192
        self.assertEqual(plan.output_bytes("s"), output)
        disk = plan.shard_sizes["s"] + output
        ram = output + conv.WORKSPACE_PER_ELEMENT * 8192 * 65536
        for free, limits in ((disk - 1, None), (5 * disk, conv.Limits(5, 1, 1))):
            with mock.patch.multiple(
                conv,
                shutil=SimpleNamespace(
                    disk_usage=lambda _, f=free: SimpleNamespace(free=f)
                ),
                psutil=SimpleNamespace(
                    virtual_memory=lambda: SimpleNamespace(
                        available=ram + conv.DOWNLOAD_BYTES
                    )
                ),
            ):
                if limits is None:
                    with self.assertRaisesRegex(RuntimeError, "needs 0.8 GB of disk"):
                        conv.capacity(plan)
                else:
                    self.assertEqual(conv.capacity(plan), limits)


class RunTests(unittest.TestCase):
    """Run the whole script on small checkpoints through fake hubs."""

    def test_deepseek(self) -> None:
        """FP8 and FP4 weights decode, the reference's weights quantize."""
        with tempfile.TemporaryDirectory() as tmp:
            shards = _deepseek_source()
            source = _write_source(Path(tmp) / "src", shards, DEEPSEEK_SOURCE_CONFIG)
            reference = _write_reference(
                Path(tmp) / "ref", _deepseek_reference_map(), DEEPSEEK_REFERENCE_CONFIG
            )
            target: dict[str, bytes] = {}
            with _offline(source, reference, target, "DeepSeek-V4-Flash-0731") as work:
                conv._run(work / "dry")  # pylint: disable=protected-access
                self.assertEqual(target, {})
                with mock.patch.object(conv, "DRY_RUN", False):
                    conv._run(work / "real")  # pylint: disable=protected-access
                for shard in SHARDS:
                    (work / shard).write_bytes(target[shard])
                outputs = {**_tensors(work / SHARDS[0]), **_tensors(work / SHARDS[1])}
        index = json.loads(target[conv.INDEX])["weight_map"]
        self.assertEqual(index, _deepseek_reference_map())
        self.assertEqual(set(outputs), set(index))
        expected = conv.merge_config(DEEPSEEK_SOURCE_CONFIG, DEEPSEEK_REFERENCE_CONFIG)
        self.assertEqual(json.loads(target[conv.CONFIG]), expected)
        self.assertIn(b"decoded first", target[conv.README])
        self._check_deepseek_tensors(outputs, shards)

    def _check_deepseek_tensors(
        self, outputs: dict[str, torch.Tensor], shards: list[dict[str, torch.Tensor]]
    ) -> None:
        first, second = shards
        for key in (
            "embed.weight",
            "layers.0.attn.attn_sink",
            "layers.0.ffn.gate.tid2eid",
        ):
            self.assertTrue(torch.equal(outputs[key], first[key]), key)
        self.assertTrue(
            torch.equal(
                outputs["layers.0.ffn.gate.weight"], second["layers.0.ffn.gate.weight"]
            )
        )
        wo_a = conv.decode(
            first["layers.0.attn.wo_a.weight"], first["layers.0.attn.wo_a.scale"]
        )
        self.assertTrue(
            torch.equal(outputs["layers.0.attn.wo_a.weight"], wo_a.bfloat16())
        )
        for name, shard in (("attn.wq_a", first), ("ffn.experts.0.w1", second)):
            key = f"layers.0.{name}.weight"
            exact = conv.decode(shard[key], shard[f"layers.0.{name}.scale"])
            packed, scale = outputs[key], outputs[f"{key}_scale"]
            self.assertEqual((packed.dtype, packed.shape), (torch.int8, exact.shape))
            self.assertEqual(scale.shape, (exact.shape[0], 1))
            error = (packed.float() * scale - exact).norm() / exact.norm()
            self.assertLess(float(error), 0.02, key)

    def test_glm(self) -> None:
        """A BF16 source converts as before: no decoding, the config gains one key."""
        torch.manual_seed(1)
        shards = [
            {
                "l.q.weight": torch.randn(32, 16).bfloat16(),
                "l.n.weight": torch.ones(32),
            },
            {"l.k.weight": torch.randn(8, 16).bfloat16()},
        ]
        config = {"model_type": "glm", "torch_dtype": "bfloat16"}
        with tempfile.TemporaryDirectory() as tmp:
            source = _write_source(Path(tmp) / "src", shards, config)
            weight_map = {"l.q.weight": SHARDS[0], "l.n.weight": SHARDS[0]}
            weight_map |= {"l.k.weight": SHARDS[1]}
            reference_map = {
                **weight_map,
                "l.q.weight_scale": SHARDS[0],
                "l.k.weight_scale": SHARDS[1],
            }
            reference = _write_reference(
                Path(tmp) / "ref",
                reference_map,
                {**config, "quantization_config": QUANTIZATION},
            )
            target = {SHARDS[1]: b"done"}
            with (
                _offline(source, reference, target, "GLM-5.3-Flash") as work,
                mock.patch.object(conv, "DRY_RUN", False),
            ):
                conv._run(work / "meta")  # pylint: disable=protected-access
                (work / "out.safetensors").write_bytes(target[SHARDS[0]])
                output = _tensors(work / "out.safetensors")
        self.assertEqual(target[SHARDS[1]], b"done")
        # The text that the script wrote before it read other references; write_text
        # ends its lines with CRLF on Windows only.
        expected_config = config | {"quantization_config": QUANTIZATION}
        self.assertEqual(
            target[conv.CONFIG].decode().replace("\r\n", "\n"),
            json.dumps(expected_config, indent=2) + "\n",
        )
        self.assertEqual(json.loads(target[conv.INDEX])["weight_map"], reference_map)
        self.assertEqual(
            sorted(output), ["l.n.weight", "l.q.weight", "l.q.weight_scale"]
        )
        self.assertTrue(torch.equal(output["l.n.weight"], shards[0]["l.n.weight"]))
        self.assertEqual(output["l.q.weight"].dtype, torch.int8)
        card = target[conv.README].decode().replace("\r", "")
        self.assertNotIn("decoded first", card)
        self.assertIn("2 of its 3 tensors", card)
        self.assertIn("- chat\n- int8\n- w8a8\n- compressed-tensors\n", card)
        self.assertNotIn("BF16\n", card.split("---")[1])


if __name__ == "__main__":
    unittest.main()
