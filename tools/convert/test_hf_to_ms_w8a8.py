"""Test the converter offline, with fake hubs serving small local checkpoints."""

# The script under test is one file, so its tests are too.
# pylint: disable=too-many-lines

import ast
import contextlib
import io
import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
import unittest
from collections.abc import Iterator, Mapping
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import hf_to_ms_w8a8 as conv
import torch
from huggingface_hub import RepoFile
from huggingface_hub.utils._safetensors import TensorInfo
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


# DeepSeek V4.1's layout: INT4 experts, INT8 attention, and engram tables whose
# scales cover 32 columns. The engram shard is converted a block of rows at a time.
V41_GROUPS: dict[str, Any] = {
    "group_0": {
        "targets": ["Linear"],
        "weights": {
            "num_bits": 8,
            "type": "int",
            "symmetric": True,
            "strategy": "channel",
            "dynamic": False,
        },
    },
    "group_1": {
        "targets": ["FusedMoE"],
        "weights": {
            "num_bits": 4,
            "type": "int",
            "symmetric": True,
            "strategy": "channel",
            "dynamic": False,
        },
    },
}
V41_SOURCE_CONFIG = {
    "model_type": "deepseek_v41",
    "quantization_config": {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "expert_dtype": "fp4",
    },
}
V41_REFERENCE_CONFIG = {
    "model_type": "deepseek_v41",
    # The runtime builds no rotation when config.json describes none, so the
    # reference's own rotation must not reach the output.
    "online_rotation": {"modules": {"model.layers.1.engram.global_rotation": {}}},
    "compression_config": {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "config_groups": V41_GROUPS,
        "ignore": ["layers.0.attn.wo_a", "layers.0.ffn.gate", "head"],
    },
}
ENGRAM = "layers.1.engram"


def _v41_source() -> list[dict[str, torch.Tensor]]:
    """One tensor of each kind: FP4 experts, FP8 linears, and an FP8 engram table."""
    torch.manual_seed(3)
    fp8 = torch.float8_e4m3fn
    return [
        {
            "embed.weight": torch.randn(16, 8).bfloat16(),
            "head.weight": torch.randn(16, 8).bfloat16(),
            "layers.0.attn.wq_a.weight": torch.randn(64, 64).to(fp8),
            "layers.0.attn.wq_a.scale": _e8m0([[124, 125]] * 2),
            "layers.0.attn.wo_a.weight": torch.randn(32, 32).to(fp8),
            "layers.0.attn.wo_a.scale": _e8m0([[126]]),
            "layers.0.ffn.gate.weight": torch.randn(4, 8).bfloat16(),
            "layers.0.ffn.experts.0.w1.weight": torch.randint(
                -128, 128, (24, 8), dtype=torch.int8
            ),
            "layers.0.ffn.experts.0.w1.scale": _e8m0([[124]] * 24),
        },
        {
            # 64 columns and two scales a row, so the output has one scale per 32.
            f"{ENGRAM}.embed.weight": torch.randn(400, 64).to(fp8),
            f"{ENGRAM}.embed.scale": _e8m0([[125, 124]] * 400),
            # Scales that span 32 rows, so a block has to start on one of them.
            f"{ENGRAM}.wkv.weight": torch.randn(64, 32).to(fp8),
            f"{ENGRAM}.wkv.scale": _e8m0([[126]] * 2),
            f"{ENGRAM}.k_weight": torch.randn(4, 8).bfloat16(),
        },
    ]


def _v41_reference_map() -> dict[str, str]:
    """INT4 experts are weight_packed; the rotation and draft copies are not here."""
    first, second = SHARDS
    return {
        "embed.weight": first,
        "head.weight": first,
        "layers.0.attn.wq_a.weight": first,
        "layers.0.attn.wq_a.weight_scale": first,
        "layers.0.attn.wo_a.weight": first,
        "layers.0.ffn.gate.weight": first,
        "layers.0.ffn.experts.0.w1.weight_packed": first,
        "layers.0.ffn.experts.0.w1.weight_scale": first,
        f"{ENGRAM}.embed.weight": second,
        f"{ENGRAM}.embed.weight_scale": second,
        f"{ENGRAM}.wkv.weight": second,
        f"{ENGRAM}.wkv.weight_scale": second,
        f"{ENGRAM}.k_weight": second,
        f"{ENGRAM}.global_rotation.hk": second,
        f"{ENGRAM}.global_rotation.sign": second,
        "mtp.0.embed.weight": first,
        "mtp.2.head.weight": first,
    }


LM, MTP = "model.language_model.layers.0.mlp.experts", "mtp.layers.0.mlp.experts"


def _qwen4_source() -> list[dict[str, torch.Tensor]]:
    """A Qwen4-shaped checkpoint: fused experts [experts, rows, columns] in BF16."""
    torch.manual_seed(2)
    return [
        {
            "model.language_model.embed_tokens.weight": torch.randn(16, 8).bfloat16(),
            f"{LM}.gate_up_proj": torch.randn(4, 8, 16).bfloat16(),
            "model.visual.blocks.0.mlp.linear_fc1.weight": torch.randn(8, 16),
        },
        {
            f"{LM}.down_proj": torch.randn(4, 16, 4).bfloat16(),
            f"{MTP}.gate_up_proj": torch.randn(2, 8, 16).bfloat16(),
            f"{MTP}.down_proj": torch.randn(2, 16, 4).bfloat16(),
        },
    ]


def _qwen4_reference_map() -> dict[str, str]:
    """Per-expert weights; the language model's are INT8, MTP's stay BF16."""
    first, second = SHARDS
    reference_map = {
        "model.language_model.embed_tokens.weight": first,
        "model.visual.blocks.0.mlp.linear_fc1.weight": first,
        "model.visual.blocks.0.mlp.linear_fc1.weight_scale": first,
    }
    for expert in range(4):
        for name, shard in (("gate", first), ("up", first), ("down", second)):
            key = f"{LM}.{expert}.{name}_proj.weight"
            reference_map |= {key: shard, f"{key}_scale": shard}
            if expert < 2:
                reference_map[f"{MTP}.{expert}.{name}_proj.weight"] = second
    return reference_map


def _qwen38_source() -> list[dict[str, torch.Tensor]]:
    """A Qwen3.8-shaped checkpoint, with the MTP experts in a shard of their own."""
    first, second = _qwen4_source()
    return [
        first | {f"{LM}.down_proj": second[f"{LM}.down_proj"]},
        {key: tensor for key, tensor in second.items() if key.startswith(MTP)},
    ]


def _qwen38_reference_map() -> dict[str, str]:
    """T-HEAD's layout: INT8 language model experts, MTP's fused in BF16."""
    first, second = SHARDS
    reference_map = {
        key: first for key in _qwen4_reference_map() if not key.startswith(MTP)
    }
    return reference_map | {f"{MTP}.gate_up_proj": second, f"{MTP}.down_proj": second}


def _expert_slices(
    shards: list[dict[str, torch.Tensor]], experts: str
) -> Iterator[tuple[str, torch.Tensor]]:
    """Each expert's weights as transformers reads them: gate is the first half."""
    tensors = {**shards[0], **shards[1]}
    gate_up, down = tensors[f"{experts}.gate_up_proj"], tensors[f"{experts}.down_proj"]
    rows = gate_up.shape[1] // 2
    for expert in range(gate_up.shape[0]):
        yield f"{experts}.{expert}.gate_proj.weight", gate_up[expert, :rows]
        yield f"{experts}.{expert}.up_proj.weight", gate_up[expert, rows:]
        yield f"{experts}.{expert}.down_proj.weight", down[expert]


GLM_CONFIG = {"model_type": "glm", "torch_dtype": "bfloat16"}


def _glm_source() -> list[dict[str, torch.Tensor]]:
    torch.manual_seed(1)
    return [
        {"l.q.weight": torch.randn(32, 16).bfloat16(), "l.n.weight": torch.ones(32)},
        {"l.k.weight": torch.randn(8, 16).bfloat16()},
    ]


def _glm_reference_map() -> dict[str, str]:
    first, second = SHARDS
    return {
        "l.q.weight": first,
        "l.n.weight": first,
        "l.k.weight": second,
        "l.q.weight_scale": first,
        "l.k.weight_scale": second,
    }


def _run_glm(target: dict[str, bytes]) -> None:
    """Convert the GLM-shaped checkpoint into target, not as a dry run."""
    with tempfile.TemporaryDirectory() as tmp:
        source = _write_source(Path(tmp) / "src", _glm_source(), GLM_CONFIG)
        reference = _write_reference(
            Path(tmp) / "ref",
            _glm_reference_map(),
            {**GLM_CONFIG, "quantization_config": QUANTIZATION},
        )
        with (
            _offline(source, reference, target, "GLM-5.3-Flash") as work,
            mock.patch.object(conv, "DRY_RUN", False),
        ):
            conv._run(work / "meta")  # pylint: disable=protected-access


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


TERABYTE = 10**12


@contextlib.contextmanager
def _offline(
    source: Path, reference: Path, target: dict[str, bytes], model: str
) -> Iterator[Path]:
    """Point the script at the fakes, as Colab would run it."""
    hub, ms = FakeHub(source), FakeModelScope(reference, target)
    # SCHEME and DST are computed from MODEL at import, so patching MODEL alone
    # would convert a W4A8 reference and label the result W8A8.
    scheme = conv.REFERENCES[model].scheme
    with (
        tempfile.TemporaryDirectory() as work,
        mock.patch.multiple(
            conv,
            HuggingFaceBackend=lambda token: hub,
            ModelScopeBackend=lambda token: ms,
            sync_repositories=lambda **_: [],
            MODEL=model,
            SCHEME=scheme,
            DST=f"u/{Path(source).name}-{scheme}",
            WORK_DIR=Path(work) / "sync",
            psutil=SimpleNamespace(
                virtual_memory=lambda: SimpleNamespace(available=TERABYTE)
            ),
        ),
        mock.patch.object(
            shutil, "disk_usage", lambda _: SimpleNamespace(free=TERABYTE)
        ),
        mock.patch.dict(os.environ, {"HF_TOKEN": "x", "MS_TOKEN": "x"}),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        yield Path(work)


def _v41_plan() -> conv.Plan:
    """A plan for the engram shard of _v41_source, as load_plan would build it."""
    tensors = {
        f"{ENGRAM}.embed.weight": _info("F8_E4M3", [400, 64], 400 * 64),
        f"{ENGRAM}.embed.scale": _info("F8_E8M0", [400, 2], 800),
        f"{ENGRAM}.wkv.weight": _info("F8_E4M3", [64, 32], 2048),
        f"{ENGRAM}.wkv.scale": _info("F8_E8M0", [2, 1], 2),
        f"{ENGRAM}.k_weight": _info("BF16", [4, 8], 64),
    }
    scales = {
        f"{ENGRAM}.embed.weight": f"{ENGRAM}.embed.scale",
        f"{ENGRAM}.wkv.weight": f"{ENGRAM}.wkv.scale",
    }
    return _plan(
        tensors,
        quantized=frozenset(scales),
        scales=scales,
    )


def _no_quantizer() -> conv.Quantizers:
    """Quantizers whose use is a test failure, for a refusal that comes first."""

    def refuse(_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        raise AssertionError("the quantizer was called")

    return conv.Quantizers(refuse, refuse)


def _info(dtype: Any, shape: list[int], size: int = 0) -> TensorInfo:
    return TensorInfo(dtype, shape, (0, size))


def _plan(tensors: dict[str, TensorInfo], **fields: Any) -> conv.Plan:
    scales = fields.get("scales", {})
    values: dict[str, Any] = {
        "weight_map": {key: "s" for key in tensors if key not in scales.values()},
        "quantized": frozenset(),
        "config": {"quantization_config": QUANTIZATION},
        "files": {"s": sum(info.data_offsets[1] for info in tensors.values())},
        "tensors": tensors,
        "scales": {},
        "parts": {},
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
        quantize = conv.make_quantizers({"quantization_config": QUANTIZATION}).plain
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
            conv.make_quantizers({key: QUANTIZATION})
        for config in ({}, dict.fromkeys(conv.QUANTIZATION_KEYS[:2], QUANTIZATION)):
            with self.assertRaisesRegex(ValueError, "Expected one of"):
                conv.make_quantizers(config)


class PackTests(unittest.TestCase):
    """Pack INT4 weights as MetaX's runtime reads them."""

    def test_words(self) -> None:
        """Eight columns to a word, lowest first, in two's complement."""
        values = torch.tensor([[-7, -1, 0, 1, 2, 3, 4, 7], [7, 0, 0, 0, 0, 0, 0, -8]])
        packed = conv._pack_words(values.to(torch.int32))  # pylint: disable=protected-access
        self.assertEqual(packed.dtype, torch.int32)
        words = [int(word) & 0xFFFFFFFF for word in packed.flatten()]
        self.assertEqual(words, [0x743210F9, 0x80000007])

    def test_scale_and_rounding(self) -> None:
        """The stored FP16 scale is the row maximum over 7, and rounding is BF16."""
        weight = (torch.randn(8, 32) * 0.02).bfloat16()
        weight[3] = 0  # a row MetaX's exporter gives a zero scale as well
        packed, scale, error = conv.pack_int4(weight, clips=(1.0,))
        expected = (weight.abs().amax(dim=1, keepdim=True) / 7).bfloat16()
        self.assertEqual(scale.dtype, torch.float16)
        self.assertTrue(torch.equal(scale, expected.to(torch.float16)))
        rounded = torch.round(weight / expected).clamp(-7, 7).nan_to_num()
        self.assertTrue(torch.equal(packed, conv._pack_words(rounded.to(torch.int32))))  # pylint: disable=protected-access
        self.assertEqual(int(packed[3].abs().sum()), 0)
        self.assertLess(error, 0.2)

    def test_scale_out_of_fp16_range(self) -> None:
        """A row whose scale FP16 cannot hold is refused, not written as zero."""
        with self.assertRaisesRegex(ValueError, "rows have no FP16 scale"):
            conv.pack_int4(torch.full((1, 32), 2.0**-23).bfloat16())
        # A row that overflows at clip 1.0 still has usable clips below it.
        _, scale, error = conv.pack_int4(torch.full((1, 32), 2.0**19).bfloat16())
        self.assertTrue(bool(scale.float().isfinite().all()))
        self.assertLess(error, 0.2)

    def test_clip_lowers_the_error(self) -> None:
        """Searching the clip beats the row maximum, and keeps the scale below it."""
        weight = (torch.randn(16, 256) * 0.02).bfloat16()
        _, plain, rounded = conv.pack_int4(weight, clips=(1.0,))
        _, clipped, searched = conv.pack_int4(weight)
        self.assertLess(searched, rounded)
        self.assertTrue(bool((clipped <= plain).all()))

    def test_error_refused(self) -> None:
        """A weight whose rounding error is too large is refused."""
        with mock.patch.object(conv, "MAX_ERROR", 0.001):
            with self.assertRaisesRegex(ValueError, "rounding error"):
                conv.pack_int4(torch.randn(4, 8).bfloat16())

    def test_group_refusals(self) -> None:
        """A reference needs an INT8 group, and this script writes only INT4 or INT8."""
        packed_only = {"group_1": dict(V41_GROUPS["group_1"])}
        with self.assertRaisesRegex(ValueError, "no weight to INT8"):
            conv.make_quantizers({"compression_config": {"config_groups": packed_only}})
        weights = dict(V41_GROUPS["group_0"]["weights"], num_bits=16)
        wide = {"group_0": {"weights": weights}}
        with self.assertRaisesRegex(ValueError, "Expected INT4 or INT8"):
            conv.make_quantizers({"compression_config": {"config_groups": wide}})

    def test_groups(self) -> None:
        """The reference's two groups give a packed quantizer and a plain one."""
        quantizers = conv.make_quantizers(V41_REFERENCE_CONFIG)
        self.assertIs(quantizers.packed, conv.pack_int4)
        plan = _plan(
            {"w.weight": _info("BF16", [4, 8])}, packed=frozenset({"w.weight"})
        )
        self.assertIs(quantizers.of("w.weight", plan), conv.pack_int4)
        self.assertIs(quantizers.of("other.weight", plan), quantizers.plain)


class WriteTests(unittest.TestCase):
    """Write a safetensors file whose tensors arrive piece by piece."""

    TENSORS = {
        "a.weight": torch.arange(12, dtype=torch.int8).reshape(2, 6),
        "a.weight_scale": torch.ones(2, 1, dtype=torch.bfloat16),
        "z": torch.zeros(3, dtype=torch.float32),
    }

    def _write(self, target: Path, order: list[str], pieces: Any) -> None:
        header = {
            name: (self.TENSORS[name].dtype, list(self.TENSORS[name].shape))
            for name in order
        }
        conv.write_safetensors(target, header, pieces)

    def test_matches_save_file(self) -> None:
        """Written in safetensors' own order, the bytes are safetensors' own."""
        order = ["z", "a.weight_scale", "a.weight"]  # widest dtype first
        with tempfile.TemporaryDirectory() as tmp:
            mine, theirs = Path(tmp) / "mine.st", Path(tmp) / "theirs.st"
            self._write(mine, order, lambda name: iter([self.TENSORS[name]]))
            save_file(dict(self.TENSORS), theirs, metadata={"format": "pt"})
            self.assertEqual(mine.read_bytes(), theirs.read_bytes())

    def test_pieces(self) -> None:
        """A tensor written in pieces reads back whole."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pieces.st"
            self._write(
                target,
                ["a.weight", "a.weight_scale", "z"],
                lambda name: iter(list(torch.split(self.TENSORS[name], 1))),
            )
            self.assertEqual(
                {key: value.tolist() for key, value in _tensors(target).items()},
                {key: value.tolist() for key, value in self.TENSORS.items()},
            )

    def test_refusals(self) -> None:
        """An order that leaves a tensor unaligned, and a short tensor, are refused."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bad.st"
            odd = {"three": torch.zeros(3, dtype=torch.int8), "z": self.TENSORS["z"]}
            header = {
                name: (tensor.dtype, list(tensor.shape)) for name, tensor in odd.items()
            }
            with self.assertRaisesRegex(ValueError, "z would start at byte 3"):
                conv.write_safetensors(target, header, lambda name: iter([odd[name]]))
            with self.assertRaisesRegex(ValueError, "wrote 6 bytes, not 12"):
                self._write(
                    target,
                    ["a.weight"],
                    lambda name: iter([self.TENSORS[name][:1]]),
                )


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


class PlanTests(unittest.TestCase):  # pylint: disable=too-many-public-methods
    """Refuse sources that the script cannot convert like the reference."""

    def test_unknown_model(self) -> None:
        """An unknown MODEL names the known ones."""
        with mock.patch.object(conv, "MODEL", "Qwen"):
            with self.assertRaisesRegex(
                ValueError,
                r"\['DeepSeek-V4-Flash-0731', 'DeepSeek-V4.1-Flash-1214', "
                r"'GLM-5.3-Flash', 'Qwen3.8-Flash-Next', 'Qwen4-35B-A3B'\]",
            ):
                conv.load_plan(cast(Any, FakeHub(Path())), cast(Any, None), Path())

    def test_packed_refusals(self) -> None:
        """A packed weight needs a scale, a width of eight, and a whole group."""
        reference = {"w.weight_packed"}  # no weight_scale beside it
        with self.assertRaisesRegex(ValueError, "packs weights with no scale"):
            conv._to_quantize({"w.weight"}, reference, "ref")  # pylint: disable=protected-access
        plan = _plan(
            {"w.weight": _info("BF16", [4, 12])},
            quantized=frozenset({"w.weight"}),
            packed=frozenset({"w.weight"}),
        )
        with self.assertRaisesRegex(ValueError, "Cannot pack w.weight, 12 columns"):
            conv._check_writable(plan)  # pylint: disable=protected-access
        with mock.patch.dict(conv.GROUPED, {"w": 32}):
            plan = _plan(
                {"w.weight": _info("BF16", [4, 40])}, quantized=frozenset({"w.weight"})
            )
            with self.assertRaisesRegex(ValueError, "in groups of 32"):
                conv._check_writable(plan)  # pylint: disable=protected-access

    def test_source_collisions(self) -> None:
        """A source that already holds a converted name, or lacks one, is refused."""
        cases = {
            "already holds tensors this script writes": (
                {"a.weight", "a.weight_scale"},
                {"a.weight", "a.weight_scale"},
            ),
            # REFERENCE_ONLY drops the draft model's copy of the embedding but not
            # a scale beside it, so the source is asked for a weight it has not got.
            "quantizes weights .* does not have": (
                set(),
                {"mtp.0.embed.weight", "mtp.0.embed.weight_scale"},
            ),
        }
        for message, (source, reference) in cases.items():
            with self.assertRaisesRegex(ValueError, message):
                conv._to_quantize(source, reference, "ref")  # pylint: disable=protected-access

    def test_quantized_shape(self) -> None:
        """A quantized weight that is not a matrix is refused."""
        plan = _plan(
            {"w.weight": _info("BF16", [2, 8, 16])}, quantized=frozenset({"w.weight"})
        )
        with self.assertRaisesRegex(ValueError, r"Cannot quantize w.weight, a \[2, 8"):
            conv._check_writable(plan)  # pylint: disable=protected-access

    def test_undecoded_copy(self) -> None:
        """An FP8 weight the reference keeps unquantized needs its source scale."""
        plan = _plan({"w.weight": _info("F8_E4M3", [8, 8])})
        with self.assertRaisesRegex(ValueError, "Cannot copy w.weight, a F8_E4M3"):
            conv._check_decodable(plan, _no_quantizer())  # pylint: disable=protected-access

    def test_packed_without_quantizer(self) -> None:
        """A reference that packs weights its config says nothing about is refused."""
        plan = _plan(
            {"w.weight": _info("BF16", [8, 8])},
            quantized=frozenset({"w.weight"}),
            packed=frozenset({"w.weight"}),
        )
        plain = conv.make_quantizers({"quantization_config": QUANTIZATION})
        with self.assertRaisesRegex(ValueError, "no 4-bit group"):
            conv._check_decodable(plan, plain)  # pylint: disable=protected-access

    def test_reference_only_tensors(self) -> None:
        """The reference's rotations and draft copies are not expected of the source."""
        reference = {
            "w.weight",
            "layers.1.engram.global_rotation.hk",
            "layers.1.engram.global_rotation.sign",
            "mtp.0.embed.weight",
            "mtp.2.head.weight",
        }
        quantized, packed = conv._to_quantize({"w.weight"}, reference, "ref")  # pylint: disable=protected-access
        self.assertEqual((quantized, packed), (frozenset(), frozenset()))

    def test_default_destination(self) -> None:
        """DST names the source, without a number format suffix."""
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
            "prem-research/DeepSeek-V4-Flash-0731-abliterated": (
                "u/prem-research-DeepSeek-V4-Flash-0731-abliterated-W8A8-INT8"
            ),
            "o/Qwen4-35B-A3B-Unbound": "u/o-Qwen4-35B-A3B-Unbound-W8A8-INT8",
            "o/Model-fp8": "u/o-Model-W8A8-INT8",
        }
        for source, destination in sources.items():
            names = {
                "MS_USER": "u",
                "SRC": source,
                "re": re,
                "FORMAT": conv.FORMAT,
                "SCHEME": "W8A8-INT8",
            }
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
                conv._check_decodable(plan, _no_quantizer())  # pylint: disable=protected-access
        plan = _plan({"w.weight": _info("I32", [4, 4])}, quantized={"w.weight"})
        with self.assertRaisesRegex(ValueError, "Cannot quantize w.weight, a I32"):
            conv._check_decodable(plan, _no_quantizer())  # pylint: disable=protected-access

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
        disk = plan.files["s"] + output
        ram = output + conv.WORKSPACE_PER_ELEMENT * 8192 * 65536
        available = ram + conv.DOWNLOAD_BYTES
        full = conv.Limits(1, 1, 1, 5 * disk, available)
        for free, limits in ((disk - 1, None), (5 * disk, full)):
            with mock.patch.multiple(
                conv,
                shutil=SimpleNamespace(
                    disk_usage=lambda _, f=free: SimpleNamespace(free=f)
                ),
                psutil=SimpleNamespace(
                    virtual_memory=lambda: SimpleNamespace(available=available)
                ),
            ):
                if limits is None:
                    with self.assertRaisesRegex(RuntimeError, "needs 0.8 GB of disk"):
                        conv.capacity(plan, ["s"])
                else:
                    self.assertEqual(conv.capacity(plan, ["s"]), limits)

    def test_split_experts(self) -> None:
        """Each fused tensor gives each expert its weights, gate before up."""
        parts = conv.split_experts(
            {
                "a.experts.gate_up_proj": _info("BF16", [2, 8, 16], 512),
                "a.experts.down_proj": _info("BF16", [2, 16, 4], 256),
                "a.experts.0.w1.weight": _info("BF16", [4, 16], 128),
                "a.gate.weight": _info("BF16", [2, 16], 64),
            }
        )
        expected = {
            f"a.experts.{expert}.{name}.weight": (fused, expert, rows)
            for expert in range(2)
            for name, fused, rows in (
                ("gate_proj", "a.experts.gate_up_proj", slice(0, 4)),
                ("up_proj", "a.experts.gate_up_proj", slice(4, 8)),
                ("down_proj", "a.experts.down_proj", slice(0, 16)),
            )
        }
        self.assertEqual({k: p[:3] for k, p in parts.items()}, expected)
        gate = parts["a.experts.1.gate_proj.weight"].info
        down = parts["a.experts.1.down_proj.weight"].info
        self.assertEqual((gate.dtype, gate.shape), ("BF16", [4, 16]))
        self.assertEqual((down.shape, down.data_offsets), ([16, 4], (0, 128)))
        self.assertEqual(gate.data_offsets, (0, 128))

    def test_split_refusals(self) -> None:
        """Refuse a fused tensor that is not 3-D, uneven, miscounted or [in, out]."""
        gate_up = "a.experts.gate_up_proj"
        cases = {
            r"Cannot split a.experts.gate_up_proj, a BF16 \[8, 16\]": {
                gate_up: _info("BF16", [8, 16])
            },
            r"a BF16 \[4, 7, 16\], into 2 weights for each of the 4 experts": {
                gate_up: _info("BF16", [4, 7, 16])
            },
            r"down_proj, a BF16 \[2, 16, 4\], .* the 4 experts of a$": {
                gate_up: _info("BF16", [4, 8, 16]),
                "a.experts.down_proj": _info("BF16", [2, 16, 4]),
            },
            # Llama 4's [experts, hidden, 2 x intermediate] and [experts, I, H].
            r"of a split into gate \[8, 8\], up \[8, 8\] and down \[4, 16\]": {
                gate_up: _info("BF16", [2, 16, 8]),
                "a.experts.down_proj": _info("BF16", [2, 4, 16]),
            },
        }
        for message, tensors in cases.items():
            with self.assertRaisesRegex(ValueError, message):
                conv.split_experts(tensors)

    def test_capacity_decoded(self) -> None:
        """The workspace counts a decoded weight kept as BF16 when it is the largest."""
        tensors = {
            "big.weight": _info("F8_E4M3", [4096, 16384], 4096 * 16384),
            "big.scale": _info("F32", [32, 128], 4 * 32 * 128),
            "small.weight": _info("BF16", [8, 8], 128),
        }
        plan = _plan(
            tensors,
            quantized=frozenset({"small.weight"}),
            scales={"big.weight": "big.scale"},
        )
        output = 2 * 4096 * 16384 + 8 * 8 + 4 * 8
        ram = output + conv.WORKSPACE_PER_ELEMENT * 4096 * 16384
        full = conv.Limits(1, 1, 1, 2**30, ram + conv.DOWNLOAD_BYTES)
        for spare, limits in ((-1, None), (0, full)):
            with mock.patch.multiple(
                conv,
                shutil=SimpleNamespace(
                    disk_usage=lambda _: SimpleNamespace(free=2**30)
                ),
                psutil=SimpleNamespace(
                    virtual_memory=lambda s=spare: SimpleNamespace(
                        available=ram + conv.DOWNLOAD_BYTES + s
                    )
                ),
            ):
                if limits is None:
                    with self.assertRaisesRegex(RuntimeError, "GB of RAM"):
                        conv.capacity(plan, ["s"])
                else:
                    self.assertEqual(conv.capacity(plan, ["s"]), limits)

    def test_need_streamed(self) -> None:
        """A streamed shard holds its scales and one block, not its whole output."""
        tensors = {
            "t.engram.embed.weight": _info("F8_E4M3", [1 << 20, 256], 1 << 28),
            "t.engram.embed.scale": _info("F8_E8M0", [1 << 20, 8], 1 << 23),
        }
        plan = _plan(
            tensors,
            quantized=frozenset({"t.engram.embed.weight"}),
            scales={"t.engram.embed.weight": "t.engram.embed.scale"},
        )
        plain = plan.need("s")
        with mock.patch.multiple(conv, STREAM_BYTES=1 << 20, BLOCK_VALUES=1 << 16):
            streamed = plan.need("s")
            self.assertTrue(plan.streamed("s"))
            scales = 2 * (1 << 20) * 8  # BF16, one per 32 columns
            self.assertEqual(
                streamed,
                conv.Need(
                    plan.files["s"] + plan.output_bytes("s"),
                    scales + conv.WORKSPACE_PER_ELEMENT * (1 << 16),
                ),
            )
        self.assertEqual(streamed.disk, plain.disk)
        self.assertLess(streamed.ram, plain.ram // 10)

    def test_stream_refuses_unquantized(self) -> None:
        """A weight too large to hold that is not quantized has no block path."""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "s.safetensors"
            tensors = {
                "big.weight": torch.zeros(64, 64).bfloat16(),
                "small.weight": torch.zeros(8, 8).bfloat16(),
            }
            save_file(tensors, source)
            plan = _plan(
                {
                    "big.weight": _info("BF16", [64, 64], 8192),
                    "small.weight": _info("BF16", [8, 8], 128),
                },
                quantized=frozenset({"small.weight"}),
            )
            with mock.patch.multiple(conv, STREAM_BYTES=1, BLOCK_VALUES=16):
                with self.assertRaisesRegex(ValueError, "not quantized"):
                    conv.convert_shard(
                        "s", source, Path(tmp) / "out.st", plan, _no_quantizer()
                    )

    def test_streamed_matches_whole(self) -> None:
        """A shard written in blocks holds the tensors the whole-shard path writes."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / "src.safetensors"
            save_file(_v41_source()[1], source)
            plan = _v41_plan()
            quantizers = conv.make_quantizers(V41_REFERENCE_CONFIG)
            outputs: dict[int, dict[str, torch.Tensor]] = {}
            for stream_bytes in (1 << 40, 1):
                target = work / f"out-{stream_bytes}.safetensors"
                with mock.patch.multiple(
                    conv, STREAM_BYTES=stream_bytes, BLOCK_VALUES=512
                ):
                    self.assertEqual(plan.streamed("s"), stream_bytes == 1)
                    conv.convert_shard("s", source, target, plan, quantizers)
                outputs[stream_bytes] = _tensors(target)
            whole, streamed = outputs[1 << 40], outputs[1]
            self.assertEqual(set(whole), set(streamed))
            for key, tensor in whole.items():
                self.assertTrue(torch.equal(tensor, streamed[key]), key)

    def test_downloaded_shard_differs(self) -> None:
        """convert_shard refuses a shard that does not hold the planned tensors."""
        plan = _plan({"a.weight": _info("BF16", [2, 2], 8)})
        with tempfile.TemporaryDirectory() as tmp:
            save_file({"b.weight": torch.ones(2, 2)}, Path(tmp) / "s")
            with self.assertRaisesRegex(
                ValueError, r"missing \['a.weight'\], extra \['b.weight'\]"
            ):
                conv.convert_shard(
                    "s", Path(tmp) / "s", Path(tmp) / "t", plan, cast(Any, None)
                )

    def test_exclude(self) -> None:
        """hf2ms skips the files this script writes and the source's checksums."""
        written = [
            "model-00001-of-00002.safetensors",
            "config.json",
            "model.safetensors.index.json",
            "README.md",
            "SHA256SUMS",
        ]
        for name in written:
            self.assertTrue(re.search(conv.EXCLUDE, name), name)
        for name in ("tokenizer.json", "generation_config.json"):
            self.assertFalse(re.search(conv.EXCLUDE, name), name)

    def test_capacity_fused(self) -> None:
        """RAM holds a fused 1 GB tensor while its 512 weights are quantized."""
        fused = {"l.experts.gate_up_proj": _info("BF16", [256, 1024, 2048], 2**30)}
        parts = conv.split_experts(fused)
        plan = _plan(
            fused | {key: part.info for key, part in parts.items()},
            weight_map=dict.fromkeys(parts, "s"),
            quantized=frozenset(parts),
            parts=parts,
        )
        output = 512 * (512 * 2048 + 4 * 512)
        self.assertEqual(plan.output_bytes("s"), output)
        ram = output + conv.WORKSPACE_PER_ELEMENT * 512 * 2048 + 2**30
        full = conv.Limits(1, 1, 1, 4 * 2**30, ram + conv.DOWNLOAD_BYTES)
        for spare, limits in ((-1, None), (0, full)):
            with mock.patch.multiple(
                conv,
                shutil=SimpleNamespace(
                    disk_usage=lambda _: SimpleNamespace(free=4 * 2**30)
                ),
                psutil=SimpleNamespace(
                    virtual_memory=lambda s=spare: SimpleNamespace(
                        available=ram + conv.DOWNLOAD_BYTES + s
                    )
                ),
            ):
                if limits is None:
                    with self.assertRaisesRegex(RuntimeError, "GB of RAM"):
                        conv.capacity(plan, ["s"])
                else:
                    self.assertEqual(conv.capacity(plan, ["s"]), limits)

    def test_capacity_unchanged(self) -> None:
        """A large shard with nothing to convert does not cut the shards in flight."""
        tensors = {f"w{i}.weight": _info("BF16", [8, 8], 128) for i in range(5)}
        tensors["n.weight"] = _info("BF16", [10**6, 10**5], 2 * 10**11)
        small = [f"s{i}" for i in range(5)]
        plan = _plan(
            tensors,
            weight_map={f"w{i}.weight": small[i] for i in range(5)} | {"n.weight": "t"},
            quantized=frozenset(f"w{i}.weight" for i in range(5)),
            files=dict.fromkeys(small, 128) | {"t": 2 * 10**11},
        )
        self.assertEqual((plan.converted("s0"), plan.converted("t")), (True, False))
        need = plan.need("s0")
        self.assertEqual(plan.need("t"), conv.Need(2 * 10**11, 0))
        free = 2 * 10**11 + 3 * need.disk
        available = 3 * need.ram + 5 * conv.DOWNLOAD_BYTES
        with mock.patch.multiple(
            conv,
            shutil=SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=free)),
            psutil=SimpleNamespace(
                virtual_memory=lambda: SimpleNamespace(available=available)
            ),
        ):
            self.assertEqual(
                conv.capacity(plan, [*small, "t"]),
                conv.Limits(5, 5, 3, free, available),
            )

    def test_budget_order(self) -> None:
        """A later, smaller request waits behind an earlier one that does not fit."""
        budget = conv.Budget(10)
        budget.take(6)
        order: list[str] = []

        def take(name: str, amount: int) -> None:
            budget.take(amount)
            order.append(name)

        waiters = budget._changed._waiters  # type: ignore[attr-defined]  # pylint: disable=protected-access
        for count, name, amount in ((1, "big", 6), (2, "small", 1)):
            threading.Thread(target=take, args=(name, amount), daemon=True).start()
            deadline = time.monotonic() + 5
            while len(waiters) < count and time.monotonic() < deadline:
                time.sleep(0.001)
        # Four bytes are free, but the small request waits behind the big one.
        self.assertEqual((len(waiters), order), (2, []))
        budget.give(6)
        deadline = time.monotonic() + 5
        while len(order) < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual((sorted(order), budget.free), (["big", "small"], 3))

    def test_stopped_shard(self) -> None:
        """After a stop, a shard that gets the disk hands it back and does not start."""
        plan = _plan({"n.weight": _info("BF16", [5], 10)})
        limits = conv.Limits(1, 1, 0, 10, 10)
        transfer, stop = conv._make_transfer(  # pylint: disable=protected-access
            plan, cast(Any, None), cast(Any, None), cast(Any, None), limits
        )
        stop.set()
        for _ in range(2):  # the second would wait forever for a disk not given back
            with self.assertRaises(CancelledError):
                transfer("s")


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

    def test_deepseek_v41(self) -> None:
        """INT4 experts, INT8 linears, and an engram shard written in blocks."""
        with tempfile.TemporaryDirectory() as tmp:
            shards = _v41_source()
            source = _write_source(Path(tmp) / "src", shards, V41_SOURCE_CONFIG)
            reference = _write_reference(
                Path(tmp) / "ref", _v41_reference_map(), V41_REFERENCE_CONFIG
            )
            target: dict[str, bytes] = {}
            with (
                _offline(source, reference, target, "DeepSeek-V4.1-Flash-1214") as work,
                mock.patch.object(conv, "DRY_RUN", False),
                # Small enough that the engram shard streams, in blocks of rows.
                mock.patch.multiple(conv, STREAM_BYTES=20_000, BLOCK_VALUES=512),
            ):
                conv._run(work / "real")  # pylint: disable=protected-access
                for shard in SHARDS:
                    (work / shard).write_bytes(target[shard])
                outputs = {**_tensors(work / SHARDS[0]), **_tensors(work / SHARDS[1])}
        index = json.loads(target[conv.INDEX])["weight_map"]
        expected = {
            key: shard
            for key, shard in _v41_reference_map().items()
            if not re.search(conv.REFERENCE_ONLY, key)
        }
        self.assertEqual(index, expected)
        self.assertEqual(set(outputs), set(index))
        self.assertNotIn("online_rotation", json.loads(target[conv.CONFIG]))
        # Written on Windows, where every newline of the card is translated.
        card = target[conv.README].decode().replace("\r", "")
        self.assertIn("> **W4A8.** This is", card)
        self.assertIn("\n- int8\n- int4\n- w4a8\n- compressed-tensors\n", card)
        self.assertIn("the expert weights, are INT4 instead", card)
        self.assertIn("engram tables keep one scale per 32 columns", card)
        self._check_v41_experts(outputs, shards[0])
        self._check_v41_engram(outputs, shards[1])

    def _check_v41_experts(
        self, outputs: dict[str, torch.Tensor], first: dict[str, torch.Tensor]
    ) -> None:
        """The expert weight is INT4 words with one FP16 scale per row."""
        key = "layers.0.ffn.experts.0.w1"
        exact = conv.decode(first[f"{key}.weight"], first[f"{key}.scale"])
        words, scale = outputs[f"{key}.weight_packed"], outputs[f"{key}.weight_scale"]
        self.assertEqual(words.dtype, torch.int32)
        self.assertEqual(tuple(words.shape), (24, exact.shape[1] // 8))
        self.assertEqual((scale.dtype, tuple(scale.shape)), (torch.float16, (24, 1)))
        nibbles = torch.stack(
            [(words.long() >> (4 * shift)) & 0xF for shift in range(8)], -1
        ).flatten(1)
        values = torch.where(nibbles >= 8, nibbles - 16, nibbles)
        error = (values * scale.float() - exact).norm() / exact.norm()
        self.assertLess(float(error), 0.2)
        wo_a = conv.decode(
            first["layers.0.attn.wo_a.weight"], first["layers.0.attn.wo_a.scale"]
        )
        self.assertTrue(
            torch.equal(outputs["layers.0.attn.wo_a.weight"], wo_a.bfloat16())
        )

    def _check_v41_engram(
        self, outputs: dict[str, torch.Tensor], second: dict[str, torch.Tensor]
    ) -> None:
        """The engram table keeps one scale per 32 of its 64 columns."""
        table = conv.decode(
            second[f"{ENGRAM}.embed.weight"], second[f"{ENGRAM}.embed.scale"]
        )
        weight = outputs[f"{ENGRAM}.embed.weight"]
        scale = outputs[f"{ENGRAM}.embed.weight_scale"]
        self.assertEqual((weight.dtype, tuple(weight.shape)), (torch.int8, (400, 64)))
        self.assertEqual((scale.dtype, tuple(scale.shape)), (torch.bfloat16, (400, 2)))
        grouped = scale.float().repeat_interleave(32, dim=1)
        error = (weight.float() * grouped - table).norm() / table.norm()
        self.assertLess(float(error), 0.02)

    def test_glm(self) -> None:
        """A BF16 source converts as before: no decoding, the config gains one key."""
        shards, reference_map = _glm_source(), _glm_reference_map()
        target = {SHARDS[1]: b"done"}
        _run_glm(target)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "out.safetensors").write_bytes(target[SHARDS[0]])
            output = _tensors(Path(tmp) / "out.safetensors")
        self.assertEqual(target[SHARDS[1]], b"done")
        # The text that the script wrote before it read other references; write_text
        # ends its lines with CRLF on Windows only.
        expected_config = GLM_CONFIG | {"quantization_config": QUANTIZATION}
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
        self.assertIn("Of the 3 tensors here besides the scales, 2 are", card)
        self.assertIn("- chat\n- int8\n- w8a8\n- compressed-tensors\n", card)
        self.assertNotIn("BF16\n", card.split("---")[1])

    def test_failed_shard(self) -> None:
        """A failed shard leaves the index out, so the repository cannot load."""
        convert = conv.convert_shard

        def fail_second(shard: str, *args: Any) -> float:
            if shard == SHARDS[1]:
                raise ValueError("refused")
            return convert(shard, *args)

        target: dict[str, bytes] = {}
        with (
            mock.patch.object(conv, "convert_shard", fail_second),
            self.assertRaisesRegex(RuntimeError, "Some files failed"),
        ):
            _run_glm(target)
        self.assertIn(SHARDS[0], target)
        self.assertNotIn(SHARDS[1], target)
        self.assertNotIn(conv.INDEX, target)

    def test_index_kept(self) -> None:
        """An index already on ModelScope is not written again."""
        target = {conv.INDEX: b"old"}
        _run_glm(target)
        self.assertEqual(target[conv.INDEX], b"old")
        self.assertIn(SHARDS[1], target)

    def test_nothing_to_convert(self) -> None:
        """With every shard on ModelScope, a rerun skips the RAM and disk check."""
        target = {SHARDS[0]: b"a", SHARDS[1]: b"b"}
        with mock.patch.object(conv, "capacity", None):
            _run_glm(target)
        self.assertEqual((target[SHARDS[0]], target[SHARDS[1]]), (b"a", b"b"))
        self.assertIn(conv.INDEX, target)
        self.assertIn(conv.CONFIG, target)

    def test_qwen4(self) -> None:
        """Fused experts split per expert, then quantize or copy like other weights."""
        shards, reference_map = _qwen4_source(), _qwen4_reference_map()
        config = {"model_type": "qwen4_moe"}
        with tempfile.TemporaryDirectory() as tmp:
            source = _write_source(Path(tmp) / "src", shards, config)
            reference = _write_reference(
                Path(tmp) / "ref",
                reference_map,
                {**config, "quantization_config": QUANTIZATION},
            )
            target: dict[str, bytes] = {}
            with _offline(source, reference, target, "Qwen4-35B-A3B") as work:
                conv._run(work / "dry")  # pylint: disable=protected-access
                self.assertEqual(target, {})
                with mock.patch.object(conv, "DRY_RUN", False):
                    conv._run(work / "real")  # pylint: disable=protected-access
                for shard in SHARDS:
                    (work / shard).write_bytes(target[shard])
                outputs = {**_tensors(work / SHARDS[0]), **_tensors(work / SHARDS[1])}
        self.assertEqual(json.loads(target[conv.INDEX])["weight_map"], reference_map)
        self.assertEqual(set(outputs), set(reference_map))
        self.assertIn(b"split into one weight per expert", target[conv.README])
        for key, exact in _expert_slices(shards, LM):
            self.assertEqual(
                (outputs[key].dtype, outputs[key].shape), (torch.int8, exact.shape)
            )
            dequantized = outputs[key].float() * outputs[f"{key}_scale"]
            error = (dequantized - exact.float()).norm() / exact.norm()
            self.assertLess(float(error), 0.02, key)
        for key, exact in _expert_slices(shards, MTP):
            self.assertTrue(torch.equal(outputs[key], exact), key)

    def test_qwen38(self) -> None:
        """Fused tensors the reference keeps stay whole; their shard is copied."""
        shards, reference_map = _qwen38_source(), _qwen38_reference_map()
        config = {"model_type": "qwen4_exp"}
        with tempfile.TemporaryDirectory() as tmp:
            source = _write_source(Path(tmp) / "src", shards, config)
            reference = _write_reference(
                Path(tmp) / "ref",
                reference_map,
                {**config, "quantization_config": QUANTIZATION},
            )
            target: dict[str, bytes] = {}
            with (
                _offline(source, reference, target, "Qwen3.8-Flash-Next") as work,
                mock.patch.object(conv, "DRY_RUN", False),
            ):
                conv._run(work / "real")  # pylint: disable=protected-access
                (work / SHARDS[0]).write_bytes(target[SHARDS[0]])
                outputs = _tensors(work / SHARDS[0])
            self.assertEqual(target[SHARDS[1]], (source / SHARDS[1]).read_bytes())
        self.assertEqual(json.loads(target[conv.INDEX])["weight_map"], reference_map)
        first = {key for key, shard in reference_map.items() if shard == SHARDS[0]}
        self.assertEqual(set(outputs), first)
        for key, exact in _expert_slices(shards, LM):
            dequantized = outputs[key].float() * outputs[f"{key}_scale"]
            error = (dequantized - exact.float()).norm() / exact.norm()
            self.assertLess(float(error), 0.02, key)


if __name__ == "__main__":
    unittest.main()
