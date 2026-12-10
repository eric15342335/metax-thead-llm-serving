"""Quantize a model on Hugging Face to W8A8 INT8 on ModelScope, like a reference.

Paste this file into one Google Colab cell, edit the settings below and run it, first
with DRY_RUN = True. The dry run creates the ModelScope repository, checks the plan
and the quantization settings, and lists what it would transfer without downloading
any weights. A rerun skips every shard that is already on ModelScope, so a stopped
run resumes where it stopped, as hf2ms does. It trusts those shards by name, so a
changed SRC_REVISION or a changed script needs a new DST.

The output has the layout of a published INT8 checkpoint of the same model, chosen by
MODEL in REFERENCES. vLLM and SGLang load it as compressed-tensors W8A8. Every weight
that has a weight_scale in the reference's index becomes INT8 with one FP32 scale per
output row, shape [out, 1], rounded to nearest. Activations are quantized per token at
run time, so the checkpoint holds no activation scales. Weights that the source stores
as FP8 with block scales or as packed FP4 with group scales are decoded first; those
the reference keeps unquantized become BF16, and the source's scales are dropped.
Expert weights that the source fuses into one tensor per layer are split per expert,
unless the reference keeps that tensor whole. Every other tensor is copied unchanged,
and a shard with nothing to quantize, decode or split is uploaded as it was downloaded.
config.json gets
the reference's description of the quantization, and the model card names the source
and the format.

compressed-tensors, the library that defines the format, does the arithmetic: the
weight settings come from the reference's config, calculate_qparams() turns each
row's minimum and maximum into a scale, and the compressor that the config names
writes the INT8 weight.

The checkpoints are larger than a Colab disk holds, so tools that quantize a local
copy cannot run here. This script streams them instead: the files other than weights
go through ms2hf's sync_repositories(), the code behind hf2ms, and up to WORKERS
threads each download one shard, quantize it, upload it and delete it. Each shard
holds the disk and RAM it needs out of what the runtime has free at the start, so
the same settings suit any Colab machine. The first shard runs alone, so that a
broken setup fails after one download. The index is uploaded last, so the
repository cannot be loaded until every shard is there.
"""

# Colab installs the packages when the cell runs, so the imports follow the install.
# ruff: noqa: E402
# pylint: disable=wrong-import-position

import contextlib
import functools
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from getpass import getpass
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

# A number format, such as BF16 or fp8, at the end of a repository name or as a tag.
FORMAT = r"(?i:bf|fp|int|mxfp|nvfp)\d+"

# EDIT
MS_USER = "eric310"
MODEL = "Qwen4-35B-A3B"  # a key of REFERENCES
SRC = "nokeepai/Qwen4-35B-A3B-Unbound"
# A commit of SRC, so that a resumed run reads the same files as the first one.
# Change it together with SRC; the script names the newest commit if it is wrong.
SRC_REVISION = "c146f219d26e1422080c307ef1ea39e64fef69b8"
# GLM: MODEL = "GLM-5.3-Flash", SRC = "Blackfrost-AI/GLM-5.3-Flash-Derisked-BF16",
# SRC_REVISION = "645b66a9fa6b75e9a660a2ca31466427c042c69a"
# DeepSeek: MODEL = "DeepSeek-V4-Flash-0731",
# SRC = "prem-research/DeepSeek-V4-Flash-0731-abliterated",
# SRC_REVISION = "457210de3a9d27d8142407cd0dac7b6ed6ad9325"
# Qwen3.8: MODEL = "Qwen3.8-Flash-Next",
# SRC = "trohrbaugh/Qwen3.8-Flash-Next-heretic-2",
# SRC_REVISION = "207cd22c347a81e8d60e2f536c955da885641afb"; or the gated
# SRC = "orcarouter/Qwen3.8-Flash-Next-Uncensored", whose gate HF_TOKEN's account
# must accept, SRC_REVISION = "32a925741f0eb3c61954e72f1e63316d5fa039ac"
DST = f"{MS_USER}/{re.sub(f'-{FORMAT}$', '', SRC.replace('/', '-'))}-W8A8-INT8"
DRY_RUN = True  # True = only list files + create repo. Then set False, rerun.
# The run that creates the repository, a dry run included, fixes its visibility.
PRIVATE = False
WORKERS = 6  # shards in flight at most; fewer if the disk and RAM cannot hold them
WORK_DIR = Path("/content/sync")


class Reference(NamedTuple):
    """A published INT8 checkpoint on ModelScope whose layout the output copies."""

    repo: str
    revision: str


REFERENCES = {
    "GLM-5.3-Flash": Reference(
        "T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken",
        "9f7ff65febc8bb3f423972561030366e0a6e8dfa",
    ),
    "DeepSeek-V4-Flash-0731": Reference(
        "metax-tech/DeepSeek-V4-Flash-0731-W8A8",
        "d657939f0fda8be6a8572339bc1e2b2db0a897ab",
    ),
    "Qwen4-35B-A3B": Reference(
        "Apsara-Stack/Qwen4-35B-A3B-INT8",
        "79deecd3cf5e5dac4c8b2927de7deb41bf074d1d",
    ),
    "Qwen3.8-Flash-Next": Reference(
        "T-HEAD/Qwen3.8-Flash-Next-MoE-Quant-W-INT8-PerChannel-A-INT8-PerToken",
        "48edd0fce942c78f4ae7e463f21266b84e8b1beb",
    ),
}
# compressed-tensors 0.13.0 wrote T-HEAD's quantization_configs and 0.18.0 wrote
# Apsara-Stack's; MetaX's names no version. All of them describe the same int-quantized
# per-channel INT8 weights, which make_quantizer checks. safetensors 0.8 writes
# tensors straight from memory; older versions copy each shard to bytes first. ms2hf
# accepts any modelscope from 1.9 and any huggingface_hub from 0.20, so they are
# pinned here as well; TensorInfo and get_safetensors_metadata come from the latter.
REQUIREMENTS = (
    "ms2hf==0.1.1",
    "modelscope==1.40.3",
    "modelscope-hub==0.7.3",
    "huggingface_hub==2.6.0",
    "compressed-tensors==0.13.0",
    "safetensors==0.8.0",
)
CONFIG = "config.json"
INDEX = "model.safetensors.index.json"
README = "README.md"
# This script writes the weights, config, index and card itself. The checksum list
# hashes the source's files, and some of them change here.
EXCLUDE = (
    r"\.safetensors$|^config\.json$|^model\.safetensors\.index\.json$|^README\.md$"
    r"|SHA256SUMS"
)
ATTEMPTS = 3
RETRY_SLEEP = 10.0
# A tensor's relative rounding error stays near 1% for these weights. A quarter means
# the scale or the packing is wrong, not that the tensor is hard to quantize.
MAX_ERROR = 0.25
# Peak RAM per element of the largest decoded or quantized weight, above its inputs,
# measured on a 4096 x 16384 weight: 17 bytes from FP4 to INT8 (the .long() index
# into FP4_VALUES), 13 from BF16 to INT8, 12 from FP8 to INT8, 8 from FP8 to BF16.
# About a quarter more than the worst case leaves slack.
WORKSPACE_PER_ELEMENT = 22
# The config keys that describe how a checkpoint is quantized.
QUANTIZATION_KEYS = ("quantization_config", "compression_config", "expert_dtype")
# The stored types that decode reads, and the values in each element: FP8, or FP4
# packed two to a byte.
VALUES_PER_ELEMENT = {"F8_E4M3": 1, "I8": 2, "U8": 2}
# The weights of each expert in a fused expert tensor [experts, rows, columns], in
# order, each an equal range of rows and [out, in] like nn.Linear. Qwen4's order was
# checked numerically against Apsara-Stack's INT8 reference, and Qwen3.8-Flash-Next's
# against T-HEAD's. split_experts refuses an
# [experts, in, out] layout by its shapes, but rows that interleave gate and up
# cannot be told apart this way.
FUSED_EXPERTS = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
# This script's limit on shards downloading at once, chosen to match hf-xet's default
# concurrency. About 8 shards at 14 MB/s each filled a 1 Gbps link, and every extra
# download only adds buffers.
DOWNLOADS = 8
# hf-xet keeps at least 1 GB prefetched for each file it downloads, plus a buffer
# per file. Its high-performance mode doubles the buffers and crashed a Colab run.
DOWNLOAD_BYTES = 2_000_000_000

if "google.colab" in sys.modules:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *REQUIREMENTS], check=True
    )

import psutil
import torch
from compressed_tensors.compressors import BaseCompressor, NaiveQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy
from compressed_tensors.quantization.utils import calculate_qparams
from huggingface_hub import ModelCard, RepoFile
from huggingface_hub.errors import RevisionNotFoundError

# huggingface_hub.utils exports its names lazily, which mypy cannot follow.
from huggingface_hub.utils import TensorInfo  # type: ignore[attr-defined]
from modelscope_hub.errors import AlreadyExistsError

# The two private helpers belong to the pinned ms2hf, so retries and the summary
# behave exactly as in hf2ms.
from ms2hf import (
    FileResult,
    HuggingFaceBackend,
    ModelScopeBackend,
    _summarize,
    _with_retries,
    sync_repositories,
)
from safetensors import safe_open
from safetensors.torch import save_file

T = TypeVar("T")


def _retried(action: Callable[[], T], label: str) -> T:
    # _with_retries runs an action that returns nothing.
    results: list[T] = []
    _with_retries(
        lambda: results.append(action()),
        max_retries=ATTEMPTS,
        retry_sleep=RETRY_SLEEP,
        retry_label=label,
    )
    return results[-1]


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Part(NamedTuple):
    """One expert's weight in a fused expert tensor: its rows of the expert's slice."""

    source: str
    expert: int
    rows: slice
    info: TensorInfo  # as if the weight were stored alone


def _size(info: TensorInfo) -> int:
    start, end = info.data_offsets
    return end - start


class Need(NamedTuple):
    """Bytes of disk and of RAM."""

    disk: int
    ram: int


@dataclass(frozen=True)
class Plan:
    """The source's tensors and files, which weights to quantize, and their config.

    weight_map holds the tensors that the output holds, by source shard: the source's
    scales are left out, and fused expert tensors are split into their parts.
    """

    weight_map: Mapping[str, str]
    quantized: frozenset[str]
    config: Mapping[str, Any]
    files: Mapping[str, int]  # every file of the source, and its size
    tensors: Mapping[str, TensorInfo]  # the source's tensors and the parts
    # Each weight that the source stores as FP8 or FP4, and its scale there.
    scales: Mapping[str, str]
    parts: Mapping[str, Part]

    @property
    def shards(self) -> set[str]:
        """The source's shards, each converted to the output shard of that name."""
        return set(self.weight_map.values())

    def weights_in(self, shard: str) -> set[str]:
        """The output tensors that come from a shard."""
        return {key for key, file in self.weight_map.items() if file == shard}

    def stored_as(self, key: str) -> str:
        """The source tensor that holds a weight: a fused one, or the weight."""
        return self.parts[key].source if key in self.parts else key

    def check_shard(self, shard: str, names: set[str]) -> None:
        """Refuse a shard whose tensors are not the ones the index places there."""
        keys = self.weights_in(shard)
        scales = {self.scales[key] for key in keys & self.scales.keys()}
        expected = {self.stored_as(key) for key in keys} | scales
        if names != expected:
            raise ValueError(
                f"{shard} does not hold the tensors {INDEX} lists: "
                f"missing {sorted(expected - names)[:3]}, "
                f"extra {sorted(names - expected)[:3]}"
            )

    def converted(self, shard: str) -> bool:
        """Whether a shard has a weight to quantize, decode or split.

        The output of a shard that has none is the source file.
        """
        changed = self.quantized | self.scales.keys() | self.parts.keys()
        return not changed.isdisjoint(self.weights_in(shard))

    def need(self, shard: str) -> Need:
        """The disk and the RAM that a shard holds at its peak.

        On disk the source file and then the output, unless the source is the
        output. In RAM, while it converts, the output, the workspace of its largest
        decoded or quantized weight and its largest fused expert tensor. An FP4
        source makes an output about twice its size.
        """
        if not self.converted(shard):
            return Need(self.files[shard], 0)
        keys = self.weights_in(shard)
        converted = keys & (self.quantized | self.scales.keys())
        largest = max((math.prod(self.shape(key)) for key in converted), default=0)
        fused = max(
            (
                _size(self.tensors[self.parts[key].source])
                for key in keys & self.parts.keys()
            ),
            default=0,
        )
        output = self.output_bytes(shard)
        return Need(
            self.files[shard] + output,
            output + WORKSPACE_PER_ELEMENT * largest + fused,
        )

    def output_map(self) -> dict[str, str]:
        """The output index, with each scale in the same shard as its weight."""
        scales = {f"{key}_scale": self.weight_map[key] for key in self.quantized}
        return {**self.weight_map, **scales}

    def shape(self, key: str) -> list[int]:
        """The shape of a weight as the output holds it."""
        info = self.tensors[key]
        if key in self.scales:
            return [info.shape[0], VALUES_PER_ELEMENT[info.dtype] * info.shape[1]]
        return info.shape

    def output_bytes(self, shard: str) -> int:
        """The size of a shard's output, from the source's headers."""
        total = 0
        for key in self.weights_in(shard):
            elements = math.prod(self.shape(key))
            if key in self.quantized:
                total += elements + 4 * self.shape(key)[0]
            elif key in self.scales:
                total += 2 * elements
            else:
                total += _size(self.tensors[key])
        return total


def _check_revision(hf: HuggingFaceBackend) -> None:
    try:
        hf.api.model_info(SRC, revision=SRC_REVISION)
    except RevisionNotFoundError:
        newest = hf.api.model_info(SRC).sha
        raise ValueError(
            f"SRC_REVISION {SRC_REVISION} is not a commit of {SRC}. "
            f'Its newest commit is {newest}: set SRC_REVISION = "{newest}".'
        ) from None


def load_plan(hf: HuggingFaceBackend, ms: ModelScopeBackend, meta_dir: Path) -> Plan:
    """Quantize the weights the reference quantized; refuse a source that differs."""
    if MODEL not in REFERENCES:
        raise ValueError(f"MODEL {MODEL!r} is not one of {sorted(REFERENCES)}")
    _check_revision(hf)
    ref = REFERENCES[MODEL]
    reference = {
        name: ms.download_file(
            ref.repo, "model", ref.revision, name, meta_dir / "reference", False
        )
        for name in (CONFIG, INDEX)
    }
    headers = hf.api.get_safetensors_metadata(SRC, revision=SRC_REVISION)
    tensors = {
        key: info
        for file in headers.files_metadata.values()
        for key, info in file.tensors.items()
    }
    reference_keys = set(_read_json(reference[INDEX])["weight_map"])
    weight_map, scales, parts = _output_weights(
        headers.weight_map, tensors, reference_keys
    )
    quantized = _to_quantize(set(weight_map), reference_keys, ref.repo)
    plan = Plan(
        weight_map,
        quantized,
        merge_config(
            _read_json(
                hf.download_file(SRC, "model", SRC_REVISION, CONFIG, meta_dir, False)
            ),
            _read_json(reference[CONFIG]),
        ),
        _source_files(hf, set(headers.weight_map.values())),
        tensors | {key: part.info for key, part in parts.items()},
        scales,
        parts,
    )
    for shard, file in headers.files_metadata.items():
        plan.check_shard(shard, set(file.tensors))
    _check_decodable(plan)
    print(
        f"Plan: {len(quantized)} of {len(weight_map)} tensors to INT8 in "
        f"{len(plan.shards)} shards, the largest "
        f"{max(plan.files[shard] for shard in plan.shards) / 1e9:.1f} GB; "
        f"{len(scales)} weights decoded from FP8 or FP4, {len(parts)} split from "
        "fused expert tensors"
    )
    return plan


def _output_weights(
    weight_map: Mapping[str, str],
    tensors: Mapping[str, TensorInfo],
    reference: set[str],
) -> tuple[dict[str, str], dict[str, str], dict[str, Part]]:
    """The output's tensors by source shard, the source's scales, and the parts.

    A fused expert tensor that the reference holds, such as T-HEAD's Qwen3.8 MTP
    experts, is kept whole.
    """
    scales = _stored_scales(weight_map)
    parts = split_experts({k: v for k, v in tensors.items() if k not in reference})
    dropped = {*scales.values(), *(part.source for part in parts.values())}
    kept = {key: file for key, file in weight_map.items() if key not in dropped}
    split = {key: weight_map[part.source] for key, part in parts.items()}
    return kept | split, scales, parts


def _to_quantize(source: set[str], reference: set[str], repo: str) -> frozenset[str]:
    """The weights that the reference quantizes; refuse a source with other tensors."""
    quantized = frozenset(
        key.removesuffix("_scale") for key in reference if key.endswith(".weight_scale")
    )
    expected = source | {f"{key}_scale" for key in quantized}
    if expected != reference:
        raise ValueError(
            f"{SRC} does not have the tensors of {repo}: "
            f"missing {sorted(reference - expected)[:3]}, "
            f"extra {sorted(expected - reference)[:3]}"
        )
    return quantized


def _stored_scales(weight_map: Mapping[str, str]) -> dict[str, str]:
    # DeepSeek names the scale of X.weight X.scale; Hugging Face's FP8 checkpoints
    # name it X.weight_scale_inv.
    return {
        key: scale
        for key in weight_map
        if key.endswith(".weight")
        for scale in (key.removesuffix("weight") + "scale", f"{key}_scale_inv")
        if scale in weight_map
    }


def split_experts(tensors: Mapping[str, TensorInfo]) -> dict[str, Part]:
    """Each expert's weights in the fused expert tensors; refuse one that won't split.

    A layer's fused tensors must hold the same number of experts.
    """
    parts: dict[str, Part] = {}
    experts: dict[str, int] = {}
    shapes: dict[str, dict[str, list[int]]] = {}
    for key, info in tensors.items():
        layer, _, name = key.rpartition(".experts.")
        if name not in FUSED_EXPERTS:
            continue
        weights, shape = FUSED_EXPERTS[name], info.shape
        if (
            len(shape) != 3
            or experts.setdefault(layer, shape[0]) != shape[0]
            or shape[1] % len(weights)
        ):
            raise ValueError(
                f"Cannot split {key}, a {info.dtype} {shape}, into {len(weights)} "
                f"weights for each of the {experts.get(layer, '?')} experts of {layer}"
            )
        rows = shape[1] // len(weights)
        alone = TensorInfo(
            info.dtype, [rows, shape[2]], (0, _size(info) // shape[0] // len(weights))
        )
        shapes.setdefault(layer, {}).update(dict.fromkeys(weights, alone.shape))
        for expert in range(shape[0]):
            for i, weight in enumerate(weights):
                parts[f"{layer}.experts.{expert}.{weight}.weight"] = Part(
                    key, expert, slice(i * rows, (i + 1) * rows), alone
                )
    _check_layout(shapes)
    return parts


def _check_layout(shapes: Mapping[str, Mapping[str, list[int]]]) -> None:
    """Refuse split experts that are not [I, H] for gate and up and [H, I] for down.

    An [experts, in, out] layout, such as Llama 4's, splits into shapes that fail.
    """
    for layer, found in shapes.items():
        gate, up, down = (found.get(f"{name}_proj") for name in ("gate", "up", "down"))
        if gate != up or (gate and down and down != gate[::-1]):
            raise ValueError(
                f"The fused experts of {layer} split into gate {gate}, up {up} and "
                f"down {down}, not [I, H], [I, H] and [H, I]"
            )


def _check_decodable(plan: Plan) -> None:
    """Refuse a weight that convert_shard cannot read, in the dry run already."""
    for key in plan.quantized - plan.scales.keys():
        if plan.tensors[key].dtype not in {"BF16", "F16", "F32"}:
            raise ValueError(f"Cannot quantize {key}, a {plan.tensors[key].dtype}")
    # check_shard has placed each scale in its weight's shard, and decode multiplies
    # by any floating-point scale.
    for key, scale in plan.scales.items():
        weight, blocks = plan.tensors[key], plan.tensors[scale]
        if not (
            weight.dtype in VALUES_PER_ELEMENT
            and blocks.dtype.startswith(("F", "BF"))
            and len(weight.shape) == 2 == len(blocks.shape)
            and all(
                math.ceil(size / _block(size, count)) == count
                for size, count in zip(plan.shape(key), blocks.shape, strict=True)
            )
        ):
            raise ValueError(
                f"Cannot decode {key}, a {weight.dtype} {weight.shape}, "
                f"with {scale}, a {blocks.dtype} {blocks.shape}"
            )


def merge_config(
    source: Mapping[str, Any], reference: Mapping[str, Any]
) -> dict[str, Any]:
    """The source's config with the reference's description of the quantization."""
    differ = sorted(
        key
        for key in source.keys() | reference.keys()
        if key not in QUANTIZATION_KEYS and source.get(key) != reference.get(key)
    )
    if differ:
        print(f"Source and reference config.json differ in {differ}")
    config = {
        key: value for key, value in source.items() if key not in QUANTIZATION_KEYS
    }
    return config | {
        key: reference[key] for key in QUANTIZATION_KEYS if key in reference
    }


def _source_files(hf: HuggingFaceBackend, shards: set[str]) -> dict[str, int]:
    tree = hf.api.list_repo_tree(SRC, recursive=True, revision=SRC_REVISION)
    files = {item.path: item.size for item in tree if isinstance(item, RepoFile)}
    weights = {name for name in files if name.endswith(".safetensors")}
    if weights != shards:
        raise ValueError(f"{INDEX} and the weight files differ: {weights ^ shards}")
    return files


def _quantize(
    weight: torch.Tensor,
    args: QuantizationArgs,
    compressor: NaiveQuantizationCompressor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    exact = weight.float()
    low, high = torch.aminmax(exact, dim=1, keepdim=True)
    scale, zero_point = calculate_qparams(low, high, args)
    packed = compressor.compress_weight(
        weight=exact, scale=scale, quantization_args=args, zero_point=zero_point
    )["weight"]
    error = float(
        (packed.float() * scale - exact).norm() / exact.norm().clamp_min(1e-12)
    )
    if not math.isfinite(error) or error > MAX_ERROR:
        raise ValueError(f"Relative rounding error {error:.1%} is over {MAX_ERROR:.0%}")
    return packed, scale, error


Quantize = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, float]]


def make_quantizer(config: Mapping[str, Any]) -> Quantize:
    """Build the quantizer from the reference's config, so a bad one fails a dry run."""
    found = [config[key] for key in QUANTIZATION_KEYS[:2] if key in config]
    if len(found) != 1:
        raise ValueError(f"Expected one of {QUANTIZATION_KEYS[:2]} in the reference")
    quantization_config = found[0]
    groups = list(quantization_config["config_groups"].values())
    if len(groups) != 1:
        raise ValueError(f"Expected one quantization group, got {len(groups)}")
    args = QuantizationArgs.model_validate(groups[0]["weights"])
    # The per-row minimum and maximum in _quantize serve only this scheme, and only
    # a symmetric one needs no stored zero point.
    if (
        args.pytorch_dtype() != torch.int8
        or args.strategy != QuantizationStrategy.CHANNEL
        or not args.symmetric
    ):
        raise ValueError(f"Expected symmetric per-channel INT8 weights, got {args}")
    compressor: object = BaseCompressor.load_from_registry(
        quantization_config["format"]
    )
    if not isinstance(compressor, NaiveQuantizationCompressor):
        raise ValueError(f"Format {quantization_config['format']} needs packing")
    return functools.partial(_quantize, args=args, compressor=compressor)


# The E2M1 values of DeepSeek's inference/convert.py, indexed by the 4-bit code.
# compressed-tensors' unpack_fp4_from_uint8 decodes the same table in the same
# nibble order, but it is wrapped in torch.compile, which needs a C++ compiler and
# compiles again in every process.
FP4_VALUES = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
)


def _block(size: int, count: int) -> int:
    # Block formats use power-of-two blocks (128 x 128 for FP8, 1 x 32 for FP4), and
    # the last block of a size that is not a multiple is short. The size divided by
    # the count alone would make a 130-row weight two blocks of 65 rows.
    return 1 << (math.ceil(size / count) - 1).bit_length()


def decode(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode an FP8 or packed FP4 weight (low nibble first) with its block scales."""
    if weight.dtype == torch.float8_e4m3fn:
        values = weight.float()
    else:
        codes = weight.view(torch.uint8)
        values = FP4_VALUES[torch.stack((codes & 15, codes >> 4), -1).flatten(1).long()]
    rows, cols = map(_block, values.shape, scale.shape)
    blocks = scale.float().repeat_interleave(rows, 0).repeat_interleave(cols, 1)
    return values * blocks[: values.shape[0], : values.shape[1]]


def convert_shard(
    shard: str, source: Path, target: Path, plan: Plan, quantize: Quantize
) -> float:
    """Write the INT8 version of one shard; return its worst relative error."""
    output: dict[str, torch.Tensor] = {}
    worst = 0.0
    fused: dict[str, torch.Tensor] = {}
    with safe_open(source, framework="pt") as tensors:
        plan.check_shard(shard, set(tensors.keys()))
        # In the order of their source tensors, so that one fused tensor at a time is
        # in RAM. safetensors 0.8 writes the parts that stay views of it.
        for key in sorted(plan.weights_in(shard), key=plan.stored_as):
            part = plan.parts.get(key)
            if part is None:
                tensor = tensors.get_tensor(key)
            else:
                if part.source not in fused:
                    fused.clear()
                    fused[part.source] = tensors.get_tensor(part.source)
                tensor = fused[part.source][part.expert, part.rows]
            if key in plan.scales:
                tensor = decode(tensor, tensors.get_tensor(plan.scales[key]))
            if key in plan.quantized:
                tensor, output[f"{key}_scale"], error = quantize(tensor)
                worst = max(worst, error)
            elif key in plan.scales:
                tensor = tensor.bfloat16()
            output[key] = tensor
    save_file(output, target, metadata={"format": "pt"})
    return worst


@dataclass(frozen=True)
class Limits:
    """Shards in flight, downloading and quantizing at once, and the bytes of disk
    and RAM that they share."""

    workers: int
    downloads: int
    quantizing: int
    disk: int
    ram: int


class Budget:
    """Bytes of disk or RAM, handed out in the order they are asked for.

    In order, so that a shard that needs much waits for the shards before it to
    finish instead of being passed by smaller ones for the whole run.
    """

    def __init__(self, total: int) -> None:
        self.free = total
        self._tickets = itertools.count()
        self._serving = 0
        self._changed = threading.Condition()

    def take(self, amount: int) -> None:
        """Wait for this caller's turn and for amount bytes, and hold them."""
        with self._changed:
            ticket = next(self._tickets)
            self._changed.wait_for(
                lambda: self._serving == ticket and self.free >= amount
            )
            self.free -= amount
            self._serving += 1
            self._changed.notify_all()

    def give(self, amount: int) -> None:
        """Hand back bytes that take held."""
        with self._changed:
            self.free += amount
            self._changed.notify_all()

    @contextlib.contextmanager
    def held(self, amount: int) -> Iterator[None]:
        """Hold amount bytes inside the block."""
        self.take(amount)
        try:
            yield
        finally:
            self.give(amount)


def _make_transfer(
    plan: Plan,
    hf: HuggingFaceBackend,
    ms: ModelScopeBackend,
    quantize: Quantize,
    limits: Limits,
) -> tuple[Callable[[str], float], threading.Event]:
    """The transfer of one shard, and the event that stops shards not yet started."""
    stop = threading.Event()
    downloads = threading.Semaphore(limits.downloads)
    disk, ram = Budget(limits.disk), Budget(limits.ram)

    def transfer(shard: str) -> float:
        need = plan.need(shard)
        with disk.held(need.disk):
            # A shard that waited for the disk while the run stopped does not start.
            if stop.is_set():
                raise CancelledError(shard)
            return send(shard, need)

    def send(shard: str, need: Need) -> float:
        shard_dir = Path(tempfile.mkdtemp(prefix="int8-", dir=WORK_DIR))
        try:
            with downloads, ram.held(DOWNLOAD_BYTES):
                source = _retried(
                    lambda: hf.download_file(
                        SRC, "model", SRC_REVISION, shard, shard_dir, False
                    ),
                    f"Download {shard}",
                )
            target, error = source, 0.0
            if plan.converted(shard):
                target = shard_dir / "int8.safetensors"
                with ram.held(need.ram):
                    error = convert_shard(shard, source, target, plan, quantize)
                source.unlink()
            message = f"hf2ms: sync {shard} (W8A8 INT8)"
            _retried(
                lambda: ms.upload_file(DST, "model", shard, target, message),
                f"Upload {shard}",
            )
            return error
        finally:
            shutil.rmtree(shard_dir, ignore_errors=True)

    return transfer, stop


def _run_shards(
    transfer: Callable[[str], float],
    stop: threading.Event,
    shards: list[str],
    workers: int,
) -> list[FileResult]:
    def run_one(shard: str) -> FileResult:
        try:
            error = transfer(shard)
            result = FileResult(shard, "uploaded", f"worst error {error:.2%}")
        except Exception as exc:  # pylint: disable=broad-exception-caught
            result = FileResult(shard, "failed", repr(exc))
        free = psutil.virtual_memory().available / 1e9
        print(f"{result.status} {shard}: {result.message}, RAM free {free:.1f} GB")
        return result

    if not shards:
        return []
    results = [run_one(shards[0])]
    if results[0].status == "failed":
        return results
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = [pool.submit(run_one, shard) for shard in shards[1:]]
    try:
        results += [future.result() for future in as_completed(futures)]
    except BaseException:
        # Finish the shards already running, so that a rerun cannot overlap them.
        running = sum(future.running() for future in futures)
        print(f"Stopping: waiting for {running} running shards", flush=True)
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown()
    return results


def capacity(plan: Plan, shards: list[str]) -> Limits:
    """Measure the disk and the RAM free now, and how many shards fit in them.

    Each shard holds its own need while it runs (see Plan.need), and a download
    holds DOWNLOAD_BYTES of RAM, so a large shard runs beside small ones instead of
    setting the pace for all of them. Uploads stream from disk in 16 MB reads.
    """
    needs = [plan.need(shard) for shard in shards]
    free = shutil.disk_usage(WORK_DIR).free
    available = psutil.virtual_memory().available
    disk_need = max(need.disk for need in needs)
    ram_need = max(need.ram for need in needs) + DOWNLOAD_BYTES
    if free < disk_need or available < ram_need:
        raise RuntimeError(
            f"One shard needs {disk_need / 1e9:.1f} GB of disk and "
            f"{ram_need / 1e9:.1f} GB of RAM; "
            f"{free / 1e9:.1f} and {available / 1e9:.1f} GB are free"
        )
    # More shards than the smallest ones fill the disk with would only wait.
    workers = min(WORKERS, _fitting([need.disk for need in needs], free))
    # The RAM budget holds back downloads that do not fit beside a conversion.
    downloads = min(DOWNLOADS, workers)
    # Only an estimate, for torch's threads: the RAM budget decides at run time.
    rams = [need.ram for need in needs if need.ram]
    room = available - downloads * DOWNLOAD_BYTES
    quantizing = min(workers, max(1, _fitting(rams, room))) if rams else 0
    return Limits(workers, downloads, quantizing, free, available)


def _fitting(sizes: list[int], room: int) -> int:
    """How many of the smallest sizes fit in room together."""
    return sum(total <= room for total in itertools.accumulate(sorted(sizes)))


def _clear_work_dir() -> None:
    # A killed kernel skips the cleanup of the per-file folders that this script and
    # ms2hf create, and they would count against the disk.
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for stale in [*WORK_DIR.glob("int8-*"), *WORK_DIR.glob("ms2hf-file-*")]:
        shutil.rmtree(stale, ignore_errors=True)


def _create_target(ms: ModelScopeBackend) -> None:
    # ms2hf 0.1.1 recognises an existing repository only by English words or 重复
    # in the error text, and ModelScope now answers "Duplicate entity: 已存在".
    try:
        ms.create_repo(DST, "model", private=PRIVATE)
    except AlreadyExistsError:
        print(f"{DST} already exists; its visibility stays as it is")


def copy_other_files(workers: int) -> list[FileResult]:
    """Copy the files that this script does not write, exactly as hf2ms does."""
    return sync_repositories(
        direction="hf2ms",
        source_repo=SRC,
        target_repo=DST,
        repo_type="model",
        source_revision=SRC_REVISION,
        target_revision=None,
        work_dir=WORK_DIR,
        include_regex=None,
        exclude_regex=[EXCLUDE],
        force=False,
        workers=workers,
        max_retries=ATTEMPTS,
        retry_sleep=RETRY_SLEEP,
        hf_token=os.environ["HF_TOKEN"],
        ms_token=os.environ["MS_TOKEN"],
        create_target=False,
        private=PRIVATE,
        dry_run=DRY_RUN,
        keep_local=False,
        commit_message_template="{direction}: sync {path}",
    )


def _upload_text(
    ms: ModelScopeBackend, name: str, text: str, out_dir: Path
) -> FileResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(text, encoding="utf-8")
    _retried(
        lambda: ms.upload_file(
            DST, "model", name, out_dir / name, f"hf2ms: write {name}"
        ),
        f"Upload {name}",
    )
    return FileResult(name, "uploaded", "written")


def _model_card(hf: HuggingFaceBackend, plan: Plan, meta_dir: Path) -> str:
    card = ModelCard.load(
        hf.download_file(SRC, "model", SRC_REVISION, README, meta_dir, False)
    )
    card.data.base_model = SRC
    card.data.base_model_relation = "quantized"
    tags = [tag for tag in card.data.tags or [] if not re.fullmatch(FORMAT, tag)]
    card.data.tags = list(dict.fromkeys([*tags, "int8", "w8a8", "compressed-tensors"]))
    ref = REFERENCES[MODEL].repo
    decoded = (
        "Weights that the source stores as FP8 or FP4 were decoded first, and those "
        f"that {ref} keeps unquantized are BF16. "
        if plan.scales
        else ""
    )
    split = (
        "The fused expert tensors of the source are split into one weight per expert "
        f"where {ref} stores them that way. "
        if plan.parts
        else ""
    )
    card.text = (
        f"> **W8A8 INT8.** This is {SRC} at revision {SRC_REVISION[:7]}. "
        f"Of the {len(plan.weight_map)} tensors here besides the INT8 scales, "
        f"{len(plan.quantized)}, the weights that {ref} quantizes, are INT8, rounded "
        "to nearest from the source weights with one FP32 scale per output row, and "
        "activations are quantized to INT8 per token at run time. "
        f"{decoded}{split}The other tensors keep their source types. The files besides "
        "README.md, config.json and the weights are copied unchanged and may describe "
        "the source's format. The original card follows; where it describes the "
        "weights' format, it describes the source model.\n\n"
    ) + card.text
    return str(card)


def _ask_tokens() -> None:
    for name, label in (("HF_TOKEN", "Hugging Face"), ("MS_TOKEN", "ModelScope")):
        if not os.environ.get(name):
            os.environ[name] = getpass(f"{label} token: ")


def _run(meta_dir: Path) -> None:
    hf = HuggingFaceBackend(token=os.environ["HF_TOKEN"])
    ms = ModelScopeBackend(token=os.environ["MS_TOKEN"])
    plan = load_plan(hf, ms, meta_dir)
    quantize = make_quantizer(plan.config)
    _clear_work_dir()
    _create_target(ms)
    existing = {item.path for item in ms.list_files(DST, "model", None)}
    todo = sorted(plan.shards - existing)
    # Only the shards need the disk and RAM that capacity checks.
    limits = capacity(plan, todo) if todo else Limits(WORKERS, 0, 0, 0, 0)
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // max(1, limits.quantizing)))
    results = copy_other_files(WORKERS)
    results += [
        FileResult(shard, "skipped", "already exists")
        for shard in sorted(plan.shards & existing)
    ]
    print(
        f"{len(todo)} shards to convert, up to {min(limits.workers, len(todo))} at a "
        f"time and {limits.downloads} downloading, in {limits.disk / 1e9:.0f} GB of "
        f"disk and {limits.ram / 1e9:.0f} GB of RAM"
    )
    texts = [CONFIG, *({README} & plan.files.keys())]
    if DRY_RUN:
        planned = [*todo, *texts, *({INDEX} - existing)]
        _summarize(results + [FileResult(name, "dry-run", "") for name in planned])
        return
    # Regenerated on every run: ModelScope may create its own README.md, and both
    # files are small.
    config = json.dumps(plan.config, indent=2) + "\n"
    results.append(_upload_text(ms, CONFIG, config, meta_dir / "out"))
    if README in texts:
        card = _model_card(hf, plan, meta_dir)
        results.append(_upload_text(ms, README, card, meta_dir / "out"))
    results += _run_shards(
        *_make_transfer(plan, hf, ms, quantize, limits), todo, limits.workers
    )
    if INDEX not in existing and not any(r.status == "failed" for r in results):
        index = json.dumps({"metadata": {}, "weight_map": plan.output_map()}, indent=2)
        results.append(_upload_text(ms, INDEX, index + "\n", meta_dir / "out"))
    if _summarize(results):
        raise RuntimeError(
            "Some files failed. A rerun retries them; a refused shard fails again."
        )
    print(f"Done: https://www.modelscope.cn/models/{DST}")


if __name__ == "__main__":
    _ask_tokens()
    with tempfile.TemporaryDirectory(prefix="int8-meta-") as meta:
        _run(Path(meta))
