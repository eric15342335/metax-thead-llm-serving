"""Quantize a model on Hugging Face to W8A8 or W4A8 on ModelScope, like a reference.

Paste this file into one Google Colab cell, edit the settings below and run it, first
with DRY_RUN = True. The dry run creates the ModelScope repository, checks the plan
and the quantization settings, and lists what it would transfer without downloading
any weights. A rerun skips every shard that is already on ModelScope, so a stopped
run resumes where it stopped, as hf2ms does. It trusts those shards by name, so a
changed SRC_REVISION or a changed script needs a new DST.

The output has the layout of a published quantized checkpoint of the same model,
chosen by MODEL in REFERENCES. vLLM and SGLang load the INT8 scheme as
compressed-tensors; the INT4 one is MetaX's, whose runtime reads the packing below.
The reference's index says what each weight becomes. A weight the reference stores as
weight_packed becomes INT4, packed eight values to an int32 word; every other weight
with a weight_scale becomes INT8. Both are symmetric and have one scale per output
row, shape [out, 1], except the engram tables of GROUPED, which the reference
quantizes in groups of 32 columns as the source already stores them. Activations are
quantized per token at run time, so the checkpoint holds no activation scales.
Weights that the source stores as FP8 with block scales or as packed FP4 with group
scales are decoded first; those the reference keeps unquantized become BF16, and the
source's scales are dropped. Expert weights that the source fuses into one tensor per
layer are split per expert, unless the reference keeps that tensor whole. Every other
tensor is copied unchanged, and a shard with nothing to quantize, decode or split is
uploaded as it was downloaded. config.json gets the reference's description of the
quantization, and the model card names the source and the format.

compressed-tensors, the library that defines the format, does the INT8 arithmetic:
the weight settings come from the reference's config, calculate_qparams() turns each
row's minimum and maximum into a scale, and the compressor that the config names
writes the INT8 weight. The INT4 weights are packed here instead, because
compressed-tensors writes a nibble as the value plus eight and MetaX's runtime reads
it as two's complement; see pack_int4.

The checkpoints are larger than a Colab disk holds, so tools that quantize a local
copy cannot run here. This script streams them instead: the files other than weights
go through ms2hf's sync_repositories(), the code behind hf2ms, and up to WORKERS
threads each download one shard, quantize it, upload it and delete it. Each shard
holds the disk and RAM it needs out of what the runtime has free at the start, so
the same settings suit any Colab machine. A shard whose output is larger than
STREAM_BYTES, such as DeepSeek V4.1's two 98 GB engram tables, is converted a block
of rows at a time and written as it goes, because it does not fit in RAM whole. The
first shard runs alone, so that a broken setup fails after one download. The index
is uploaded last, so the repository cannot be loaded until every shard is there.
"""

# Colab installs the packages when the cell runs, so the imports follow the install.
# ruff: noqa: E402
# pylint: disable=wrong-import-position
# One cell has to hold the whole script, so it is longer than the usual limit.
# pylint: disable=too-many-lines

import contextlib
import functools
import itertools
import json
import math
import os
import re
import shutil
import struct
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
# DeepSeek V4.1: MODEL = "DeepSeek-V4.1-Flash-1214",
# SRC = "ressl/DeepSeek-V4.1-Flash-1214-uncensored",
# SRC_REVISION = "a16ae994d7c0c91e74287361023fb3868d365734"; its two engram shards
# each need 206 GB of disk, which only a paid Colab runtime has.
DRY_RUN = True  # True = only list files + create repo. Then set False, rerun.
# The run that creates the repository, a dry run included, fixes its visibility.
PRIVATE = False
WORKERS = 6  # shards in flight at most; fewer if the disk and RAM cannot hold them
WORK_DIR = Path("/content/sync")


class Reference(NamedTuple):
    """A published quantized checkpoint on ModelScope whose layout the output copies."""

    repo: str
    revision: str
    # The format, for DST and the model card: the reference's own name for it.
    scheme: str = "W8A8-INT8"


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
    # The 1017 release of the same architecture: its text_config and vision_config
    # are identical to the 1214 source's, so its layout describes 1214 as well.
    "DeepSeek-V4.1-Flash-1214": Reference(
        "metax-tech/DeepSeek-V4.1-Flash-1017-W4A8",
        "1bab80583f44d25dbaa4607a2dbd48fa89d8893d",
        "W4A8",
    ),
}
# load_plan reports an unknown MODEL; DST falls back to the common scheme until then.
SCHEME = REFERENCES[MODEL].scheme if MODEL in REFERENCES else "W8A8-INT8"
DST = f"{MS_USER}/{re.sub(f'-{FORMAT}$', '', SRC.replace('/', '-'))}-{SCHEME}"
# compressed-tensors 0.13.0 wrote T-HEAD's quantization_configs and 0.18.0 wrote
# Apsara-Stack's; MetaX's names no version. They describe per-channel int-quantized
# weights, INT8 and, for MetaX's W4A8 references, INT4, which make_quantizers
# checks. safetensors 0.8 writes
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
# A tensor's relative rounding error stays near 1% for an INT8 weight and near 8% for
# an INT4 one. A quarter means the scale or the packing is wrong, not that the tensor
# is hard to quantize.
MAX_ERROR = 0.25
# Peak RAM per element of the largest decoded or quantized weight, above its inputs,
# measured on a 4096 x 16384 weight: 17 bytes from FP4 to INT8 (the .long() index
# into FP4_VALUES), 13 from BF16 to INT8, 12 from FP8 to INT8, 8 from FP8 to BF16.
# The INT4 clip search holds the best weight and its error beside the candidate's,
# 20 bytes from FP4. About a quarter more than the worst case leaves slack.
WORKSPACE_PER_ELEMENT = 26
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
# INT4 values per int32 word, and the largest magnitude this scheme stores. MetaX's
# runtime reads a word as eight two's-complement nibbles, lowest first; a symmetric
# scale leaves -8, which two's complement could hold, unused. See
# CompressedTensorsW4A8Int4MoEMethod in vllm-metax.
VALUES_PER_WORD = 8
INT4_MAX = 7
# Candidate clips of each row's largest magnitude, searched per row for the smallest
# squared error. Plain INT4 round-to-nearest (a clip of 1.0, which reproduces MetaX's
# own RTN export byte for byte) leaves a relative error of 0.171 on DeepSeek V4.1's
# experts; this grid leaves 0.079, matching what a scale per 32 columns would give
# without its extra scales. The optimum sits near 0.6, so the grid starts below it.
# A step of 0.01 instead reaches 0.0788 against 0.0790, which is not worth five times
# the search: the expert weights alone are 557 billion values, 5 hours of this grid.
INT4_CLIPS = tuple(clip / 100 for clip in range(50, 101, 5))
# Modules the reference quantizes in groups of this many columns instead of per
# output row: DeepSeek V4.1's engram tables, whose rows are 256 columns wide and
# carry 8 scales. MacaInt8EngramEmbedding registers dim // 32 scale columns.
GROUPED = {".engram.embed": 32}
# Reference tensors the output leaves out, because no source tensor produces them.
# The rotations come from the QuaRot stage of MetaX's own pipeline, which this script
# does not run, and the runtime builds no rotation module when config.json describes
# none. The draft model's embedding and head are copies of the target's, which it
# aliases when the checkpoint has none of its own; see dspark.py in vllm-metax.
REFERENCE_ONLY = r"\.engram\.global_rotation\.|^mtp\.\d+\.(embed|head)\.weight$"
# A shard whose output is larger than this is converted a block of rows at a time.
# Only DeepSeek V4.1's engram shards are, at 104 GB each.
STREAM_BYTES = 8 * 10**9
# The decoded values one block of a streamed weight holds, so that its workspace
# stays near a gigabyte.
BLOCK_VALUES = 10**9 // WORKSPACE_PER_ELEMENT

if "google.colab" in sys.modules:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *REQUIREMENTS], check=True
    )

import psutil
import torch
from compressed_tensors.compressors import BaseCompressor, NaiveQuantizationCompressor
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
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


# Every derived size the run needs belongs to the plan, so that a dry run reports
# the same numbers a conversion uses; hence the many small methods.
@dataclass(frozen=True)
class Plan:  # pylint: disable=too-many-instance-attributes,too-many-public-methods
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
    # The quantized weights the reference packs into INT4 words, a subset of
    # quantized; the rest become INT8.
    packed: frozenset[str] = frozenset()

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
        source makes an INT8 output about twice its size and an INT4 one slightly
        smaller than itself. A streamed shard holds every output but the blocked weights
        themselves, which it writes as it converts them.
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
        if self.streamed(shard):
            blocked = self.blocked(shard)
            held = output - sum(self.weight_bytes(key) for key in blocked)
            block = max(
                (self.block_step(key) * self.shape(key)[1] for key in blocked),
                default=0,
            )
            return Need(
                self.files[shard] + output,
                held + WORKSPACE_PER_ELEMENT * block + fused,
            )
        return Need(
            self.files[shard] + output,
            output + WORKSPACE_PER_ELEMENT * largest + fused,
        )

    def streamed(self, shard: str) -> bool:
        """Whether a shard's output is too large to hold in RAM while it is built."""
        return self.converted(shard) and self.output_bytes(shard) > STREAM_BYTES

    def output_map(self) -> dict[str, str]:
        """The output index, with each scale in the same shard as its weight."""
        scales = {f"{key}_scale": self.weight_map[key] for key in self.quantized}
        weights = {self.output_name(key): file for key, file in self.weight_map.items()}
        return {**weights, **scales}

    def output_name(self, key: str) -> str:
        """The name the output holds a weight under: INT4 weights are packed."""
        return f"{key}_packed" if key in self.packed else key

    def shape(self, key: str) -> list[int]:
        """A weight's shape in values, which an INT4 output holds eight to a word."""
        info = self.tensors[key]
        if key in self.scales:
            return [info.shape[0], VALUES_PER_ELEMENT[info.dtype] * info.shape[1]]
        return info.shape

    def output_bytes(self, shard: str) -> int:
        """The size of a shard's output, from the source's headers.

        The safetensors header is left out: it is a few bytes for each tensor.
        """
        return self.scale_bytes(shard) + sum(
            self.weight_bytes(key) for key in self.weights_in(shard)
        )

    def weight_bytes(self, key: str) -> int:
        """The bytes a weight takes in the output, without its scales."""
        elements = math.prod(self.shape(key))
        if key in self.packed:
            return elements // 2  # eight values to a four-byte word
        if key in self.quantized:
            return elements
        if key in self.scales:
            return 2 * elements  # decoded to BF16
        return _size(self.tensors[key])

    def blocked(self, shard: str) -> list[str]:
        """The weights of a streamed shard written a block of rows at a time."""
        keys = self.weights_in(shard)
        return sorted(key for key in keys if math.prod(self.shape(key)) > BLOCK_VALUES)

    def block_step(self, key: str) -> int:
        """The rows one block of a weight holds: whole rows of its source scales."""
        columns = self.shape(key)[1]
        height = self.scale_height(key)
        return max(1, BLOCK_VALUES // columns // height) * height

    def scale_height(self, key: str) -> int:
        """The rows of a weight one source scale row covers; 1 without scales."""
        scale = self.scales.get(key)
        if scale is None:
            return 1
        return _block(self.shape(key)[0], self.tensors[scale].shape[0])

    def scale_bytes(self, shard: str) -> int:
        """The bytes a shard's output scales take."""
        return sum(
            self.shape(key)[0] * self.scale_columns(key) * self.scale_itemsize(key)
            for key in self.weights_in(shard) & self.quantized
        )

    def output_header(self, shard: str) -> dict[str, tuple[torch.dtype, list[int]]]:
        """Every output tensor of a shard, in the order a streamed one writes them.

        A blocked weight comes before its own scale, because the scales are only
        complete once its blocks are written. The rest follow widest dtype first,
        as safetensors' own writer orders them, which keeps them aligned.
        """
        blocked = self.blocked(shard)
        header: dict[str, tuple[torch.dtype, list[int]]] = {}
        for key in blocked:
            header |= self.output_tensors(key)
        rest: dict[str, tuple[torch.dtype, list[int]]] = {}
        for key in self.weights_in(shard) - set(blocked):
            rest |= self.output_tensors(key)

        def widest(name: str) -> tuple[int, str]:
            return (-int(rest[name][0].itemsize), name)  # pylint: disable=no-member

        for name in sorted(rest, key=widest):
            header[name] = rest[name]
        return header

    def output_tensors(self, key: str) -> dict[str, tuple[torch.dtype, list[int]]]:
        """The dtype and the shape of each output tensor one source weight becomes."""
        shape = self.shape(key)
        if key not in self.quantized:
            dtype = torch.bfloat16 if key in self.scales else self.dtype(key)
            return {key: (dtype, shape)}
        rows, columns = shape
        packed = key in self.packed
        return {
            self.output_name(key): (
                torch.int32 if packed else torch.int8,
                [rows, columns // VALUES_PER_WORD if packed else columns],
            ),
            f"{key}_scale": (self.scale_dtype(key), [rows, self.scale_columns(key)]),
        }

    def dtype(self, key: str) -> torch.dtype:
        """The torch dtype of a tensor the output copies unchanged."""
        name = self.tensors[key].dtype
        if name not in DTYPES:
            raise ValueError(f"Cannot copy {key}, a {name}")
        return DTYPES[name]

    def scale_columns(self, key: str) -> int:
        """The scales one output row of a quantized weight holds."""
        group = self.group(key)
        return self.shape(key)[1] // group if group else 1

    def group(self, key: str) -> int | None:
        """The columns one scale of a weight covers, where the reference groups them.

        The module has to be the weight's own, so that a sibling whose name starts
        the same way, such as engram.embed_proj beside engram.embed, is not grouped.
        """
        for module, columns in GROUPED.items():
            if key.endswith(f"{module}.weight"):
                return columns
        return None

    def scale_dtype(self, key: str) -> torch.dtype:
        """The dtype the reference stores a scale in, smaller where it stores many.

        The engram tables hold one scale per 32 columns of 384 million rows, which
        is 6 GB in BF16 and twice that in FP32. Every loader copies a scale into
        its own parameter, which is FP32 throughout vllm-metax.
        """
        if key in self.packed:
            return torch.float16  # pack_int4 already rounds to it
        return torch.bfloat16 if self.group(key) else torch.float32

    def scale_itemsize(self, key: str) -> int:
        """The bytes one of a weight's scales takes."""
        # torch's stubs hide dtype attributes from pylint.
        return int(self.scale_dtype(key).itemsize)  # pylint: disable=no-member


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
    reference_keys = _reference_keys(ms, ref, meta_dir)
    headers = hf.api.get_safetensors_metadata(SRC, revision=SRC_REVISION)
    tensors = {
        key: info
        for file in headers.files_metadata.values()
        for key, info in file.tensors.items()
    }
    weight_map, scales, parts = _output_weights(
        headers.weight_map, tensors, reference_keys
    )
    quantized, packed = _to_quantize(set(weight_map), reference_keys, ref.repo)
    plan = Plan(
        weight_map,
        quantized,
        _merged_config(hf, ms, ref, meta_dir),
        _source_files(hf, set(headers.weight_map.values())),
        tensors | {key: part.info for key, part in parts.items()},
        scales,
        parts,
        packed,
    )
    for shard, file in headers.files_metadata.items():
        plan.check_shard(shard, set(file.tensors))
    _check_decodable(plan, make_quantizers(plan.config))
    _check_writable(plan)
    _print_plan(plan)
    return plan


def _reference_file(
    ms: ModelScopeBackend, ref: Reference, name: str, meta_dir: Path
) -> Any:
    """One of the reference's files, read as JSON."""
    path = ms.download_file(
        ref.repo, "model", ref.revision, name, meta_dir / "reference", False
    )
    return _read_json(path)


def _reference_keys(ms: ModelScopeBackend, ref: Reference, meta_dir: Path) -> set[str]:
    """The tensor names of the reference's index, which say what each weight becomes."""
    return set(_reference_file(ms, ref, INDEX, meta_dir)["weight_map"])


def _merged_config(
    hf: HuggingFaceBackend, ms: ModelScopeBackend, ref: Reference, meta_dir: Path
) -> dict[str, Any]:
    """The source's config.json with the reference's description of the quantization."""
    source = hf.download_file(SRC, "model", SRC_REVISION, CONFIG, meta_dir, False)
    return merge_config(_read_json(source), _reference_file(ms, ref, CONFIG, meta_dir))


def _print_plan(plan: Plan) -> None:
    """Say what the run will do, so that a dry run shows it."""
    streamed = sum(plan.streamed(shard) for shard in plan.shards)
    print(
        f"Plan: {len(plan.quantized) - len(plan.packed)} of {len(plan.weight_map)} "
        f"tensors to INT8 and {len(plan.packed)} to INT4 in {len(plan.shards)} "
        f"shards, the largest "
        f"{max(plan.files[shard] for shard in plan.shards) / 1e9:.1f} GB; "
        f"{len(plan.scales)} weights decoded from FP8 or FP4, {len(plan.parts)} "
        f"split from fused expert tensors, {streamed} shards written a block at a time"
    )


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


def _suffixed(reference: set[str], suffix: str) -> frozenset[str]:
    """The weights the reference holds under X.weight plus a suffix."""
    return frozenset(
        key.removesuffix(suffix)
        for key in reference
        if key.endswith(f".weight{suffix}")
    )


def _to_quantize(
    source: set[str], reference: set[str], repo: str
) -> tuple[frozenset[str], frozenset[str]]:
    """The weights the reference quantizes and packs; refuse other tensors.

    The reference names a packed weight X.weight_packed and holds no X.weight.
    """
    kept = {key for key in reference if not re.search(REFERENCE_ONLY, key)}
    quantized = _suffixed(kept, "_scale")
    packed = _suffixed(kept, "_packed")
    named = {f"{key}_packed" if key in packed else key for key in source}
    expected = named | {f"{key}_scale" for key in quantized}
    if expected != kept:
        raise ValueError(
            f"{SRC} does not have the tensors of {repo}: "
            f"missing {sorted(kept - expected)[:3]}, "
            f"extra {sorted(expected - kept)[:3]}"
        )
    _check_producers(source, quantized, packed, repo)
    return quantized, packed


def _check_producers(
    source: set[str], quantized: frozenset[str], packed: frozenset[str], repo: str
) -> None:
    """Refuse a reference and a source that cannot produce each quantized weight."""
    if not packed <= quantized:
        raise ValueError(f"{repo} packs weights with no scale: {sorted(packed)[:3]}")
    if not quantized <= source:
        raise ValueError(
            f"{repo} quantizes weights {SRC} does not have: "
            f"{sorted(quantized - source)[:3]}"
        )
    # Names this script writes itself; a source that holds one would overwrite the
    # converted tensor, because convert_shard copies it unchanged.
    written = {f"{key}_scale" for key in quantized} | {
        f"{key}_packed" for key in packed
    }
    if written & source:
        raise ValueError(
            f"{SRC} already holds tensors this script writes: "
            f"{sorted(written & source)[:3]}"
        )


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


def _check_decodable(plan: Plan, quantizers: "Quantizers") -> None:
    """Refuse what convert_shard cannot write, in the dry run already."""
    if plan.packed and quantizers.packed is None:
        raise ValueError(
            f"The reference packs {len(plan.packed)} weights but its config has no "
            "4-bit group"
        )
    for key in plan.quantized - plan.scales.keys():
        if plan.tensors[key].dtype not in {"BF16", "F16", "F32"}:
            raise ValueError(f"Cannot quantize {key}, a {plan.tensors[key].dtype}")
    # A weight the source stores with scales and the reference does not quantize is
    # decoded to BF16; without them its codes would be copied as they are.
    for key in plan.weight_map.keys() - plan.quantized - plan.scales.keys():
        if plan.tensors[key].dtype in VALUES_PER_ELEMENT:
            raise ValueError(
                f"Cannot copy {key}, a {plan.tensors[key].dtype} with no scale"
            )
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


def _check_writable(plan: Plan) -> None:
    """Refuse an output shape or order this script cannot write."""
    for key in plan.quantized:
        if len(plan.shape(key)) != 2:
            raise ValueError(
                f"Cannot quantize {key}, a {plan.shape(key)}: a quantized weight has "
                "rows and columns"
            )
        columns = plan.shape(key)[1]
        if key in plan.packed and columns % VALUES_PER_WORD:
            raise ValueError(
                f"Cannot pack {key}, {columns} columns wide, into "
                f"{VALUES_PER_WORD}-value words"
            )
        for module, group in GROUPED.items():
            if module in key and columns % group:
                raise ValueError(
                    f"Cannot quantize {key}, {columns} columns wide, in groups "
                    f"of {group}"
                )
    # A streamed shard is written by hand, so its order has to align every tensor.
    for shard in plan.shards:
        if plan.streamed(shard):
            header_offsets(plan.output_header(shard))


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


def _check_error(error: float) -> float:
    if not math.isfinite(error) or error > MAX_ERROR:
        raise ValueError(f"Relative rounding error {error:.1%} is over {MAX_ERROR:.0%}")
    return error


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
    return packed, scale, _check_error(error)


def pack_int4(
    weight: torch.Tensor, clips: tuple[float, ...] = INT4_CLIPS
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize a weight to INT4 per output row and pack it as MetaX's runtime reads it.

    The scale is the row's largest magnitude, clipped by the candidate of clips that
    leaves the smallest squared error in the row, over the largest nibble. MetaX's own
    exporter computes it in BF16 and rounds in BF16, which clips = (1.0,) reproduces
    exactly; the arithmetic is kept here so that a clipped scale rounds the same way.
    """
    exact = weight.bfloat16()
    reference = exact.float()  # once, not inside the search
    amax = exact.abs().amax(dim=1, keepdim=True)
    best = torch.zeros_like(exact)
    scale = torch.zeros(amax.shape, dtype=torch.float16)
    worst = torch.full(amax.shape, torch.inf)
    for clip in clips:
        # The scale the file will hold, so that the error below is the one a
        # reader sees: a scale FP16 cannot hold becomes zero or infinity here,
        # not silently after the check. A BF16 value inside FP16's normal range
        # survives both casts, which is what keeps MetaX's rounding. A row of
        # zeros divides 0 by 0, so nothing is ever closer than the zeros best
        # and scale start as, which is what MetaX's exporter writes for it.
        candidate = (clip * amax / INT4_MAX).bfloat16().to(torch.float16)
        rounded = torch.round(exact / candidate.bfloat16()).clamp(-INT4_MAX, INT4_MAX)
        error = _squared_error(rounded, candidate, reference)
        closer = error < worst
        best = torch.where(closer, rounded, best)
        scale = torch.where(closer, candidate, scale)
        worst = torch.where(closer, error, worst)
    unusable = ((scale == 0) & (amax > 0)) | ~scale.float().isfinite()
    if bool(unusable.any()):
        raise ValueError(
            f"{int(unusable.sum())} of {len(amax)} rows have no FP16 scale: their "
            f"largest magnitudes run from {float(amax[unusable].min()):.3e} to "
            f"{float(amax[unusable].max()):.3e}"
        )
    # Of the stored scales, not of the BF16 candidates the search compared.
    error = _squared_error(best, scale, reference).sum().sqrt()
    relative = float(error / reference.norm().clamp_min(1e-12))
    return _pack_words(best.to(torch.int32)), scale, _check_error(relative)


def _squared_error(
    rounded: torch.Tensor, scale: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """Each row's squared rounding error against an FP32 copy of the weight."""
    difference = rounded.float() * scale.float() - reference
    return difference.pow(2).sum(dim=1, keepdim=True)


def _pack_words(values: torch.Tensor) -> torch.Tensor:
    """Pack INT4 values into int32 words, eight columns to a word, lowest first."""
    rows, columns = values.shape
    # In int64, because the top nibble of a word overflows a signed int32, and a
    # nibble at a time, so that the widened copy is an eighth of the weight.
    words = torch.zeros(rows, columns // VALUES_PER_WORD, dtype=torch.int64)
    for shift in range(VALUES_PER_WORD):
        nibbles = values[:, shift::VALUES_PER_WORD] & 0xF
        words |= nibbles.long() << (4 * shift)
    words -= (words >= 2**31) * 2**32
    return words.to(torch.int32)


Quantize = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, float]]


class Quantizers(NamedTuple):
    """How to quantize a weight the reference packs, and one it does not."""

    plain: Quantize
    packed: Quantize | None = None

    def of(self, key: str, plan: Plan) -> Quantize:
        """The quantizer for one weight."""
        if key not in plan.packed:
            return self.plain
        assert self.packed is not None  # _check_decodable refused a plan without it
        return self.packed


def make_quantizers(config: Mapping[str, Any]) -> Quantizers:
    """The quantizers the reference's config describes, one per group.

    Built before any download, so that a reference whose scheme this script does not
    write fails the dry run.
    """
    found = [config[key] for key in QUANTIZATION_KEYS[:2] if key in config]
    if len(found) != 1:
        raise ValueError(f"Expected one of {QUANTIZATION_KEYS[:2]} in the reference")
    quantization_config = found[0]
    plain: Quantize | None = None
    packed: Quantize | None = None
    for group in quantization_config["config_groups"].values():
        args = QuantizationArgs.model_validate(group["weights"])
        # The per-row minimum and maximum in _quantize serve only this scheme, and
        # only a symmetric one needs no stored zero point.
        if args.strategy != QuantizationStrategy.CHANNEL or not args.symmetric:
            raise ValueError(f"Expected symmetric per-channel weights, got {args}")
        if args.type != QuantizationType.INT or args.num_bits not in (4, 8):
            raise ValueError(f"Expected INT4 or INT8 weights, got {args}")
        if args.num_bits == 4:
            packed = pack_int4
        else:
            if plain is not None:
                raise ValueError("The reference has more than one INT8 group")
            plain = _int8_quantizer(args, quantization_config["format"])
    if plain is None:
        raise ValueError("The reference quantizes no weight to INT8")
    return Quantizers(plain, packed)


def _int8_quantizer(args: QuantizationArgs, fmt: str) -> Quantize:
    compressor: object = BaseCompressor.load_from_registry(fmt)
    if not isinstance(compressor, NaiveQuantizationCompressor):
        raise ValueError(f"Format {fmt} needs packing")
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


def _read_weight(
    key: str,
    tensors: Any,
    plan: Plan,
    fused: dict[str, torch.Tensor],
    rows: slice | None = None,
) -> torch.Tensor:
    """One source weight, decoded when the source stores it with scales.

    rows reads a block of its rows instead of all of them, for a weight that does
    not fit in RAM. A block starts where a row of block scales does, so that it
    decodes on its own.
    """
    part = plan.parts.get(key)
    if part is not None:
        if part.source not in fused:
            fused.clear()
            fused[part.source] = tensors.get_tensor(part.source)
        expert = fused[part.source][part.expert, part.rows]
        return expert if rows is None else expert[rows]
    tensor: torch.Tensor = (
        tensors.get_tensor(key) if rows is None else tensors.get_slice(key)[rows]
    )
    if key not in plan.scales:
        return tensor
    scale = plan.scales[key]
    if rows is None:
        return decode(tensor, tensors.get_tensor(scale))
    height = plan.scale_height(key)
    if rows.start % height:
        raise ValueError(f"{key}: a block of rows starts at {rows.start}, mid-scale")
    blocks = slice(rows.start // height, -(-rows.stop // height))
    return decode(tensor, tensors.get_slice(scale)[blocks])


def _convert_weight(
    key: str, tensor: torch.Tensor, plan: Plan, quantizers: Quantizers
) -> tuple[dict[str, torch.Tensor], float]:
    """The output tensors one source weight becomes, and its relative error.

    A weight quantized in groups is quantized as the rows of those groups, which is
    what makes one scale per group out of a quantizer that makes one per row.
    """
    if key not in plan.quantized:
        return {key: tensor.bfloat16() if key in plan.scales else tensor}, 0.0
    rows = tensor.shape[0]
    group = plan.shape(key)[1] // plan.scale_columns(key)
    weight, scale, error = quantizers.of(key, plan)(tensor.reshape(-1, group))
    return {
        plan.output_name(key): weight.reshape(rows, -1),
        f"{key}_scale": scale.reshape(rows, -1).to(plan.scale_dtype(key)),
    }, error


def convert_shard(
    shard: str, source: Path, target: Path, plan: Plan, quantizers: Quantizers
) -> float:
    """Write the quantized version of one shard; return its worst relative error."""
    if plan.streamed(shard):
        return stream_shard(shard, source, target, plan, quantizers)
    output: dict[str, torch.Tensor] = {}
    worst = 0.0
    fused: dict[str, torch.Tensor] = {}
    with safe_open(source, framework="pt") as tensors:
        plan.check_shard(shard, set(tensors.keys()))
        # In the order of their source tensors, so that one fused tensor at a time is
        # in RAM. safetensors 0.8 writes the parts that stay views of it.
        for key in sorted(plan.weights_in(shard), key=plan.stored_as):
            tensor = _read_weight(key, tensors, plan, fused)
            written, error = _convert_weight(key, tensor, plan, quantizers)
            output |= written
            worst = max(worst, error)
    save_file(output, target, metadata={"format": "pt"})
    return worst


def stream_shard(
    shard: str, source: Path, target: Path, plan: Plan, quantizers: Quantizers
) -> float:
    """Convert a shard whose output does not fit in RAM, a block of rows at a time.

    Each weight too large to hold is written as its blocks convert, and its scales,
    which are small enough to keep, follow it. The other weights are converted
    first, so that only one block and the scales are in RAM while the file is
    written.
    """
    with safe_open(source, framework="pt") as tensors:
        plan.check_shard(shard, set(tensors.keys()))
        keys = sorted(plan.weights_in(shard), key=plan.stored_as)
        large = plan.blocked(shard)
        unquantized = [key for key in large if key not in plan.quantized]
        if unquantized:
            raise ValueError(
                f"{shard} holds weights too large for RAM that are not quantized: "
                f"{sorted(unquantized)[:3]}"
            )
        streamer = _Streamer(plan, quantizers, tensors)
        output = streamer.convert([key for key in keys if key not in large])
        header = plan.output_header(shard)
        write_safetensors(target, header, streamer.reader(large, output))
    return streamer.worst


class _Streamer:
    """Converts a shard's weights, the large ones a block of rows at a time.

    It keeps what spans the blocks of one weight: the scales they compute, and the
    worst relative error of the shard.
    """

    def __init__(self, plan: Plan, quantizers: Quantizers, tensors: Any) -> None:
        self.plan = plan
        self.quantizers = quantizers
        self.tensors = tensors
        self.fused: dict[str, torch.Tensor] = {}
        self.scales: dict[str, list[torch.Tensor]] = {}
        self.worst = 0.0

    def convert(self, keys: list[str]) -> dict[str, torch.Tensor]:
        """The output tensors of the weights small enough to hold whole."""
        output: dict[str, torch.Tensor] = {}
        for key in keys:
            tensor = _read_weight(key, self.tensors, self.plan, self.fused)
            written, error = _convert_weight(key, tensor, self.plan, self.quantizers)
            output |= written
            self.worst = max(self.worst, error)
        return output

    def blocks(self, key: str) -> Iterator[torch.Tensor]:
        """One weight's blocks of converted rows, keeping their scales."""
        rows = self.plan.shape(key)[0]
        step = self.plan.block_step(key)
        self.scales[key] = []
        for start in range(0, rows, step):
            block = _read_weight(
                key,
                self.tensors,
                self.plan,
                self.fused,
                slice(start, min(start + step, rows)),
            )
            written, error = _convert_weight(key, block, self.plan, self.quantizers)
            self.worst = max(self.worst, error)
            self.scales[key].append(written.pop(f"{key}_scale"))
            yield written[self.plan.output_name(key)]

    def reader(
        self, large: list[str], output: Mapping[str, torch.Tensor]
    ) -> Callable[[str], Iterator[torch.Tensor]]:
        """What write_safetensors reads each output tensor from."""
        weights = {self.plan.output_name(key): key for key in large}
        scales = {f"{key}_scale": key for key in large}

        def read(name: str) -> Iterator[torch.Tensor]:
            if name in weights:
                yield from self.blocks(weights[name])
            elif name in scales:
                # Handed over piece by piece and dropped, so that the shard never
                # holds a second copy of an engram table's six gigabytes of scales.
                yield from self.scales.pop(scales[name])
            else:
                yield output[name]

        return read


# safetensors' own names for the dtypes a checkpoint holds, so that a streamed
# shard can carry an untouched tensor of any of them.
DTYPE_NAMES = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
    torch.float8_e8m0fnu: "F8_E8M0",
}
DTYPES = {name: dtype for dtype, name in DTYPE_NAMES.items()}


def header_offsets(
    header: Mapping[str, tuple[torch.dtype, list[int]]],
) -> dict[str, Any]:
    """The safetensors header of these tensors in this order, offsets and all.

    Refuses an order that would start a tensor off a multiple of its element size,
    which safetensors has no padding to repair; load_plan checks every streamed
    shard with this, so that a shard is refused before it is downloaded.
    """
    offsets: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    start = 0
    for name, (dtype, shape) in header.items():
        itemsize = int(dtype.itemsize)  # pylint: disable=no-member
        if start % itemsize:
            raise ValueError(f"{name} would start at byte {start}, not aligned")
        end = start + itemsize * math.prod(shape)
        offsets[name] = {
            "dtype": DTYPE_NAMES[dtype],
            "shape": shape,
            "data_offsets": [start, end],
        }
        start = end
    return offsets


def write_safetensors(
    target: Path,
    header: Mapping[str, tuple[torch.dtype, list[int]]],
    pieces: Callable[[str], Iterator[torch.Tensor]],
) -> None:
    """Write a safetensors file whose tensors arrive piece by piece, in header's order.

    save_file writes the widest dtype first so that every tensor starts at a
    multiple of its element size; this writer keeps the caller's order, which has to
    put a streamed weight before its scale, and refuses an order that would leave a
    tensor unaligned.
    """
    offsets = header_offsets(header)
    blob = json.dumps(offsets, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)  # the data begins at a multiple of eight
    with target.open("wb") as file:
        file.write(struct.pack("<Q", len(blob)))
        file.write(blob)
        for name, (dtype, shape) in header.items():
            written = 0
            for piece in pieces(name):
                if piece.dtype != dtype or list(piece.shape[1:]) != shape[1:]:
                    raise ValueError(
                        f"{name}: a {piece.dtype} {list(piece.shape)} piece does not "
                        f"belong in a {dtype} {shape}"
                    )
                written += file.write(_raw(piece))
            start, end = offsets[name]["data_offsets"]
            if written != end - start:
                raise ValueError(f"{name}: wrote {written} bytes, not {end - start}")


def _raw(tensor: torch.Tensor) -> memoryview:
    """A tensor's bytes, without copying them."""
    # Flattened, because a zero-dimensional tensor cannot be viewed as bytes.
    return memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())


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
    quantizers: Quantizers,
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
                    error = convert_shard(shard, source, target, plan, quantizers)
                source.unlink()
            message = f"hf2ms: sync {shard} ({SCHEME})"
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
    bits = ["int8", "int4"] if plan.packed else ["int8"]
    scheme = SCHEME.lower().split("-")[0]  # w8a8 or w4a8, without the INT8 suffix
    card.data.tags = list(dict.fromkeys([*tags, *bits, scheme, "compressed-tensors"]))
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
    packed = (
        f"{len(plan.packed)} of them, the expert weights, are INT4 instead, packed "
        "eight values to an int32 word as MetaX's runtime reads them, each row's "
        "scale clipped to the smallest squared error in that row. "
        if plan.packed
        else ""
    )
    grouped = sorted(key for key in plan.quantized if plan.group(key))
    groups = (
        f"The engram tables keep one scale per {plan.group(grouped[0])} columns "
        "instead, as the source stores them. "
        if grouped
        else ""
    )
    card.text = (
        f"> **{SCHEME}.** This is {SRC} at revision {SRC_REVISION[:7]}. "
        f"Of the {len(plan.weight_map)} tensors here besides the scales, "
        f"{len(plan.quantized)} are quantized: the weights that {ref} quantizes, "
        "rounded to nearest from the source weights with one scale per output row, "
        f"and activations are quantized to INT8 per token at run time. {packed}"
        f"{groups}{decoded}{split}The other tensors keep their source types. The files "
        "besides README.md, config.json and the weights are copied unchanged and may "
        "describe the source's format. The original card follows; where it describes "
        "the weights' format, it describes the source model.\n\n"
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
    quantizers = make_quantizers(plan.config)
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
        *_make_transfer(plan, hf, ms, quantizers, limits), todo, limits.workers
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
