"""Quantize a model on Hugging Face to W8A8 INT8 on ModelScope, like a reference.

Paste this file into one Google Colab cell, edit the settings below and run it, first
with DRY_RUN = True. The dry run creates the ModelScope repository, checks the plan
and the quantization settings, and lists what it would transfer without downloading
any weights. A rerun skips every shard that is already on ModelScope, so a stopped
run resumes where it stopped, as hf2ms does.

The output has the layout of a published INT8 checkpoint of the same model, chosen by
MODEL in REFERENCES: T-HEAD's for GLM-5.3-Flash, MetaX's for DeepSeek-V4-Flash-0731.
vLLM and SGLang load it as compressed-tensors W8A8. Every weight that has a
weight_scale in the reference's index becomes INT8 with one FP32 scale per output
row, shape [out, 1], rounded to nearest. Activations are quantized per token at run
time, so the checkpoint holds no activation scales. Weights that the source stores as
FP8 with block scales or as packed FP4 with group scales are decoded first; those the
reference keeps unquantized become BF16, and the source's scales are dropped. Every
other tensor is copied unchanged. config.json gets the reference's description of the
quantization, and the model card names the source and the format.

compressed-tensors, the library that defines the format, does the arithmetic: the
weight settings come from the reference's config, calculate_qparams() turns each
row's minimum and maximum into a scale, and the compressor that the config names
writes the INT8 weight.

The checkpoints are larger than a Colab disk holds, so tools that quantize a local
copy cannot run here. This script streams them instead: the files other than weights
go through ms2hf's sync_repositories(), the code behind hf2ms, and up to WORKERS
threads each download one shard, quantize it, upload it and delete it. The first
shard runs alone, so that a broken setup fails after one download. The index is
uploaded last, so the repository cannot be loaded until every shard is there.
"""

# Colab installs the packages when the cell runs, so the imports follow the install.
# ruff: noqa: E402
# pylint: disable=wrong-import-position

import functools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from getpass import getpass
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

# EDIT
MS_USER = "username"
MODEL = "DeepSeek-V4-Flash-0731"  # a key of REFERENCES
SRC = "prem-research/DeepSeek-V4-Flash-0731-abliterated"
# A commit of SRC, so that a resumed run reads the same files as the first one.
# Change it together with SRC; the script names the newest commit if it is wrong.
SRC_REVISION = "457210de3a9d27d8142407cd0dac7b6ed6ad9325"
# GLM: MODEL = "GLM-5.3-Flash", SRC = "Blackfrost-AI/GLM-5.3-Flash-Derisked-BF16",
# SRC_REVISION = "645b66a9fa6b75e9a660a2ca31466427c042c69a"
DST = f"{MS_USER}/{SRC.replace('/', '-').removesuffix('-BF16')}-W8A8-INT8"
DRY_RUN = True  # True = only list files + create repo. Then set False, rerun.
# The run that creates the repository, a dry run included, fixes its visibility.
PRIVATE = False
WORKERS = 21  # shards in flight; fewer if the disk cannot hold them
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
}
# compressed-tensors 0.13.0 wrote T-HEAD's quantization_config. safetensors 0.8
# writes tensors straight from memory; older versions copy each shard to bytes first.
# ms2hf accepts any modelscope from 1.9, so it is pinned here as well.
REQUIREMENTS = (
    "ms2hf==0.1.1",
    "modelscope==1.40.3",
    "modelscope-hub==0.7.3",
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
# Peak RAM per element of the largest quantized weight while it is decoded,
# quantized and checked, measured on a 4096 x 16384 weight: 12 bytes from BF16
# (0.8 GB), 16 from FP8 with block scales. A quarter more leaves slack.
WORKSPACE_PER_ELEMENT = 20
# The config keys that describe how a checkpoint is quantized.
QUANTIZATION_KEYS = ("quantization_config", "compression_config", "expert_dtype")
FLOAT_DTYPES = {"BF16", "F16", "F32"}
PACKED_DTYPES = {"I8", "U8"}  # two FP4 values per byte
# hf-xet's own limit on files downloaded at once. About 8 shards at 14 MB/s each
# filled a 1 Gbps link, and every extra download only adds buffers.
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


@dataclass(frozen=True)
class Plan:
    """The source's tensors and files, which weights to quantize, and their config."""

    weight_map: Mapping[str, str]
    quantized: frozenset[str]
    config: Mapping[str, Any]
    shard_sizes: Mapping[str, int]
    source_files: frozenset[str]
    tensors: Mapping[str, TensorInfo]
    # Each weight that the source stores as FP8 or FP4, and its scale there.
    scales: Mapping[str, str]

    def _tensors_in(self, shard: str) -> set[str]:
        return {key for key, file in self.weight_map.items() if file == shard}

    def check_shard(self, shard: str, names: set[str]) -> None:
        """Refuse a shard whose tensors are not the ones the index places there."""
        if names != self._tensors_in(shard):
            raise ValueError(f"{shard} does not hold the tensors {INDEX} lists")

    def output_map(self) -> dict[str, str]:
        """The output index, with each scale in the same shard as its weight."""
        dropped = set(self.scales.values())
        kept = {
            key: file for key, file in self.weight_map.items() if key not in dropped
        }
        scales = {f"{key}_scale": self.weight_map[key] for key in self.quantized}
        return {**kept, **scales}

    def shape(self, key: str) -> list[int]:
        """The shape of a tensor as the output holds it; packed FP4 has two per byte."""
        info = self.tensors[key]
        if key in self.scales and info.dtype in PACKED_DTYPES:
            return [info.shape[0], 2 * info.shape[1]]
        return info.shape

    def output_bytes(self, shard: str) -> int:
        """The size of a shard's output, from the source's headers."""
        total = 0
        for key in self._tensors_in(shard) - set(self.scales.values()):
            elements = math.prod(self.shape(key))
            if key in self.quantized:
                total += elements + 4 * self.shape(key)[0]
            elif key in self.scales:
                total += 2 * elements
            else:
                start, end = self.tensors[key].data_offsets
                total += end - start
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


def _reference() -> Reference:
    if MODEL not in REFERENCES:
        raise ValueError(f"MODEL {MODEL!r} is not one of {sorted(REFERENCES)}")
    return REFERENCES[MODEL]


def load_plan(hf: HuggingFaceBackend, ms: ModelScopeBackend, meta_dir: Path) -> Plan:
    """Quantize the weights the reference quantized; refuse a source that differs."""
    _check_revision(hf)
    ref = _reference()
    reference = {
        name: ms.download_file(
            ref.repo, "model", ref.revision, name, meta_dir / "reference", False
        )
        for name in (CONFIG, INDEX)
    }
    headers = hf.api.get_safetensors_metadata(SRC, revision=SRC_REVISION)
    weight_map = headers.weight_map
    scales = _stored_scales(weight_map)
    quantized = _to_quantize(
        set(weight_map) - set(scales.values()),
        set(_read_json(reference[INDEX])["weight_map"]),
        ref.repo,
    )
    files = _source_files(hf, set(weight_map.values()))
    config = merge_config(
        _read_json(
            hf.download_file(SRC, "model", SRC_REVISION, CONFIG, meta_dir, False)
        ),
        _read_json(reference[CONFIG]),
    )
    sizes = {shard: files[shard] for shard in set(weight_map.values())}
    plan = Plan(
        weight_map,
        quantized,
        config,
        sizes,
        frozenset(files),
        {
            key: info
            for file in headers.files_metadata.values()
            for key, info in file.tensors.items()
        },
        scales,
    )
    for shard, file in headers.files_metadata.items():
        plan.check_shard(shard, set(file.tensors))
    _check_decodable(plan)
    print(
        f"Plan: {len(quantized)} of {len(weight_map)} tensors to INT8 in "
        f"{len(sizes)} shards, the largest {max(sizes.values()) / 1e9:.1f} GB; "
        f"{len(scales)} weights decoded from FP8 or FP4"
    )
    return plan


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


def _check_decodable(plan: Plan) -> None:
    """Refuse a weight that convert_shard cannot read, in the dry run already."""
    for key in plan.quantized - plan.scales.keys():
        if plan.tensors[key].dtype not in FLOAT_DTYPES:
            raise ValueError(f"Cannot quantize {key}, a {plan.tensors[key].dtype}")
    for key, scale in plan.scales.items():
        weight, blocks = plan.tensors[key], plan.tensors[scale]
        if not (
            weight.dtype in PACKED_DTYPES | {"F8_E4M3"}
            and blocks.dtype in FLOAT_DTYPES | {"F8_E8M0"}
            and len(weight.shape) == 2 == len(blocks.shape)
            and all(
                math.ceil(size / _block(size, count)) == count
                for size, count in zip(plan.shape(key), blocks.shape, strict=True)
            )
            and plan.weight_map[key] == plan.weight_map[scale]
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
    """Decode an FP8 or packed FP4 weight (low nibble first) to FP32 with its scale.

    Each scale covers one block of the weight; see _block.
    """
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
    with safe_open(source, framework="pt") as tensors:
        names = set(tensors.keys())
        plan.check_shard(shard, names)
        for key in names - set(plan.scales.values()):
            tensor = tensors.get_tensor(key)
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
    """Shards in flight, shards downloading, and shards quantizing at once."""

    workers: int
    downloads: int
    quantizing: int


def _make_transfer(
    plan: Plan,
    hf: HuggingFaceBackend,
    ms: ModelScopeBackend,
    quantize: Quantize,
    limits: Limits,
) -> Callable[[str], float]:
    downloads = threading.Semaphore(limits.downloads)
    quantizing = threading.Semaphore(limits.quantizing)

    def transfer(shard: str) -> float:
        shard_dir = Path(tempfile.mkdtemp(prefix="int8-", dir=WORK_DIR))
        try:
            with downloads:
                source = _retried(
                    lambda: hf.download_file(
                        SRC, "model", SRC_REVISION, shard, shard_dir, False
                    ),
                    f"Download {shard}",
                )
            target = shard_dir / "int8.safetensors"
            with quantizing:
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

    return transfer


def _run_shards(
    transfer: Callable[[str], float], shards: list[str], workers: int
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
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown()
    return results


def capacity(plan: Plan) -> Limits:
    """Split the disk and the RAM free now between the stages of the shards.

    A shard in flight holds its source file and then its output file on disk. A
    download holds DOWNLOAD_BYTES of RAM, and a quantization holds the output shard
    plus the FP32 workspace of the largest quantized weight. An FP4 source makes an
    output about twice its size. Uploads stream from disk in 16 MB reads.
    """
    outputs = {shard: plan.output_bytes(shard) for shard in plan.shard_sizes}
    largest = max((math.prod(plan.shape(key)) for key in plan.quantized), default=0)
    free = shutil.disk_usage(WORK_DIR).free
    available = psutil.virtual_memory().available
    disk_need = max(plan.shard_sizes[shard] + outputs[shard] for shard in outputs)
    quantize_need = max(outputs.values()) + WORKSPACE_PER_ELEMENT * largest
    if free < disk_need or available < quantize_need + DOWNLOAD_BYTES:
        raise RuntimeError(
            f"One shard needs {disk_need / 1e9:.1f} GB of disk and "
            f"{(quantize_need + DOWNLOAD_BYTES) / 1e9:.1f} GB of RAM; "
            f"{free / 1e9:.1f} and {available / 1e9:.1f} GB are free"
        )
    workers = min(WORKERS, free // disk_need)
    downloads = min(DOWNLOADS, workers, (available - quantize_need) // DOWNLOAD_BYTES)
    quantizing = (available - downloads * DOWNLOAD_BYTES) // quantize_need
    return Limits(workers, downloads, min(workers, quantizing))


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
    formats = {"bf16", "fp8", "fp4"}
    tags = [tag for tag in card.data.tags or [] if tag.lower() not in formats]
    card.data.tags = list(dict.fromkeys([*tags, "int8", "w8a8", "compressed-tensors"]))
    decoded = (
        "Weights that the source stores as FP8 or FP4 were decoded first, and those "
        f"that {_reference().repo} keeps unquantized are BF16. "
        if plan.scales
        else ""
    )
    card.text = (
        f"> **W8A8 INT8.** This is {SRC} at revision {SRC_REVISION[:7]}. "
        f"{len(plan.quantized)} of its {len(plan.weight_map) - len(plan.scales)} "
        f"tensors, the weights that {_reference().repo} quantizes, are INT8, rounded "
        "to nearest from the source weights with one FP32 scale per output row, and "
        "activations are quantized to INT8 per token at run time. "
        f"{decoded}The other tensors keep their source types. The files besides "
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
    limits = capacity(plan)
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // limits.quantizing))
    _create_target(ms)
    results = copy_other_files(limits.workers)
    existing = {item.path for item in ms.list_files(DST, "model", None)}
    todo = sorted(plan.shard_sizes.keys() - existing)
    results += [
        FileResult(shard, "skipped", "already exists")
        for shard in sorted(plan.shard_sizes.keys() & existing)
    ]
    print(
        f"{len(todo)} shards to convert, {min(limits.workers, len(todo))} at a time: "
        f"{limits.downloads} downloading and {limits.quantizing} quantizing at once"
    )
    texts = [CONFIG, *({README} & plan.source_files)]
    if DRY_RUN:
        planned = [*todo, *texts, *({INDEX} - existing)]
        _summarize(results + [FileResult(name, "dry-run", "") for name in planned])
        return
    # Regenerated on every run: ModelScope may create its own README.md, and both
    # files are small.
    write = {
        CONFIG: lambda: json.dumps(plan.config, indent=2) + "\n",
        README: lambda: _model_card(hf, plan, meta_dir),
    }
    results += [
        _upload_text(ms, name, write[name](), meta_dir / "out") for name in texts
    ]
    results += _run_shards(
        _make_transfer(plan, hf, ms, quantize, limits), todo, limits.workers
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
