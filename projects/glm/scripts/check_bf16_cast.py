"""Check whether the official BF16 GLM-5.3-Flash weights are a cast of the FP8 ones.

zai-org publishes GLM-5.3-Flash twice: as FP8 with 128x128 block scales, and as
BF16. If the BF16 weights are only the FP8 weights decoded and rounded to BF16,
they hold no extra information, and the INT8 conversion can start from the FP8
checkpoint, which is half the size. If they differ, the BF16 weights hold more
information, and the conversion should start from them.

For each sampled FP8 linear weight, this script decodes the FP8 values with the
transform() function of method2_convert.py, the converter used in production,
which rounds the result to BF16. It then compares the bits with the same tensor
in the BF16 repository. A few tensors that are BF16 in both repositories, such
as the MoE router, are compared as controls: they must match exactly, or the two
repositories hold different models.

The script reads only the sampled tensors with HTTP range requests, so it
downloads about --budget-mb megabytes instead of whole 5 GB shards. It runs in
Google Colab (paste the whole file into one cell) or locally with Python 3.10 or
newer, PyTorch 2.1 or newer, and huggingface_hub.
"""

import argparse
import importlib
import json
import re
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple, cast

FP8_REPO = "zai-org/GLM-5.3-Flash"
BF16_REPO = "zai-org/GLM-5.3-Flash-BF16"
INVERSE = ".weight_scale_inv"
# The pushed commit of method2_convert.py, used when the file is not next to this one.
CONVERTER = (
    "https://raw.githubusercontent.com/eric15342335/metax-thead-llm-serving/"
    "2a5b20ab100af6116e563549cb4a105aaa704757/projects/glm/scripts/method2_convert.py"
)
CONTROL = re.compile(r".*(?:mlp\.gate\.weight|indexer\..*|norm\.weight)")
LARGE = re.compile(r".*(?:embed_tokens|lm_head).*")
Transform = Callable[[Any, Any, bool], tuple[Any, Any]]


class Result(NamedTuple):
    """The comparison of one tensor between the two repositories."""

    key: str
    elements: int
    mismatches: int
    max_ulps: int
    max_abs: float


def load_transform() -> Transform:
    """Import transform() from method2_convert.py, downloading it if needed."""
    try:
        module = importlib.import_module("method2_convert")
    except ModuleNotFoundError:
        folder = Path(tempfile.mkdtemp())
        with urllib.request.urlopen(CONVERTER) as response:
            (folder / "method2_convert.py").write_bytes(response.read())
        sys.path.insert(0, str(folder))
        module = importlib.import_module("method2_convert")
    return cast(Transform, module.transform)


def natural(key: str) -> list[Any]:
    """Sort layer 2 before layer 10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", key)]


class Repo:
    """Read tensors from a Hugging Face safetensors checkpoint by byte range."""

    def __init__(self, name: str) -> None:
        hub = importlib.import_module("huggingface_hub")
        self.fs = hub.HfFileSystem()
        self.revision: str = hub.HfApi().model_info(name).sha
        self.root = f"{name}@{self.revision}"
        index = json.loads(self.read("model.safetensors.index.json"))
        self.weight_map: dict[str, str] = index["weight_map"]
        self.headers: dict[str, tuple[dict[str, Any], int]] = {}

    def read(
        self, file: str, start: int | None = None, end: int | None = None
    ) -> bytes:
        """Read a whole file, or the bytes from start to end."""
        return cast(
            bytes, self.fs.cat_file(f"{self.root}/{file}", start=start, end=end)
        )

    def entry(self, key: str) -> tuple[dict[str, Any], int]:
        """Return the tensor's header entry and the offset where tensor data starts."""
        file = self.weight_map[key]
        if file not in self.headers:
            size = int.from_bytes(self.read(file, 0, 8), "little")
            self.headers[file] = (json.loads(self.read(file, 8, 8 + size)), 8 + size)
        header, base = self.headers[file]
        return header[key], base

    def tensor(self, key: str) -> Any:
        """Download one tensor and return it as a CPU torch tensor."""
        torch = importlib.import_module("torch")
        dtypes = {
            "F8_E4M3": torch.float8_e4m3fn,
            "BF16": torch.bfloat16,
            "F32": torch.float32,
        }
        entry, base = self.entry(key)
        begin, end = entry["data_offsets"]
        raw = bytearray(self.read(self.weight_map[key], base + begin, base + end))
        flat = torch.frombuffer(raw, dtype=torch.uint8).view(dtypes[entry["dtype"]])
        return flat.reshape(entry["shape"])


def spread(keys: Iterable[str], per_kind: int) -> list[str]:
    """Pick the first, middle and last tensor of each kind, round by round."""
    kinds: dict[str, list[str]] = {}
    for key in sorted(keys, key=natural):
        kinds.setdefault(re.sub(r"\.\d+\.", ".N.", key), []).append(key)
    rounds: list[list[str]] = [[] for _ in range(per_kind)]
    for members in kinds.values():
        chosen = dict.fromkeys(
            members[round(position * (len(members) - 1) / max(per_kind - 1, 1))]
            for position in range(per_kind)
        )
        for number, key in enumerate(chosen):
            rounds[number].append(key)
    return [key for picks in rounds for key in picks]


def compare(key: str, expected: Any, actual: Any) -> Result:
    """Compare two BF16 tensors bit for bit and measure the largest difference."""
    torch = importlib.import_module("torch")
    if tuple(expected.shape) != tuple(actual.shape):
        raise ValueError(f"{key}: shape {expected.shape} != {actual.shape}")
    left = expected.view(torch.int16).int()
    right = actual.view(torch.int16).int()
    differs = left != right
    mismatches = int(differs.sum())
    if not mismatches:
        return Result(key, expected.numel(), 0, 0, 0.0)
    max_abs = float((expected.float() - actual.float()).abs().max())
    return Result(
        key, expected.numel(), mismatches, int((left - right).abs().max()), max_abs
    )


def show(label: str, result: Result) -> None:
    """Print one comparison line."""
    share = result.mismatches / result.elements
    print(
        f"{label} {result.key}: elements={result.elements} "
        f"mismatches={result.mismatches} ({share:.4%}) "
        f"max_ulps={result.max_ulps} max_abs={result.max_abs:.3e}",
        flush=True,
    )


def verdict(weights: list[Result], controls: list[Result]) -> str:
    """Turn the comparisons into a recommendation."""
    if any(result.mismatches for result in controls):
        return (
            "UNCLEAR: tensors stored as BF16 in both repositories differ, so the "
            "repositories may hold different models or revisions."
        )
    if not weights:
        return "UNCLEAR: no FP8 weight was compared; raise --budget-mb."
    worst = max(result.max_ulps for result in weights)
    if worst == 0:
        return (
            "CAST: every sampled BF16 weight equals the decoded FP8 weight bit for "
            "bit. Convert to INT8 from the FP8 checkpoint."
        )
    if worst == 1:
        return (
            "CAST, ROUNDED DIFFERENTLY: the BF16 weights differ from the decoded FP8 "
            "weights by at most one BF16 step, which is a different rounding of "
            "the same values. Convert to INT8 from the FP8 checkpoint."
        )
    return (
        "DIFFERENT: the BF16 weights hold values that the FP8 weights cannot "
        "represent. Convert to INT8 from the BF16 checkpoint."
    )


def compare_weights(fp8: Repo, bf16: Repo, per_kind: int, budget: int) -> list[Result]:
    """Decode sampled FP8 weights and compare them with the BF16 repository."""
    transform = load_transform()
    scaled = [
        key.removesuffix(INVERSE) + ".weight"
        for key in fp8.weight_map
        if key.endswith(INVERSE)
    ]
    weights: list[Result] = []
    for key in spread(scaled, per_kind):
        entry, _ = fp8.entry(key)
        elements = 1
        for size in entry["shape"]:
            elements *= size
        if key not in bf16.weight_map:
            print(f"missing from {bf16.root}: {key}", flush=True)
            continue
        if entry["dtype"] != "F8_E4M3" or elements * 3 > budget:
            continue
        budget -= elements * 3
        inverse = fp8.tensor(key.removesuffix(".weight") + INVERSE)
        decoded, _ = transform(fp8.tensor(key), inverse, False)
        weights.append(compare(key, decoded, bf16.tensor(key)))
        show("weight", weights[-1])
    return weights


def main() -> None:
    """Sample tensors, compare them and print a verdict."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fp8-repo", default=FP8_REPO)
    parser.add_argument("--bf16-repo", default=BF16_REPO)
    parser.add_argument("--per-kind", type=int, default=3)
    parser.add_argument("--budget-mb", type=int, default=1500)
    # A notebook kernel passes its own arguments, so ignore the unknown ones.
    args, _ = parser.parse_known_args()
    fp8, bf16 = Repo(args.fp8_repo), Repo(args.bf16_repo)
    print(f"FP8 {fp8.root}\nBF16 {bf16.root}", flush=True)
    weights = compare_weights(fp8, bf16, args.per_kind, args.budget_mb * 1024 * 1024)
    plain = {
        key
        for key in fp8.weight_map
        if CONTROL.fullmatch(key) and not LARGE.fullmatch(key)
    }
    controls: list[Result] = []
    for key in spread(plain, 1):
        if key in bf16.weight_map and fp8.entry(key)[0]["dtype"] == "BF16":
            controls.append(compare(key, fp8.tensor(key), bf16.tensor(key)))
            show("control", controls[-1])
    print(verdict(weights, controls))


if __name__ == "__main__":
    main()
