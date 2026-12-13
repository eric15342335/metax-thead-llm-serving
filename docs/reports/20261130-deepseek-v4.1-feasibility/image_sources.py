"""Copy the Python sources of the serving engines out of a `docker save` tar.

Reads the image layers in order, so a later layer's file replaces an earlier one,
and writes only files of the packages named below. Nothing from the image is
imported or executed.

Usage: python -I image_sources.py IMAGE.tar OUT_DIR
"""

import argparse
import json
import os
import re
import tarfile
from pathlib import Path

PACKAGES = r"(sglang|vllm|vllm_metax|vllm_sail|sgl_kernel|mcoplib)"
WANTED = re.compile(
    rf"(^|/){PACKAGES}/.*\.(py|txt|toml)$|{PACKAGES}[^/]*\.dist-info/METADATA$"
)


def copy_layer(layer: tarfile.TarFile, out_dir: Path) -> int:
    """Write the wanted files of one layer below out_dir; return how many."""
    count = 0
    for member in layer:
        if not member.isfile() or not WANTED.search(member.name):
            continue
        dest = (out_dir / member.name.lstrip("/")).resolve()
        if not dest.is_relative_to(out_dir):
            continue
        source = layer.extractfile(member)
        if source is None:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read())
        count += 1
    return count


def main() -> None:
    """Parse the arguments and print the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    with tarfile.open(args.image, "r:") as outer:
        manifest_file = outer.extractfile("manifest.json")
        if manifest_file is None:
            raise SystemExit("manifest.json missing: not a docker save tar")
        layers = json.load(manifest_file)[0]["Layers"]
        for name in layers:
            layer_file = outer.extractfile(name)
            if layer_file is None:
                continue
            try:
                with tarfile.open(fileobj=layer_file, mode="r|*") as layer:
                    total += copy_layer(layer, out_dir)
            except tarfile.ReadError:
                continue
    print(f"{args.image}: {len(layers)} layers, {total} files written to {out_dir}")


if __name__ == "__main__":
    main()
