"""Upgrade a MetaX MACA image's Python packages without replacing vendor builds.

MetaX ships its own compiled wheels (`torch`, `flashinfer`, `flash_attn`, the MACA
kernel libraries). Installing any of them from PyPI silently swaps a MACA build for
a CUDA build, which cannot run on a C550 or PPU. Some of those wheels carry no
vendor marker in their version at all, so the only reliable signal is what their
compiled extensions link against.

This tool therefore pins a package when any of these hold:

* its version string carries a vendor marker (`maca`, `metax`, `mcoplib`);
* one of its compiled extensions references the MACA runtime, libtorch or CUDA;
* its name belongs to a vendor or CUDA namespace;
* it is ABI-frozen for the rest of the environment (`numpy`: every extension built
  against 1.x breaks against 2.x).

Everything else is upgraded as far as the dependency graph allows: the declared
requirements of the installed distributions are turned into constraints, so the
result is the newest self-consistent environment rather than "latest of each",
which would walk straight past the exact pins the vendor tested.

Subcommands:
    classify    print the pin/upgrade split and exit (reads only)
    upgrade     write the constraints file and run pip

Run `classify` first when auditing an image; `upgrade` is what the Dockerfile calls.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass

from packaging.requirements import InvalidRequirement, Requirement

VENDOR_VERSION = re.compile(r"maca|metax|mcoplib", re.IGNORECASE)
VENDOR_NAME = re.compile(r"^(nvidia[-_]|cuda[-_]|maca|mc|mx)", re.IGNORECASE)

# Sonames that tie a wheel to this image's torch, to the MACA runtime, or to the
# CUDA shims MACA provides through cu-bridge.
COUPLED_SONAMES = (
    b"libtorch",
    b"libc10",
    b"libmaca",
    b"libmcruntime",
    b"libmcr",
    b"libmcblas",
    b"libmcdnn",
    b"libmccl",
    b"libmctlass",
    b"libmxsml",
    b"libcuda.so",
    b"libcudart",
    b"libcublas",
    b"libnccl",
)

# Upgrading these breaks the compiled extensions of everything else in the image.
ABI_FROZEN = frozenset({"numpy"})

# Upstream packages the namespace rule over-pins: nvidia-cutlass-dsl is a
# pure-Python DSL with no vendor marker or MACA linkage, but the nvidia-* name
# rule pins it, and its version-locked libs payload then pins with it. sglang
# 1.0.0 declares quack-kernels==0.6.5, which needs nvidia-cutlass-dsl>=4.7, so
# holding the family at the installed 4.6.2 makes the graph unsatisfiable.
# Members resolve fresh and pip still keeps the family internally consistent.
EXEMPT = frozenset(
    {
        "nvidia-cutlass-dsl",
        "nvidia-cutlass-dsl-libs-base",
        "nvidia-cutlass-dsl-libs-core",
        "nvidia-cutlass-dsl-libs-cu12",
    }
)

# conda manages /opt/conda; pip-upgrading its own stack breaks the environment manager.
CONDA_STACK = frozenset(
    {
        "conda",
        "conda-libmamba-solver",
        "conda-package-handling",
        "conda-package-streaming",
        "conda-content-trust",
        "libmambapy",
        "mamba",
        "archspec",
        "menuinst",
        "boltons",
        "pycosat",
        "ruamel.yaml",
        "ruamel.yaml.clib",
    }
)

# Never handed to pip as an upgrade target: the editable source tree under test.
SELF = frozenset({"sglang"})


@dataclass(frozen=True)
class Package:
    """An installed distribution and the verdict on whether it may be upgraded."""

    name: str
    version: str
    refs: tuple[str, ...]
    reasons: tuple[str, ...]

    @property
    def pinned(self) -> bool:
        """True when this package must keep its installed version."""
        return bool(self.reasons)


def _scan_elf(path: pathlib.Path) -> set[str]:
    """Return the coupled sonames referenced anywhere in one ELF file."""
    try:
        blob = path.read_bytes()
    except OSError:
        return set()
    return {name.decode() for name in COUPLED_SONAMES if name in blob}


def _extensions(dist: md.Distribution) -> list[pathlib.Path]:
    """Return the existing compiled extensions of one distribution."""
    try:
        entries = dist.files or []
    except (OSError, ValueError):
        return []
    root = pathlib.Path(str(dist.locate_file("")))
    found = []
    for entry in entries:
        text = str(entry)
        if text.endswith(".so") or ".so." in text:
            candidate = root / text
            if candidate.exists():
                found.append(candidate)
    return found


SONAME_GROUPS = (
    ("links libtorch", ("libtorch", "libc10")),
    ("links MACA runtime", ("libmaca", "libmc", "libmx")),
    ("links CUDA", ("libcud", "libcub", "libnccl")),
)

NAME_SETS = (("ABI frozen", ABI_FROZEN), ("conda toolchain", CONDA_STACK))


def _verdict(name: str, version: str, refs: set[str]) -> tuple[str, ...]:
    """Return the reasons this package is pinned, empty when it may be upgraded."""
    canonical = name.lower().replace("_", "-")
    if canonical in EXEMPT:
        # Allowlisted upstream family: not held even when its own libs link CUDA.
        return ()
    reasons = []
    if VENDOR_VERSION.search(version):
        reasons.append("vendor version")
    if VENDOR_NAME.match(name):
        reasons.append("vendor namespace")
    reasons.extend(
        reason
        for reason, prefixes in SONAME_GROUPS
        if any(ref.startswith(prefixes) for ref in refs)
    )
    reasons.extend(reason for reason, names in NAME_SETS if canonical in names)
    return tuple(reasons)


def classify(limit: int = 40) -> list[Package]:
    """Inspect every installed distribution and decide whether it may be upgraded."""
    packages = []
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        refs: set[str] = set()
        for extension in _extensions(dist)[:limit]:
            refs |= _scan_elf(extension)
        packages.append(
            Package(
                name=name,
                version=dist.version,
                refs=tuple(sorted(refs)),
                reasons=_verdict(name, dist.version, refs),
            )
        )
    return sorted(packages, key=lambda package: package.name.lower())


def _requirements(dist_name: str) -> list[Requirement]:
    """Return the runtime requirements one installed distribution declares."""
    try:
        raw = md.requires(dist_name) or []
    except md.PackageNotFoundError:
        return []
    parsed = []
    for text in raw:
        try:
            requirement = Requirement(text)
        except InvalidRequirement:
            continue
        marker = requirement.marker
        if marker is not None and not marker.evaluate({"extra": ""}):
            continue
        parsed.append(requirement)
    return parsed


def _declared_bounds(held: set[str]) -> dict[str, set[str]]:
    """Return version bounds declared by distributions that stay installed, by package.

    Upper bounds matter as much as `==` pins: a vendor wheel that cannot move, such
    as `lmcache` or `tilelang`, caps packages that otherwise look free to upgrade.
    Bounds from unpinned packages this pass is upgrading are omitted so outgoing
    pins (e.g. old `quack-kernels` pinning `nvidia-cutlass-dsl==4.6.2`) do not
    block the incoming versions.
    """
    bounds: dict[str, set[str]] = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if not name or name.lower().replace("_", "-") not in held:
            continue
        for requirement in _requirements(name):
            specifier = str(requirement.specifier)
            if specifier:
                bounds.setdefault(requirement.name.lower(), set()).add(specifier)
    return bounds


def _held(packages: list[Package]) -> set[str]:
    """Return the canonical names that must keep their installed version."""
    return {
        package.name.lower().replace("_", "-") for package in packages if package.pinned
    }


def _constraints(packages: list[Package]) -> list[str]:
    """Return the constraint lines that protect the image from the upgrade."""
    lines = [
        f"{package.name}=={package.version}" for package in packages if package.pinned
    ]
    held = _held(packages)
    for name, specifiers in sorted(_declared_bounds(held).items()):
        # A pinned package keeps its version even when something declares otherwise;
        # that disagreement is reported by `verify`, not resolved by downgrading.
        if name not in held and name not in SELF:
            lines.append(name + ",".join(sorted(specifiers)))
    return lines


def _targets(packages: list[Package], source: str) -> list[str]:
    """Return the pip arguments: declared requirements first, then the free packages."""
    held = _held(packages) | SELF
    declared = [
        str(requirement)
        for requirement in _requirements(source)
        if requirement.name.lower() not in held
    ]
    asked = {Requirement(text).name.lower() for text in declared}
    free = [
        package.name
        for package in packages
        if not package.pinned and package.name.lower() not in SELF | asked
    ]
    return declared + free


def _pip(arguments: list[str]) -> int:
    """Run pip in this interpreter and return its exit status."""
    command = [sys.executable, "-m", "pip", *arguments]
    print("+ " + " ".join(command), flush=True)
    return subprocess.run(command, check=False).returncode


def _unmet(held: set[str]) -> list[str]:
    """Return the `pip check` complaints that no pinned package explains.

    A pinned package may well disagree with what something declares: a vendor wheel
    the branch has outgrown, such as `sglang-kernel`, cannot be upgraded without
    replacing a MACA build with a CUDA one. Those lines are expected. A complaint
    naming nothing pinned means the upgrade itself left the environment inconsistent.
    """
    command = [sys.executable, "-m", "pip", "check"]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    output = (completed.stdout + completed.stderr).strip()
    if output:
        print(output, flush=True)
    if completed.returncode == 0:
        return []
    return [
        line
        for line in output.splitlines()
        if "requires" in line
        and not any(name in line.lower().replace("_", "-") for name in held)
    ]


def cmd_classify(_: argparse.Namespace) -> int:
    """Print the pin/upgrade split as JSON and a readable summary."""
    packages = classify()
    pinned = [package for package in packages if package.pinned]
    print(f"installed={len(packages)} pinned={len(pinned)}")
    for package in pinned:
        print(f"  PIN {package.name}=={package.version}  {', '.join(package.reasons)}")
    print(json.dumps([package.__dict__ for package in packages], default=list))
    return 0


def cmd_upgrade(args: argparse.Namespace) -> int:
    """Write the constraints file and upgrade everything that is not pinned."""
    packages = classify()
    constraints = pathlib.Path(args.constraints)
    constraints.write_text("\n".join(_constraints(packages)) + "\n", encoding="utf-8")
    targets = _targets(packages, args.source)
    pinned = sum(1 for package in packages if package.pinned)
    print(f"pinned {pinned} of {len(packages)}; {len(targets)} targets", flush=True)
    if args.dry_run:
        print("\n".join(targets))
        return 0

    shared = ["--no-cache-dir", "--constraint", str(constraints)]
    eager = ["--upgrade", "--upgrade-strategy", "eager"]
    status = _pip(["install", *eager, *shared, *targets])
    if status != 0:
        print("eager upgrade failed; retrying declared only", flush=True)
        declared = [
            target for target in targets if any(mark in target for mark in "=<>!~")
        ]
        status = _pip(["install", "--upgrade", *shared, *declared])
    if status != 0:
        return status
    return cmd_verify(args)


def cmd_verify(args: argparse.Namespace) -> int:
    """Fail only on dependency conflicts that a pinned package does not explain."""
    unmet = _unmet(_held(classify()))
    if unmet:
        print()
        print(f"{len(unmet)} conflict(s) not explained by a pinned package:")
        for line in unmet:
            print(f"  {line}")
        return 1
    print()
    print("Dependency check: every conflict left involves a pinned package.")
    return 0 if not getattr(args, "strict", False) else _pip(["check"])


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to a subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(required=True)

    audit = subparsers.add_parser("classify", help="print the pin/upgrade split")
    audit.set_defaults(handler=cmd_classify)

    upgrade = subparsers.add_parser("upgrade", help="upgrade everything not pinned")
    upgrade.add_argument(
        "--source",
        default="sglang",
        help="distribution whose declared requirements set the upgrade targets",
    )
    upgrade.add_argument(
        "--constraints",
        default="/tmp/maca-constraints.txt",
        help="where to write the generated constraints file",
    )
    upgrade.add_argument("--dry-run", action="store_true", help="print the plan only")
    upgrade.set_defaults(handler=cmd_upgrade)

    verify = subparsers.add_parser("verify", help="check the environment is consistent")
    verify.add_argument(
        "--strict",
        action="store_true",
        help="also fail on conflicts a pinned package explains",
    )
    verify.set_defaults(handler=cmd_verify)

    args = parser.parse_args(argv)
    handler: object = args.handler
    assert callable(handler)
    result: int = handler(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
