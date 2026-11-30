"""Fail when code is copied instead of reused. check.ps1 runs this on every call.

Looks at every code file git would track (.py, .sh, .ps1, .env), outside record and
history folders, where copies are kept on purpose as a record of what ran:

1. Byte-identical files.
2. Python files that share near-identical functions or classes (pyscn clones).

Known duplicates are listed in known-duplicates.txt. That list should only shrink.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
KNOWN = Path(__file__).with_name("known-duplicates.txt")
CODE = {".py", ".sh", ".ps1", ".env"}
# Copies inside folders with these names are records of a run, not code to reuse.
RECORD_NAMES = {"results", "remote-results", "evidence", "remote-evidence", "research"}
HISTORY = (
    "artifacts/",
    "docs/",
    "projects/deepseek/deployment/",
    "projects/metax-runtime/source-audit/",
    "projects/server-audit/probe/original/",
)
SIMILARITY = 0.8

Pair = tuple[str, str]


def select(names: list[str]) -> list[str]:
    """Code files outside record and history folders, sorted."""
    chosen = []
    for name in names:
        path = PurePosixPath(name)
        if (
            path.suffix in CODE
            and not RECORD_NAMES.intersection(path.parts[:-1])
            and not name.startswith(HISTORY)
        ):
            chosen.append(name)
    return sorted(chosen)


def code_files(root: Path) -> list[str]:
    """Tracked and new, not ignored, existing code files, as / paths."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    names = [name for name in listed.split("\0") if (root / name).is_file()]
    return select(names)


def identical(root: Path, files: list[str]) -> dict[Pair, str]:
    """Pairs of byte-identical, non-empty files."""
    groups: dict[str, list[str]] = defaultdict(list)
    for name in files:
        data = (root / name).read_bytes()
        if data:
            groups[hashlib.sha256(data).hexdigest()].append(name)
    return {
        pair: "byte-identical"
        for names in groups.values()
        for pair in combinations(sorted(names), 2)
    }


def relative(root: Path, location: dict[str, Any]) -> str:
    """A pyscn location's file as a / path below ROOT."""
    return (root / str(location["file_path"])).resolve().relative_to(root).as_posix()


def clones(root: Path, files: list[str]) -> dict[Pair, str]:
    """Pairs of Python files sharing near-identical code, according to pyscn."""
    python = [name for name in files if name.endswith(".py")]
    if len(python) < 2:
        return {}
    tool = shutil.which("pyscn", path=str(Path(sys.executable).parent)) or "pyscn"
    command = [tool, "analyze", "--select", "clones", "--json", "--output", "-"]
    command += ["--clone-threshold", str(SIMILARITY), *python]
    run = subprocess.run(
        command, cwd=root, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if run.returncode != 0:
        raise RuntimeError(f"pyscn failed ({run.returncode}): {run.stderr[-2000:]}")
    report: dict[str, Any] = json.loads(run.stdout)
    spans: dict[Pair, list[str]] = defaultdict(list)
    for item in report["clone"]["clone_pairs"] or []:
        one, two = item["clone1"]["location"], item["clone2"]["location"]
        a, b = relative(root, one), relative(root, two)
        if a == b:
            continue
        if b < a:
            a, b, one, two = b, a, two, one
        spans[(a, b)].append(
            f"lines {one['start_line']}-{one['end_line']} ~ "
            f"{two['start_line']}-{two['end_line']} ({float(item['similarity']):.2f})"
        )
    return {pair: "; ".join(found) for pair, found in spans.items()}


def known(path: Path) -> set[Pair]:
    """Allowed pairs: two paths per line, then an optional # reason."""
    pairs = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if len(words) != 2:
            raise ValueError(f"{path.name}: expected two paths in: {line}")
        a, b = sorted(words)
        pairs.add((a, b))
    return pairs


def main() -> int:
    """Print duplicates. Exit 0: none new; 1: new ones; 2: the check could not run."""
    try:
        files = code_files(ROOT)
        found = identical(ROOT, files)
        for pair, note in clones(ROOT, files).items():
            found.setdefault(pair, note)
        allowed = known(KNOWN)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR duplicate check could not run: {error}")
        return 2
    for a, b in sorted(allowed - set(found)):
        print(f"NOTE no longer duplicated; remove from {KNOWN.name}: {a} {b}")
    new = sorted(set(found) - allowed)
    for a, b in new:
        print(f"DUPLICATE {a} <-> {b}: {found[(a, b)]}")
    if new:
        print(
            "Reuse instead of copying: import or source the existing file, or add a "
            "flag or model profile. A copy kept as a record of a run belongs in a "
            "results/ or evidence/ folder."
        )
        return 1
    remaining = len(allowed & set(found))
    print(f"Duplicate check passed: {len(files)} code files, {remaining} known left")
    return 0


if __name__ == "__main__":
    sys.exit(main())
