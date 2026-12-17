"""Prototype of tools/quality/layout.py (plan revision 4.3; revision 3 rules updated).

The script checks that a checkout follows the planned layout and prints every problem it
finds.

Usage: python layout.py ROOT [--allowlist FILE] [--report]
The allowlist holds "<file> -> <link target>" lines (rule 6) and
"<file> :: <pattern label>" lines (rule 7).
With --report, the script always exits with 0 (report-only mode, plan step 5).
Without it, the script exits with 1 when it finds a problem (failing mode, plan step
12).
"""

from __future__ import annotations

import argparse
import posixpath
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

Problems = dict[str, list[str]]

ROOT_ALLOW = {
    ".gitattributes",
    ".gitignore",
    "AGENTS.md",
    "LICENSE",
    "LICENSE-docs",
    "README.md",
    "server.env.example",
    ".github",
    "docs",
    "lib",
    "results",
    "serve",
    "site",
    "tools",
}
GPUS = {"c550", "ppu-zw810"}
RESULTS_INDEX = {"README.md", "index.csv", "index.json"}
RUN_NAME = re.compile(r"^\d{8}-[a-z0-9][a-z0-9.]*(-[a-z0-9.]+)+$")
REPORT_NAME = re.compile(r"^\d{8}-[a-z0-9][a-z0-9.]*(-[a-z0-9.]+)+(\.[a-z]+)?$")
CODE_SUFFIXES = {".py", ".sh", ".ps1", ".env"}
DATE_IN_NAME = re.compile(r"(20\d{6}|20\d{2}-\d{2}-\d{2})")
UPPER_OK = {"README.md", "AGENTS.md", "LICENSE", "LICENSE-docs", "Dockerfile"}
# Folders whose contents are records: their file names are not checked.
RECORDS = ("results/", "docs/reports/")
# Site sources follow the web tooling's own naming (components in PascalCase).
NAMING_EXEMPT = ("site/", ".github/")
# The only Markdown files allowed outside docs/, results/ and site/ (plan section 6).
READMES = {
    "README.md",
    "AGENTS.md",
    "lib/README.md",
    "tools/quality/README.md",
    "tools/eval/README.md",
    "serve/c550/README.md",
    "serve/ppu-zw810/README.md",
    "serve/c550/patches/README.md",
}
LINK = re.compile(r"\]\(([^)\s#]+)")
PRIVATE = {
    # A JSON "version" value such as a CUDA library's 10.x.x.x is a version number, not
    # an address.
    "private network address": re.compile(
        r"(?<!\"version\": \")\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)"
        r"\.\d{1,3}\.\d{1,3}\b"
    ),
    "[host]:port": re.compile(r"\[[A-Za-z0-9.-]+\]:\d{2,5}"),
    "SSH port": re.compile(r"(?i)\bport 3\d{4}\b|-p 3\d{4}\b"),
    "tenant path": re.compile(
        "/" + "inspire" + "/"
    ),  # label and pattern built so this file does not flag itself
    "Windows user folder": re.compile(r"C:\\+Users\\+"),
    "root@ real host": re.compile(r"root@(?!<)(?!test\b)[A-Za-z0-9]"),
    "API key shape": re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
}
# Records may keep the SSH ports, host:port pairs and Windows paths they were written
# with.
RECORD_LABELS = ("SSH port", "[host]:port", "Windows user folder")
TEXT_SUFFIXES = {
    ".md",
    ".py",
    ".sh",
    ".ps1",
    ".env",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".csv",
    ".log",
}


def tracked(root: Path) -> list[str]:
    """The tracked files of the checkout at ROOT."""
    out = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return [line for line in out.splitlines() if line]


def read_text(root: Path, name: str) -> str:
    """The text of a tracked file, or "" when it is not on disk."""
    path = root / name
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def ancestors(files: list[str]) -> set[str]:
    """Every ancestor of a tracked file: a folder a link may point to (rehearsal 2,
    N6)."""
    return {
        "/".join(f.split("/")[:k]) for f in files for k in range(1, f.count("/") + 1)
    }


def link_targets(name: str, text: str) -> list[tuple[str, str]]:
    """The relative link targets of a Markdown text, each with its path from the
    root."""
    return [
        (target, posixpath.normpath(posixpath.join(posixpath.dirname(name), target)))
        for target in LINK.findall(text)
        if not re.match(r"[a-z]+:", target)
    ]


def link_broken(
    link: tuple[str, str, str], present: set[str], folders: set[str], allow: set[str]
) -> bool:
    """Whether the link (file, target, path) misses every tracked file and folder.

    Only tracked targets count: a file that exists only on this PC is a broken link on
    GitHub (rehearsal D10). Links to ignored raw records are listed in the allowlist
    file.
    """
    name, target, path = link
    return (
        path not in present
        and path.rstrip("/") not in folders
        and f"{name} -> {target}" not in allow
    )


def root_entries(files: list[str], problems: Problems) -> None:
    """Rule 1: only the planned entries at the root."""
    for top in sorted({f.split("/")[0] for f in files} - ROOT_ALLOW):
        problems["1 root entry not in the allowlist"].append(top)


def scattered_notes(files: list[str], problems: Problems) -> None:
    """Rule 1b: Markdown lives in docs/, results/, site/ or the README set."""
    for f in files:
        if (
            f.endswith(".md")
            and not f.startswith(("docs/", "results/", "site/"))
            and f not in READMES
        ):
            problems["1 Markdown file outside docs/ and the README set"].append(f)


def run_contents(files: list[str], problems: Problems) -> dict[str, set[str]]:
    """The files of each results/ run folder; loose files in results/ are problems."""
    runs: dict[str, set[str]] = defaultdict(set)
    for f in files:
        parts = f.split("/")
        if parts[0] != "results":
            continue
        if len(parts) == 2:
            if parts[1] not in RESULTS_INDEX:
                problems["2 loose file in results/"].append(f)
            continue
        runs[f"{parts[0]}/{parts[1]}"].add("/".join(parts[2:]))
    return runs


def run_folders(files: list[str], problems: Problems) -> None:
    """Rules 2 and 3: results/<YYYYMMDD>-<gpu>-<model>-<slug>/ with README.md and
    run.yaml."""
    for run, contents in sorted(run_contents(files, problems).items()):
        name = run.split("/")[1]
        gpu = next((g for g in GPUS if name[9:].startswith(g + "-")), None)
        if not RUN_NAME.match(name) or gpu is None:
            problems[
                "2 run folder name (needs <YYYYMMDD>-<known gpu>-<model>-<slug>)"
            ].append(run)
        if "README.md" not in contents:
            problems["2 run without README.md"].append(run)
        if "run.yaml" not in contents:
            problems["3 run without run.yaml"].append(run)


def results_index(root: Path, problems: Problems) -> None:
    """Rule 4: the generated index (index.json, index.csv, README.md) is current."""
    normalizer = root / "tools" / "results" / "index.py"
    if not normalizer.exists():
        problems["4 tools/results/index.py missing (added in phase 2)"].append(
            str(normalizer.relative_to(root))
        )
        return
    out = subprocess.run(
        [sys.executable, str(normalizer), "--check"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        problems["4 stale results index"] += out.stdout.splitlines()[-5:] or [
            "index.py --check failed"
        ]


def report_names(files: list[str], problems: Problems) -> None:
    """Report names follow the same date-first pattern as run folders."""
    for f in files:
        parts = f.split("/")
        if (
            parts[:2] == ["docs", "reports"]
            and len(parts) >= 3
            and not REPORT_NAME.match(parts[2])
        ):
            problems["2 report name"].append(f"docs/reports/{parts[2]}")


def dated_code(files: list[str], problems: Problems) -> None:
    """Rule 5: no date in the name of a code file outside the record folders."""
    for f in files:
        name = posixpath.basename(f)
        if f.startswith(RECORDS) or Path(name).suffix not in CODE_SUFFIXES:
            continue
        if DATE_IN_NAME.search(name):
            problems["5 date in a code file name"].append(f)


def upper_case(files: list[str], problems: Problems) -> None:
    """Section 6: new names are lowercase, except the usual upper-case names."""
    for f in files:
        if f.startswith(RECORDS + NAMING_EXEMPT):
            continue
        if any(part not in UPPER_OK and part != part.lower() for part in f.split("/")):
            problems["6 upper-case name"].append(f)


def broken_links(
    root: Path, files: list[str], allowlist: set[str], problems: Problems
) -> None:
    """Rule 6: relative Markdown links resolve to tracked files or folders."""
    present, folders = set(files), ancestors(files)
    for f in files:
        if not f.endswith(".md"):
            continue
        for target, path in link_targets(f, read_text(root, f)):
            if link_broken((f, target, path), present, folders, allowlist):
                problems["6 broken relative link"].append(f"{f} -> {target}")


def private_labels(name: str, text: str, allowlist: set[str]) -> list[str]:
    """The private patterns found in one file's text, minus those allowed for it
    (D11)."""
    record = name.startswith(("results/", "docs/reports/", "docs/history/"))
    return [
        label
        for label, pattern in PRIVATE.items()
        if not (record and label in RECORD_LABELS)
        and f"{name} :: {label}" not in allowlist
        and pattern.search(text)
    ]


def private_patterns(
    root: Path, files: list[str], allowlist: set[str], problems: Problems
) -> None:
    """Rule 7: private patterns.

    Historical records (results/, docs/reports/, docs/history/) may keep the SSH
    ports, host:port pairs and Windows paths they were written with; keys, private
    addresses and the tenant path are flagged everywhere. Files on the allowlist are
    skipped.
    """
    for f in files:
        if f in allowlist or Path(f).suffix not in TEXT_SUFFIXES:
            continue
        for label in private_labels(f, read_text(root, f), allowlist):
            problems[f"7 private pattern: {label}"].append(f)


def unnamed_profiles(root: Path, files: list[str], problems: Problems) -> None:
    """Rule 8: every profile is named in a model page."""
    model_pages = "".join(
        (root / f).read_text(encoding="utf-8", errors="replace")
        for f in files
        if f.startswith("docs/models/") or f == "serve/c550/README.md"
    )
    for f in files:
        parts = f.split("/")
        if (
            len(parts) == 4
            and parts[0] == "serve"
            and parts[2] == "models"
            and f.endswith((".env", ".json"))
            and parts[3].rsplit(".", 1)[0] not in model_pages
        ):
            problems[
                "8 profile not named in docs/models/ or serve/c550/README.md"
            ].append(f)


def check(root: Path, allowlist: set[str]) -> Problems:
    """Every layout problem of the checkout at ROOT, by rule."""
    files = tracked(root)
    problems: Problems = defaultdict(list)
    root_entries(files, problems)
    scattered_notes(files, problems)
    run_folders(files, problems)
    results_index(root, problems)
    report_names(files, problems)
    dated_code(files, problems)
    upper_case(files, problems)
    broken_links(root, files, allowlist, problems)
    private_patterns(root, files, allowlist, problems)
    unnamed_profiles(root, files, problems)
    return problems


def read_allowlist(path: Path | None) -> set[str]:
    """The non-blank lines of the allowlist file, or none without one."""
    if path is None:
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def main() -> int:
    """Print the problems by rule; exit 1 on any problem unless --report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--allowlist", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    problems = check(args.root, read_allowlist(args.allowlist))
    total = sum(len(v) for v in problems.values())
    for rule in sorted(problems):
        print(f"{rule}: {len(problems[rule])}")
        for item in problems[rule][:5]:
            print(f"    {item}")
    print(f"layout problems: {total}")
    return 0 if args.report or total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
