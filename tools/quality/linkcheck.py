"""Markdown link check (phase 2 source of tools/quality/linkcheck.py, plan rev. 4.2).

Usage, from the repository root:
    python tools/quality/linkcheck.py [--allowlist FILE] [--report]

Checks every relative link in every tracked Markdown file. A target counts only when it
is a tracked file or a folder that holds tracked files: a file that exists only on this
PC is a broken link on GitHub (rehearsal D10). Links to ignored raw records that a
report must keep are listed in the allowlist as "<file> -> <target>". Exits 1 on any
broken link unless --report. The link rules are layout.py's (rule 6), so both checks
agree.
"""

import argparse
import posixpath
import subprocess
import sys
from pathlib import Path

from layout import ancestors, link_broken, link_targets, read_allowlist


def main() -> int:
    """Print every broken relative link and the totals."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--allowlist", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    files = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, encoding="utf8", check=True
    ).stdout.splitlines()
    present, allow = set(files), read_allowlist(args.allowlist)
    folders = {posixpath.dirname(f) for f in files} | ancestors(files)
    broken, total = [], 0
    for f in files:
        if not f.endswith(".md") or not Path(f).exists():
            continue
        text = Path(f).read_text(encoding="utf8", errors="replace")
        for target, path in link_targets(f, text):
            total += 1
            if link_broken((f, target, path), present, folders, allow):
                broken.append(f"{f} -> {target}")
    for line in broken:
        print("BROKEN", line)
    print(f"relative links: {total}, broken: {len(broken)}")
    return 0 if args.report or not broken else 1


if __name__ == "__main__":
    sys.exit(main())
