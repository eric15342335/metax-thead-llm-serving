#!/usr/bin/env bash
# Apply one patch from this folder to the installed sglang, or report whether it is applied.
#   bash apply.sh sglang-dcp-norope-kv.diff
#   bash apply.sh --check sglang-dcp-norope-kv.diff
# Applying twice is a no-op, so a bootstrap can call it on every run. Run the --check form before
# starting a DCP profile: unpatched, DCP crashes under concurrent load and hangs on long prompts.
set -euo pipefail
check=0
if [ "${1:-}" = "--check" ]; then
    check=1
    shift
fi
name=${1:?Pass the name of a .diff in this folder}
here=$(cd "$(dirname "$0")" && pwd)
diff=$here/${name##*/}
[ -f "$diff" ] || { echo "No such patch: $diff" >&2; exit 1; }
# Every patch is cut against one wheel. A different build needs the hunks replaced by hand, not
# fuzzed into place, which is why the hunks must match exactly. A patch names its wheel in a
# "sglang-version:" line in its header; the three cut against 0.5.19 predate that line.
want=$(sed -n '/^--- /q; s/^sglang-version: //p' "$diff")
want=${want:-0.5.19+512ddff883.maca3.10.1.13}
python=${PYTHON:-/opt/conda/bin/python}
have=$("$python" -c 'import sglang; print(sglang.__version__)')
if [ "$have" != "$want" ]; then
    echo "Patches here are cut against sglang $want; installed is $have" >&2
    exit 1
fi
cd "$("$python" -c 'import pathlib, sglang; print(pathlib.Path(sglang.__file__).parent.parent)')"
mapfile -t files < <(sed -n 's|^+++ b/||p' "$diff")
# Some wheel files have CRLF line endings (the 1.0.0 qsa/mqa.py does); --ignore-whitespace
# lets LF hunks match them. A reverse apply that would succeed means the patched text is present.
if git apply -R --check --ignore-whitespace "$diff" > /dev/null 2>&1; then
    echo "APPLIED ${name##*/}"
    exit 0
fi
if [ "$check" = 1 ]; then
    echo "NOT APPLIED ${name##*/}"
    exit 1
fi
git apply --ignore-whitespace "$diff"
# Syntax-check what the patch touched; importing the engine needs the devices. A file that does not
# compile is taken back out, so the next run cannot report a broken install as APPLIED.
if ! "$python" -m py_compile "${files[@]}"; then
    git apply -R --ignore-whitespace "$diff"
    echo "REVERTED ${name##*/}: a patched file does not compile" >&2
    exit 1
fi
echo "APPLIED ${name##*/}"
