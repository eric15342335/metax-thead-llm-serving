#!/usr/bin/env bash
# Apply one patch from this folder to the installed sglang, or report whether it is applied.
#   bash apply.sh sglang-dcp-norope-kv.diff
#   bash apply.sh --check sglang-dcp-norope-kv.diff
#   bash apply.sh --reset
# Applying twice is a no-op, so a bootstrap can call it on every run. If a patch file is
# updated later, the previously applied copy recorded in .sglang-patch-state/applied/ is
# reversed automatically before applying the new version. --reset restores every backed-up
# original file from .sglang-patch-state/orig/ so all patches can be reapplied cleanly
# without rebuilding the image.
set -euo pipefail
python=${PYTHON:-/opt/conda/bin/python}
root=$("$python" -c 'import pathlib, sglang; print(pathlib.Path(sglang.__file__).parent.parent)')
state=$root/.sglang-patch-state

if [ "${1:-}" = "--reset" ]; then
    if [ ! -d "$state/orig" ]; then
        echo "No backed-up originals to restore."
        exit 0
    fi
    while IFS= read -r -d '' src; do
        rel=${src#"$state/orig/"}
        cp -p "$src" "$root/$rel"
    done < <(find "$state/orig" -type f -print0)
    rm -rf "$state/applied" "$state/orig"
    echo "RESET restored originals in $root"
    exit 0
fi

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
have=$("$python" -c 'import sglang; print(sglang.__version__)')
if [ "$have" != "$want" ]; then
    echo "Patches here are cut against sglang $want; installed is $have" >&2
    exit 1
fi
cd "$root"
mapfile -t files < <(sed -n 's|^+++ b/||p' "$diff")
prev=$state/applied/${name##*/}

save_originals() {
    for f in "${files[@]}"; do
        if [ -f "$f" ] && [ ! -f "$state/orig/$f" ]; then
            mkdir -p "$(dirname "$state/orig/$f")"
            cp -p "$f" "$state/orig/$f"
        fi
    done
}

record_applied() {
    mkdir -p "$state/applied"
    cp "$diff" "$prev"
}

# Some wheel files have CRLF line endings (the 1.0.0 qsa/mqa.py does); --ignore-whitespace
# lets LF hunks match them. A reverse apply that would succeed means the patched text is present.
if git apply -R --check --ignore-whitespace "$diff" > /dev/null 2>&1; then
    if [ "$check" = 0 ] && [ ! -f "$prev" ]; then
        record_applied
    fi
    echo "APPLIED ${name##*/}"
    exit 0
fi
if [ "$check" = 1 ]; then
    echo "NOT APPLIED ${name##*/}"
    exit 1
fi

# If a different version of this patch was applied previously, reverse it first so updated
# patches can replace older ones without rebuilding the image. Checks the recorded copy in
# .sglang-patch-state/applied/ first, then any shipped <stem>.prev*.diff fallback.
reapplied=0
reverted_from=""
if ! apply_err=$(git apply --check --ignore-whitespace "$diff" 2>&1); then
    stem=${name##*/}
    stem=${stem%.diff}
    candidates=("$prev")
    for c in "$here/$stem".prev*.diff; do
        [ -f "$c" ] && candidates+=("$c")
    done
    for cand in "${candidates[@]}"; do
        if [ -f "$cand" ] && git apply -R --check --ignore-whitespace "$cand" > /dev/null 2>&1; then
            reverted_from=$cand
            break
        fi
    done
    if [ -n "$reverted_from" ]; then
        git apply -R --ignore-whitespace "$reverted_from"
        if ! git apply --check --ignore-whitespace "$diff" > /dev/null 2>&1; then
            git apply --ignore-whitespace "$reverted_from"
            echo "FAILED ${name##*/}: does not apply cleanly after reverting ${reverted_from##*/} (try: bash apply.sh --reset)" >&2
            exit 1
        fi
        reapplied=1
        save_originals
    else
        echo "FAILED ${name##*/}: conflicts with current files and no reversible prior copy found (try: bash apply.sh --reset)" >&2
        echo "$apply_err" >&2
        exit 1
    fi
fi

if [ "$reapplied" = 0 ]; then
    save_originals
fi
git apply --ignore-whitespace "$diff"
# Syntax-check what the patch touched; importing the engine needs the devices. A file that does not
# compile is taken back out, so the next run cannot report a broken install as APPLIED.
if ! "$python" -m py_compile "${files[@]}"; then
    git apply -R --ignore-whitespace "$diff"
    if [ "$reapplied" = 1 ]; then
        git apply --ignore-whitespace "$reverted_from"
    fi
    echo "REVERTED ${name##*/}: a patched file does not compile" >&2
    exit 1
fi
record_applied
if [ "$reapplied" = 1 ]; then
    echo "REAPPLIED ${name##*/}"
else
    echo "APPLIED ${name##*/}"
fi
