#!/usr/bin/env bash
# Offline checks of install-glm-runtime.sh rerun handling: a validated runtime for this environment
# is reused untouched, one for another environment is refused, an unvalidated one is renamed aside;
# a source archive that is not its pinned revision, or is damaged, is refused and kept.
# Run from the workspace root in Git Bash or Linux: bash serve/c550/runtimes/glm-runtime/test_install_glm_runtime.sh
# Writes only under .cache/quality/glm-runtime-tests/; removes nothing.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=install-glm-runtime.sh
. "$here/install-glm-runtime.sh"
t=$PWD/.cache/quality/glm-runtime-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$t"
STAMP=test
FINGERPRINT="arch=x86_64 os=22.04 maca=3.8.2.6"
validate() { echo validate-ran; }
fails=0
check() {
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got '$2', want '$3'"; fails=$((fails + 1)); fi
}

PREFIX=$t/validated
mkdir "$PREFIX"
printf '{\n "fingerprint": "%s",\n "x": 1\n}\n' "$FINGERPRINT" > "$PREFIX/VALIDATED.json"
out=$( (reuse_or_set_aside) 2>&1 || true)
check "validated runtime reused" "$(grep -c 'validate-ran\|Reusing validated' <<< "$out") $(ls "$t")" "2 validated"

PREFIX=$t/other
mkdir "$PREFIX"
printf '{\n "fingerprint": "arch=x86_64 os=24.04",\n "x": 1\n}\n' > "$PREFIX/VALIDATED.json"
out=$( (reuse_or_set_aside) 2>&1 && echo returned || echo refused)
check "runtime for another environment refused and kept" "$(tail -n 1 <<< "$out") $(ls "$t" | tr '\n' ' ')" \
    "refused other validated "

PREFIX=$t/partial
mkdir "$PREFIX"
: > "$PREFIX/half-built"
(reuse_or_set_aside) > /dev/null
check "unvalidated runtime renamed aside, contents kept" "$(ls "$t" | tr '\n' ' ')$(ls "$t/partial.failed-test")" \
    "other partial.failed-test validated half-built"

CACHE=$t/cache
mkdir -p "$CACHE/sources" "$t/src/repo-abc123"
: > "$t/src/repo-abc123/x"
tar -czf "$CACHE/sources/good-abc123.tar.gz" -C "$t/src" repo-abc123
check "archive of the pinned revision accepted" "$( (fetch good owner/repo abc123) 2> /dev/null)" "$CACHE/sources/good-abc123.tar.gz"
cp "$CACHE/sources/good-abc123.tar.gz" "$CACHE/sources/other-def456.tar.gz"
out=$( (fetch other owner/repo def456) > /dev/null 2>&1 && echo accepted || echo refused)
check "archive of another revision refused and kept" "$out $(ls "$CACHE/sources" | grep -c '^other-def456.tar.gz.bad-test$')" "refused 1"
head -c 30 "$CACHE/sources/good-abc123.tar.gz" > "$CACHE/sources/cut-abc123.tar.gz"
out=$( (fetch cut owner/repo abc123) > /dev/null 2>&1 && echo accepted || echo refused)
check "damaged archive refused" "$out" refused

if [ "$fails" -ne 0 ]; then echo "$fails check(s) failed; files in $t"; exit 1; fi
echo "all install-glm-runtime checks passed; files in $t"
