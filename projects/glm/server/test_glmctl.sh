#!/usr/bin/env bash
# Offline fixture test; preserves all artifacts under the local quality cache.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SERVER_ENV=/dev/null MODEL_STORE=/store
. "$here/glmctl.sh"
work=$PWD/.cache/quality/glmctl-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$work/lib"
ORIGINAL=$work/original
LIB=$work/lib
printf 'fixture /dev/shm/pccl-XXXXXX\n' > "$ORIGINAL"
# Avoid creating /root/pc on the PC; check the alias behavior separately on Linux.
mkdir() { command mkdir -p "$LIB"; }
ln() { :; }
readlink() { echo libpccl.so.2; }
prepare_pccl
[ "$(cat "$LIB/libpccl.so.2")" = 'fixture /root/pc/pccl-XXXXXX' ] || { echo 'FAIL: path not replaced'; exit 1; }
prepare_pccl
printf 'changed' >> "$ORIGINAL"
if (prepare_pccl) >/dev/null 2>&1; then echo 'FAIL: changed vendor build accepted'; exit 1; fi
ORIGINAL=$work/missing
if (prepare_pccl) >/dev/null 2>&1; then echo 'FAIL: missing PCCL accepted'; exit 1; fi
echo 'PASS: exact path patch, idempotent reuse, changed vendor build and missing PCCL refused'
