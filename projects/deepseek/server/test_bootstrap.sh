#!/usr/bin/env bash
# Offline check of the bootstrap.sh setup step on a fake /root: run twice, then once more with
# inference switched off. Run from the workspace root in Git Bash or Linux:
#   bash projects/deepseek/server/test_bootstrap.sh
# Writes only under .cache/quality/bootstrap-tests/; removes nothing.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
r=$PWD/.cache/quality/bootstrap-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$r/deepseek-w8a8/scripts"
# shellcheck source=bootstrap.sh
. "$here/bootstrap.sh"
printf '#!/bin/sh\necho status-ran\n' > "$r/deepseek-w8a8/dsctl.sh"
printf 'echo packages-ran\n' > "$r/deepseek-w8a8/scripts/server-packages.sh"
printf 'echo key-ran\n' > "$r/deepseek-w8a8/scripts/tunnel-key.sh"
bash -c "$SETUP" _ "$r" > "$r/setup-1.txt"
bash -c "$SETUP" _ "$r" > "$r/setup-2.txt"
echo '{"allow_inference": false}' > "$r/deepseek-w8a8/control.json"
bash -c "$SETUP" _ "$r" > "$r/setup-3.txt"
if grep -q false "$r/deepseek-w8a8/control.json" && [ -d "$r/deepseek-w8a8/logs" ] &&
    grep -q "Created control.json" "$r/setup-1.txt" && ! grep -q Created "$r/setup-2.txt" &&
    [ "$(grep -h -c status-ran "$r"/setup-*.txt | tr -d '\n')" = 111 ] &&
    [ "$(grep -h -c packages-ran "$r"/setup-*.txt | tr -d '\n')" = 111 ] &&
    [ "$(grep -h -c key-ran "$r"/setup-*.txt | tr -d '\n')" = 111 ]; then
    echo "ok   setup installs packages and keeps an existing control.json; files in $r"
else
    echo "FAIL setup check; files in $r"
    exit 1
fi
