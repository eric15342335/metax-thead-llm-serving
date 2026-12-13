#!/usr/bin/env bash
# Layout and link checks on Linux (the shell counterpart of check.ps1's last two steps), in
# report-only mode until the reorganization's last phase.
# Usage: bash tools/quality/check.sh   (PYTHON overrides the interpreter, default python3)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=$(cd "$here/../.." && pwd)
python=${PYTHON:-python3}
cd "$ws"
"$python" -B "$here/layout.py" "$ws" --allowlist "$here/layout-allowlist.txt" --report
"$python" -B "$here/linkcheck.py" --allowlist "$here/layout-allowlist.txt" --report
