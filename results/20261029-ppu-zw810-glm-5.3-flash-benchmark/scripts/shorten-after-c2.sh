#!/usr/bin/env bash
# Let the running C2 collector finish before replacing its paused sweep driver.
set -euo pipefail
base=/root/glm-ppu-validation/benchmarks-20261029
driver=${1:?paused sweep PID required}
collector=${2:?C2 collector PID required}
until jq -e '.phase == "complete"' "$base/short-c2/status.json" > /dev/null 2>&1; do
    state=$(ps -p "$collector" -o stat= || true)
    [[ -n $state && $state != Z* ]] || { echo 'STOP: C2 collector exited'; exit 1; }
    sleep 30
done
tr '\0' '\n' < "/proc/$driver/cmdline" | grep -Fxq "$base/run-sweep.sh"
kill -TERM "$driver"
kill -CONT "$driver" 2>/dev/null || true
echo "C2 complete; starting shortened sweep $(date -Is)"
exec bash "$base/run-sweep-short.sh"
