#!/usr/bin/env bash
# Start only after the existing server has stopped; retain the verified RAM keeper.
set -euo pipefail
base=/root/glm-ppu-validation
ram=${1:?verified RAM checkpoint directory required}
fraction=${2:-0.86}
lib=$base/pccl-root-ipc
RAM_DIR="$ram" bash "$base/glmctl.sh" stage
set +u
source /usr/local/PPU_SDK/envsetup.sh cuda
set -u
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
# launch_from_ram.py is copied to $base by bootstrap.sh; the 29 October runs used the
# separate benchmarks-20261029/launch_benchmark_from_ram.py (git commit 162f11d).
exec python3 -B "$base/launch_from_ram.py" \
    "$ram" --port 8000 --mem-fraction-static "$fraction" --enable-metrics
