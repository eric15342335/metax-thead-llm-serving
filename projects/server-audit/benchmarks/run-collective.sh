#!/bin/bash
set -u
cd /root/codex-audit-2026-10-24/benchmarks || exit 1
mkdir -p /root/codex-audit-2026-10-24/benchmarks/tmp /root/codex-audit-2026-10-24/benchmarks/cache
export TMPDIR=/root/codex-audit-2026-10-24/benchmarks/tmp
export XDG_CACHE_HOME=/root/codex-audit-2026-10-24/benchmarks/cache
export TORCH_EXTENSIONS_DIR=/root/codex-audit-2026-10-24/benchmarks/cache/torch-extensions
export CUDA_CACHE_PATH=/root/codex-audit-2026-10-24/benchmarks/cache/cuda
export PYTHONDONTWRITEBYTECODE=1
timeout 180 python3 -m torch.distributed.run --standalone --nproc-per-node=8 collective.py > collective.log 2>&1
printf 'Collective exit=%s\n' "$?"
tar -czf benchmark-results.tar.gz -- *.json *.txt *.log benchmark.py memory.c run-benchmarks.sh collective.py run-collective.sh
