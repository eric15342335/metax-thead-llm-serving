#!/bin/bash
set -u
cd /root/codex-audit-2026-10-24/benchmarks || exit 1
mkdir -p /root/codex-audit-2026-10-24/benchmarks/tmp /root/codex-audit-2026-10-24/benchmarks/cache
export TMPDIR=/root/codex-audit-2026-10-24/benchmarks/tmp
export XDG_CACHE_HOME=/root/codex-audit-2026-10-24/benchmarks/cache
export TORCH_EXTENSIONS_DIR=/root/codex-audit-2026-10-24/benchmarks/cache/torch-extensions
export CUDA_CACHE_PATH=/root/codex-audit-2026-10-24/benchmarks/cache/cuda
export PYTHONDONTWRITEBYTECODE=1
date -Is > baseline.txt
uptime >> baseline.txt
cat /sys/fs/cgroup/cpu.stat >> baseline.txt
mx-smi > gpu-baseline.txt
gcc --version > compiler.txt
gcc -O3 -march=native -fopenmp memory.c -o memory-benchmark || exit 1
timeout 180 ./memory-benchmark > memory.json
printf 'RAM exit=%s\n' "$?"
timeout 180 python3 -u benchmark.py --cpu --output cpu.json > cpu.log 2>&1
printf 'CPU exit=%s\n' "$?"
for i in 0 1 2 3 4 5 6 7; do
    timeout 120 python3 -u benchmark.py --gpu "$i" --output "gpu-$i.json" > "gpu-$i.log" 2>&1
    printf 'GPU %s exit=%s\n' "$i" "$?"
done
mx-smi > gpu-final.txt
date -Is > final.txt
uptime >> final.txt
cat /sys/fs/cgroup/cpu.stat >> final.txt
