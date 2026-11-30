#!/usr/bin/env bash
# Wait for the existing RAM-first controller, then run a small max-reasoning sample.
set -euo pipefail
set -C
base=/root/glm-ppu-validation/benchmarks-20261029
controller_pid=${1:?controller PID required}
controller_log=${2:?controller log required}
deadline=$((SECONDS + 5400))
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
until grep -q 'READY http://127.0.0.1:8000/v1' "$controller_log" &&
    grep -q '"verified": true' "$controller_log" &&
    curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/health > /dev/null; do
    kill -0 "$controller_pid" || { echo 'Controller exited before readiness'; exit 1; }
    ((SECONDS < deadline)) || { echo 'Readiness deadline exceeded'; exit 1; }
    sleep 30
done
head -n 4 "$base/real_queries_20261027.jsonl" > "$base/baseline-four.jsonl"
exec python3 -B "$base/serving_sweep.py" \
    --dataset "$base/baseline-four.jsonl" --output "$base/baseline-c1" \
    --concurrency 1 --effort max --max-output-tokens 4096
