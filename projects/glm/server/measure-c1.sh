#!/usr/bin/env bash
# Short-context, sequential throughput; leaves server and RAM keeper running.
set -euo pipefail
PORT=${1:-8000}
OUT=${2:-/root/glm-ppu-validation/speed-c1-$(date +%Y%m%dT%H%M%S)}
mkdir -p "$OUT"
payload='{"text":"Describe the history and design of computers, with concrete examples and explanations.","sampling_params":{"temperature":0,"max_new_tokens":512,"ignore_eos":true}}'
curl --noproxy '*' -fsS --max-time 180 "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' -d "$payload" -o "$OUT/warmup.json"
ppu-smi dmon -s pum -d 2 -c 25 -f "$OUT/utilization.txt" > "$OUT/monitor.log" 2>&1 &
monitor=$!
for n in 1 2 3; do
    curl --noproxy '*' -fsS --max-time 180 "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' -d "$payload" -o "$OUT/run-$n.json" -w "run=$n wall_seconds=%{time_total}\n" | tee -a "$OUT/timing.txt"
    jq -e '.meta_info | select(.completion_tokens == 512) | {prompt_tokens,completion_tokens,e2e_latency,tokens_per_second:(.completion_tokens/.e2e_latency)}' "$OUT/run-$n.json"
done
wait "$monitor"
