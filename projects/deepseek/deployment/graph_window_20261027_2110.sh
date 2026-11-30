#!/usr/bin/env bash
set -euo pipefail
cd /root/deepseek-w8a8
ready=0
for attempt in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null; then ready=1; break; fi
  if ! tmux has-session -t deepseek-graph-trial-2110; then echo "Graph server exited"; exit 1; fi
  sleep 10
done
if test "$ready" != 1; then echo "Readiness timeout"; exit 1; fi
date -Is
curl -fsS http://127.0.0.1:8000/metrics > /root/deepseek-w8a8/profiles/graph-before-20261027-2110.prom
curl -fsS -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash-w8a8","messages":[{"role":"user","content":"Explain why high allocated GPU memory can coexist with low GPU utilization during single-request language model decoding."}],"stream":true}' \
  > /root/deepseek-w8a8/profiles/graph-request-20261027-2110.sse &
request_pid=$!
sleep 60
date -Is
curl -fsS http://127.0.0.1:8000/metrics > /root/deepseek-w8a8/profiles/graph-after-20261027-2110.prom
if kill -0 "$request_pid" 2>/dev/null; then kill -TERM "$request_pid"; fi
wait "$request_pid" || true
echo "Diagnostic window complete; inspect server throughput and generated text"
