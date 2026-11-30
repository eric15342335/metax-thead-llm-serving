#!/usr/bin/env bash
set -euo pipefail
cd /root/deepseek-w8a8
ready=0
for attempt in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null; then ready=1; break; fi
  if ! tmux has-session -t deepseek-profile-eager-2048; then echo "Server exited; capture stopped"; exit 1; fi
  sleep 10
done
if test "$ready" != 1; then echo "Server readiness timeout"; exit 1; fi
curl -fsS -X POST http://127.0.0.1:8000/start_profile
curl -fsS -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash-w8a8","messages":[{"role":"user","content":"Explain why high allocated GPU memory can coexist with low GPU utilization during single-request language model decoding."}],"stream":true}' \
  > /root/deepseek-w8a8/profiles/request-eager-20261027-2048.sse &
request_pid=$!
sleep 12
curl -fsS -X POST http://127.0.0.1:8000/stop_profile
if kill -0 "$request_pid" 2>/dev/null; then kill -TERM "$request_pid"; fi
wait "$request_pid" || true
find /root/deepseek-w8a8/profiles/eager-20261027-2048 -maxdepth 2 -type f -printf '%f %s bytes\n'
echo "Capture finished; generation intentionally cancelled after diagnostic window"
