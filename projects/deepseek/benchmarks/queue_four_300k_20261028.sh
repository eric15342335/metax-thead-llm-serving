#!/usr/bin/env bash
# Wait for successful completion of the existing suite before touching inference.
set -euo pipefail
base=/root/deepseek-w8a8
prior="$base/comprehensive-serving-20261027"
run="$base/validation-four-300k-20261028"
ram="$base/model-ram-20261027-2118"
mkdir "$run"
record() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$run/journal.log"
}
trap 'record "STOPPED line=$LINENO; no automatic retry/workaround"' ERR
record 'QUEUED: waiting for current comprehensive suite to finish successfully'
while kill -0 488196 2>/dev/null; do
    sleep 15
done
grep -q 'COMPLETE: all scheduled measurements finished' "$prior/journal.log"
if ss -ltnp 'sport = :8000' | grep -q LISTEN ||
   pgrep -f '^VLLM::Worker_TP' >/dev/null; then
    record 'STOP: unexpected live inference after main suite; no process killed'
    exit 1
fi
kill -0 156427
test -r "$ram/RAM_STAGE_READY.json"
test -r "$ram/model-00001-of-00030.safetensors"
record 'Main suite complete; verified RAM keeper; preparing separate18GiB KV launch'
sed -e 's/--max-model-len 1048576/--max-model-len 300000/' \
    -e 's/--host 127.0.0.1/--kv-cache-memory-bytes 19327352832 --long-prefill-token-threshold 1024 --no-enable-prefix-caching --host 127.0.0.1/' \
    "$base/scripts/serve_graph_ram_1m_seq4_reasoning_20261027.sh" > "$run/serve.sh"
bash -n "$run/serve.sh"
tmux new-session -d -s four-300k-server "exec bash $run/serve.sh > $run/server.log 2>&1"
api_pid=$(tmux display-message -p -t four-300k-server '#{pane_pid}')
printf '%s\n' "$api_pid" > "$run/api.pid"
ready=false
for attempt in $(seq 1 150); do
    if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        ready=true
        break
    fi
    tmux has-session -t four-300k-server
    sleep 4
done
test "$ready" = true
record "Healthy API=$api_pid; validating four synchronized near300K inputs, cold and warm"
python "$base/scripts/validate_four_long.py" --source "$base/scripts/rfc9293.txt" \
    --output "$run/results" > "$run/validation.log" 2>&1
grep -q '"phase": "complete"' "$run/results/status.json"
record 'COMPLETE: two four-request rounds passed correctness/overlap/preemption checks'
test "$(cat "/proc/$api_pid/comm")" = vllm
kill -TERM "$api_pid"
for attempt in $(seq 1 90); do
    if ! ss -ltnp 'sport = :8000' | grep -q LISTEN &&
       ! pgrep -f '^VLLM::Worker_TP' >/dev/null; then
        record 'Inference stopped; RAM keeper preserved'
        exit 0
    fi
    sleep 2
done
record 'STOP: inference did not exit gracefully; no forced kill'
exit 1
