#!/usr/bin/env bash
# Orchestrate quality-checked Python collectors and unchanged vendor server code.
# Preserve all evidence and stop on runtime failures; never delete or retry inference.
set -euo pipefail
base=/root/deepseek-w8a8
run="$base/comprehensive-serving-20261027"
ram="$base/model-ram-20261027-2118"
collector="$base/scripts/serving_sweep_20261027.py"
template="$base/scripts/serve_graph_ram_1m_seq4_reasoning_20261027.sh"
anchor="$base/benchmarks-serving-anchor-20261027-2259"
contexts="$base/context-cases-20261027"
api_pid=423678
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
mkdir "$run"

record() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$run/journal.log"
}
trap 'record "STOPPED line=$LINENO; inspect logs; no automatic workaround"' ERR
vmstat -w -t 5 1440 > "$run/vmstat.log" &
vmstat_pid=$!
mpstat -P ALL 10 720 > "$run/mpstat.log" &
mpstat_pid=$!
trap 'kill -TERM "$vmstat_pid" "$mpstat_pid" 2>/dev/null || true' EXIT

verify_ram() {
    kill -0 156427
    test -r "$ram/RAM_STAGE_READY.json"
    test -r "$ram/model-00001-of-00030.safetensors"
}

stop_server() {
    record "Stopping API $api_pid"
    test "$(cat "/proc/$api_pid/comm")" = vllm
    kill -TERM "$api_pid"
    for attempt in $(seq 1 90); do
        if ! ss -ltnp 'sport = :8000' | grep -q LISTEN &&
           ! pgrep -f '^VLLM::Worker_TP' >/dev/null; then
            record 'Server listener and workers exited'
            return
        fi
        sleep 2
    done
    record 'STOP: graceful shutdown did not finish'
    return 1
}

launch() {
    local label=$1 sequences=$2 batch=$3 length=$4 prefix=$5
    verify_ram
    stop_server
    local launcher="$run/serve-$label.sh"
    local log="$run/server-$label.log"
    sed -e "s/--max-num-seqs 4/--max-num-seqs $sequences/" \
        -e "s/--max-num-batched-tokens 4096/--max-num-batched-tokens $batch/" \
        -e "s/--max-model-len 1048576/--max-model-len $length/" \
        "$template" > "$launcher"
    if test "$prefix" = off; then
        # Write a distinct final launcher rather than editing the preserved source.
        sed 's/--host 127.0.0.1/--no-enable-prefix-caching --host 127.0.0.1/' \
            "$launcher" > "$run/serve-$label-final.sh"
        launcher="$run/serve-$label-final.sh"
    fi
    bash -n "$launcher"
    record "Launching $label maxseq=$sequences batch=$batch context=$length prefix=$prefix"
    tmux new-session -d -s "suite-$label" "exec bash $launcher > $log 2>&1"
    api_pid=$(tmux display-message -p -t "suite-$label" '#{pane_pid}')
    printf '%s\n' "$api_pid" > "$run/api-$label.pid"
    for attempt in $(seq 1 150); do
        if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
            record "Healthy $label API=$api_pid"
            curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
                > "$run/models-$label.json"
            return
        fi
        if ! tmux has-session -t "suite-$label" 2>/dev/null; then
            record "STOP: server $label exited"
            return 1
        fi
        sleep 4
    done
    record "STOP: readiness deadline $label; preserve live state, do not restart"
    return 1
}

measure() {
    local label=$1 dataset=$2 levels=$3
    record "Measuring $label client concurrency=$levels"
    python "$collector" --dataset "$dataset" --output "$run/$label" \
        --concurrency "$levels" > "$run/bench-$label.log" 2>&1
    grep -q '"phase": "complete"' "$run/$label/status.json"
    record "Completed $label"
}

record 'Waiting for already-running four-sequence anchor sweep'
verify_ram
while tmux has-session -t serving-anchor-sweep-2259 2>/dev/null; do
    sleep 15
done
grep -q '"phase": "complete"' "$anchor/status.json"
test -r "$contexts/manifest.json"
record 'Anchor complete; beginning broader sequence sweep'

# Identical short-query corpus for controlled comparison, then a larger queue workload.
for repetition in 1 2 3 4; do
    cat "$base/scripts/real_queries_20261027.jsonl"
done > "$run/real-queries-64.jsonl"
for repetition in $(seq 1 8); do
    cat "$contexts/context-32768.jsonl"
done > "$run/context-32k-eight.jsonl"

launch seq32-b4096 32 4096 1048576 on
measure seq32-short16 "$base/scripts/real_queries_20261027.jsonl" 1,2,4,8,16
measure seq32-short64 "$run/real-queries-64.jsonl" 8,16,32,64

# Prefix caching is disabled consistently in every prefill experiment.
launch prefill-b4096 4 4096 1048576 off
for length in 32768 131072 262144 1000000; do
    measure "context-$length" "$contexts/context-$length.jsonl" 1
done
measure prefill-b4096-eight "$run/context-32k-eight.jsonl" 4

for batch in 2048 8192; do
    launch "prefill-b$batch" 4 "$batch" 1048576 off
    measure "prefill-b$batch-eight" "$run/context-32k-eight.jsonl" 4
    measure "prefill-b$batch-128k" "$contexts/context-131072.jsonl" 1
done

# The source-derived 16K prefill reserve exceeds the previous 1M/BF16 cache budget.
# Compare 4K and16K at the same256K ceiling instead of forcing a predicted OOM.
for batch in 4096 16384; do
    launch "ctx256k-b$batch" 4 "$batch" 262144 off
    measure "ctx256k-b$batch-eight" "$run/context-32k-eight.jsonl" 4
    measure "ctx256k-b$batch-128k" "$contexts/context-131072.jsonl" 1
done
stop_server
record 'COMPLETE: all scheduled measurements finished; RAM keeper preserved'
