#!/usr/bin/env bash
# One finite, fail-fast A/B transition; never deletes files or retries inference.
set -euo pipefail
base=/root/deepseek-w8a8
baseline="$base/benchmarks-natural-chat-eager-seq1-20261027/status.json"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost

for attempt in $(seq 1 2160); do
    if ! tmux has-session -t real-query-natural-chat 2>/dev/null; then
        break
    fi
    sleep 10
done
if tmux has-session -t real-query-natural-chat 2>/dev/null; then
    echo 'STOP: baseline still running after bounded wait'
    exit 1
fi
grep -q '^  "phase": "complete",' "$baseline"
echo 'BASELINE COMPLETE: beginning graph A/B transition'
date -Is

# Target only the API process/session observed for this specific experiment.
test "$(cat /proc/12418/comm)" = vllm
tmux has-session -t deepseek-optimization
tmux send-keys -t deepseek-optimization C-c
for attempt in $(seq 1 60); do
    if ! kill -0 12418 2>/dev/null; then
        break
    fi
    sleep 2
done
if kill -0 12418 2>/dev/null; then
    echo 'STOP: eager API did not exit gracefully'
    exit 1
fi
sleep 10

test ! -e "$base/logs/optimization-graph-natural-chat-seq1-20261027.log"
test ! -e "$base/benchmarks-natural-chat-graph-seq1-20261027"
bash -n "$base/scripts/serve_graph_decode_seq1_20261027.sh"
tmux new-session -d -s deepseek-graph-natural-chat-seq1 \
    "bash $base/scripts/serve_graph_decode_seq1_20261027.sh >> $base/logs/optimization-graph-natural-chat-seq1-20261027.log 2>&1"
echo 'GRAPH SERVER LAUNCHED: FULL_DECODE_ONLY, max-num-seqs=1'

for attempt in $(seq 1 180); do
    if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo 'GRAPH SERVER HEALTHY: beginning identical real-query suite'
        export BENCHMARK_RUN=benchmarks-natural-chat-graph-seq1-20261027
        export BENCHMARK_SERVER_MAX_SEQS=1
        exec python "$base/scripts/benchmark_suite_20261027.py"
    fi
    if ! tmux has-session -t deepseek-graph-natural-chat-seq1 2>/dev/null; then
        echo 'STOP: graph server exited; inspect its log, no workaround attempted'
        exit 1
    fi
    sleep 10
done
echo 'STOP: graph readiness timeout; no restart attempted'
exit 1
