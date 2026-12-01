#!/usr/bin/env bash
# DCP_SIZE=8 long-prompt diagnosis: one retrieval prompt per target; on a hang, record GPU
# utilization and make each scheduler print its Python stack (faulthandler on SIGABRT; no ptrace here).
set -u
cd /root/deepseek-w8a8
export MODEL=glm-5.3-flash-w8a8-int8-v2-sglang DCP_SIZE=${DCP_SIZE-8}
stamp=$1
shift
say() { echo "$(date -Is) $*"; }
ts() { sed -E 's/^\[([0-9-]+ [0-9:]+).*/\1/' | xargs -I{} date -d {} +%s; }

for t in "$@"; do
    if ! ./dsctl.sh status | grep -q '^UP:'; then
        ./dsctl.sh start > "results/$stamp-start-$t.log" 2>&1 || { say "START FAILED before $t"; exit 1; }
    fi
    log=$(ls -t logs/sglang-*.log | head -n 1)
    n0=$(wc -l < "$log")
    say "RUN target=$t server_log=$log"
    (cd lib && exec /opt/conda/bin/python -u bench_matrix.py --output "../results/$stamp-$t" \
        --short-levels "" --context-source rfc9293.txt --context-targets "$t" \
        --context-levels 1 --context-requests 1) > "results/$stamp-$t.log" 2>&1 &
    bench=$!
    hung=0
    while kill -0 "$bench" 2>/dev/null; do
        sleep 10
        last=$(tail -n "+$((n0 + 1))" "$log" | grep -E 'Prefill batch|Decode batch' | tail -n 1)
        newest=$(tail -n "+$((n0 + 1))" "$log" | grep -E '^\[20' | tail -n 1)
        [ -n "$last" ] || continue
        idle=$(( $(echo "$newest" | ts) - $(echo "$last" | ts) ))
        if [ "$idle" -ge 60 ]; then hung=1; break; fi
    done
    if [ "$hung" = 1 ]; then
        say "HANG target=$t idle=${idle}s last: ${last:0:200}"
        for i in 1 2 3; do mx-smi | grep -oE '[0-9]+%  ' | tr '\n' ' '; echo; sleep 2; done
        for i in 0 1 2 3 4 5 6 7; do
            p=$(pgrep -f "^sglang::scheduler_TP$i( .*)?\$" | head -n 1)
            say "SIGABRT TP$i pid=$p"
            [ -n "$p" ] && kill -ABRT "$p"
            sleep 3
        done
        wait "$bench"
        ./dsctl.sh stop || true
    else
        wait "$bench"
        say "DONE target=$t rc=$?"
    fi
    tail -n 3 "results/$stamp-$t.log"
done
say "ALL DONE"
