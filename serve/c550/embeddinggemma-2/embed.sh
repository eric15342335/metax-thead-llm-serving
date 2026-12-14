#!/usr/bin/env bash
# Serve EmbeddingGemma 2 with llama-server on the node's CPU, beside the GLM server. On the server:
#   bash /root/deepseek-w8a8/embeddinggemma-2/embed.sh start|stop|status
# start reuses a READY RAM copy of the GGUF, or runs setup.sh "$MODEL_STORE" (it skips what is
# done) and copies the GGUF into RAM as dsctl.sh stage does; then starts llama-server on
# 127.0.0.1:8001 (log logs/embeddinggemma-2-<time>.log), waits for /health and checks that one
# embedding has 768 dimensions. A healthy server is checked, not restarted. stop keeps the RAM copy.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# BASE, server.env, launch, running, alive, listening, api, cmd_stage and ready_stage.
# shellcheck source=../dsctl.sh
. "$here/../dsctl.sh"
MODEL=embeddinggemma-2
SRC=${MODEL_STORE:?Set MODEL_STORE in server.env}/embeddinggemma-2-GGUF
STAGE_SESSION=ram-$MODEL
RECURSIVE=''
PYTHON=/opt/conda/bin/python
PORT=8001
LLAMA=$here/llama.cpp/build/bin/llama-server

embed_start() {
    local dir cpus t out waited=0 dims
    if ! api /health > /dev/null 2>&1; then
        running "$MODEL" && die "llama-server runs but /health fails; see the newest logs/$MODEL-*.log, or embed.sh stop"
        if listening "$PORT"; then die "Port $PORT is used by another program"; fi
        if ! dir=$(ready_stage) || [ ! -x "$LLAMA" ]; then
            bash "$here/setup.sh" "$MODEL_STORE"
            cmd_stage
            dir=$(ready_stage) || die "No READY RAM copy of $SRC"
        fi
        # Threads: the container's CPU quota (cgroup cpu.max) less 20 for the GLM server and the
        # system, at most 48, where speed stopped growing in the 11 December 2026 sweep.
        cpus=$(awk '$1 != "max" { print int($1 / $2) }' /sys/fs/cgroup/cpu.max 2> /dev/null || true)
        t=$((${cpus:-$(nproc)} - 20))
        if [ "$t" -gt 48 ]; then t=48; elif [ "$t" -lt 4 ]; then t=4; fi
        out=$BASE/logs/$MODEL-$(date +%Y%m%d-%H%M%S).log
        log "Starting llama-server with $t threads from $dir (log $out)"
        launch "$MODEL" "$out" env OMP_NUM_THREADS="$t" "$LLAMA" -m "$dir/embeddinggemma-2-Q8_0.gguf" \
            --mmproj "$dir/mmproj-embeddinggemma-2-Q8_0.gguf" --image-max-tokens 280 --embeddings \
            --host 127.0.0.1 --port "$PORT" -a "$MODEL" -t "$t" -tb "$t" -np 1 -c 8192 -ub 8192 -b 8192 \
            --metrics
        until api /health > /dev/null 2>&1; do
            if ! running "$MODEL"; then
                tail -n 20 "$out" >&2
                die "llama-server exited during startup; log $out"
            fi
            [ "$waited" -lt 300 ] || die "Not healthy after 300 s; left running. Log $out"
            sleep 2
            waited=$((waited + 2))
        done
    fi
    dims=$(curl --noproxy '*' -fsS --max-time 60 "http://127.0.0.1:$PORT/v1/embeddings" \
        -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL\",\"input\":\"task: search result | query: Which planet is known as the Red Planet?\"}" |
        "$PYTHON" -c 'import json, sys; print(len(json.load(sys.stdin)["data"][0]["embedding"]))') || dims=none
    [ "$dims" = 768 ] || die "One embedding has $dims dimensions, not 768"
    log "READY: http://127.0.0.1:$PORT/v1/embeddings  model=$MODEL  768 dimensions"
}

embed_stop() {
    local pid
    if pid=$(cat "$BASE/logs/$MODEL.pid" 2> /dev/null) && alive "$pid"; then
        kill -TERM "$pid"
        log "Stopped llama-server PID $pid; the RAM copy stays for the next start"
    else
        log "llama-server is not running"
    fi
}

embed_status() {
    local dir
    if api /health > /dev/null 2>&1; then
        echo "embedding UP: http://127.0.0.1:$PORT/v1  model=$MODEL"
    else
        echo "embedding DOWN. Next: bash $here/embed.sh start"
    fi
    if dir=$(ready_stage); then echo "GGUF RAM copy READY: $dir"; else echo "no READY RAM copy of $SRC"; fi
}

mkdir -p "$BASE/logs"
case ${1:-} in
    start | stop | status) "embed_$1" ;;
    *)
        sed -n '2,7s/^# \{0,1\}//p' "$0"
        exit 2
        ;;
esac
