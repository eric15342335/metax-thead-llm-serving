#!/usr/bin/env bash
# One-off isolation of the GLM graph-mode warmup crash. Runs vllm serve directly with the profile's
# arguments plus one variation per case, stops it, and records READY/CRASH plus a 1234*5678 check.
# Usage: bash glm-graph-matrix.sh CASE...   (cases below). Writes only under bench/graph-<time>/.
set -uo pipefail
. /root/glm53-runtime/activate
MODEL=$(ls -d /root/deepseek-w8a8/model-ram-glm-5.3-flash-w8a8-* | head -n 1)
out=/root/deepseek-w8a8/bench/graph-$(date +%Y%m%d-%H%M%S); mkdir -p "$out"
base=(vllm serve "$MODEL" --served-model-name glm-5.3-flash-w8a8 --tensor-parallel-size 8
    --distributed-executor-backend mp --gpu-memory-utilization 0.85 --max-num-seqs 1
    --max-num-batched-tokens 4096 --host 127.0.0.1 --port 8000 --max-model-len 4096
    --quantization compressed-tensors --dtype bfloat16
    --model-loader-extra-config '{"enable_weights_track": true}' --reasoning-parser glm47)
macaenv=(MACA_DIRECT_DISPATCH=1 MACA_GRAPH_LAUNCH_MODE=5)

case_args() {
    case $1 in
        graph-nocompile) echo '--no-enforce-eager --compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' ;;
        compile-nograph) echo '--no-enforce-eager --compilation-config {"cudagraph_mode":"NONE"}' ;;
        fdo-noenv|fdo-dispatch|fdo-launchmode) echo '--no-enforce-eager --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}' ;;
        eager|eager-noenv) echo '--enforce-eager' ;;
        default-noenv)   echo '--no-enforce-eager' ;;
        fdo-blocking)    echo '--no-enforce-eager --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}' ;;
        piecewise)       echo '--no-enforce-eager --compilation-config {"cudagraph_mode":"PIECEWISE"}' ;;
        # A fixed KV budget skips vLLM's profiling graph capture (determine_available_memory).
        fdo-kvbytes)     echo '--no-enforce-eager --kv-cache-memory-bytes 11811160064 --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}' ;;
        default-kvbytes) echo '--no-enforce-eager --kv-cache-memory-bytes 11811160064' ;;
        *) echo "unknown case $1" >&2; return 1 ;;
    esac
}
case_env() {
    case $1 in
        fdo-noenv|eager-noenv|default-noenv) echo "" ;;
        fdo-dispatch) echo "MACA_DIRECT_DISPATCH=1" ;;
        fdo-launchmode) echo "MACA_GRAPH_LAUNCH_MODE=5" ;;
        fdo-blocking) echo "${macaenv[*]} CUDA_LAUNCH_BLOCKING=1 MACA_LAUNCH_BLOCKING=1" ;;
        *) echo "${macaenv[*]}" ;;
    esac
}
gpus_free() { # every GPU below 2 GiB used
    ! mx-smi --show-memory | awk '/vis_vram used/ {if ($4 > 2097152) bad=1} END {exit !bad}'
}

for c in "$@"; do
    args=$(case_args "$c") || continue
    log=$out/$c.log
    # shellcheck disable=SC2046,SC2086  # case env and args are split into words on purpose
    setsid env $(case_env "$c") "${base[@]}" $args > "$log" 2>&1 &
    pid=$!
    start=$(date +%s); result=TIMEOUT
    while (( $(date +%s) - start < 900 )); do
        if grep -q "Application startup complete" "$log"; then result=READY; break; fi
        if grep -qE "illegal memory access|initialization failed" "$log" || ! kill -0 "$pid" 2>/dev/null; then
            result=CRASH; break
        fi
        sleep 5
    done
    secs=$(( $(date +%s) - start )); answer=-
    if [ "$result" = READY ]; then
        answer=$(curl -sS --noproxy '*' -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions \
            -d '{"model":"glm-5.3-flash-w8a8","temperature":0,"max_tokens":512,"chat_template_kwargs":{"reasoning_effort":"low"},"messages":[{"role":"user","content":"Compute 1234 * 5678. Reply with only the integer."}]}' |
            python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' 2>&1 | tr -d '\n')
        # Decode speed: 64 and 256 forced tokens; the difference cancels prefill and request overhead.
        for n in 64 256; do
            curl -sS --noproxy '*' -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions \
                -d '{"model":"glm-5.3-flash-w8a8","temperature":0,"max_tokens":'$n',"min_tokens":'$n',"ignore_eos":true,"chat_template_kwargs":{"reasoning_effort":"low"},"messages":[{"role":"user","content":"Explain TCP slow start."}]}' \
                -o /dev/null -w '%{time_total}\n'
        done > "$out/$c.speed"
        answer="$answer ms_per_token=$(python3 -c 'import sys; a, b = map(float, open(sys.argv[1]).read().split()); print(round((b - a) / 192 * 1000, 1))' "$out/$c.speed")"
    fi
    kill -TERM -- -"$pid" 2>/dev/null
    for _ in $(seq 24); do kill -0 "$pid" 2>/dev/null || break; sleep 5; done
    kill -KILL -- -"$pid" 2>/dev/null
    for _ in $(seq 60); do gpus_free && break; sleep 5; done
    echo "$c $result ${secs}s answer=$answer gpus_free=$(gpus_free && echo yes || echo NO)" | tee -a "$out/summary.txt"
done
echo "$out"
