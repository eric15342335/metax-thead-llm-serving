#!/bin/bash
# Background load on the local vLLM endpoint plus a batch-1 decode probe that logs its rate.
# Usage: keepbusy.sh start|stop|status   (env: N streams, default 4; MODEL; PORT; PROBE_EVERY seconds)
set -u
DIR=/root/keepbusy
# MODEL is the unified OpenAI request model id shown by ./dsctl.sh status after model=, not a profile name.
MODEL=${MODEL:-deepseek-v4-flash-0731}
URL=http://127.0.0.1:${PORT:-8000}/v1/chat/completions
mkdir -p "$DIR"

load() {
    echo $$ > "$DIR/load.pid"
    body='{"model":"'$MODEL'","messages":[{"role":"user","content":"Explain TCP congestion control."}],"max_tokens":512}'
    for _ in $(seq "${N:-4}"); do
        while :; do curl -s --max-time 600 "$URL" -H 'Content-Type: application/json' -d "$body" >/dev/null || sleep 5; done &
    done
    wait
}

# One streamed request with exactly 256 tokens; decode rate excludes time to first byte.
probe() {
    echo $$ > "$DIR/probe.pid"
    body='{"model":"'$MODEL'","messages":[{"role":"user","content":"Count upward from 1."}],"max_tokens":256,"min_tokens":256,"ignore_eos":true,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"reasoning_effort":"low"}}'
    while :; do
        t=$(date +%FT%T)
        read -r first total < <(curl -s -N --max-time 300 -o "$DIR/probe.sse" -w '%{time_starttransfer} %{time_total}\n' \
            "$URL" -H 'Content-Type: application/json' -d "$body")
        n=$(grep -o '"completion_tokens":[0-9]*' "$DIR/probe.sse" | tail -1 | cut -d: -f2)
        state=off; kill -0 "$(cat "$DIR/load.pid" 2>/dev/null)" 2>/dev/null && state="on N=$(cat "$DIR/load.n")"
        awk -v t="$t" -v f="${first:-0}" -v e="${total:-0}" -v n="${n:-0}" -v s="$state" 'BEGIN {
            r = (n > 1 && e > f) ? (n - 1) / (e - f) : 0
            printf "%s load=%s tokens=%d ttfb_s=%.3f decode_tok_s=%.2f tpot_ms=%.2f\n", t, s, n, f, r, r ? 1000 / r : 0 }'
        sleep "${PROBE_EVERY:-30}"
    done >> "$DIR/decode1.log"
}

case ${1:-status} in
    start-load) echo "${N:-4}" > "$DIR/load.n"; setsid nohup "$0" _load > "$DIR/load.log" 2>&1 & ;;
    start-probe) setsid nohup "$0" _probe > "$DIR/probe.log" 2>&1 & ;;
    start) "$0" start-probe; "$0" start-load ;;
    _load) load ;;
    _probe) probe ;;
    stop-load) kill -- -"$(cat "$DIR/load.pid")" ;;
    stop) for p in load probe; do kill -- -"$(cat "$DIR/$p.pid")" 2>/dev/null; done ;;
    status) for p in load probe; do kill -0 "$(cat "$DIR/$p.pid" 2>/dev/null)" 2>/dev/null && echo "$p running" || echo "$p stopped"; done
            tail -5 "$DIR/decode1.log" 2>/dev/null ;;
    *) echo "usage: $0 start|start-load|start-probe|stop|stop-load|status" >&2; exit 2 ;;
esac
