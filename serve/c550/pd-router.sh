#!/usr/bin/env bash
# Managed SGLang PD router. Usage: ./pd-router.sh start|stop|status
set -euo pipefail

BASE=${PD_ROUTER_BASE:-/root/deepseek-w8a8}
PIDFILE=$BASE/logs/pd-router.pid
LOGFILE=$BASE/logs/pd-router.log
PYTHON=${PD_ROUTER_PYTHON:-/opt/conda/bin/python}
ENGINE=${PD_ROUTER_ENGINE:-smg}
SMG_BIN=${SMG_BIN:-}
REASONING_PARSER=${PD_ROUTER_REASONING_PARSER:-}
TOOL_CALL_PARSER=${PD_ROUTER_TOOL_CALL_PARSER:-}

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
alive() {
    local s
    kill -0 "$1" 2>/dev/null || return 1
    s=$(ps -o stat= -p "$1" 2>/dev/null) || return 0
    s=${s//[[:space:]]/}
    [ -z "$s" ] || [ "${s:0:1}" != Z ]
}
router_pid() {
    local pid
    pid=$(cat "$PIDFILE" 2>/dev/null) || return 1
    [[ $pid =~ ^[0-9]+$ ]] && alive "$pid" && echo "$pid"
}

detect_ip() {
    ip -4 addr show eth0 2>/dev/null | awk '$1 == "inet" { sub(/\/.*/, "", $2); print $2; exit }' || true
}
POD_IP=${SGLANG_HOST_IP:-$(detect_ip)}
PREFILL_URL=${PREFILL_URL:-http://${POD_IP}:8002}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
DECODE_URLS=${DECODE_URLS:-}
ROUTER_PORT=${ROUTER_PORT:-8000}

resolve_smg() {
    local cand
    if [ -n "$SMG_BIN" ]; then
        [ -x "$SMG_BIN" ] || die "SMG_BIN is not executable: $SMG_BIN"
        printf '%s' "$SMG_BIN"
        return 0
    fi
    for cand in "$BASE/bin/smg" /root/deepseek-w8a8/bin/smg; do
        if [ -x "$cand" ]; then
            printf '%s' "$cand"
            return 0
        fi
    done
    cand=$(command -v smg 2>/dev/null || true)
    [ -n "$cand" ] && [ -x "$cand" ] || die "smg binary not found (set SMG_BIN or run stage-smg.sh, or set PD_ROUTER_ENGINE=sglang_router)"
    printf '%s' "$cand"
}

cmd_start() {
    local policy pid smg_bin urls=() decode_args=() common_args=() launch_cmd=() u
    read -r -a urls <<< "${DECODE_URLS//,/ }" || true
    [ "${#urls[@]}" -gt 0 ] || die 'DECODE_URLS is required (space- or comma-separated decode worker URLs)'
    [ -n "$POD_IP" ] || [ "$PREFILL_URL" != 'http://:8002' ] || die 'Cannot detect POD_IP on eth0; set SGLANG_HOST_IP or PREFILL_URL'
    for u in "${urls[@]}"; do decode_args+=(--decode "$u"); done
    if [ "${#urls[@]}" -ge 2 ]; then policy=power_of_two; else policy=round_robin; fi
    common_args=(
        --pd-disaggregation
        --host 0.0.0.0
        --port "$ROUTER_PORT"
        --prefill "$PREFILL_URL" "$BOOTSTRAP_PORT"
        "${decode_args[@]}"
        --prefill-policy round_robin
        --decode-policy "$policy"
        --health-check-interval-secs 15
        --health-check-timeout-secs 15
        --health-failure-threshold 10
        --cb-failure-threshold 20
        --request-timeout-secs 1800
    )
    case "$ENGINE" in
        smg)
            smg_bin=$(resolve_smg)
            launch_cmd=("$smg_bin" launch "${common_args[@]}" --backend sglang)
            [ -z "$REASONING_PARSER" ] || launch_cmd+=(--reasoning-parser "$REASONING_PARSER")
            [ -z "$TOOL_CALL_PARSER" ] || launch_cmd+=(--tool-call-parser "$TOOL_CALL_PARSER")
            ;;
        sglang_router)
            launch_cmd=("$PYTHON" -m sglang_router.launch_router "${common_args[@]}")
            ;;
        *)
            die "Unknown PD_ROUTER_ENGINE: $ENGINE (expected smg or sglang_router)"
            ;;
    esac
    if pid=$(router_pid); then log "pd-router already running (PID $pid)"; return 0; fi
    mkdir -p "$BASE/logs"
    rm -f "$PIDFILE"
    log "Starting pd-router engine=$ENGINE on :$ROUTER_PORT (prefill $PREFILL_URL:$BOOTSTRAP_PORT, decode ${urls[*]}, policy $policy)" >> "$LOGFILE"
    (cd "$BASE" && exec setsid nohup "${launch_cmd[@]}" >> "$LOGFILE" 2>&1 < /dev/null) &
    pid=$!
    echo "$pid" > "$PIDFILE"
    log "pd-router running (PID $pid, engine $ENGINE, port $ROUTER_PORT, decode-policy $policy; log $LOGFILE)"
}

cmd_stop() {
    local pid waited=0
    if pid=$(router_pid); then
        log "Stopping pd-router (PID $pid)"
        kill -TERM "$pid" 2>/dev/null || true
        while alive "$pid"; do
            [ "$waited" -lt 30 ] || die "Still running after 30s: PID $pid"
            sleep 1
            waited=$((waited + 1))
        done
        rm -f "$PIDFILE"
        log "pd-router stopped after ${waited}s"
    else
        rm -f "$PIDFILE"
        log 'pd-router not running'
    fi
}

cmd_status() {
    local pid
    if pid=$(router_pid); then
        log "pd-router running (PID $pid, port $ROUTER_PORT)"
    else
        log 'pd-router not running'
        return 1
    fi
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0
case ${1:-} in
    start) cmd_start ;;
    stop) cmd_stop ;;
    status) cmd_status ;;
    *) printf 'Usage: %s start|stop|status\n' "$0" >&2; exit 2 ;;
esac
