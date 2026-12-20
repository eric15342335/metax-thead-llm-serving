#!/usr/bin/env bash
# RAM-first control for the pinned eight-PPU GLM image. No installs or cleanup.
# API_PORT=8000 RAM_DIR=/root/... bash glmctl.sh start|stage|status|test
set -euo pipefail
BASE=/root/glm-ppu-validation
# server.env (copied here by bootstrap.sh) sets MODEL_STORE and FORBIDDEN; exported for the launcher.
SERVER_ENV=${SERVER_ENV:-$BASE/server.env}
# shellcheck source=/dev/null
if [ -r "$SERVER_ENV" ]; then set -a && . "$SERVER_ENV" && set +a; fi
SOURCE=${SOURCE:-${MODEL_STORE:?Set MODEL_STORE in server.env}/glm-5.3-flash-w8a8-int8}
API_PORT=${API_PORT:-8000}
TP_SIZE=${TP_SIZE:-8}
# Unified OpenAI request model id, shared with the C550 GLM-5.3-Flash profiles.
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm-5.3-flash}
MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-}
ENABLE_METRICS=${ENABLE_METRICS:-0}
SERVER_ARGS=${SERVER_ARGS:-}
LIB=$BASE/pccl-root-ipc
ORIGINAL=/usr/local/pccl/lib/libpccl.so.2.2.1
log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
api() { curl --noproxy '*' -fsS --max-time 15 "http://127.0.0.1:$API_PORT$1"; }
# The isolated variant: the installed PCCL with /dev/shm replaced by the equal-length /root/pc.
variant() { LC_ALL=C sed 's|/dev/shm|/root/pc|g' "$ORIGINAL"; }

# Match the keeper's exact source and script, not merely a stale READY file.
find_ram() {
    local pid i dir source args=()
    for pid in $(pgrep -f 'ram_stage[.]py' || true); do
        [ -r "/proc/$pid/cmdline" ] || continue
        mapfile -d '' -t args < "/proc/$pid/cmdline"
        dir='' source=''
        for i in "${!args[@]}"; do
            if [ "${args[i]}" = "$BASE/ram_stage.py" ]; then dir=${args[i+1]:-}; fi
            if [ "${args[i]}" = --source ]; then source=${args[i+1]:-}; fi
        done
        if [ "$source" = "$SOURCE" ] && [ -n "$dir" ]; then printf '%s\n' "$dir"; return 0; fi
    done
    return 1
}

prepare_pccl() {
    [ -f "$ORIGINAL" ] || die "PCCL 2.2.1 is not installed at $ORIGINAL; this is not the tested image"
    grep -q /dev/shm "$ORIGINAL" || die 'Installed PCCL has no /dev/shm path to redirect'
    mkdir -p "$LIB" /root/pc
    if [ ! -e "$LIB/libpccl.so.2" ]; then
        (set -C; variant > "$LIB/libpccl.so.2")
    fi
    variant | cmp -s - "$LIB/libpccl.so.2" || die 'Isolated PCCL is not the installed one with the path replaced; preserve and inspect it'
    if [ ! -e "$LIB/libpccl.so" ]; then ln -s libpccl.so.2 "$LIB/libpccl.so"; fi
    [ "$(readlink "$LIB/libpccl.so")" = libpccl.so.2 ] || die 'Unexpected PCCL alias'
}

cmd_stage() {
    local ram stamp pid began=$SECONDS
    ram=${RAM_DIR:-$(find_ram || true)}
    if [ -z "$ram" ]; then ram=$BASE/model-ram-glm-$(date +%Y%m%d-%H%M%S); fi
    [[ $ram == "$BASE"/model-ram-* ]] || die 'RAM_DIR must be a model-ram-* folder under the GLM base'
    if [ ! -e "$ram" ]; then
        stamp=$(date +%Y%m%d-%H%M%S)
        nohup python3 -B -u "$BASE/ram_stage.py" "$ram" --source "$SOURCE" \
            > "$BASE/logs/ram-stage-$stamp.log" 2>&1 < /dev/null 9>&- &
        log "Staging RAM: PID $!, $ram"
        sleep 2
    fi
    until [ -r "$ram/RAM_STAGE_READY.json" ]; do
        [ "$(find_ram || true)" = "$ram" ] || die 'RAM keeper stopped before READY; partial files preserved'
        [ $((SECONDS-began)) -lt 3600 ] || die 'RAM stage exceeded one hour; inspect logs'
        sleep 30
    done
    python3 -B "$BASE/launch_from_ram.py" "$ram" --source "$SOURCE" --check-keeper \
        > "$BASE/logs/ram-check-$(date +%Y%m%d-%H%M%S).log" 2>&1 || die 'RAM keeper check failed; inspect logs'
    RAM_DIR=$ram
    pid=$(jq -r '.pid // empty' "$ram/RAM_STAGE_READY.json")
    [ -n "$pid" ] || die "no pid in $ram/RAM_STAGE_READY.json"
    log "RAM READY: keeper $pid, $ram"
}

sglang_pids() { pgrep -f '^[^ ]*/python[0-9.]* -m sglang.launch_server '; }

cmd_start() {
    local pid cmd arg args=() began=$SECONDS
    cmd_stage
    if api /health >/dev/null 2>&1; then
        for pid in $(sglang_pids || true); do
            if tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fxq "$RAM_DIR"; then
                log "Server already healthy on $API_PORT; keeping PID $pid"
                return 0
            fi
        done
        die 'Port is healthy but is not the expected RAM model; leave it alone'
    fi
    if sglang_pids >/dev/null; then
        die 'An existing SGLang process is not healthy here; inspect it before retrying'
    fi
    prepare_pccl
    args=(python3 -B "$BASE/launch_from_ram.py" "$RAM_DIR" --port "$API_PORT" --source "$SOURCE" --tp-size "$TP_SIZE" --served-model-name "$SERVED_MODEL_NAME")
    if [ -n "$MEM_FRACTION_STATIC" ]; then args+=(--mem-fraction-static "$MEM_FRACTION_STATIC"); fi
    if [ "$ENABLE_METRICS" = 1 ]; then args+=(--enable-metrics); fi
    for arg in $SERVER_ARGS; do args+=("--server-arg=$arg"); done
    printf -v cmd '%q ' "${args[@]}"
    CURRENT_LOG=$BASE/logs/inference-$(date +%Y%m%d-%H%M%S).log
    nohup bash -c 'source /usr/local/PPU_SDK/envsetup.sh cuda; export LD_LIBRARY_PATH="$1:$LD_LIBRARY_PATH"; exec "${@:2}"' \
        _ "$LIB" "${args[@]}" > "$CURRENT_LOG" 2>&1 < /dev/null 9>&- &
    pid=$!
    log "Starting PID $pid: $cmd; log $CURRENT_LOG"
    until api /health >/dev/null 2>&1; do
        kill -0 "$pid" 2>/dev/null || { tail -n 20 "$CURRENT_LOG"; die 'Launch exited'; }
        [ $((SECONDS-began)) -lt 3600 ] || die 'Startup exceeded one hour; processes preserved for inspection'
        sleep 30
    done
    log "READY http://127.0.0.1:$API_PORT/v1 model=$SERVED_MODEL_NAME"
    cmd_test
}

cmd_test() {
    python3 -B /opt/glm-flash/service/http_smoke.py --url "http://127.0.0.1:$API_PORT" \
        --model "$SERVED_MODEL_NAME" --output "$BASE/logs/smoke-$(date +%Y%m%d-%H%M%S).json"
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0
[[ $API_PORT =~ ^[0-9]+$ ]] && [ "$API_PORT" -ge 1 ] && [ "$API_PORT" -le 65535 ] || die 'Invalid API_PORT'
mkdir -p "$BASE/logs"
exec 9>"$BASE/controller.lock"
flock -n 9 || die 'Another controller is active'
case ${1:-start} in
    start) cmd_start ;;
    stage) cmd_stage ;;
    test) cmd_test ;;
    status) find_ram || true; api /health && echo 'healthy'; api /v1/models; echo ;;
    *) die 'Usage: API_PORT=8000 RAM_DIR=/root/... bash glmctl.sh start|stage|status|test' ;;
esac
