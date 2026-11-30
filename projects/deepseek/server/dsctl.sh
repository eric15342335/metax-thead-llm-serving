#!/usr/bin/env bash
# RAM-first vLLM control for 8x MetaX C550, one profile per model in models/NAME.env.
# Usage: [MODEL=name] ./dsctl.sh status|download|stage|start|stop|test|logs   (walkthrough: README.md)
set -euo pipefail

BASE=/root/deepseek-w8a8
STAGER=$BASE/scripts/ram_stage.py
# Official ModelScope CLI (github.com/modelscope/modelscope_hub), installed on first download.
MS_HUB_VERSION=0.5.1
MS_HUB=$BASE/tools/modelscope-hub-$MS_HUB_VERSION
# server.env (copied here by bootstrap.sh) sets MODEL_STORE, the checkpoint folder the profiles
# use, and FORBIDDEN, a folder never to read or write.
SERVER_ENV=${SERVER_ENV:-$BASE/server.env}
# shellcheck source=/dev/null
if [ -r "$SERVER_ENV" ]; then . "$SERVER_ENV"; fi
FORBIDDEN=${FORBIDDEN:-}
MODEL=${MODEL:-deepseek-v4-flash-w8a8}

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
api() { curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$PORT$1"; }
alive() {
    local s
    s=$(ps -o stat= -p "$1" 2>/dev/null) || return 1
    s=${s//[[:space:]]/}
    [ -n "$s" ] && [ "${s:0:1}" != Z ]
}
# Run a command in $BASE, detached (setsid nohup, so no tmux is needed), appending its output to
# LOG; logs/NAME.pid lets `running NAME` find it again. Usage: launch NAME LOG COMMAND...
launch() {
    local name=$1 out=$2
    shift 2
    (cd "$BASE" && exec setsid nohup "$@" >> "$out" 2>&1 < /dev/null) &
    echo $! > "$BASE/logs/$name.pid"
}
running() {
    local pid
    pid=$(cat "$BASE/logs/$1.pid" 2>/dev/null) && alive "$pid"
}
# True when a TCP socket on PORT is in LISTEN state (0A); read from /proc, as not every image has ss.
listening() {
    cat /proc/net/tcp /proc/net/tcp6 2>/dev/null |
        awk -v p=":$(printf '%04X' "$1")" 'substr($2, length($2) - 4) == p && $4 == "0A" { f = 1 } END { exit !f }'
}

# Read models/$MODEL.env (SRC, REPO, REVISION, INCLUDE, RUNTIME, VLLM_ENV, VLLM_ARGS, TEST_KWARGS), then
# fill in defaults. INCLUDE lists ms-hub --include globs; empty downloads the whole repository.
# RUNTIME is a venv prefix from scripts/install-glm-runtime.sh; empty means /opt/conda's vLLM.
# A profile sets its own default as VAR=${VAR:-value}, so VAR=... on the command line still wins.
load_profile() {
    local profile=$BASE/models/$MODEL.env
    [[ $MODEL =~ ^[A-Za-z0-9._-]+$ ]] || die "MODEL may only contain letters, digits, ., - and _"
    [ -r "$profile" ] || die "No profile $profile. Profiles: $(ls "$BASE/models" 2>/dev/null | tr '\n' ' ')"
    REPO=''
    SRC=''
    RUNTIME=''
    TEST_KWARGS=''
    INCLUDE=()
    VLLM_ENV=()
    VLLM_ARGS=()
    # shellcheck source=/dev/null
    . "$profile"
    SRC=${SRC%/}
    [[ $SRC =~ ^/[A-Za-z0-9._/+=@-]+$ ]] || die "SRC in $profile must be an absolute path without spaces"
    [ -z "$FORBIDDEN" ] || case $SRC/ in "$FORBIDDEN"/*) die "$FORBIDDEN is staff-maintained; never use it" ;; esac
    : "${MAX_MODEL_LEN:=}" "${MAX_NUM_SEQS:=4}" "${MAX_BATCHED_TOKENS:=4096}"
    : "${GPU_MEM_UTIL:=0.85}" "${PORT:=8000}" "${EXTRA_ARGS:=}" "${START_TIMEOUT:=1200}"
    : "${REVISION:=}" "${DOWNLOAD_ROUNDS:=20}"
    SESSION=vllm-$MODEL
    STAGE_SESSION=ram-$MODEL
    DOWNLOAD_SESSION=download-$MODEL
}

# "DIR SOURCE" from the NUL-separated command line of a RAM keeper on stdin.
stage_args() {
    tr '\0' '\n' | awk '
        d == 1 { dir = $0; d = 2; next }
        !d && /\/ram_stage[0-9a-z_]*\.py$/ { d = 1; next }
        s { src = $0; s = 0; next }
        $0 == "--source" { s = 1 }
        END { if (dir != "") print dir, src }'
}

# "PID DIR SOURCE" for each live RAM keeper (the python process holding a model in RAM).
keepers() {
    local pid args
    for pid in $(pgrep -f '^[^ ]*python[0-9.]* -u [^ ]*/ram_stage[0-9a-z_]*\.py ' || true); do
        alive "$pid" || continue
        args=$(stage_args 2>/dev/null < "/proc/$pid/cmdline") || continue
        if [ -n "$args" ]; then echo "$pid $args"; fi
    done
}

# True when keeper PID finished copying DIR.
stage_ok() {
    local pid=$1 ready=$2/RAM_STAGE_READY.json
    [ -r "$ready" ] && grep -q "\"pid\": $pid," "$ready"
}

# Directory of a READY RAM copy of this profile's SRC.
ready_stage() {
    local pid dir src
    while read -r pid dir src; do
        if [ "$src" = "$SRC" ] && stage_ok "$pid" "$dir"; then echo "$dir"; return 0; fi
    done < <(keepers)
    return 1
}

served_model() { api /v1/models 2>/dev/null | grep -oE '"id":"[^"]*"' | head -n 1 | cut -d'"' -f4 || true; }

# Live vLLM processes: API servers (comm "vllm") plus engine/worker processes.
vllm_pids() {
    local pid
    for pid in $(pgrep -x vllm || true) $(pgrep -f '^VLLM::' || true); do
        if alive "$pid"; then echo "$pid"; fi
    done
}

cmd_status() {
    local pid dir src state f
    echo "== Profiles in $BASE/models (choose with MODEL=name; now $MODEL)"
    ls "$BASE/models" | sed -n 's/\.env$//p' | tr '\n' ' '
    echo
    echo "== RAM copies (models held in RAM)"
    [ -n "$(keepers)" ] || echo "none. Next: ./dsctl.sh stage   (about 10 min)"
    while read -r pid dir src; do
        if stage_ok "$pid" "$dir"; then
            state=READY
        else
            state="copying: $(grep -c '^STAGED ' "$(readlink "/proc/$pid/fd/1")" || true) files done"
        fi
        echo "keeper PID $pid  $state  $dir  from $src"
    done < <(keepers)
    echo "== vLLM server (port $PORT)"
    if api /health >/dev/null 2>&1; then
        echo "UP: http://127.0.0.1:$PORT/v1  model=$(served_model)  $(api /v1/models | grep -oE '"max_model_len":[0-9]+' || true)"
        api /metrics | grep -E '^vllm:num_requests_(running|waiting)' || true
    elif [ -n "$(vllm_pids)" ]; then
        echo "STARTING or UNHEALTHY: vLLM processes exist but /health fails. Next: ./dsctl.sh logs"
    else
        echo "DOWN. Next: ./dsctl.sh start"
    fi
    echo "== Download of $MODEL"
    if running "$DOWNLOAD_SESSION"; then echo "running, PID $(cat "$BASE/logs/$DOWNLOAD_SESSION.pid")"; fi
    f=$(ls -t "$BASE/logs/download-$MODEL-"*.log 2>/dev/null | head -n 1 || true)
    if [ -n "$f" ]; then tail -n 2 "$f" | tr '\r' '\n' | tail -n 2; else echo "no download log"; fi
    echo "== GPU memory used/total per card"
    mx-smi | grep -oE '[0-9]+/[0-9]+ MiB' | tr '\n' ' '
    echo
    echo "== Container RAM"
    awk -v u="$(cat /sys/fs/cgroup/memory.current)" -v l="$(cat /sys/fs/cgroup/memory.max)" \
        'BEGIN { printf "%.0f GiB used of %.0f GiB limit\n", u / 2^30, l / 2^30 }'
}

cmd_download() {
    local stamp dlog proxy=()
    [ -n "$REPO" ] || die "No REPO in $BASE/models/$MODEL.env"
    [ -n "$REVISION" ] || die "No REVISION in $BASE/models/$MODEL.env: use the commit id (a branch can move mid-download)"
    if [ -e "$SRC/.download/complete.json" ]; then
        log "Already complete: $(cat "$SRC/.download/complete.json")"
        return 0
    fi
    # ms-hub replaces a file that fails its SHA-256, so only resume folders that dsctl started.
    if [ -n "$(ls -A "$SRC" 2>/dev/null)" ] && [ ! -d "$SRC/.download" ]; then
        die "$SRC already has files that dsctl did not download; refusing to let ms-hub replace them"
    fi
    case $SRC/ in /root/*) log "WARNING: files under /root count toward the saved image size" ;; esac
    if running "$DOWNLOAD_SESSION"; then
        die "Download already running. Watch: ./dsctl.sh status, or tail -f the newest logs/download-$MODEL-*.log"
    fi
    # DOWNLOAD_PROXY from server.env, while its port is listening.
    if [ -n "${DOWNLOAD_PROXY:-}" ] && listening "${DOWNLOAD_PROXY##*:}"; then
        proxy=(http_proxy="$DOWNLOAD_PROXY" https_proxy="$DOWNLOAD_PROXY")
    fi
    stamp=$(date +%Y%m%d-%H%M%S)
    dlog=$BASE/logs/download-$MODEL-$stamp.log
    launch "$DOWNLOAD_SESSION" "$dlog" env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY \
        -u HTTPS_PROXY -u ALL_PROXY "${proxy[@]}" MODEL="$MODEL" REVISION="$REVISION" \
        DOWNLOAD_ROUNDS="$DOWNLOAD_ROUNDS" bash "$BASE/dsctl.sh" fetch
    log "Downloading $REPO at $REVISION into $SRC in the background (about 17 h per 300 GB)"
    log "Watch: tail -f $dlog   After any stop, run ./dsctl.sh download again; it resumes"
}

# Runs in the background, started by cmd_download: ms-hub resumes partial files and checks every SHA-256;
# a failed run is repeated up to DOWNLOAD_ROUNDS times, waiting a minute longer each time.
cmd_fetch() {
    local round rc pattern include=() listed=''
    for pattern in "${INCLUDE[@]}"; do
        include+=(--include "$pattern")
        listed+="${listed:+, }\"$pattern\""
    done
    mkdir -p "$SRC/.download"
    # Compare versions: an import alone also succeeds on an image's own copy (0.4.6 on the PPU images).
    if [ "$(PYTHONPATH=$MS_HUB python -c 'import importlib.metadata as m; print(m.version("modelscope-hub"))' \
        2>/dev/null)" != "$MS_HUB_VERSION" ]; then
        log "Installing modelscope-hub $MS_HUB_VERSION into $MS_HUB"
        # PyPI itself: the PPU images' pip.conf names T-Head's internal index, unreachable from here.
        python -m pip install --no-cache-dir --upgrade --index-url https://pypi.org/simple \
            --target "$MS_HUB" "modelscope-hub==$MS_HUB_VERSION" || die "pip could not install modelscope-hub $MS_HUB_VERSION"
    fi
    for round in $(seq 1 "$DOWNLOAD_ROUNDS"); do
        log "Round $round of $DOWNLOAD_ROUNDS: modelscope-hub $MS_HUB_VERSION, $REPO at $REVISION${listed:+, only $listed}"
        rc=0
        PYTHONPATH=$MS_HUB python -u -m modelscope_hub.cli.main download "$REPO" \
            --revision "$REVISION" --local-dir "$SRC" --max-workers 4 "${include[@]}" || rc=$?
        if [ "$rc" -eq 0 ]; then
            printf '{"repo": "%s", "revision": "%s", "include": [%s], "tool": "modelscope-hub %s", "finished": "%s"}\n' \
                "$REPO" "$REVISION" "$listed" "$MS_HUB_VERSION" "$(date -Is)" > "$SRC/.download/complete.json"
            log "Download complete; every file passed its SHA-256 check"
            return 0
        fi
        [ "$rc" -ne 130 ] || die "Download interrupted; partial files kept"
        log "ms-hub exited with $rc; partial files kept; next round in $((round * 60)) s"
        sleep $((round * 60))
    done
    die "Still incomplete after $DOWNLOAD_ROUNDS rounds; partial files kept. Next: ./dsctl.sh download"
}

cmd_stage() {
    local pid='' dir='' stamp slog total sub
    if dir=$(ready_stage); then log "RAM copy READY, reusing $dir"; return 0; fi
    read -r pid dir < <(keepers | awk -v s="$SRC" '$3 == s { print $1, $2; exit }') || true
    if [ -n "$pid" ]; then
        log "RAM copy already in progress: keeper PID $pid -> $dir"
    else
        [ -r "$STAGER" ] || die "Missing $STAGER; run bootstrap.sh from the PC"
        [ -d "$SRC" ] || die "Model folder missing: $SRC. Next: ./dsctl.sh download"
        if [ -e "$SRC/.download" ] && [ ! -e "$SRC/.download/complete.json" ]; then
            die "Download into $SRC is not complete. Next: ./dsctl.sh download (it resumes)"
        fi
        compgen -G "$SRC/*.safetensors" >/dev/null || die "No *.safetensors files in $SRC"
        sub=$(find "$SRC" -mindepth 1 -maxdepth 1 -type d ! -name .download -printf '%f ')
        [ -z "$sub" ] || log "WARNING: subfolders are not copied into RAM: $sub"
        stamp=$(date +%Y%m%d-%H%M%S)
        dir=$BASE/model-ram-$MODEL-$stamp
        slog=$BASE/logs/ram-stage-$MODEL-$stamp.log
        log "Copying $SRC into RAM at $dir (about 10 min per 300 GB; log $slog)"
        launch "$STAGE_SESSION" "$slog" nice -n 10 python -u "$STAGER" "$dir" --source "$SRC"
        sleep 3
        read -r pid _ < <(keepers | grep -F " $dir ") || die "RAM keeper did not start; see $slog"
    fi
    slog=$(readlink "/proc/$pid/fd/1")
    total=$(find "$SRC" -maxdepth 1 -type f | wc -l)
    until stage_ok "$pid" "$dir"; do
        if ! alive "$pid"; then
            tail -n 20 "$slog" >&2
            die "RAM copy stopped before READY; partial stage left in $dir, log $slog"
        fi
        log "RAM copy: $(grep -c '^STAGED ' "$slog" || true)/$total files done"
        sleep 30
    done
    log "RAM stage READY: $dir (keeper PID $pid)"
}

cmd_start() {
    local dir vlog served args run waited=0
    [ -r "$BASE/control.json" ] || die "Missing $BASE/control.json; run bootstrap.sh from the PC"
    grep -q '"allow_inference": *true' "$BASE/control.json" ||
        die "Inference disabled: set allow_inference to true in $BASE/control.json"
    if api /health >/dev/null 2>&1; then
        served=$(served_model)
        [ "$served" = "$MODEL" ] || die "Port $PORT already serves $served. Stop it first: ./dsctl.sh stop"
        log "Server already running"
        cmd_status
        return 0
    fi
    [ -z "$(vllm_pids)" ] || die "vLLM processes exist but are not healthy. Run ./dsctl.sh stop first"
    if listening "$PORT"; then die "Port $PORT is used by another program"; fi
    if [ -n "$RUNTIME" ] && [ ! -r "$RUNTIME/VALIDATED.json" ]; then
        die "Runtime $RUNTIME is not installed and validated. Next: bash $BASE/scripts/install-glm-runtime.sh"
    fi
    case $MAX_NUM_SEQS in
        1 | 2 | 4) ;;
        *) [ $((MAX_NUM_SEQS % 8)) -eq 0 ] || die "MAX_NUM_SEQS must be 1, 2, 4 or a multiple of 8" ;;
    esac
    cmd_stage
    dir=$(ready_stage) || die "No READY RAM stage"
    vlog=$BASE/logs/vllm-$(date +%Y%m%d-%H%M%S).log
    mkdir -p /root/.cache/{tmp,huggingface,torchinductor,triton,cuda,tilelang}
    args=(vllm serve "$dir" --served-model-name "$MODEL" --tensor-parallel-size 8
        --distributed-executor-backend mp --gpu-memory-utilization "$GPU_MEM_UTIL"
        --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
        --host 127.0.0.1 --port "$PORT")
    if [ -n "$MAX_MODEL_LEN" ]; then args+=(--max-model-len "$MAX_MODEL_LEN"); fi
    # Profile flags come after these and EXTRA_ARGS last; vLLM keeps the last value of a flag.
    # shellcheck disable=SC2206  # EXTRA_ARGS is split into separate flags on purpose
    args+=("${VLLM_ARGS[@]}" $EXTRA_ARGS)
    run=(env NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
        TMPDIR=/root/.cache/tmp HF_HOME=/root/.cache/huggingface XDG_CACHE_HOME=/root/.cache
        TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor TRITON_CACHE_DIR=/root/.cache/triton
        CUDA_CACHE_PATH=/root/.cache/cuda TILELANG_CACHE_DIR=/root/.cache/tilelang
        "${VLLM_ENV[@]}" "${args[@]}")
    # The runtime's activate script sets the MACA paths and puts its venv's vllm first on PATH.
    if [ -n "$RUNTIME" ]; then run=(bash -c '. "$0/activate" && exec "$@"' "$RUNTIME" "${run[@]}"); fi
    echo "# $(date -Is) $(printf '%q ' "${run[@]}")" > "$vlog"
    log "Starting vLLM for $MODEL from RAM stage $dir (about 2 min; log $vlog)"
    launch "$SESSION" "$vlog" "${run[@]}"
    until api /health >/dev/null 2>&1; do
        if ! running "$SESSION"; then
            tail -n 30 "$vlog" >&2
            die "vLLM exited during startup; full log $vlog"
        fi
        [ "$waited" -lt "$START_TIMEOUT" ] ||
            die "Not healthy after ${START_TIMEOUT}s; left running. Inspect: ./dsctl.sh logs"
        if [ $((waited % 30)) -eq 0 ]; then
            log "Waiting for vLLM (${waited}s) $(grep -oE 'Loading weights took [0-9.]+ seconds|Capturing CUDA graphs' "$vlog" | tail -n 1 || true)"
        fi
        sleep 5
        waited=$((waited + 5))
    done
    log "READY after ${waited}s: http://127.0.0.1:$PORT/v1  model=$MODEL  max_model_len=${MAX_MODEL_LEN:-model default}  max_num_seqs=$MAX_NUM_SEQS"
    log "Next: ./dsctl.sh test"
}

cmd_stop() {
    local pids waited=0
    pids=$(for p in $(pgrep -x vllm || true); do if alive "$p"; then echo "$p"; fi; done)
    [ -n "$pids" ] || pids=$(vllm_pids)
    if [ -z "$pids" ]; then log "No vLLM server running"; return 0; fi
    log "Stopping vLLM PIDs $(echo $pids) (graceful, up to 2 min)"
    # shellcheck disable=SC2086  # one PID per word
    kill -TERM $pids
    while [ -n "$(vllm_pids)" ]; do
        [ "$waited" -lt 120 ] ||
            die "Still running after 120s: $(vllm_pids | tr '\n' ' '). Force with: kill -9 <those PIDs>"
        sleep 2
        waited=$((waited + 2))
    done
    log "vLLM stopped after ${waited}s; GPUs free. RAM stage kept for the next fast start."
}

cmd_test() {
    local reply served
    api /health >/dev/null 2>&1 || die "Server is not running. Next: ./dsctl.sh start"
    served=$(served_model)
    [ "$served" = "$MODEL" ] || die "Port $PORT serves $served, not $MODEL. Use: MODEL=$served ./dsctl.sh test"
    log "Asking: What is 17*23-19*7? (expected 258, usually under 1 min)"
    reply=$(curl --noproxy '*' -fsS --max-time 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23-19*7? Reply with the number only.\"}]${TEST_KWARGS:+,$TEST_KWARGS}}")
    echo "$reply" | grep -oE '"content":"[^"]*"|"finish_reason":"[^"]*"|"completion_tokens":[0-9]+' || true
    if echo "$reply" | grep -qE '"content":"[^"]*258'; then
        log "PASS"
    else
        echo "${reply:0:800}" >&2
        die "Unexpected answer"
    fi
}

cmd_logs() {
    local f
    f=$(ls -t "$BASE"/logs/vllm-*.log 2>/dev/null | head -n 1 || true)
    [ -n "$f" ] || die "No vLLM log yet"
    log "Following $f (Ctrl-C stops watching; the server keeps running)"
    tail -n 40 -f "$f"
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0 # sourced by test_dsctl.sh: functions only
case ${1:-} in
    status | download | fetch | stage | start | test) load_profile; mkdir -p "$BASE/logs"; "cmd_$1" ;;
    stop | logs) "cmd_$1" ;;
    *)
        cat <<'EOF'
Usage: [MODEL=name] ./dsctl.sh COMMAND
  status    profiles, RAM copies, server health, download, GPU and RAM use
  download  ms-hub download of REPO at REVISION (only the INCLUDE globs, if set) into SRC, in the background
            (about 17 h per 300 GB; rerun resumes)
  stage     copy SRC into RAM (about 10 min per 300 GB; reused while alive)
  start     stage if needed, then start vLLM from RAM and wait until healthy (about 2 min)
  test      one short chat request; expects 258
  stop      stop every vLLM process gracefully; keeps the RAM copy
  logs      follow the newest vLLM log
Model:    MODEL=name reads models/name.env (default deepseek-v4-flash-w8a8)
Settings: MAX_MODEL_LEN MAX_NUM_SEQS=4 MAX_BATCHED_TOKENS=4096 GPU_MEM_UTIL=0.85 PORT=8000 EXTRA_ARGS=
          REVISION (download) DOWNLOAD_ROUNDS=20
Example:  MAX_NUM_SEQS=32 ./dsctl.sh start
EOF
        exit 1
        ;;
esac
