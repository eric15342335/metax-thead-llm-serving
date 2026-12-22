#!/usr/bin/env bash
# RAM-first vLLM or SGLang control for 8x MetaX C550, one profile per model in models/NAME.env.
# Usage: ./dsctl.sh list|status|download|stage|start|stop|test|watch|logs [NAME]   (walkthrough: README.md)
set -euo pipefail

BASE=/root/deepseek-w8a8
STAGER=$BASE/scripts/ram_stage.py
# Official ModelScope CLI (github.com/modelscope/modelscope_hub), installed on first download.
MS_HUB_VERSION=0.5.1
MS_HUB=$BASE/tools/modelscope-hub-$MS_HUB_VERSION
# server.env (copied here by bootstrap.sh) sets MODEL_STORE, the checkpoint folder the profiles
# use, FORBIDDEN, a folder never to read or write, and optionally DEFAULT_MODEL, the profile to use
# when a command names none.
SERVER_ENV=${SERVER_ENV:-$BASE/server.env}
# A command-line MAX_NUM_SEQS or GPU_MEM_UTIL wins even when server.env assigns it (plain assignments
# there would otherwise overwrite the caller's value before any profile default is read).
CLI_MAX_NUM_SEQS=${MAX_NUM_SEQS:-}
CLI_GPU_MEM_UTIL=${GPU_MEM_UTIL:-}
# shellcheck source=/dev/null
if [ -r "$SERVER_ENV" ]; then . "$SERVER_ENV"; fi
[ -z "$CLI_MAX_NUM_SEQS" ] || MAX_NUM_SEQS=$CLI_MAX_NUM_SEQS
[ -z "$CLI_GPU_MEM_UTIL" ] || GPU_MEM_UTIL=$CLI_GPU_MEM_UTIL
FORBIDDEN=${FORBIDDEN:-}
MODEL=${MODEL:-${DEFAULT_MODEL:-}}
DRY_RUN=${DRY_RUN:-} # set by start --dry-run
WATCH_SECS=${WATCH_SECS:-30}
WATCH_FAILS=${WATCH_FAILS:-3}
CGROUP=${CGROUP:-/sys/fs/cgroup} # the container's cgroup v2 folder; tests point it at fake files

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

# Read models/$MODEL.env (STATUS, SRC, REPO, REVISION, INCLUDE, RECURSIVE, RUNTIME, ENGINE, PYTHON, VLLM_ENV,
# VLLM_ARGS, SGLANG_ENV, SGLANG_ARGS, TEST_KWARGS, SERVED_NAME), then fill in defaults.
# STATUS is validated (started and tested through dsctl.sh on the hardware), experimental (serving
# settings not tested that way yet; start warns) or download-only (no serving settings; start refuses).
# SERVED_NAME is the request model id OpenAI clients send. Every profile sets it to the model's
# unified base name (for example glm-5.3-flash or deepseek-v4.1-flash-1214), without quantization,
# engine, or speculative-decoding suffixes. All profiles of one model share it, so switching
# variants leaves clients unchanged. The profile file name stays descriptive; it is only the
# fallback when a profile sets no SERVED_NAME.
# INCLUDE lists ms-hub --include globs; empty downloads the whole repository.
# RECURSIVE copies subfolders into RAM as well, for a checkpoint whose weights sit under one.
# RUNTIME is a venv prefix from scripts/install-glm-runtime.sh; empty means /opt/conda's vLLM.
# ENGINE picks the server: vllm, or sglang, which reads the same knobs under its own flag names and
# is started by PYTHON -m sglang.launch_server, or diffusion for a video model, which runs SGLang's
# sglang.multimodal_gen entry point on NUM_GPUS cards and reads the same SGLANG_ENV and SGLANG_ARGS.
# With sglang, @MODEL_DIR@ in SGLANG_ARGS becomes the RAM copy's folder.
# LINK_NAME is the folder name a diffusion server sees: SGLang picks the pipeline from the model
# path's basename, so the RAM copy is served through a symlink called LINK_NAME.
# OUTPUT_PATH is where a diffusion server writes its clips.
# With @L3_SIZES@ in SGLANG_ARGS, start fills in the SharedRAMHiCache L3 settings (l3_budget below).
# A profile sets its own default as VAR=${VAR:-value}, so VAR=... on the command line still wins.
load_profile() {
    local profile=$BASE/models/$MODEL.env
    [ -n "$MODEL" ] || die "No profile named: use ./dsctl.sh COMMAND NAME, or set DEFAULT_MODEL in server.env. Profiles: ./dsctl.sh list"
    [[ $MODEL =~ ^[A-Za-z0-9._-]+$ ]] || die "MODEL may only contain letters, digits, ., - and _"
    [ -r "$profile" ] || die "No profile $profile. Profiles: $(ls "$BASE/models" 2>/dev/null | tr '\n' ' ')"
    STATUS=''
    REPO=''
    SRC=''
    DRAFT_SRC=''
    DRAFT_STORE=''
    RUNTIME=''
    RECURSIVE=''
    LINK_NAME=''
    TEST_KWARGS=''
    ENGINE=vllm
    # The refreshed MACA image leaves conda off a detached process's PATH, where bare python fails.
    PYTHON=$(command -v python 2>/dev/null || echo /opt/conda/bin/python)
    INCLUDE=()
    VLLM_ENV=()
    VLLM_ARGS=()
    SGLANG_ENV=()
    SGLANG_ARGS=()
    SGLANG_PATCHES=()
    SGLANG_OBS=''
    # shellcheck source=/dev/null
    . "$profile"
    SRC=${SRC%/}
    [[ $SRC =~ ^/[A-Za-z0-9._/+=@-]+$ ]] || die "SRC in $profile must be an absolute path without spaces"
    [ -z "$FORBIDDEN" ] || case $SRC/ in "$FORBIDDEN"/*) die "$FORBIDDEN is staff-maintained; never use it" ;; esac
    case $ENGINE in vllm | sglang | diffusion) ;; *) die "ENGINE in $profile must be vllm, sglang or diffusion" ;; esac
    # Every sglang profile serves with the shared metrics and logging flags, so it has to source that
    # file (its runtime env does) and append its own with SGLANG_ARGS+=(...). Diffusion is a different
    # entry point and takes none of them.
    [ "$ENGINE" != sglang ] || [ -n "$SGLANG_OBS" ] ||
        die "$profile must source runtimes/sglang-observability.env, then use SGLANG_ARGS+=(...)"
    if [ "$ENGINE" = diffusion ]; then
        [[ $LINK_NAME =~ ^[A-Za-z0-9._-]+$ ]] && [ "$LINK_NAME" != . ] && [ "$LINK_NAME" != .. ] ||
            die "LINK_NAME in $profile must be a plain folder name"
    fi
    case $STATUS in validated | experimental | download-only) ;; *) die "STATUS in $profile must be validated, experimental or download-only" ;; esac
    : "${MAX_MODEL_LEN:=}" "${MAX_NUM_SEQS:=4}" "${MAX_BATCHED_TOKENS:=4096}"
    : "${GPU_MEM_UTIL:=0.85}" "${PORT:=8000}" "${EXTRA_ARGS:=}" "${EXTRA_ENV:=}" "${START_TIMEOUT:=1200}"
    : "${REVISION:=}" "${DOWNLOAD_ROUNDS:=20}" "${DOWNLOAD_WORKERS:=4}" "${DOWNLOAD_STALL_SECONDS:=600}"
    : "${REQUEST_LOG:=3}"
    : "${L3_GIB:=}" "${L3_HEADROOM_GIB:=50}" "${L3_RANK_LOCAL:=1}"
    [[ $REQUEST_LOG =~ ^[0-3]$ ]] || die "REQUEST_LOG must be 0 (off) to 3, got $REQUEST_LOG"
    : "${NUM_GPUS:=8}" "${OUTPUT_PATH:=/root/$MODEL-out}"
    : "${TEST_SHORT_EDGE:=768}" "${TEST_DURATION:=4.0}" "${GEN_TIMEOUT:=3600}"
    [[ $NUM_GPUS =~ ^[1-9][0-9]*$ ]] || die "NUM_GPUS must be a positive whole number, got $NUM_GPUS"
    SERVED=${SERVED_NAME:-$MODEL}
    [[ $SERVED =~ ^[A-Za-z0-9._:/-]+$ ]] || die "SERVED_NAME may only contain letters, digits, ., :, /, - and _"
    SESSION=$ENGINE-$MODEL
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
    for pid in $(pgrep -f '^[^ ]*python[0-9.]* (-u )?[^ ]*/ram_stage[0-9a-z_]*\.py ' || true); do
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

# Sizes the SharedRAMHiCache L3 so that, with every RAM copy staged and L2 and L3 full, about
# L3_HEADROOM_GIB of the cgroup's memory.max stays free (AGENTS.md); the plugin keeps that much
# back when it checks each pool against free RAM. Sets L3_SIZES, the keys for @L3_SIZES@, and
# L3_LINE. L3_GIB is the whole L3 total, set by the profile from a measured run; it is
# split 230:57:33 per rank (max_memory_gb, extra_shared_memory_gb, rank_local_memory_gb), each
# rounded down, and what rounding leaves goes to max_memory_gb. With L3_RANK_LOCAL=0 (models with
# no Mamba/SSM pools), rank_local_memory_gb is 0 and the full L3_GIB goes to shared pools (230:57).
l3_budget() {
    local total why rank extra
    [[ $L3_HEADROOM_GIB =~ ^[0-9]+$ ]] ||
        die "L3_HEADROOM_GIB must be a whole number of GiB, got $L3_HEADROOM_GIB"
    [[ $L3_GIB =~ ^[0-9]+$ ]] || die "$MODEL.env must set L3_GIB, the L3 total in whole GiB, got '$L3_GIB'"
    [[ $L3_RANK_LOCAL =~ ^[01]$ ]] ||
        die "L3_RANK_LOCAL must be 0 or 1, got $L3_RANK_LOCAL"
    total=$L3_GIB
    why="fixed by L3_GIB"
    if [ "$L3_RANK_LOCAL" = 0 ]; then
        rank=0
        extra=$((total * 57 / 287))
    else
        rank=$((total * 33 / (287 + 33 * NUM_GPUS)))
        extra=$((total * 57 / (287 + 33 * NUM_GPUS)))
    fi
    L3_SIZES="\"max_memory_gb\":$((total - extra - NUM_GPUS * rank)),\"extra_shared_memory_gb\":$extra,\"rank_local_memory_gb\":$rank,\"headroom_gb\":$L3_HEADROOM_GIB"
    L3_LINE="L3 budget: $why = $total GiB: $L3_SIZES"
    log "$L3_LINE"
}

served_model() { api /v1/models 2>/dev/null | jq -r '.data[0].id // empty' 2>/dev/null || true; }

# Live server processes: vLLM API servers (comm "vllm") plus engine/worker processes, or SGLang's
# launcher plus its children, which retitle themselves sglang::scheduler_TP0, sglang::detoken...
server_pids() {
    local pid
    for pid in $(pgrep -x vllm || true) $(pgrep -f '^VLLM::' || true) \
        $(pgrep -f ' -m sglang\.launch_server ' || true) $(pgrep -f '^sglang::' || true) \
        $(pgrep -f ' -m sglang\.multimodal_gen\.' || true) $(pgrep -f '^sgl_diffusion::' || true); do
        if alive "$pid"; then echo "$pid"; fi
    done
}

# One line per profile in models/: its name, STATUS, engine and the model name clients send.
cmd_list() {
    local f name
    printf '%-42s %-14s %-10s %s\n' PROFILE STATUS ENGINE 'SERVED AS'
    for f in "$BASE"/models/*.env; do
        name=${f##*/}
        name=${name%.env}
        (MODEL=$name && load_profile && case $STATUS/$ENGINE in download-only/*) ENGINE=- SERVED=- ;; */diffusion) SERVED=- ;; esac &&
            printf '%-42s %-14s %-10s %s\n' "$name" "$STATUS" "$ENGINE" "$SERVED") 2> /dev/null ||
            printf '%-42s %s\n' "$name" "does not load; ./dsctl.sh status $name says why"
    done
}

cmd_status() {
    local pid dir src state f
    echo "== Profiles in $BASE/models (choose one with ./dsctl.sh COMMAND NAME; now ${MODEL:-none})"
    cmd_list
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
    echo "== ${ENGINE:-Model} server (port $PORT)"
    if api /health >/dev/null 2>&1; then
        echo "UP: http://127.0.0.1:$PORT/v1  model=$(served_model)  $(m=$(api /v1/models | jq -r '.data[0].max_model_len // empty' 2>/dev/null) || true; echo "${m:+\"max_model_len\":$m}")"
        api /metrics | grep -E '^(vllm:num_requests_(running|waiting)|sglang:num_(running|queue)_reqs)' || true
    elif [ -n "$(server_pids)" ]; then
        echo "STARTING or UNHEALTHY: server processes exist but /health fails. Next: ./dsctl.sh logs"
    else
        echo "DOWN. Next: ./dsctl.sh start"
    fi
    if [ -n "$MODEL" ]; then
        echo "== Download of $MODEL"
        if running "$DOWNLOAD_SESSION"; then echo "running, PID $(cat "$BASE/logs/$DOWNLOAD_SESSION.pid")"; fi
        f=$(ls -t "$BASE/logs/download-$MODEL-"*.log 2>/dev/null | head -n 1 || true)
        if [ -n "$f" ]; then tail -n 2 "$f" | tr '\r' '\n' | tail -n 2; else echo "no download log"; fi
    fi
    echo "== GPU memory used/total per card"
    mx-smi | grep -oE '[0-9]+/[0-9]+ MiB' | tr '\n' ' '
    echo
    echo "== Container RAM"
    awk -v u="$(cat /sys/fs/cgroup/memory.current)" -v l="$(cat /sys/fs/cgroup/memory.max)" \
        'BEGIN { printf "%.0f GiB used of %.0f GiB limit\n", u / 2^30, l / 2^30 }'
    echo "== Watchdog (auto-restart)"
    if wpid=$(watch_pid); then
        echo "running (PID $wpid; log $BASE/logs/watch.log)"
    elif [ -e "$BASE/logs/stopped" ]; then
        echo "stopped (logs/stopped present)"
    else
        echo "not running"
    fi
    echo "== Request logs"
    echo "unencrypted: $(du -sh "$BASE/logs/requests" 2>/dev/null | cut -f1 || true), encrypted in $BASE/log-archive:" \
        "$(find "$BASE/log-archive" -name '*.zst.gpg' 2>/dev/null | wc -l) files, $(du -sh "$BASE/log-archive" 2>/dev/null | cut -f1 || true)," \
        "archivers running: $(pgrep -fc '/log-archive\.sh ' || true)"
    grep -h ERROR "$BASE"/logs/log-archive-*.log 2>/dev/null | tail -n 3 || true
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
        DOWNLOAD_ROUNDS="$DOWNLOAD_ROUNDS" DOWNLOAD_WORKERS="$DOWNLOAD_WORKERS" DOWNLOAD_STALL_SECONDS="$DOWNLOAD_STALL_SECONDS" \
        bash "$BASE/dsctl.sh" fetch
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
    if [ "$(PYTHONPATH=$MS_HUB "$PYTHON" -c 'import importlib.metadata as m; print(m.version("modelscope-hub"))' \
        2>/dev/null)" != "$MS_HUB_VERSION" ]; then
        log "Installing modelscope-hub $MS_HUB_VERSION into $MS_HUB"
        # PyPI itself: the PPU images' pip.conf names T-Head's internal index, unreachable from here.
        "$PYTHON" -m pip install --no-cache-dir --upgrade --index-url https://pypi.org/simple \
            --target "$MS_HUB" "modelscope-hub==$MS_HUB_VERSION" || die "pip could not install modelscope-hub $MS_HUB_VERSION"
    fi
    for round in $(seq 1 "$DOWNLOAD_ROUNDS"); do
        log "Round $round of $DOWNLOAD_ROUNDS: modelscope-hub $MS_HUB_VERSION, $REPO at $REVISION${listed:+, only $listed}"
        rc=0
        # ms-hub re-hashes a partial file after opening the request, and its low-speed check counts that time;
        # 60 s (its default) is shorter than re-reading a ~100 GB partial from network storage, so it never resumed.
        PYTHONPATH=$MS_HUB MODELSCOPE_DOWNLOAD_LOW_SPEED_WINDOW_SECONDS="$DOWNLOAD_STALL_SECONDS" \
            "$PYTHON" -u -m modelscope_hub.cli.main download "$REPO" \
            --revision "$REVISION" --local-dir "$SRC" --max-workers "$DOWNLOAD_WORKERS" "${include[@]}" || rc=$?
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
        if [ -n "$RECURSIVE" ]; then
            [ -n "$(find "$SRC" -name '*.safetensors' -print -quit)" ] || die "No *.safetensors files in $SRC"
        else
            compgen -G "$SRC/*.safetensors" >/dev/null || compgen -G "$SRC/*.gguf" >/dev/null ||
                die "No *.safetensors or *.gguf files in $SRC"
            sub=$(find "$SRC" -mindepth 1 -maxdepth 1 -type d ! -name .download -printf '%f ')
            [ -z "$sub" ] || log "WARNING: subfolders are not copied into RAM: $sub"
        fi
        stamp=$(date +%Y%m%d-%H%M%S)
        dir=$BASE/model-ram-$MODEL-$stamp
        slog=$BASE/logs/ram-stage-$MODEL-$stamp.log
        log "Copying $SRC into RAM at $dir (about 10 min per 300 GB; log $slog)"
        launch "$STAGE_SESSION" "$slog" nice -n 10 "$PYTHON" -u "$STAGER" "$dir" --source "$SRC" ${RECURSIVE:+--recursive}
        sleep 3
        read -r pid _ < <(keepers | grep -F " $dir ") || die "RAM keeper did not start; see $slog"
    fi
    slog=$(readlink "/proc/$pid/fd/1")
    total=$(find "$SRC" ${RECURSIVE:--maxdepth 1} -type f ! -path "$SRC/.download/*" | wc -l)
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

# Run scripts/log-archive.sh in the background on request-log folder DIR, logging to
# logs/log-archive-<DIR name>.log. Usage: archiver DIR [--server-pid PID]
archiver() {
    local name=log-archive-${1##*/}
    launch "$name" "$BASE/logs/$name.log" env LOG_ARCHIVE_KEY="$LOG_ARCHIVE_KEY" \
        LOG_ARCHIVE_PUBKEY="$BASE/log-archive.pub.asc" LOG_ARCHIVE_GNUPGHOME="$BASE/log-archive-gnupg" \
        bash "$BASE/scripts/log-archive.sh" "${@:2}" "$1" "$BASE/log-archive"
}

# Start the archiver on request-log folder DIR for server PID: it compresses and encrypts each hourly
# file into log-archive/ once SGLang closes it, and the last one once the server exits. An older
# folder that no archiver holds (its archiver died with an instance restart, say) is finished too.
# Usage: start_archiver DIR PID
start_archiver() {
    local d
    if [ -z "${LOG_ARCHIVE_KEY:-}" ] || [ ! -r "$BASE/log-archive.pub.asc" ]; then
        log "WARNING: no LOG_ARCHIVE_KEY in server.env or no $BASE/log-archive.pub.asc, so the request logs in $1 stay unencrypted"
        return 0
    fi
    archiver "$1" --server-pid "$2"
    for d in "$BASE"/logs/requests/*; do
        [ -d "$d" ] && [ "$d" != "$1" ] && ! pgrep -f "/log-archive\.sh .*$d " > /dev/null || continue
        log "Request logs in $d were left unencrypted; encrypting them now"
        archiver "$d"
    done
    sleep 2
    running "log-archive-${1##*/}" ||
        log "WARNING: the request-log archiver stopped at once, so $1 stays unencrypted; see logs/log-archive-${1##*/}.log"
    log "Request logs: $1; each hourly file is encrypted into $BASE/log-archive once SGLang closes it"
}

# What /v1/models reports for this profile: the model name, or for a diffusion server the symlink
# it was started from.
served_want() {
    if [ "$ENGINE" = diffusion ]; then echo "$BASE/run/$LINK_NAME"; else echo "$SERVED"; fi
}

cmd_start() {
    local dir vlog served args senv run waited=0 stamp reqdir='' L3_SIZES='' L3_LINE='' cmax='' ccur='' patch
    [ "$STATUS" != download-only ] || die "$MODEL is download-only: it has no tested serving settings. Profiles: ./dsctl.sh list"
    [ "$STATUS" != experimental ] || log "WARNING: $MODEL has not been started and tested through dsctl.sh yet"
    [ -r "$BASE/control.json" ] || die "Missing $BASE/control.json; run bootstrap.sh from the PC"
    jq -e '.allow_inference == true' "$BASE/control.json" > /dev/null 2>&1 ||
        die "Inference disabled: set allow_inference to true in $BASE/control.json"
    # A dry run only prints the command, so a server that is already up does not stop it.
    if [ -z "$DRY_RUN" ]; then
        if api /health >/dev/null 2>&1; then
            served=$(served_model)
            [ "$served" = "$(served_want)" ] || die "Port $PORT already serves $served. Stop it first: ./dsctl.sh stop"
            # Profiles of one checkpoint share a served name, so ask which profile started it.
            running "$SESSION" || die "Port $PORT serves $served from another profile. Stop it first: ./dsctl.sh stop"
            log "Server already running"
            cmd_status
            return 0
        fi
        [ -z "$(server_pids)" ] || die "Server processes exist but are not healthy. Run ./dsctl.sh stop first"
        if listening "$PORT"; then die "Port $PORT is used by another program"; fi
    fi
    if [ -n "$RUNTIME" ] && [ ! -r "$RUNTIME/VALIDATED.json" ]; then
        die "Runtime $RUNTIME is not installed and validated. Next: bash $BASE/scripts/install-glm-runtime.sh"
    fi
    # Rebuilding the instance drops the patch from site-packages. Unpatched, DCP crashes under load.
    if [ "$ENGINE" = sglang ] && [ -n "${DCP_SIZE:-}" ] &&
        ! PYTHON=$PYTHON bash "$BASE/patches/apply.sh" --check sglang-dcp-norope-kv.diff > /dev/null 2>&1; then
        die "DCP_SIZE needs sglang-dcp-norope-kv.diff applied. Next: bash $BASE/patches/apply.sh sglang-dcp-norope-kv.diff"
    fi
    # Unpatched, GLM-V image requests hang after the first JPEG (patches/README.md), and a rebuilt
    # instance drops the patch. It only touches Glm4vImageProcessor; apply.sh refuses other wheels.
    if [ "$ENGINE" = sglang ] && [ -z "$DRY_RUN" ] &&
        ! PYTHON=$PYTHON bash "$BASE/patches/apply.sh" sglang-glm4v-cpu-jpeg-decode.diff; then
        log "WARNING: sglang-glm4v-cpu-jpeg-decode.diff not applied; GLM-V image requests will hang"
    fi
    # A profile lists the wheel patches it needs in SGLANG_PATCHES. apply.sh is idempotent (a second
    # run reports APPLIED without touching the file) and refuses a wheel the patch was not cut for,
    # so a patch that does not apply stops the start here rather than serving the unpatched wheel.
    if [ "$ENGINE" = sglang ] && [ -z "$DRY_RUN" ]; then
        for patch in "${SGLANG_PATCHES[@]}"; do
            PYTHON=$PYTHON bash "$BASE/patches/apply.sh" "$patch" ||
                die "$patch did not apply to this wheel; apply.sh printed why above"
        done
    fi
    # With LOG_ARCHIVE_KEY set, the request logs must be encrypted: check the archiver can do it first.
    if [ "$ENGINE" = sglang ] && [ "$REQUEST_LOG" != 0 ] && [ -n "${LOG_ARCHIVE_KEY:-}" ] && [ -z "$DRY_RUN" ] &&
        ! env LOG_ARCHIVE_KEY="$LOG_ARCHIVE_KEY" LOG_ARCHIVE_PUBKEY="$BASE/log-archive.pub.asc" \
            LOG_ARCHIVE_GNUPGHOME="$BASE/log-archive-gnupg" bash "$BASE/scripts/log-archive.sh" --self-test; then
        die "LOG_ARCHIVE_KEY is set but the request logs cannot be encrypted (see above), so SGLang does not start"
    fi
    if [ "$ENGINE" != diffusion ]; then # a video server batches by request, not by sequence
        case $MAX_NUM_SEQS in
            1 | 2 | 4) ;;
            *) [ $((MAX_NUM_SEQS % 8)) -eq 0 ] || die "MAX_NUM_SEQS must be 1, 2, 4 or a multiple of 8" ;;
        esac
    fi
    if [ "${SRC#/dev/shm/}" != "$SRC" ]; then
        # SRC is already in tmpfs (RAM): serve it in place, with no keeper and no second copy.
        dir=$SRC
    elif [ -n "$DRY_RUN" ]; then
        dir=$(ready_stage) || { dir=$BASE/model-ram-$MODEL-STAMP; log "No READY RAM copy yet; start would make $dir"; }
    else
        cmd_stage
        dir=$(ready_stage) || die "No READY RAM stage"
    fi
    # SGLang's default sampling comes from generation_config.json in the model folder (--sampling-defaults model).
    [ -z "${SAMPLING_DEFAULTS:-}" ] || printf '%s\n' "$SAMPLING_DEFAULTS" > "$dir/generation_config.json"
    stamp=$(date +%Y%m%d-%H%M%S)
    vlog=$BASE/logs/$ENGINE-$stamp.log
    mkdir -p /root/.cache/{tmp,huggingface,torchinductor,triton,cuda,tilelang}
    # Profile flags come after the controller's and EXTRA_ARGS last; both engines keep a flag's last value.
    if [ "$ENGINE" = diffusion ]; then
        # SGLang resolves the pipeline from the model path's basename, and a RAM stage is named
        # model-ram-*, which resolves to the generic loader instead.
        mkdir -p "$BASE/run" "$OUTPUT_PATH"
        # ln -sfn into an existing directory would link inside it and serve that directory instead.
        [ ! -e "$BASE/run/$LINK_NAME" ] || [ -L "$BASE/run/$LINK_NAME" ] ||
            die "$BASE/run/$LINK_NAME exists and is not a symlink; move it aside"
        [ -n "$DRY_RUN" ] || ln -sfn "$dir" "$BASE/run/$LINK_NAME"
        args=("$PYTHON" -m sglang.multimodal_gen.runtime.entrypoints.cli.main serve
            --model-path "$BASE/run/$LINK_NAME" --num-gpus "$NUM_GPUS"
            --output-path "$OUTPUT_PATH" --host 127.0.0.1 --port "$PORT")
        # shellcheck disable=SC2206  # EXTRA_ARGS is split into separate flags on purpose
        args+=("${SGLANG_ARGS[@]}" $EXTRA_ARGS)
        senv=("${SGLANG_ENV[@]}")
    elif [ "$ENGINE" = sglang ]; then
        args=("$PYTHON" -m sglang.launch_server --model-path "$dir" --served-model-name "$SERVED" --tp "$NUM_GPUS"
            --mem-fraction-static "$GPU_MEM_UTIL"
            --max-running-requests "$MAX_NUM_SEQS" --chunked-prefill-size "$MAX_BATCHED_TOKENS"
            --host "${HOST:-127.0.0.1}" --port "$PORT")
        if [ -n "$MAX_MODEL_LEN" ]; then args+=(--context-length "$MAX_MODEL_LEN"); fi
        # Request logs (REQUEST_LOG is SGLang's level; 0 leaves them to the profile) go to their own
        # folder as JSON lines, never to the server log, and start_archiver encrypts them.
        if [ "$REQUEST_LOG" != 0 ]; then
            reqdir=$BASE/logs/requests/$stamp
            args+=(--log-requests --log-requests-level "$REQUEST_LOG" --log-requests-format json
                --log-requests-target "$reqdir")
        fi
        if [[ ${SGLANG_ARGS[*]} == *@L3_SIZES@* ]]; then
            l3_budget
            SGLANG_ARGS=("${SGLANG_ARGS[@]//@L3_SIZES@/$L3_SIZES}")
        fi
        # shellcheck disable=SC2206  # EXTRA_ARGS is split into separate flags on purpose
        args+=("${SGLANG_ARGS[@]//@MODEL_DIR@/$dir}" $EXTRA_ARGS)
        senv=("${SGLANG_ENV[@]}")
    else
        args=(vllm serve "$dir" --served-model-name "$SERVED" --tensor-parallel-size "$NUM_GPUS"
            --distributed-executor-backend mp --gpu-memory-utilization "$GPU_MEM_UTIL"
            --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
            --host 127.0.0.1 --port "$PORT")
        if [ -n "$MAX_MODEL_LEN" ]; then args+=(--max-model-len "$MAX_MODEL_LEN"); fi
        # shellcheck disable=SC2206  # EXTRA_ARGS is split into separate flags on purpose
        args+=("${VLLM_ARGS[@]}" $EXTRA_ARGS)
        senv=("${VLLM_ENV[@]}")
    fi
    # shellcheck disable=SC2206  # EXTRA_ENV is split into separate VAR=VALUE words on purpose
    senv+=($EXTRA_ENV)
    run=(env NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
        TMPDIR=/root/.cache/tmp HF_HOME=/root/.cache/huggingface XDG_CACHE_HOME=/root/.cache
        TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor TRITON_CACHE_DIR=/root/.cache/triton
        CUDA_CACHE_PATH=/root/.cache/cuda TILELANG_CACHE_DIR=/root/.cache/tilelang
        "${senv[@]}" "${args[@]}")
    # The runtime's activate script sets the MACA paths and puts its venv's vllm first on PATH.
    if [ -n "$RUNTIME" ]; then run=(bash -c '. "$0/activate" && exec "$@"' "$RUNTIME" "${run[@]}"); fi
    if [ -n "$DRAFT_SRC" ] && [ -n "$DRAFT_STORE" ] && [ ! -d "$DRAFT_SRC" ] && [ -z "$DRY_RUN" ]; then
        [ -d "$DRAFT_STORE" ] || die "DRAFT_STORE $DRAFT_STORE does not exist"
        log "Copying draft model $DRAFT_STORE to $DRAFT_SRC"
        rm -rf "${DRAFT_SRC}.tmp"
        cp -r "$DRAFT_STORE" "${DRAFT_SRC}.tmp" && mv "${DRAFT_SRC}.tmp" "$DRAFT_SRC" || {
            rm -rf "${DRAFT_SRC}.tmp"
            die "Failed to copy draft model from $DRAFT_STORE to $DRAFT_SRC"
        }
    fi
    if [ -n "$DRY_RUN" ]; then printf '%q ' "${run[@]}"; echo; return 0; fi
    echo "# $(date -Is) $(printf '%q ' "${run[@]}")" > "$vlog"
    if [ -n "$L3_LINE" ]; then echo "# $L3_LINE" >> "$vlog"; fi
    log "Starting $ENGINE for $MODEL from RAM stage $dir (about 2 min; log $vlog)"
    launch "$SESSION" "$vlog" "${run[@]}"
    if [ -n "$reqdir" ]; then start_archiver "$reqdir" "$(cat "$BASE/logs/$SESSION.pid")"; fi
    until api /health >/dev/null 2>&1; do
        if ! running "$SESSION"; then
            tail -n 30 "$vlog" >&2
            die "$ENGINE exited during startup; full log $vlog"
        fi
        [ "$waited" -lt "$START_TIMEOUT" ] ||
            die "Not healthy after ${START_TIMEOUT}s; left running. Inspect: ./dsctl.sh logs"
        if [ $((waited % 30)) -eq 0 ]; then
            log "Waiting for $ENGINE (${waited}s) $(grep -oE 'Loading weights took [0-9.]+ seconds|Capturing CUDA graphs' "$vlog" | tail -n 1 || true)"
        fi
        sleep 5
        waited=$((waited + 5))
    done
    log "READY after ${waited}s: http://127.0.0.1:$PORT/v1  model=$SERVED  max_model_len=${MAX_MODEL_LEN:-model default}  max_num_seqs=$MAX_NUM_SEQS"
    cmax=$(cat "$CGROUP/memory.max" 2>/dev/null || true)
    ccur=$(cat "$CGROUP/memory.current" 2>/dev/null || true)
    if [[ $cmax =~ ^[0-9]+$ ]] && [[ $ccur =~ ^[0-9]+$ ]] && [[ $L3_HEADROOM_GIB =~ ^[0-9]+$ ]] &&
        [ "$((cmax - ccur))" -lt "$((L3_HEADROOM_GIB * 2**30))" ]; then
        log "WARNING: $(awk -v f="$((cmax - ccur))" -v h="$L3_HEADROOM_GIB" \
            'BEGIN { printf "container RAM headroom %.1f GiB is below %d GiB (memory.max - memory.current)", f / 2^30, h }')"
    fi
    log "Next: ./dsctl.sh test $MODEL"
    ensure_watch
}

watch_pid() {
    local pid
    [ -r "$BASE/logs/watch.pid" ] || return 1
    pid=$(cat "$BASE/logs/watch.pid" 2>/dev/null) || return 1
    [[ $pid =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && echo "$pid"
}

ensure_watch() {
    local pid
    [ -z "${DSCTL_IN_WATCH:-}" ] || return 0
    rm -f "$BASE/logs/stopped"
    if pid=$(watch_pid); then
        log "Auto-restart watch kept (PID $pid; log $BASE/logs/watch.log)"
        return 0
    fi
    setsid nohup bash "$BASE/dsctl.sh" watch "$MODEL" >> "$BASE/logs/watch.log" 2>&1 < /dev/null &
    echo $! > "$BASE/logs/watch.pid"
    log "Auto-restart watch started (PID $!; log $BASE/logs/watch.log)"
}

cmd_stop() {
    local pids waited=0
    pids=$(for p in $(pgrep -x vllm || true); do if alive "$p"; then echo "$p"; fi; done)
    [ -n "$pids" ] || pids=$(server_pids)
    if [ -z "$pids" ]; then log "No server running"; return 0; fi
    log "Stopping server PIDs $(echo $pids) (graceful, up to 2 min)"
    # shellcheck disable=SC2086  # one PID per word
    kill -TERM $pids
    while [ -n "$(server_pids)" ]; do
        [ "$waited" -lt 120 ] ||
            die "Still running after 120s: $(server_pids | tr '\n' ' '). Force with: kill -9 <those PIDs>"
        sleep 2
        waited=$((waited + 2))
    done
    log "Server stopped after ${waited}s; GPUs free. RAM stage kept for the next fast start."
    if pgrep -f '/log-archive\.sh ' > /dev/null; then log "Request-log archivers encrypt the last files in the background; see ./dsctl.sh status"; fi
}

# Restart the server after WATCH_FAILS failed /health checks in a row, WATCH_SECS apart. It ends when
# ./dsctl.sh stop writes logs/stopped, and refuses a fourth restart within an hour (a crash loop).
cmd_watch() {
    local fails=0 now t restarts=() kept=()
    rm -f "$BASE/logs/stopped"
    log "Watching $MODEL on port $PORT every ${WATCH_SECS}s"
    while sleep "$WATCH_SECS"; do
        if [ -e "$BASE/logs/stopped" ]; then log "Stopped by ./dsctl.sh stop; watch ends"; return 0; fi
        if api /health >/dev/null 2>&1; then fails=0; continue; fi
        fails=$((fails + 1))
        [ "$fails" -ge "$WATCH_FAILS" ] || continue
        fails=0
        now=$(date +%s)
        kept=()
        for t in "${restarts[@]}"; do [ $((now - t)) -ge 3600 ] || kept+=("$t"); done
        restarts=("${kept[@]}")
        [ "${#restarts[@]}" -lt 3 ] || die "3 restarts within an hour; not restarting. Read the newest logs/$ENGINE-*.log"
        restarts+=("$now")
        log "Unhealthy; restarting. Crashed server's log: $(ls -t "$BASE"/logs/"$ENGINE"-*.log 2>/dev/null | head -n 1)"
        # Subshells: both end in die on failure, which would end the watch.
        (cmd_stop) && (DSCTL_IN_WATCH=1 cmd_start) || log "Restart failed; the next checks retry"
    done
}

# Inspect a generated clip. sglang #34227 exited cleanly while writing dark frames and noise audio,
# so a completed status is not a result: decode both streams and measure them.
verify_clip() {
    local f=$1 streams errs luma mean min frames audio peak zcr
    command -v ffprobe > /dev/null || die "ffprobe is missing. Next: bash $BASE/scripts/server-packages.sh"
    command -v ffmpeg > /dev/null || die "ffmpeg is missing. Next: bash $BASE/scripts/server-packages.sh"
    [ -s "$f" ] || die "No output file $f"
    streams=$(ffprobe -v error -show_entries stream=codec_type,width,height,nb_frames,sample_rate \
        -of csv=p=0 "$f") || die "ffprobe cannot read $f"
    log "Streams: $(tr '\n' ' ' <<< "$streams")"
    grep -q '^video' <<< "$streams" || die "No video stream in $f"
    grep -q '^audio' <<< "$streams" || die "No audio stream in $f; H3 output is audio plus video"
    # Captured, not piped into grep: under pipefail a pipeline reports ffmpeg's status, so a crash
    # or a missing ffmpeg would skip the message and surface as a bare non-zero exit.
    errs=$(ffmpeg -v error -i "$f" -f null - 2>&1) || die "ffmpeg failed on $f: ${errs:0:200}"
    [ -z "$errs" ] || die "Stream errors while decoding $f: ${errs:0:200}"
    luma=$(ffmpeg -v error -nostats -i "$f" \
        -vf "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-" -f null - 2>/dev/null |
        grep -oE 'YAVG=[0-9.]+' | cut -d= -f2 |
        awk 'NR == 1 || $1 < m { m = $1 } { s += $1; n++ }
            END { if (n == 0) exit 1; printf "%.1f %.1f %d", s / n, m, n }') ||
        die "No video frames decoded from $f"
    read -r mean min frames <<< "$luma"
    log "Video: mean luma $mean, darkest frame $min, $frames frames"
    # Limited-range black is 16, not 0, so a threshold of 16 lets a fully black clip through. A
    # verified clip's darkest frame sits above 110.
    awk -v m="$min" 'BEGIN { exit !(m <= 24) }' && die "Darkest frame of $f is luma $min, near black"
    audio=$(ffmpeg -hide_banner -nostats -i "$f" -af 'volumedetect,astats=metadata=1' -f null - 2>&1) ||
        die "ffmpeg cannot measure the audio of $f"
    peak=$(grep -aoE 'max_volume: -?[0-9.]+' <<< "$audio" | head -n 1 | awk '{ print $2 }') || true
    zcr=$(grep -aoE 'Zero crossings rate: [0-9.]+' <<< "$audio" |
        awk '{ if ($4 > m) m = $4 } END { printf "%.4f", m }') || true
    [ -n "$peak" ] && [ -n "$zcr" ] || die "Could not measure the audio of $f"
    log "Audio: peak $peak dB, zero-crossing rate up to $zcr"
    awk -v p="$peak" 'BEGIN { exit !(p < -60) }' && die "Audio in $f is silent at $peak dB"
    # White noise crosses zero about half the time; a verified clip stays near 0.05.
    awk -v z="$zcr" 'BEGIN { exit !(z > 0.25) }' && die "Audio in $f is noise: zero-crossing rate $zcr"
    log "PASS: $f"
}

cmd_test_diffusion() {
    local id job status file waited=0 misses=0
    [[ $TEST_SHORT_EDGE =~ ^[0-9]+$ ]] || die "TEST_SHORT_EDGE must be a whole number, got $TEST_SHORT_EDGE"
    [[ $TEST_DURATION =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "TEST_DURATION must be a number, got $TEST_DURATION"
    command -v ffprobe > /dev/null && command -v ffmpeg > /dev/null ||
        die "No ffmpeg or ffprobe to check the clip with. Next: bash $BASE/scripts/server-packages.sh"
    log "Generating a ${TEST_DURATION}s clip at short edge $TEST_SHORT_EDGE (several minutes)"
    job=$(curl --noproxy '*' -fsS --max-time 60 "http://127.0.0.1:$PORT/v1/videos" \
        -H 'Content-Type: application/json' \
        -d "{\"task\":\"t2va\",\"conditions\":[],\"target\":{\"short_edge\":$TEST_SHORT_EDGE,\"aspect_ratio\":\"16:9\",\"duration_seconds\":$TEST_DURATION},\"prompt\":\"A golden retriever runs along a beach at sunset, waves crashing, barking happily.\",\"seed\":42}") ||
        die "The server rejected the request; see ./dsctl.sh logs"
    id=$(jq -r '.id // empty' <<< "$job" 2>/dev/null) || true
    [ -n "$id" ] || die "No job id in the reply: ${job:0:200}"
    log "Job $id; polling every 10s for up to ${GEN_TIMEOUT}s"
    while :; do
        # Not api(): its 5s budget expires while the server is busy denoising.
        if job=$(curl --noproxy '*' -fsS --max-time 30 "http://127.0.0.1:$PORT/v1/videos/$id"); then
            misses=0
            status=$(jq -r '.status // empty' <<< "$job" 2>/dev/null) || true
            # Anything but a terminal status means keep waiting; GEN_TIMEOUT bounds it either way.
            case $status in
                completed) break ;;
                failed | cancelled | error) die "Job $id $status: $(jq -c '.error // empty' <<< "$job" 2>/dev/null | head -c 300 || true). Next: ./dsctl.sh logs" ;;
            esac
        else
            misses=$((misses + 1))
            [ "$misses" -lt 5 ] || die "No answer about job $id in five tries. Next: ./dsctl.sh status"
            log "Poll $misses did not answer; retrying"
        fi
        [ "$waited" -lt "$GEN_TIMEOUT" ] ||
            die "Job $id is still $status after ${GEN_TIMEOUT}s; left running. Inspect: ./dsctl.sh logs"
        sleep 10
        waited=$((waited + 10))
    done
    log "Completed in $(jq -r '.inference_time_s // empty' <<< "$job" 2>/dev/null || true)s, peak $(jq -r '.peak_memory_mb // empty' <<< "$job" 2>/dev/null || true) MiB"
    file=$(jq -r '.file_path // empty' <<< "$job" 2>/dev/null) || true
    [ -n "$file" ] || die "Job $id completed without naming an output file: ${job:0:300}"
    verify_clip "$file"
}

cmd_test() {
    local reply served
    api /health >/dev/null 2>&1 || die "Server is not running. Next: ./dsctl.sh start"
    served=$(served_model)
    if [ "$served" != "$(served_want)" ]; then
        # A diffusion server reports its model path, which is no profile name to suggest.
        [ "$ENGINE" = diffusion ] && die "Port $PORT serves $served, not $MODEL. Stop it first: ./dsctl.sh stop"
        die "Port $PORT serves $served, not $SERVED. Name the profile that started it: ./dsctl.sh test NAME"
    fi
    if [ "$ENGINE" = diffusion ]; then cmd_test_diffusion; return $?; fi
    if [ "$ENGINE" = sglang ]; then
        local i disagg=''
        for ((i = 0; i < ${#SGLANG_ARGS[@]}; i++)); do
            if [ "${SGLANG_ARGS[i]}" = --disaggregation-mode ] && [ -n "${SGLANG_ARGS[i + 1]:-}" ]; then
                disagg=${SGLANG_ARGS[i + 1]}
            fi
        done
        if [ "$disagg" = decode ] || [ "$disagg" = prefill ]; then
            log "SKIP chat test: --disaggregation-mode $disagg requires a paired PD worker and router (health and served model checked)"
            return 0
        fi
    fi
    log "Asking: What is 17*23-19*7? (expected 258, usually under 1 min)"
    reply=$(curl --noproxy '*' -fsS --max-time 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23-19*7? Reply with the number only.\"}]${TEST_KWARGS:+,$TEST_KWARGS}}")
    jq -c '{content: .choices[0].message.content, finish_reason: .choices[0].finish_reason, completion_tokens: .usage.completion_tokens}' <<< "$reply" 2>/dev/null || true
    if jq -r '.choices[0].message.content // empty' <<< "$reply" 2>/dev/null | grep -q 258; then
        log "PASS"
    else
        echo "${reply:0:800}" >&2
        die "Unexpected answer"
    fi
}

cmd_logs() {
    local f
    f=$(ls -t "$BASE"/logs/vllm-*.log "$BASE"/logs/sglang-*.log "$BASE"/logs/diffusion-*.log 2>/dev/null | head -n 1 || true)
    [ -n "$f" ] || die "No server log yet"
    log "Following $f (Ctrl-C stops watching; the server keeps running)"
    tail -n 40 -f "$f"
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0 # sourced by test_dsctl.sh: functions only
# A NAME after the command picks the profile, as MODEL=NAME in front does.
named=''
for arg in "${@:2}"; do
    case $arg in
        --dry-run) [ "${1:-}" = start ] || die "--dry-run works with start only"; DRY_RUN=1 ;;
        -*) die "Unknown option $arg" ;;
        *) [ -z "$named" ] || die "Name one profile, not $named and $arg"; named=$arg; MODEL=$arg ;;
    esac
done
case ${1:-} in
    status) if [ -n "$MODEL" ]; then load_profile; else PORT=${PORT:-8000}; fi; mkdir -p "$BASE/logs"; cmd_status ;;
    download | fetch | stage | start | test | watch) load_profile; mkdir -p "$BASE/logs"; "cmd_$1" ;;
    stop) mkdir -p "$BASE/logs"; touch "$BASE/logs/stopped"; cmd_stop ;;
    list | logs) "cmd_$1" ;;
    *)
        cat <<'EOF'
Usage: ./dsctl.sh COMMAND [NAME]
  list      every profile with its STATUS (validated, experimental or download-only), engine and request model id
  status    profiles, RAM copies, server health, download, GPU and RAM use
  download  ms-hub download of REPO at REVISION (only the INCLUDE globs, if set) into SRC, in the background
            (about 17 h per 300 GB; rerun resumes)
  stage     copy SRC into RAM (about 10 min per 300 GB; reused while alive)
  start     stage if needed, then start the profile's engine from RAM and wait until healthy (about 2 min);
            clears logs/stopped and starts the auto-restart watch if not running. Refuses a download-only profile.
            start NAME --dry-run prints the command instead and runs nothing
  test     one short chat request (expects 258), or for a video model one clip, decoded and measured
  stop      stop every vLLM or SGLang process gracefully; keeps the RAM copy; ends watch
  watch     restart the server when /health fails WATCH_FAILS=3 checks in a row, WATCH_SECS=30 apart;
            at most 3 restarts an hour (deploy.sh runs it in the background)
  logs      follow the newest server log
Model:    NAME, or MODEL=NAME in front, reads models/NAME.env; without either, DEFAULT_MODEL from server.env
Settings: MAX_MODEL_LEN MAX_NUM_SEQS=4 MAX_BATCHED_TOKENS=4096 GPU_MEM_UTIL=0.85 PORT=8000 EXTRA_ARGS= EXTRA_ENV=
          NUM_GPUS=8 REVISION (download) DOWNLOAD_ROUNDS=20 DOWNLOAD_WORKERS=4 DOWNLOAD_STALL_SECONDS=600
SGLang:   REQUEST_LOG=3 (0 = off; encrypted when server.env sets LOG_ARCHIVE_KEY)
          L3_GIB (L3 total in GiB, from the profile) L3_HEADROOM_GIB=50 L3_RANK_LOCAL=1
Video:    OUTPUT_PATH TEST_SHORT_EDGE=768 TEST_DURATION=4.0
Example:  MAX_NUM_SEQS=32 ./dsctl.sh start deepseek-v4-flash-0731-w8a8
          NUM_GPUS=4 ./dsctl.sh start minimax-h3-fl2va && ./dsctl.sh test minimax-h3-fl2va
EOF
        exit 1
        ;;
esac
