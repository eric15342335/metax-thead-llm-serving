#!/usr/bin/env bash
# Deploy the standard DeepSeek V4.1 Flash server (PROFILE=... picks another) and the embedding server on a C550 instance. Run on the PC
# in Git Bash, once, then wait once; every step is idempotent, so a rerun continues:
#   PORT=<ssh-port> serve/c550/deploy.sh [--no-embed]
#   PORT=<ssh-port> serve/c550/deploy.sh wait   blocks up to 9 min until the deploy ends, then prints its summary
# Steps: 1 preflight (SSH with the agent's key, SGLang 0.5.21 or 1.0.0 in /opt/conda, the profile's checkpoint
# SRC exists, is not empty and is not under FORBIDDEN), 2 bootstrap.sh --update, 3 the request-log
# archiver's self-test, 4 GLM (a running server with the same command line and environment is kept,
# a different one stops the deploy; else dsctl.sh start; then dsctl.sh test and the archiver),
# 5 embed.sh start, 6 summary. Each step prints "STEP n name: OK (seconds)" or "FAIL" with what to
# read, and a failed step exits 10 + n; one deploy per port runs at a time. Progress and summary:
# .cache/deploy/<port>/<time>.log and latest.txt (ends EXIT=<code>). Runbook: docs/runbooks/deploy-glm.md.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(cd "$here/../.." && pwd)
# shellcheck source=../../lib/xfer.sh
. "$ws/lib/xfer.sh"
PROFILE=${PROFILE:-deepseek-v4.1-flash-1214-w4a8}
out=$ws/.cache/deploy/${PORT:-}
latest=$out/latest.txt

# Server-side steps. $1 is empty on the server; tests pass a fake filesystem root.
PREFLIGHT=$(
    cat << 'EOF'
set -euo pipefail
x=${1:-}
v=$("$x/opt/conda/bin/python" -c 'import importlib.metadata as m; print(m.version("sglang"))' 2> /dev/null) || v=none
case $v in
    0.5.21* | 1.0.0*) echo "SGLang $v in /opt/conda" ;;
    *) echo "SGLang in /opt/conda is $v, not 0.5.21 or 1.0.0: boot the instance from the 0.5.21 or 1.0.0 image"; exit 1 ;;
esac
s=$(realpath -e -- "$x$src" 2> /dev/null) && [ -n "$(ls -A -- "$s")" ] ||
    { echo "The checkpoint folder $src is missing or empty"; exit 1; }
if [ -n "$forbidden" ]; then
    case ${s#"$x"}/ in "$forbidden"/*) echo "$src resolves under FORBIDDEN; never use it"; exit 1 ;; esac
fi
echo "Checkpoint (SRC of the profile): $src"
EOF
)
ARCHIVE=$(
    cat << 'EOF'
set -euo pipefail
d=${1:-}/root/deepseek-w8a8
. "$d/server.env"
env LOG_ARCHIVE_KEY="${LOG_ARCHIVE_KEY:-}" LOG_ARCHIVE_PUBKEY="$d/log-archive.pub.asc" \
    LOG_ARCHIVE_GNUPGHOME="$d/log-archive-gnupg" bash "$d/scripts/log-archive.sh" --self-test
EOF
)
GLM=$(
    cat << 'EOF'
set -euo pipefail
x=${1:-}
cd "$x/root/deepseek-w8a8"
gov_ok=0
gov_ro=0
for f in "$x"/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -e "$f" ] || break
    if printf performance > "$f" 2> /dev/null; then gov_ok=$((gov_ok + 1)); else gov_ro=$((gov_ro + 1)); fi
done
for f in "$x"/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    [ -e "$f" ] || break
    printf performance > "$f" 2> /dev/null || true
done
if [ "$gov_ok" -gt 0 ] && [ "$gov_ro" -eq 0 ]; then
    echo "CPU scaling governor set to performance ($gov_ok CPUs)"
elif [ "$gov_ro" -gt 0 ]; then
    gov_cur=$(sort -u "$x"/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2> /dev/null | paste -sd,)
    echo "WARNING: could not set CPU scaling governor on $gov_ro CPU(s) (/sys read-only?); current=${gov_cur:-unknown} (set on host)"
fi
# One word per line, with the request-log folder and the L3 run id (both new on every start) and
# fixed L3 sizes blanked.
words() {
    awk 'p { $0 = "DIR"; p = 0 } $0 == "--log-requests-target" { p = 1 }
        { gsub(/"(max|extra_shared|rank_local)_memory_gb":[0-9]+|"run_id":"[^"]*"/, "SIZE") } 1'
}
pid=$(pgrep -f ' -m sglang\.launch_server ' | head -n 1 || true)
if [ -n "$pid" ]; then
    w=$(./dsctl.sh start "$p" --dry-run | tail -n 1)
    eval "want=($w)"
    i=0
    if [ "${want[0]}" = env ]; then i=1; fi
    envs=()
    while [[ ${want[i]} =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do
        envs+=("${want[i]}")
        i=$((i + 1))
    done
    mapfile -d '' have < "$x/proc/$pid/cmdline"
    # The interpreter's path is left out: it comes from the shell's PATH, not from the profile.
    differ=''
    [ "$(printf '%s\n' "${want[@]:i+1}" | words)" = "$(printf '%s\n' "${have[@]:1}" | words)" ] || differ=' command line'
    # A profile that sources another and overrides a variable lists it twice; env keeps the last.
    declare -A last=()
    for e in "${envs[@]}"; do last[${e%%=*}]=$e; done
    for e in "${last[@]}"; do
        grep -qzxF -- "$e" "$x/proc/$pid/environ" || differ+=" ${e%%=*}"
    done
    if [ -n "$differ" ]; then
        echo "Server PID $pid runs another configuration (differs in:$differ). Stop it first: ./dsctl.sh stop"
        exit 1
    fi
    echo "Server PID $pid already runs $p with the same command line and environment; kept"
else
    ./dsctl.sh start "$p"
fi
./dsctl.sh test "$p"
./dsctl.sh status "$p" | grep -E 'archivers running: [1-9]' ||
    { echo "The request-log archiver is not running; read logs/log-archive-*.log"; exit 1; }
# Not pgrep -f: this script's own shell has "dsctl.sh watch" in its command line.
if [ -r logs/watch.pid ] && kill -0 "$(cat logs/watch.pid)" 2> /dev/null; then
    echo "Auto-restart watch kept (it was running); log logs/watch.log"
else
    setsid nohup ./dsctl.sh watch "$p" >> logs/watch.log 2>&1 < /dev/null &
    echo $! > logs/watch.pid
    echo "Auto-restart watch started; log logs/watch.log"
fi
EOF
)
EMBED=$(
    cat << 'EOF'
set -euo pipefail
bash "${1:-}/root/deepseek-w8a8/embeddinggemma-2/embed.sh" start
EOF
)
SUMMARY=$(
    cat << 'EOF'
x=${1:-}
cd "$x/root/deepseek-w8a8"
./dsctl.sh status "$p"
bash embeddinggemma-2/embed.sh status
echo "== CPU quota (cgroup cpu.max): $(cat "$x/sys/fs/cgroup/cpu.max")"
gov=$(sort -u "$x"/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2> /dev/null | paste -sd,)
echo "== CPU scaling governor: ${gov:-unavailable}"
echo "== /dev/shm: $(df -h "$x/dev/shm" | tail -n 1)"
echo "== HiCache settings of the GLM server"
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/get_server_info |
    grep -oE '"hicache_[a-z_]+": *("[^"]*"|[^,}]*)' || echo "no answer from /get_server_info"
# dsctl.sh start writes the L3 sizes it computed at the top of the server log.
l3=$(grep -m 1 '^# L3 budget' "$(ls -t logs/sglang-*.log 2> /dev/null | head -n 1)" 2> /dev/null) ||
    l3='# L3 budget: none in the newest server log (its profile has no SharedRAMHiCache)'
echo "== ${l3#\# }"
# The plugin logs the size it chose at runtime.
l3=$(grep -m 1 'L3 sized at' "$(ls -t logs/sglang-*.log 2> /dev/null | head -n 1)" 2> /dev/null) ||
    l3='none in the newest server log'
echo "== L3 sized at runtime: $l3"
echo "== Request logs of this start: $(ls -d logs/requests/*/ 2> /dev/null | tail -n 1)"
EOF
)

# remote SNIPPET: run it on the server with bash; BatchMode fails at once when the agent holds no key.
remote() {
    "$SSH" -T -p "$PORT" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 \
        -o ClearAllForwardings=yes "$SERVER" "bash -c $(printf %q "$1") _" < /dev/null
}

say() {
    log "$*"
    echo "$*" >> "$latest"
}

# step N NAME WHAT-TO-READ COMMAND...: run one step, timed; a failure ends the deploy with 10 + N.
step() {
    local n=$1 name=$2 read=$3 t=$SECONDS
    shift 3
    log "STEP $n $name: started"
    if "$@"; then
        say "STEP $n $name: OK ($((SECONDS - t)) s)"
    else
        say "STEP $n $name: FAIL ($((SECONDS - t)) s); read $read"
        exit $((10 + n))
    fi
}

preflight() {
    local src rc=0
    # The profile's SRC as dsctl.sh resolves it from the files bootstrap.sh copies to the server.
    src=$(SERVER_ENV=$ws/server.env bash -c '. "$1/dsctl.sh" && BASE=$1 && MODEL=$2 && load_profile && echo "$SRC"' \
        _ "$here" "$PROFILE") || return 1
    remote "src=$(printf %q "$src") forbidden=$(printf %q "$FORBIDDEN")"$'\n'"$PREFLIGHT" || rc=$?
    if [ "$rc" = 255 ]; then
        echo "SSH failed: ask the owner to unlock the key in the ephemeral agent, and check PORT=$PORT"
    fi
    return "$rc"
}

bootstrap() { PROFILE=$PROFILE bash "$here/bootstrap.sh" --update < /dev/null; }

summary() { remote "p=$(printf %q "$PROFILE")"$'\n'"$SUMMARY" | tee -a "$latest"; }

# Wait for the running or last deploy to end (up to 9 min), print its summary and exit with its code.
cmd_wait() {
    local i pid
    [[ ${PORT:-} =~ ^[0-9]+$ ]] || die "Set PORT to the SSH port of the deploy to wait for"
    [ -r "$latest" ] || die "No deploy has run here yet: PORT=<ssh-port> serve/c550/deploy.sh"
    for ((i = 0; i < 540; i += 3)); do
        if grep -q '^EXIT=' "$latest"; then
            cat "$latest"
            return "$(sed -n 's/^EXIT=//p' "$latest" | tail -n 1)"
        fi
        pid=$(sed -n '1s/^RUNNING pid=\([0-9]*\).*/\1/p' "$latest")
        if [ -n "$pid" ] && ! kill -0 "$pid" 2> /dev/null && ! grep -q '^EXIT=' "$latest"; then
            cat "$latest"
            echo "The deploy (PID $pid) ended without an EXIT line; read its log, named on the first line"
            return 1
        fi
        sleep 3
    done
    echo "Still running after 9 min: run PORT=$PORT serve/c550/deploy.sh wait again; do not start a second deploy"
    return 1
}

noembed=''
case ${1:-} in
    wait)
        rc=0
        cmd_wait || rc=$?
        exit "$rc"
        ;;
    '') ;;
    --no-embed) noembed=1 ;;
    *)
        sed -n '2,12s/^# \{0,1\}//p' "$0"
        exit 2
        ;;
esac
[[ $PORT =~ ^[0-9]+$ ]] || die "Set PORT to the instance's current SSH port; it changes whenever the instance restarts"
[ -n "$SERVER" ] || die "Set SERVER=user@host in server.env (copy server.env.example)"
mkdir -p "$out"
# mkdir is atomic, so of two deploys started together only one gets the lock (no flock in Git Bash).
# A lock whose owner died without its EXIT trap is stale and is taken over.
until mkdir "$out/.lock" 2> /dev/null; do
    pid=$(cat "$out/.lock/pid" 2> /dev/null || true)
    if [ -z "$pid" ] || kill -0 "$pid" 2> /dev/null; then
        die "A deploy is already running (PID ${pid:-starting}). Wait for it: PORT=$PORT serve/c550/deploy.sh wait"
    fi
    rm -rf "$out/.lock"
done
echo $$ > "$out/.lock/pid"
progress=$out/$(date +%Y%m%d-%H%M%S).log
echo "RUNNING pid=$$ log=$progress" > "$latest"
trap 'code=$?; echo "EXIT=$code" >> "$latest"; rm -rf "$out/.lock"; log "EXIT=$code; summary in $latest"' EXIT
exec > >(tee -a "$progress") 2>&1

step 1 preflight "the lines above" preflight
step 2 bootstrap "the bootstrap.sh lines above" bootstrap
step 3 archive-check "the self-test lines above" remote "$ARCHIVE"
step 4 GLM "the lines above and the newest /root/deepseek-w8a8/logs/sglang-*.log" \
    remote "p=$(printf %q "$PROFILE")"$'\n'"$GLM"
if [ -n "$noembed" ]; then
    say "STEP 5 embedding: skipped (--no-embed)"
else
    step 5 embedding "the lines above and the newest /root/deepseek-w8a8/logs/embeddinggemma-2-*.log" remote "$EMBED"
fi
step 6 summary "the lines above" summary
