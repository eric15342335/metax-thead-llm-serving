#!/usr/bin/env bash
# Offline checks of deploy.sh. A fake ssh runs each server step with bash against a fake server
# filesystem (stand-ins for dsctl.sh, log-archive.sh, embed.sh, /proc, pgrep and curl), and a
# stand-in bootstrap.sh records its call. Covers a fresh deploy, a rerun after a step-4 failure, a
# running server with the same and with a different command line or environment, a missing archive
# key, a failed SSH login, --no-embed, and deploy.sh wait on a slow deploy. No server is contacted.
# Run from the workspace root in Git Bash or Linux:
#   bash serve/c550/test_deploy.sh
# Writes only under .cache/quality/deploy-tests/; removes nothing.
set -euo pipefail
# The scenarios below check the GLM path; deploy.sh now defaults to DeepSeek V4.1.
export PROFILE=glm-5.3-flash-w8a8-int8-v3-sglang
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
r=$PWD/.cache/quality/deploy-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$r/bin" "$r/fake"
fails=0
check() {
    if [ "$2" = "$3" ]; then
        echo "ok   $1"
    else
        echo "FAIL $1"
        diff <(echo "$3") <(echo "$2") || true
        fails=$((fails + 1))
    fi
}

# PC side: ssh runs the remote command locally with the fake root as $1; a login can be refused.
cat > "$r/bin/ssh" << 'EOF'
#!/usr/bin/env bash
if [ -e "$FAKE_FS/ssh-down" ]; then echo "Permission denied (publickey)." >&2; exit 255; fi
eval "${*: -1} \"\$FAKE_FS\""
EOF
# Server side: pgrep finds the one fake server process, curl answers /get_server_info.
cat > "$r/bin/pgrep" << 'EOF'
#!/usr/bin/env bash
ls "$FAKE_FS/proc" 2> /dev/null | grep . || exit 1
EOF
printf '#!/usr/bin/env bash\necho '\''{"hicache_ratio": 7.0, "hicache_storage_backend": "dynamic"}'\''\n' > "$r/bin/curl"
# The command line dsctl.sh start --dry-run prints for the profile; a started server has the same,
# with another interpreter path and another request-log folder.
cat > "$r/fake/dsctl.sh" << 'EOF'
#!/usr/bin/env bash
echo "dsctl $*" >> "$FAKE_FS/calls"
# dsctl.sh gives L3 a new run id at each start, so the dry run's differs from the running server's.
case "$1 ${3:-}" in "start --dry-run") l3=238 ;; *) l3=230 ;; esac
args=(-m sglang.launch_server --model-path /root/deepseek-w8a8/model-ram-1
    --hicache-storage-backend-extra-config "{\"max_memory_gb\":$l3,\"rank_local_memory_gb\":33,\"run_id\":\"$l3\"}"
    --log-requests-target)
case "$1 ${3:-}" in
    "start --dry-run")
        echo "2026-12-13 00:00:00 WARNING: not tested through dsctl.sh yet"
        printf '%q ' env NO_PROXY=127.0.0.1,localhost SGLANG_X=0 SGLANG_X=1 /opt/conda/bin/python "${args[@]}" \
            /root/deepseek-w8a8/logs/requests/20261213-000000
        echo
        ;;
    "start ")
        sleep "${FAKE_START_SECONDS:-0}"
        mkdir -p "$FAKE_FS/proc/4242"
        printf '%s\0' python "${args[@]}" /root/deepseek-w8a8/logs/requests/20261213-010101 > "$FAKE_FS/proc/4242/cmdline"
        printf '%s\0' PATH=/usr/bin NO_PROXY=127.0.0.1,localhost SGLANG_X=1 > "$FAKE_FS/proc/4242/environ"
        mkdir -p logs
        printf '# 2026-12-13 command\n# L3 budget: fake = 550 GiB\nTP0 L3 sized at 448 GiB\n' > logs/sglang-20261213-010101.log
        echo "READY"
        ;;
    "test ") if [ -e "$FAKE_FS/test-fails" ]; then echo "ERROR: Unexpected answer"; exit 1; fi; echo PASS ;;
    "status ") echo "== Request logs"; echo "archivers running: 1" ;;
esac
EOF
cat > "$r/fake/log-archive.sh" << 'EOF'
#!/usr/bin/env bash
[ "$1" = --self-test ] && [ -n "$LOG_ARCHIVE_KEY" ] || { echo "ERROR: Set LOG_ARCHIVE_KEY" >&2; exit 1; }
echo "Self-test passed"
EOF
printf '#!/usr/bin/env bash\necho "embed $*" >> "$FAKE_FS/calls"\necho "embedding UP"\n' > "$r/fake/embed.sh"
printf '#!/usr/bin/env bash\necho 0.5.21.dev0\n' > "$r/fake/python"
chmod +x "$r"/bin/* "$r"/fake/*

# fresh NAME: a workspace copy in $r/NAME/ws and a fake server in $r/NAME/fs, both set as w and fs.
fresh() {
    w=$r/$1/ws fs=$r/$1/fs
    local d=$fs/root/deepseek-w8a8
    mkdir -p "$w/lib" "$w/serve/c550/runtimes" "$fs/opt/conda/bin" "$fs/store/glm-5.3-flash-w8a8-int8-v2" \
        "$d/scripts" "$d/embeddinggemma-2" "$fs/proc" "$fs/sys/fs/cgroup" "$fs/dev/shm"
    cp "$here/../../lib/xfer.sh" "$w/lib/"
    cp -r "$here/deploy.sh" "$here/dsctl.sh" "$here/models" "$w/serve/c550/"
    cp "$here"/runtimes/*.env "$w/serve/c550/runtimes/"
    printf '#!/usr/bin/env bash\necho "bootstrap $*" >> "$FAKE_FS/calls"\n' > "$w/serve/c550/bootstrap.sh"
    printf 'SERVER=root@test\nMODEL_STORE=/store\nFORBIDDEN=/staff\n' > "$w/server.env"
    cp "$r/fake/python" "$fs/opt/conda/bin/"
    echo x > "$fs/store/glm-5.3-flash-w8a8-int8-v2/model.safetensors"
    cp "$r/fake/dsctl.sh" "$d/"
    cp "$r/fake/log-archive.sh" "$d/scripts/"
    cp "$r/fake/embed.sh" "$d/embeddinggemma-2/"
    echo 'LOG_ARCHIVE_KEY=ABC' > "$d/server.env"
    echo '7700000 100000' > "$fs/sys/fs/cgroup/cpu.max"
    : > "$fs/calls"
}
# deploy ARGS...: run the copy's deploy.sh against the fake server; sets rc, out and sum.
deploy() {
    rc=0
    (cd "$w" && FAKE_FS=$fs PATH=$r/bin:$PATH SSH=ssh PORT=1 bash serve/c550/deploy.sh "$@") > "$w/out.txt" 2>&1 || rc=$?
    sleep 1 # the progress log's tee may still be writing
    out=$(cat "$w/out.txt")
    sum=$(cat "$w/.cache/deploy/1/latest.txt")
}
calls() { grep -c "^$1\$" "$fs/calls" || true; }

fresh fresh
deploy
check "a fresh deploy passes every step and exits 0" \
    "$rc $(grep -c '^STEP [1-6] [a-zA-Z-]*: OK (' <<< "$sum") $(tail -n 1 <<< "$sum")" "0 6 EXIT=0"
check "it bootstraps, starts and tests the profile, archives and starts the embedding" \
    "$(calls 'bootstrap --update') $(calls 'dsctl start glm-5.3-flash-w8a8-int8-v3-sglang') $(calls 'dsctl test glm-5.3-flash-w8a8-int8-v3-sglang') $(calls 'embed start')" \
    "1 1 1 1"
check "preflight prints the resolved checkpoint" "$(grep -c 'Checkpoint (SRC of the profile): /store/glm-5.3-flash-w8a8-int8-v2$' <<< "$out")" 1
check "the summary holds the HiCache settings and the progress log the same steps" \
    "$(grep -c '"hicache_ratio": 7.0' <<< "$sum") $(grep -c 'STEP [1-6] [a-zA-Z-]*: OK' "$w"/.cache/deploy/1/2*.log)" "1 6"
check "the summary holds the L3 budget from the top of the server log and the plugin's size" \
    "$(grep -c '^== L3 budget: fake = 550 GiB$' <<< "$sum") $(grep -c '^== L3 sized at runtime: TP0 L3 sized at 448 GiB$' <<< "$sum")" "1 1"
deploy wait
check "wait after the end prints the summary and its code" "$rc $(tail -n 1 <<< "$out")" "0 EXIT=0"

fresh rerun
touch "$fs/test-fails"
deploy
check "a failed GLM test stops at step 4 with exit 14" \
    "$rc $(grep -c '^STEP 4 GLM: FAIL' <<< "$sum") $(grep -c '^STEP 5' <<< "$sum") $(tail -n 1 <<< "$sum")" "14 1 0 EXIT=14"
rm "$fs/test-fails"
deploy
check "the rerun keeps the server the first run started, L3 sizes aside, and finishes" \
    "$rc $(calls 'dsctl start glm-5.3-flash-w8a8-int8-v3-sglang') $(grep -c 'with the same command line and environment; kept' <<< "$out")" "0 1 1"

fresh other-command
FAKE_FS=$fs bash "$fs/root/deepseek-w8a8/dsctl.sh" start x > /dev/null
printf '%s\0' --tp 4 >> "$fs/proc/4242/cmdline"
: > "$fs/calls"
deploy
check "a server with another command line stops the deploy at step 4" \
    "$rc $(grep -c 'differs in: command line).*Stop it first' <<< "$out") $(calls 'dsctl start glm-5.3-flash-w8a8-int8-v3-sglang') $(calls 'dsctl test glm-5.3-flash-w8a8-int8-v3-sglang')" \
    "14 1 0 0"

fresh other-environment
FAKE_FS=$fs bash "$fs/root/deepseek-w8a8/dsctl.sh" start x > /dev/null
printf '%s\0' PATH=/usr/bin NO_PROXY=127.0.0.1,localhost SGLANG_X=2 > "$fs/proc/4242/environ"
deploy
check "a server with another profile environment stops the deploy at step 4" \
    "$rc $(grep -c 'differs in: SGLANG_X)' <<< "$out")" "14 1"

fresh no-key
echo 'LOG_ARCHIVE_KEY=' > "$fs/root/deepseek-w8a8/server.env"
deploy
check "no archive key stops the deploy at step 3, before inference starts" \
    "$rc $(grep -c '^STEP 3 archive-check: FAIL' <<< "$sum") $(grep -c '^dsctl' "$fs/calls" || true)" "13 1 0"

fresh no-ssh
touch "$fs/ssh-down"
deploy
check "a refused SSH login stops at step 1 and asks for the key" \
    "$rc $(grep -c 'unlock the key' <<< "$out") $(calls 'bootstrap --update')" "11 1 0"

fresh no-embed
deploy --no-embed
check "--no-embed skips the embedding server" \
    "$rc $(grep -c '^STEP 5 embedding: skipped' <<< "$sum") $(calls 'embed start')" "0 1 0"

fresh slow
(cd "$w" && FAKE_FS=$fs FAKE_START_SECONDS=6 PATH=$r/bin:$PATH SSH=ssh PORT=1 bash serve/c550/deploy.sh) > "$w/slow.txt" 2>&1 &
sleep 2
second=0
(cd "$w" && FAKE_FS=$fs PATH=$r/bin:$PATH SSH=ssh PORT=1 bash serve/c550/deploy.sh) > "$w/second.txt" 2>&1 || second=$?
check "a second deploy is refused while one runs" "$second $(grep -c 'already running' "$w/second.txt")" "1 1"
(cd "$w" && FAKE_FS=$fs PATH=$r/bin:$PATH SSH=ssh PORT=2 bash serve/c550/deploy.sh --no-embed) > "$w/other.txt" 2>&1 || true
check "a deploy to another port is not refused" "$(grep -c 'already running' "$w/other.txt")" 0
t=$SECONDS
deploy wait
check "wait blocks until the slow deploy ends, then prints its summary" \
    "$rc $(($(grep -c '^STEP [1-6] [a-zA-Z-]*: OK (' <<< "$out") + (SECONDS - t >= 3))) $(tail -n 1 <<< "$out")" "0 7 EXIT=0"
wait
check "a finished deploy leaves no lock" "$(ls -A "$w/.cache/deploy/1" | grep -c '^\.lock$')" 0

fresh together
for i in 1 2 3; do
    (cd "$w" && FAKE_FS=$fs FAKE_START_SECONDS=3 PATH=$r/bin:$PATH SSH=ssh PORT=1 bash serve/c550/deploy.sh --no-embed) > "$w/together$i.txt" 2>&1 &
done
wait
check "of deploys started together exactly one runs" "$(cat "$w"/together*.txt | grep -c 'already running')" 2

fresh stale
mkdir -p "$w/.cache/deploy/1/.lock"
echo 999999 > "$w/.cache/deploy/1/.lock/pid"
deploy --no-embed
check "a lock left by a dead deploy is taken over" "$rc $(grep -c 'already running' <<< "$out")" "0 0"

fresh governor
mkdir -p "$fs/sys/devices/system/cpu/cpu0/cpufreq"
echo powersave > "$fs/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
echo balance_performance > "$fs/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"
deploy --no-embed
check "deploy sets writable scaling governor and EPP to performance" \
    "$rc $(cat "$fs/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") $(cat "$fs/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")" \
    "0 performance performance"

fresh governor-ro
mkdir -p "$fs/sys/devices/system/cpu/cpu0/cpufreq"
echo powersave > "$fs/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
chmod 444 "$fs/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
deploy --no-embed
chmod 644 "$fs/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
check "deploy warns and continues when scaling governor is read-only" \
    "$rc $(grep -c 'WARNING: could not set CPU scaling governor' <<< "$out")" "0 1"

if [ "$fails" -ne 0 ]; then
    echo "$fails check(s) failed; files in $r"
    exit 1
fi
echo "all deploy checks passed; files in $r"
