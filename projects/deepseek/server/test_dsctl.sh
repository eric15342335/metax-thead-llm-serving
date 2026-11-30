#!/usr/bin/env bash
# Offline checks of dsctl.sh: keeper parsing, that every profile loads, and how the controller turns a
# profile into the vLLM, test and download commands. The command checks use a fixture profile written
# here, so changing a real profile's flags never breaks them.
# Run from the workspace root in Git Bash or Linux: bash projects/deepseek/server/test_dsctl.sh
# Writes only under .cache/quality/dsctl-tests/; removes nothing.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Test settings, read by dsctl.sh when it is sourced below.
export SERVER_ENV=$PWD/.cache/quality/dsctl-tests/server-$$.env
mkdir -p "${SERVER_ENV%/*}"
printf 'MODEL_STORE=/store\nFORBIDDEN=/staff\nDOWNLOAD_PROXY=http://127.0.0.1:3128\n' > "$SERVER_ENV"
# shellcheck source=dsctl.sh
. "$here/dsctl.sh"
unset MAX_MODEL_LEN MAX_NUM_SEQS MAX_BATCHED_TOKENS GPU_MEM_UTIL PORT EXTRA_ARGS START_TIMEOUT \
    REVISION DOWNLOAD_ROUNDS
BASE=$PWD/.cache/quality/dsctl-tests/$(date +%Y%m%d-%H%M%S)-$$
STAGER=$here/../../../lib/ram_stage.py
mkdir -p "$BASE/models" "$BASE/logs"
cp "$here"/models/*.env "$BASE/models/"
cat > "$BASE/models/fixture.env" << 'EOF'
REPO=org/fixture
SRC=/root/fixture-src
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1000}
VLLM_ENV=(FIXTURE_ENV=1)
VLLM_ARGS=(--profile-flag a --dup-flag profile)
TEST_KWARGS='"chat_template_kwargs":{"x":1}'
EOF
echo 'SRC=/staff/x' > "$BASE/models/staff.env"
echo '{"allow_inference": true}' > "$BASE/control.json"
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

# at WORD: index of WORD's first occurrence in the captured command; val FLAG: the word after its last.
at() {
    local i
    for i in "${!new[@]}"; do [ "${new[i]}" != "$1" ] || { echo "$i"; return; }; done
    echo -1
}
val() {
    local i v=''
    for i in "${!new[@]}"; do [ "${new[i]}" != "$1" ] || v=${new[i + 1]}; done
    echo "$v"
}

check "keeper command line" \
    "$(printf '%s\0' python -u /root/x/scripts/ram_stage_20261027_v3.py /root/x/ram-1 --source /m | stage_args)" \
    "/root/x/ram-1 /m"
broken=''
for profile in "$here"/models/*.env; do
    name=${profile##*/}
    (MODEL=${name%.env} && load_profile) > /dev/null 2>&1 || broken+=" ${name%.env}"
done
check "every profile in models/ loads" "$broken" ""
MODEL=fixture
load_profile
check "session names follow MODEL" "$SESSION $STAGE_SESSION" "vllm-fixture ram-fixture"
check "bad MODEL and staff folder refused" \
    "$( (MODEL=bad/name load_profile) 2>/dev/null && echo loaded || echo refused) $( (MODEL=staff load_profile) 2>/dev/null && echo loaded || echo refused)" \
    "refused refused"

# start: capture the command handed to launch instead of running it.
api() { return 1; }
vllm_pids() { :; }
listening() { return 1; }
cmd_stage() { :; }
ready_stage() { echo /root/ram-stage-dir; }
mkdir() { :; }
launch() {
    shift 2
    printf '%s\0' "$@" > "$BASE/launch.txt"
    exit 0
}
(MAX_NUM_SEQS=16 PORT=8123 EXTRA_ARGS='--dup-flag extra' && load_profile && cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "serves the RAM stage under MODEL" "$(val serve) $(val --served-model-name)" "/root/ram-stage-dir fixture"
check "settings reach vLLM" "$(val --max-model-len) $(val --max-num-seqs) $(val --port)" "1000 16 8123"
check "profile environment is set before vllm" \
    "${new[0]} $(($(at FIXTURE_ENV=1) < $(at vllm)))" "env 1"
check "profile flags follow the controller's, EXTRA_ARGS come last" \
    "$(($(at --host) < $(at --profile-flag))) $(val --dup-flag) ${new[*]: -2}" "1 extra --dup-flag extra"
(MAX_NUM_SEQS=12 && load_profile && cmd_start) > /dev/null 2>&1 && seqs=started || seqs=refused
check "MAX_NUM_SEQS that is not 1, 2, 4 or a multiple of 8 refused" "$seqs" refused

# A profile with RUNTIME: refused until it is validated, then the runtime's activate script wraps vLLM.
rt=$BASE/fixture-runtime
(RUNTIME=$rt cmd_start) > /dev/null 2>&1 && unvalidated=started || unvalidated=refused
check "start refused without a validated runtime" "$unvalidated" refused
command mkdir -p "$rt"
echo '{}' > "$rt/VALIDATED.json"
(RUNTIME=$rt cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "runtime activated before the command" "${new[0]} ${new[3]} ${new[4]}" "bash $rt env"
check "activate script sourced" "${new[2]}" '. "$0/activate" && exec "$@"'

# test: capture the request body; the server reports the fixture model.
api() { if [ "$1" = /v1/models ]; then echo '{"data":[{"id":"fixture"}]}'; fi; }
curl() {
    printf '%s' "${@: -1}" > "$BASE/body.json"
    echo '{"content":"258"}'
}
(cmd_test) > /dev/null
body=$(cat "$BASE/body.json")
check "test request names MODEL and adds TEST_KWARGS" \
    "${body:0:29} ${body: -32}" '{"model":"fixture","messages" ,"chat_template_kwargs":{"x":1}}'

# download: the refusals, then the command handed to launch, with DOWNLOAD_PROXY listening.
launch() {
    shift 2
    printf '%s\0' "$@" > "$BASE/launch.txt"
}
running() { return 1; }
listening() { [ "$1" = 3128 ]; }
refused() { (cmd_download) > /dev/null 2>&1 && echo started || echo refused; }
check "download without REVISION refused" "$(refused)" refused
REVISION=0123456789abcdef0123456789abcdef01234567
DOWNLOAD_ROUNDS=3
SRC=$BASE/model
command mkdir -p "$SRC"
echo x > "$SRC/a.safetensors"
check "folder that dsctl did not download refused" "$(refused)" refused
command mkdir "$SRC/.download"
cmd_download > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "download command" "${new[*]}" \
    "env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY http_proxy=http://127.0.0.1:3128 https_proxy=http://127.0.0.1:3128 MODEL=$MODEL REVISION=$REVISION DOWNLOAD_ROUNDS=3 bash $BASE/dsctl.sh fetch"

# fetch: the image's own older ms-hub is ignored and the pinned one installed; ms-hub fails once,
# then succeeds; the receipt follows the success only.
calls=$BASE/python-calls.txt
python() {
    printf '%s\n' "$*" >> "$calls"
    case $* in
        "-c import importlib.metadata"*) echo 0.4.6 ;;
        *" download "*) [ -e "$BASE/failed-once" ] && return 0; : > "$BASE/failed-once"; return 1 ;;
    esac
}
sleep() { :; }
cmd_fetch > /dev/null
check "fetch installs the pinned ms-hub" "$(grep -c "pip install --no-cache-dir --upgrade --index-url https://pypi.org/simple --target $MS_HUB modelscope-hub==$MS_HUB_VERSION" "$calls")" 1
check "ms-hub command, run twice" "$(grep ' download ' "$calls" | sort | uniq -c | sed 's/^ *//')" \
    "2 -u -m modelscope_hub.cli.main download $REPO --revision $REVISION --local-dir $SRC --max-workers 4"
check "receipt" "$(cut -d'"' -f4,8 "$SRC/.download/complete.json")" "$REPO\"$REVISION"
check "complete download left alone" "$(cmd_download | grep -c 'Already complete')" 1

# A profile's INCLUDE globs reach ms-hub as repeated --include flags and are named in the receipt.
(
    fails=0 # the subshell reports only its own failures
    INCLUDE=(a.json 'B/*')
    SRC=$BASE/include
    command mkdir -p "$SRC/.download" # mkdir is stubbed out above
    : > "$calls"
    cmd_fetch > /dev/null
    check "ms-hub command with INCLUDE" "$(grep ' download ' "$calls" | tail -n 1)" \
        "-u -m modelscope_hub.cli.main download $REPO --revision $REVISION --local-dir $SRC --max-workers 4 --include a.json --include B/*"
    check "receipt names INCLUDE" "$(grep -o '"include": \[[^]]*\]' "$SRC/.download/complete.json")" \
        '"include": ["a.json", "B/*"]'
    exit "$fails"
) || fails=$((fails + $?))

if [ "$fails" -ne 0 ]; then
    echo "$fails check(s) failed; files in $BASE"
    exit 1
fi
echo "all dsctl checks passed; files in $BASE"
