#!/usr/bin/env bash
# Offline checks of dsctl.sh: keeper parsing, that every profile loads, and how the controller turns a
# profile into the vLLM, test and download commands. The command checks use a fixture profile written
# here, so changing a real profile's flags never breaks them.
# Run from the workspace root in Git Bash or Linux: bash serve/c550/test_dsctl.sh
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
    REVISION DOWNLOAD_ROUNDS DOWNLOAD_WORKERS REQUEST_LOG LOG_ARCHIVE_KEY HOST CUDA_GRAPH_BS_DECODE \
    DISABLE_CUDA_GRAPH DISABLE_SCHEDULE_POLICY SCHEDULE_POLICY SHORTEST_PREFILL_AGING_FACTOR \
    PREFILL_DECODE_INTERVAL_MIN_BS
BASE=$PWD/.cache/quality/dsctl-tests/$(date +%Y%m%d-%H%M%S)-$$
STAGER=$here/../../lib/ram_stage.py
eval "real_$(declare -f cmd_stage)" # kept for the RECURSIVE check; the start checks stub cmd_stage out
eval "real_$(declare -f ensure_watch)" # keep the real helper for the watch lifecycle check below
ensure_watch() { :; } # do not spawn a background watch loop during offline cmd_start checks
mkdir -p "$BASE/models" "$BASE/runtimes" "$BASE/logs" "$BASE/patches"
: > "$BASE/patches/apply.sh" # cmd_start runs it; tests below replace it
cp "$here"/models/*.env "$BASE/models/"
cp "$here"/runtimes/*.env "$BASE/runtimes/"
cat > "$BASE/models/fixture.env" << 'EOF'
STATUS=validated
REPO=org/fixture
SRC=/root/fixture-src
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1000}
VLLM_ENV=(FIXTURE_ENV=1)
VLLM_ARGS=(--profile-flag a --dup-flag profile)
TEST_KWARGS='"chat_template_kwargs":{"x":1}'
EOF
cat > "$BASE/models/fixture-sglang.env" << 'EOF'
STATUS=validated
ENGINE=sglang
SRC=/root/fixture-src
PYTHON=/opt/conda/bin/python
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.78}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}
SGLANG_ENV=(SGLANG_FIXTURE_ENV=1)
. "$(dirname "${BASH_SOURCE[0]}")/../runtimes/sglang-observability.env"
SGLANG_ARGS+=(--profile-flag a --draft-path @MODEL_DIR@)
if [ -n "${DCP_SIZE:-}" ]; then SGLANG_ARGS+=(--dcp-size "$DCP_SIZE"); fi
EOF
# The same profile without that file: every sglang profile has to carry the observability flags.
printf 'STATUS=validated\nENGINE=sglang\nSRC=/root/fixture-src\n' > "$BASE/models/noobs-sglang.env"
cat > "$BASE/models/fixture-diffusion.env" << 'EOF'
STATUS=validated
ENGINE=diffusion
LINK_NAME=Fixture-Model
SRC=/root/fixture-src
PYTHON=/opt/conda/bin/python
NUM_GPUS=${NUM_GPUS:-4}
OUTPUT_PATH=${OUTPUT_PATH:-$BASE/fixture-out}
SGLANG_ENV=(SGLANG_FIXTURE_ENV=1)
SGLANG_ARGS=(--sp-degree "$NUM_GPUS" --profile-flag a)
EOF
echo 'ENGINE=diffusion
SRC=/root/fixture-src' > "$BASE/models/badlink.env"
echo 'SRC=/staff/x' > "$BASE/models/staff.env"
echo 'ENGINE=tgi
SRC=/root/fixture-src' > "$BASE/models/badengine.env"
echo 'SRC=/root/fixture-src' > "$BASE/models/nostatus.env"
echo '{"allow_inference": true}' > "$BASE/control.json"
# dsctl.sh parses JSON with jq (server-packages.sh installs it on the servers). Without jq here, a
# stand-in covers the filters dsctl.sh uses: paths, "// empty", "== true" with -e, and {k: path} objects.
command -v jq > /dev/null || jq() {
    command python -c '
import json, re, sys
args = sys.argv[1:]
f = [a for a in args if not a.startswith("-")][0]
def get(d, p):
    for k, i in re.findall(r"\.(\w+)|\[(\d+)\]", p):
        d = d.get(k) if k and isinstance(d, dict) else d[int(i)] if i and isinstance(d, list) and int(i) < len(d) else None
    return d
try:
    d = json.loads(open(args[-1]).read() if len(args) > 1 and not args[-1].startswith("-") and args[-1] != f else sys.stdin.read())
except ValueError:
    sys.exit(5)
if f.startswith("{"):
    vals = [{k: get(d, p) for k, p in re.findall(r"(\w+): *([^,}]+)", f)}]
else:
    vals = []
    for t in f.split(","):
        p, empty, eq = t.split("//")[0].split("==")[0].strip(), "// empty" in t, "== true" in t
        v = get(d, p) is True if eq else get(d, p)
        if not (v is None and empty):
            vals.append(v)
for v in vals:
    print(v if "-r" in args and isinstance(v, str) else json.dumps(v, separators=(",", ":")))
sys.exit(1 if "-e" in args and (not vals or vals[-1] in (None, False)) else 0)
' "$@"
}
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
# listval FLAG: the numeric words after FLAG, joined by spaces (for repeatable bucket flags).
listval() {
    local i j out=''
    for i in "${!new[@]}"; do
        [ "${new[i]}" != "$1" ] || {
            for ((j = i + 1; j < ${#new[@]}; j++)); do
                [[ ${new[j]} =~ ^[0-9]+$ ]] || break
                out+="${out:+ }${new[j]}"
            done
        }
    done
    echo "$out"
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
# A setting on the command line beats every profile's own default, which is set as VAR=${VAR:-value}.
ignored=''
for profile in "$here"/models/*.env; do
    name=${profile##*/}
    (MODEL=${name%.env} GPU_MEM_UTIL=0.5 MAX_NUM_SEQS=8 MAX_MODEL_LEN=99 REVISION=r PORT=1 NUM_GPUS=2 &&
        load_profile && [ "$GPU_MEM_UTIL $MAX_NUM_SEQS $MAX_MODEL_LEN $REVISION $PORT $NUM_GPUS" = "0.5 8 99 r 1 2" ]) \
        > /dev/null 2>&1 || ignored+=" ${name%.env}"
done
check "command-line settings beat every profile's defaults" "$ignored" ""
MODEL=fixture
load_profile
check "session names follow MODEL" "$SESSION $STAGE_SESSION" "vllm-fixture ram-fixture"
check "bad MODEL, staff folder and unknown ENGINE refused" \
    "$( (MODEL=bad/name load_profile) 2>/dev/null && echo loaded || echo refused) $( (MODEL=staff load_profile) 2>/dev/null && echo loaded || echo refused) $( (MODEL=badengine load_profile) 2>/dev/null && echo loaded || echo refused)" \
    "refused refused refused"
check "profile without a valid STATUS refused" "$( (MODEL=nostatus load_profile) 2>/dev/null && echo loaded || echo refused)" refused
listing=$(cmd_list)
check "list shows STATUS and engine" \
    "$(awk '$1 == "fixture-sglang" || $1 == "gemma-4-31b-it" { print $1, $2, $3 }' <<< "$listing")" \
    "fixture-sglang validated sglang
gemma-4-31b-it download-only -"
check "list names the profiles that do not load" \
    "$(grep 'does not load' <<< "$listing" | cut -d' ' -f1 | tr '\n' ' ')" "badengine badlink noobs-sglang nostatus staff "

# The command line, run as a script: each of these stops while loading the profile, before it acts.
run_dsctl() { env -u MODEL -u DEFAULT_MODEL bash "$here/dsctl.sh" "$@" 2>&1 || true; }
check "a NAME after the command picks the profile" \
    "$(run_dsctl start no-such-profile | grep -o 'models/no-such-profile\.env' | head -n 1)" models/no-such-profile.env
check "no NAME and no DEFAULT_MODEL refused" "$(run_dsctl start | grep -c 'No profile named')" 1
check "two NAMEs, an unknown option, or --dry-run without start refused" \
    "$(run_dsctl start a b | grep -c 'Name one profile') $(run_dsctl start --bogus | grep -c 'Unknown option') $(run_dsctl stage x --dry-run | grep -c 'start only')" "1 1 1"
printf 'MODEL_STORE=/store\nDEFAULT_MODEL=no-such-default\n' > "$SERVER_ENV-default"
check "DEFAULT_MODEL in server.env picks the profile" \
    "$(SERVER_ENV=$SERVER_ENV-default run_dsctl start | grep -o 'models/no-such-default\.env' | head -n 1)" models/no-such-default.env

# start: capture the command handed to launch instead of running it.
api() { return 1; }
server_pids() { :; }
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
(NUM_GPUS=4 && load_profile && cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "NUM_GPUS sets the tensor parallel size" "$(val --tensor-parallel-size)" 4
(unset NUM_GPUS && MODEL=deepseek-v4-flash-0731-w4a8 && load_profile && cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "the W4A8 profile asks for 4 GPUs once" \
    "$(printf '%s\n' "${new[@]}" | grep -c -- --tensor-parallel-size) $(val --tensor-parallel-size)" "1 4"
(MAX_NUM_SEQS=12 && load_profile && cmd_start) > /dev/null 2>&1 && seqs=started || seqs=refused
check "MAX_NUM_SEQS that is not 1, 2, 4 or a multiple of 8 refused" "$seqs" refused
(MODEL=gemma-4-31b-it && load_profile && cmd_start) > /dev/null 2>&1 && only=started || only=refused
check "start refuses a download-only profile" "$only" refused

# start --dry-run prints the command and launches nothing, even while a server is up.
echo unchanged > "$BASE/launch.txt"
dry=$(api() { :; } && server_pids() { echo 1; } && DRY_RUN=1 && load_profile && cmd_start)
check "dry run prints the command and launches nothing" \
    "$(tail -n 1 <<< "$dry" | grep -c '^env .* vllm serve /root/ram-stage-dir --served-model-name fixture ') $(cat "$BASE/launch.txt")" \
    "1 unchanged"
dry=$(ready_stage() { return 1; } && DRY_RUN=1 && load_profile && cmd_start)
check "dry run without a RAM copy names the one start would make" \
    "$(tail -n 1 <<< "$dry" | grep -c " vllm serve $BASE/model-ram-fixture-STAMP ")" 1

# SERVED_NAME: the request model id OpenAI clients send. Every profile names its model's unified
# base id (no quantization, engine, or speculation suffix), so variants are interchangeable for
# clients. start still tells which profile launched a server by its own session.
expected_model_id() {
    case $1 in
        deepseek-v4-flash-0731-w4a8 | deepseek-v4-flash-0731-w8a8 | \
            deepseek-v4-flash-0731-w8a8-sglang | deepseek-v4-flash-0731-w8a8-sglang-dspark) echo deepseek-v4-flash-0731 ;;
        deepseek-v4-flash-w8a8) echo deepseek-v4-flash-preview ;;
        deepseek-v4.1-flash-1214-w4a8 | deepseek-v4.1-flash-1214-w4a8-nodspark | \
            deepseek-v4.1-flash-1214-w4a8-int8-index | deepseek-v4.1-flash-1214-w4a8-int8-index-nodspark | \
            deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6 | \
            deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6-pd-prefill | \
            deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6-pd-decode) echo deepseek-v4.1-flash-1214 ;;
        gemma-4-31b-it) echo gemma-4-31b-it ;;
        glm-5.3-flash-dflash2 | glm-5.3-flash-speculator-dspark | glm-5.3-flash-w8a8 | \
            glm-5.3-flash-w8a8-int8-v2 | glm-5.3-flash-w8a8-int8-v2-sglang | \
            glm-5.3-flash-w8a8-int8-v2-sglang-dspark-offload | glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache | \
            glm-5.3-flash-w8a8-int8-v2-sglang-spec-off | \
            glm-5.3-flash-w8a8-int8-v3-sglang | glm-5.3-flash-w8a8-int8-v3-sglang-dflash2 | \
            glm-5.3-flash-w8a8-int8-v3-sglang-nol3) echo glm-5.3-flash ;;
        magistral-small-2509) echo magistral-small-2509 ;;
        minimax-h3-fl2va) echo minimax-h3 ;;
        qwen3.8-flash-next-w8a8) echo qwen3.8-flash-next ;;
        qwen3.8-27b) echo qwen3.8-27b ;;
        qwen4-35b-a3b-w8a8-sglang) echo qwen4-35b-a3b ;;
        *) echo "UNLISTED" ;;
    esac
}
mismatched=''
for profile in "$here"/models/*.env; do
    name=${profile##*/}
    name=${name%.env}
    want=$(expected_model_id "$name")
    got=$( (MODEL=$name && load_profile && printf '%s' "$SERVED") 2> /dev/null) || got=LOAD-FAIL
    [ "$got" = "$want" ] || mismatched+=" $name=$got(want $want)"
done
check "every profile serves its model's unified request model id" "$mismatched" ""
(SERVED_NAME=shared-name && load_profile && cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "SERVED_NAME is the served model name" "$(val --served-model-name)" shared-name
check "the GLM SGLang variants share the unified request model id" \
    "$(cmd_list | awk '$1 ~ /^glm-5\.3-flash-w8a8-int8-v2(-sglang.*)?$/ { print $4 }' | sort -u)" glm-5.3-flash
up() { if [ "$1" = /v1/models ]; then echo '{"data":[{"id":"fixture"}]}'; fi; }
(api() { up "$@"; } && running() { return 1; } && cmd_status() { :; } && load_profile && cmd_start) > /dev/null 2>&1 && other=started || other=refused
(api() { up "$@"; } && running() { :; } && cmd_status() { :; } && load_profile && cmd_start) > /dev/null 2>&1 && own=started || own=refused
check "a server under this name from another profile is not taken for this one" "$other $own" "refused started"

# An ENGINE=sglang profile: the same knobs reach SGLang under its own flag names, and DCP_SIZE is
# off unless it is set.
(unset MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS && MODEL=fixture-sglang && load_profile && cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "sglang launcher serves the RAM stage under MODEL" \
    "$(val -m) $(val --model-path) $(val --served-model-name)" \
    "sglang.launch_server /root/ram-stage-dir fixture-sglang"
check "the profile's knobs reach sglang" \
    "$(val --mem-fraction-static) $(val --max-running-requests) $(val --chunked-prefill-size) $(val --tp)" \
    "0.78 128 4096 8"
check "sglang binds loopback by default" "$(val --host)" 127.0.0.1
check "sglang environment and flags, no vLLM ones" \
    "$(($(at SGLANG_FIXTURE_ENV=1) < $(at /opt/conda/bin/python))) $(($(at --profile-flag) > 0)) $(at --gpu-memory-utilization) $(at --dcp-size)" \
    "1 1 -1 -1"
check "@MODEL_DIR@ becomes the RAM stage" "$(val --draft-path)" /root/ram-stage-dir
check "the shared observability flags reach sglang, once each" \
    "$(val --decode-log-interval) $(val --soft-watchdog-timeout) $(printf '%s\n' "${new[@]}" | grep -cx -- --enable-metrics) $(($(at --enable-cache-report) > 0)) $(($(at --enable-metrics-for-all-schedulers) > 0))" \
    "10 60 1 1 1"
check "an sglang profile without them is refused" \
    "$( (MODEL=noobs-sglang && load_profile) 2>&1 | grep -c 'sglang-observability.env')" 1
(export HOST=0.0.0.0; MODEL=fixture-sglang; load_profile; cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "SGLang HOST override reaches --host" "$(val --host)" 0.0.0.0
# A stub apply.sh stands in for the DCP patch check: it reports applied when PATCHED=1.
printf '[ "${PATCHED:-}" = 1 ]\n' > "$BASE/patches/apply.sh"
check "DCP_SIZE without the patch refused" \
    "$( (MODEL=fixture-sglang DCP_SIZE=8 && load_profile && cmd_start) 2>&1 | grep -c 'needs sglang-dcp-norope-kv.diff')" 1
(unset MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS && MODEL=fixture-sglang DCP_SIZE=8 PATCHED=1 && export PATCHED &&
    load_profile && cmd_start) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "DCP_SIZE adds --dcp-size" "$(val --dcp-size)" 8
printf 'echo "$*" >> "%s/apply-calls"\n' "$BASE" > "$BASE/patches/apply.sh"
(unset MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS && MODEL=fixture-sglang && load_profile && cmd_start) > /dev/null
check "sglang start applies the GLM-V JPEG patch" "$(cat "$BASE/apply-calls")" sglang-glm4v-cpu-jpeg-decode.diff
rm -f "$BASE/apply-calls"
(unset MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS && MODEL=fixture-sglang && load_profile &&
    SGLANG_PATCHES=(sglang-dsv4-index-logits-int8.diff sglang-dsv4-scoring-decode-memory.diff) && cmd_start) > /dev/null
check "sglang start applies each profile patch in order" "$(cat "$BASE/apply-calls")" \
    "$(printf 'sglang-glm4v-cpu-jpeg-decode.diff\nsglang-dsv4-index-logits-int8.diff\nsglang-dsv4-scoring-decode-memory.diff')"

# V4.1 aggregated profiles: keep 4K chunks and 0.76 memory in the parent, inherit SPF/aging/min-bs,
# and carry configurable per-bucket decode graph rows without shell re-splitting.
# Their parent writes generation_config.json into the RAM stage, so point it at writable test storage.
command mkdir -p "$BASE/ram-stage-dir"
ready_stage() { echo "$BASE/ram-stage-dir"; }
v41_bad=''
v41_want='0.76|16|4096|4096|shortest-prefill-first|0.2|4|1|127.0.0.1|1 2 3 4 5 6 7 8 10 12 16|1|-1'
for name in deepseek-v4.1-flash-1214-w4a8 deepseek-v4.1-flash-1214-w4a8-nodspark \
    deepseek-v4.1-flash-1214-w4a8-int8-index deepseek-v4.1-flash-1214-w4a8-int8-index-nodspark \
    deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6; do
    (unset MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS MAX_PREFILL_TOKENS PORT HOST PREFILL_DECODE_INTERVAL HICACHE DISABLE_CUDA_GRAPH DISABLE_SCHEDULE_POLICY CUDA_GRAPH_BS_DECODE SCHEDULE_POLICY SHORTEST_PREFILL_AGING_FACTOR PREFILL_DECODE_INTERVAL_MIN_BS; MODEL=$name; load_profile; cmd_start) > /dev/null 2>&1
    mapfile -d '' new < "$BASE/launch.txt"
    got="$(val --mem-fraction-static)|$(val --max-running-requests)|$(val --chunked-prefill-size)|
$(val --max-prefill-tokens)|$(val --schedule-policy)|$(val --shortest-prefill-aging-factor)|
$(val --prefill-decode-interval)|$(val --prefill-decode-interval-min-bs)|$(val --host)|
$(listval --cuda-graph-bs-decode)|$(($(at --disable-prefill-cuda-graph) > 0))|$(at --disable-decode-cuda-graph)"
    got=${got//$'\n'/}
    [ "$got" = "$v41_want" ] || v41_bad+=" $name=[$got]"
done
check "all non-PD V4.1 profiles inherit 4K/0.76, SPF/0.2/min-bs 1 and 16 default graph buckets" "$v41_bad" ""
(unset MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS MAX_PREFILL_TOKENS PORT HOST PREFILL_DECODE_INTERVAL HICACHE DISABLE_CUDA_GRAPH DISABLE_SCHEDULE_POLICY CUDA_GRAPH_BS_DECODE SCHEDULE_POLICY SHORTEST_PREFILL_AGING_FACTOR PREFILL_DECODE_INTERVAL_MIN_BS; export CUDA_GRAPH_BS_DECODE='1  2 4 8 16 24 32'; MODEL=deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6; load_profile; cmd_start) > /dev/null 2>&1
mapfile -d '' new < "$BASE/launch.txt"
check "CUDA_GRAPH_BS_DECODE override splits into separate --cuda-graph-bs-decode words" \
    "$(listval --cuda-graph-bs-decode)" "1 2 4 8 16 24 32"
(unset MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS MAX_PREFILL_TOKENS PORT HOST PREFILL_DECODE_INTERVAL HICACHE DISABLE_CUDA_GRAPH DISABLE_SCHEDULE_POLICY CUDA_GRAPH_BS_DECODE SCHEDULE_POLICY SHORTEST_PREFILL_AGING_FACTOR PREFILL_DECODE_INTERVAL_MIN_BS; export SCHEDULE_POLICY=none; MODEL=deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6; load_profile; cmd_start) > /dev/null 2>&1
mapfile -d '' new < "$BASE/launch.txt"
check "SCHEDULE_POLICY=none omits policy and aging flags" "$(at --schedule-policy) $(at --shortest-prefill-aging-factor)" "-1 -1"
(unset MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS MAX_PREFILL_TOKENS PORT HOST PREFILL_DECODE_INTERVAL HICACHE DISABLE_CUDA_GRAPH DISABLE_SCHEDULE_POLICY CUDA_GRAPH_BS_DECODE SCHEDULE_POLICY SHORTEST_PREFILL_AGING_FACTOR PREFILL_DECODE_INTERVAL_MIN_BS; export SCHEDULE_POLICY=''; MODEL=deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6; load_profile; cmd_start) > /dev/null 2>&1
mapfile -d '' new < "$BASE/launch.txt"
check "explicitly empty SCHEDULE_POLICY omits policy and aging flags" "$(at --schedule-policy) $(at --shortest-prefill-aging-factor)" "-1 -1"

# PD decode: 32 running requests and graph buckets covering every row from 1 through 32, no SPF.
(unset MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS MAX_PREFILL_TOKENS PORT HOST PREFILL_DECODE_INTERVAL HICACHE DISABLE_CUDA_GRAPH DISABLE_SCHEDULE_POLICY CUDA_GRAPH_BS_DECODE SCHEDULE_POLICY SHORTEST_PREFILL_AGING_FACTOR PREFILL_DECODE_INTERVAL_MIN_BS; MODEL=deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6-pd-decode; load_profile; cmd_start) > /dev/null 2>&1
mapfile -d '' new < "$BASE/launch.txt"
check "PD decode resolves 0.80 memory, 32 requests, 1M context and 1..32 graph buckets" \
    "$(val --mem-fraction-static)|$(val --max-running-requests)|$(val --context-length)|$(val --chunked-prefill-size)|$(val --max-prefill-tokens)|$(val --port)|$(val --host)|$(listval --cuda-graph-bs-decode)" \
    "0.80|32|1048576|4096|4096|8000|0.0.0.0|1 2 3 4 5 6 7 8 10 12 16 24 32"
check "PD decode keeps graphs on and omits prefill/decode scheduling flags" \
    "$(($(at --disable-prefill-cuda-graph) > 0)) $(at --disable-decode-cuda-graph) $(at --disable-cuda-graph) $(at --schedule-policy) $(at --shortest-prefill-aging-factor) $(at --prefill-decode-interval) $(at --prefill-decode-interval-min-bs)" \
    "1 -1 -1 -1 -1 -1 -1"

# PD prefill keeps its proven 8192/8192 chunks at 0.72 memory, graphs off, and SPF/aging.
(unset MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL MAX_BATCHED_TOKENS MAX_PREFILL_TOKENS PORT HOST PREFILL_DECODE_INTERVAL HICACHE DISABLE_CUDA_GRAPH DISABLE_SCHEDULE_POLICY CUDA_GRAPH_BS_DECODE SCHEDULE_POLICY SHORTEST_PREFILL_AGING_FACTOR PREFILL_DECODE_INTERVAL_MIN_BS; MODEL=deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6-pd-prefill; load_profile; cmd_start) > /dev/null 2>&1
mapfile -d '' new < "$BASE/launch.txt"
check "PD prefill keeps 8192 chunks, 0.72 memory, 64 requests and bootstrap 8998" \
    "$(val --mem-fraction-static)|$(val --max-running-requests)|$(val --chunked-prefill-size)|$(val --max-prefill-tokens)|$(val --context-length)|$(val --port)|$(val --host)|$(val --disaggregation-bootstrap-port)" \
    "0.72|64|8192|8192|1048576|8002|0.0.0.0|8998"
check "PD prefill disables both CUDA graphs but keeps SPF with aging and no interleaving" \
    "$(($(at --disable-prefill-cuda-graph) > 0))|$(($(at --disable-decode-cuda-graph) > 0))|$(at --disable-cuda-graph)|$(at --cuda-graph-bs-decode)|$(val --schedule-policy)|$(val --shortest-prefill-aging-factor)|$(at --prefill-decode-interval)|$(at --prefill-decode-interval-min-bs)" \
    "1|1|-1|-1|shortest-prefill-first|0.2|-1|-1"
ready_stage() { echo /root/ram-stage-dir; }

# Request logs: level 3 as JSON into their own folder under logs/requests; REQUEST_LOG=0 leaves them
# to the profile.
(MODEL=fixture-sglang && load_profile && cmd_start) > /dev/null 2>&1
mapfile -d '' new < "$BASE/launch.txt"
check "SGLang request logs go to their own folder as level-3 JSON" \
    "$(val --log-requests-level) $(val --log-requests-format) $(($(at --log-requests) > 0)) ${new[$(($(at --log-requests-target) + 1))]%/*}" \
    "3 json 1 $BASE/logs/requests"
(MODEL=fixture-sglang REQUEST_LOG=0 && load_profile && cmd_start) > /dev/null 2>&1
mapfile -d '' new < "$BASE/launch.txt"
check "REQUEST_LOG outside 0 to 3 refused" "$( (MODEL=fixture-sglang REQUEST_LOG=foo && load_profile) 2>&1 | grep -c 'REQUEST_LOG must be')" 1
check "REQUEST_LOG=0 adds no request-log flags" "$(at --log-requests) $(at --log-requests-target)" "-1 -1"
# start_archiver launches the archiver on the folder for that server PID, or warns without a key.
check "no LOG_ARCHIVE_KEY: request logs stay plaintext, with a warning" \
    "$( (LOG_ARCHIVE_KEY='' && start_archiver "$BASE/logs/requests/s1" 42) 2>&1 | grep -c 'stay unencrypted')" 1
touch "$BASE/log-archive.pub.asc"
(LOG_ARCHIVE_KEY=ABC && start_archiver "$BASE/logs/requests/s1" 42) > /dev/null
mapfile -d '' new < "$BASE/launch.txt"
check "start_archiver runs log-archive.sh on the folder for the server PID" \
    "$(at LOG_ARCHIVE_KEY=ABC) $(val --server-pid) ${new[*]: -2}" "1 42 $BASE/logs/requests/s1 $BASE/log-archive"
# An older folder that no archiver holds gets a one-shot run (no --server-pid); one that has an
# archiver is left to it.
command mkdir -p "$BASE/logs/requests/s0" "$BASE/logs/requests/s2" # mkdir is stubbed out here
swept=$(launch() { shift 2 && echo "${*: -3:1} ${*: -2:1}"; } && running() { :; } && sleep() { :; } &&
    pgrep() { [[ $* == *requests/s2* ]]; } && LOG_ARCHIVE_KEY=ABC && start_archiver "$BASE/logs/requests/s1" 42 | grep -v '^20')
check "start also finishes older folders that no archiver holds" "$swept" \
    "42 $BASE/logs/requests/s1
$BASE/scripts/log-archive.sh $BASE/logs/requests/s0"
# With LOG_ARCHIVE_KEY set, start runs the archiver's self-test first and refuses SGLang when it fails.
command mkdir -p "$BASE/scripts"
printf '[ "${SELF_TEST:-}" = ok ] && [ "$1" = --self-test ]\n' > "$BASE/scripts/log-archive.sh"
check "a failing archive self-test stops an SGLang start" \
    "$( (MODEL=fixture-sglang LOG_ARCHIVE_KEY=ABC && load_profile && cmd_start) 2>&1 | grep -c 'cannot be encrypted')" 1
(MODEL=fixture-sglang LOG_ARCHIVE_KEY=ABC SELF_TEST=ok && export SELF_TEST && load_profile && cmd_start) > /dev/null 2>&1 &&
    passed=started || passed=refused
check "a passing archive self-test lets SGLang start" "$passed" started

# SharedRAMHiCache L3: the profile's L3_GIB is the total, which start splits per rank.
# A 1,399 GiB limit, as on 14 December 2026.
CGROUP=$BASE/cgroup
command mkdir -p "$CGROUP"
echo 1502164811776 > "$CGROUP/memory.max"
# l3 SETUP: start (or with DRY_RUN=1 in SETUP, dry-run) the L3 profile after running SETUP; prints
# the L3 settings it passes to SGLang, run_id as STAMP, or the error that refused the start.
l3() {
    local out
    echo none > "$BASE/launch.txt"
    out=$( (MODEL=glm-5.3-flash-w8a8-int8-v3-sglang && load_profile && eval "$1" && cmd_start) 2>&1) || true
    # A dry run prints the command with printf %q, which escapes the quotes.
    printf '%s\n%s\n' "$(tr '\0' '\n' < "$BASE/launch.txt")" "$out" | tr -d '\\' |
        grep -oE '"max_memory_gb":[0-9]+,"extra_shared_memory_gb":[0-9]+,"rank_local_memory_gb":[0-9]+,"headroom_gb":[0-9]+|ERROR: .{0,40}' |
        head -n 1
}
check "the profile's own L3_GIB reaches the plugin: 464 GiB split per rank" "$(l3 :)" \
    '"max_memory_gb":200,"extra_shared_memory_gb":48,"rank_local_memory_gb":27,"headroom_gb":50'
check "the budget line is in start's output and at the top of the server log" \
    "$( (MODEL=glm-5.3-flash-w8a8-int8-v3-sglang && load_profile && cmd_start) 2>&1 | grep -c 'L3 budget: fixed by L3_GIB = 464 GiB') $(v=$(ls -t "$BASE"/logs/sglang-*.log | head -n 1) && grep -c "^# L3 budget: fixed by L3_GIB" "$v")" \
    "1 1"
check "the same L3 settings in a dry run with nothing staged" \
    "$(l3 'keepers() { :; } && ready_stage() { return 1; } && DRY_RUN=1')" \
    '"max_memory_gb":200,"extra_shared_memory_gb":48,"rank_local_memory_gb":27,"headroom_gb":50'
check "L3_GIB on the command line wins: 551 gives the earlier 230, 57 and 8 x 33" \
    "$(l3 L3_GIB=551)" '"max_memory_gb":230,"extra_shared_memory_gb":57,"rank_local_memory_gb":33,"headroom_gb":50'
check "L3_RANK_LOCAL=0 sends the full L3_GIB to shared pools (230:57)" \
    "$(l3 'L3_GIB=302 L3_RANK_LOCAL=0')" '"max_memory_gb":243,"extra_shared_memory_gb":59,"rank_local_memory_gb":0,"headroom_gb":50'
check "invalid L3_RANK_LOCAL refused" "$(l3 L3_RANK_LOCAL=2)" \
    "ERROR: L3_RANK_LOCAL must be 0 or 1, got 2"
check "a non-numeric L3_GIB refused" "$(l3 L3_GIB=abc)" \
    "ERROR: glm-5.3-flash-w8a8-int8-v3-sglang.env mu"
check "a non-numeric L3_HEADROOM_GIB refused" "$(l3 L3_HEADROOM_GIB=abc)" \
    "ERROR: L3_HEADROOM_GIB must be a whole number o"

# An ENGINE=diffusion profile: the video entry point, served through the LINK_NAME symlink so
# SGLang's registry recognizes the folder name, with NUM_GPUS reaching both the flag and the profile.
(
    fails=0 # the subshell reports only its own failures
    unset NUM_GPUS OUTPUT_PATH # defaults from the profiles loaded above, as the other knobs are
    # MSYS ln copies instead of linking, so record the call rather than inspect the result.
    ln() { printf '%s\n' "$*" > "$BASE/ln.txt"; }
    (MODEL=fixture-diffusion && load_profile && cmd_start) > /dev/null
    mapfile -d '' new < "$BASE/launch.txt"
    check "diffusion serves the stage through the LINK_NAME symlink" \
        "$(val -m) $(val --model-path) $(cat "$BASE/ln.txt")" \
        "sglang.multimodal_gen.runtime.entrypoints.cli.main $BASE/run/Fixture-Model -sfn /root/ram-stage-dir $BASE/run/Fixture-Model"
    check "NUM_GPUS reaches the flag and the profile" "$(val --num-gpus) $(val --sp-degree)" "4 4"
    check "diffusion environment and profile flags, no text-server ones" \
        "$(($(at SGLANG_FIXTURE_ENV=1) < $(at /opt/conda/bin/python))) $(($(at --profile-flag) > 0)) $(at --served-model-name)" \
        "1 1 -1"
    (MODEL=badlink && load_profile && cmd_start) > /dev/null 2>&1 && nolink=started || nolink=refused
    check "diffusion profile without LINK_NAME refused" "$nolink" refused
    exit "$fails"
) || fails=$((fails + $?))

# verify_clip on synthetic clips. sglang #34227 writes dark frames and noise audio and still exits
# cleanly, so each of those has to fail here; limited-range black is luma 16, not 0.
if command -v ffmpeg > /dev/null && command -v ffprobe > /dev/null; then
    (
        fails=0 # the subshell reports only its own failures
        unset -f mkdir
        clips=$BASE/clips
        command mkdir -p "$clips"
        # A 440 Hz tone crosses zero about 0.03 of the time, as generated speech and effects do.
        good="sine=frequency=440:sample_rate=32000:duration=1"
        make_clip() { # make_clip FILE VIDEO_SOURCE [AUDIO_SOURCE]
            local out=$1 vsrc=$2 asrc=${3:-}
            if [ -n "$asrc" ]; then
                ffmpeg -y -v error -f lavfi -i "$vsrc" -f lavfi -i "$asrc" \
                    -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$out"
            else
                ffmpeg -y -v error -f lavfi -i "$vsrc" -c:v libx264 -pix_fmt yuv420p "$out"
            fi
        }
        verdict() { # verdict FILE -> pass|fail
            if (verify_clip "$1") > /dev/null 2>&1; then echo pass; else echo fail; fi
        }
        make_clip "$clips/ok.mp4" "testsrc2=size=64x64:rate=24:duration=1" "$good"
        make_clip "$clips/black.mp4" "color=black:size=64x64:rate=24:duration=1" \
            "anoisesrc=d=1:sample_rate=32000"
        make_clip "$clips/silent.mp4" "testsrc2=size=64x64:rate=24:duration=1" \
            "anullsrc=sample_rate=32000"
        make_clip "$clips/noisy.mp4" "testsrc2=size=64x64:rate=24:duration=1" \
            "anoisesrc=d=1:sample_rate=32000"
        make_clip "$clips/mute.mp4" "testsrc2=size=64x64:rate=24:duration=1"
        check "verify_clip passes a clip with picture and sound" "$(verdict "$clips/ok.mp4")" pass
        check "verify_clip fails black frames and noise" "$(verdict "$clips/black.mp4")" fail
        check "verify_clip fails silent audio" "$(verdict "$clips/silent.mp4")" fail
        check "verify_clip fails noise audio" "$(verdict "$clips/noisy.mp4")" fail
        check "verify_clip fails a clip with no audio stream" "$(verdict "$clips/mute.mp4")" fail
        exit "$fails"
    ) || fails=$((fails + $?))
else
    echo "skip verify_clip checks: ffmpeg or ffprobe is not installed here"
fi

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
    echo '{"choices":[{"message":{"content":"258"},"finish_reason":"stop"}],"usage":{"completion_tokens":3}}'
}
(cmd_test) > /dev/null
body=$(cat "$BASE/body.json")
check "test request names MODEL and adds TEST_KWARGS" \
    "${body:0:29} ${body: -32}" '{"model":"fixture","messages" ,"chat_template_kwargs":{"x":1}}'
check "test prints the answer, finish reason and token count from the JSON reply" \
    "$(cmd_test 2> /dev/null | grep "^{")" '{"content":"258","finish_reason":"stop","completion_tokens":3}'
pd_out=$(ENGINE=sglang; SGLANG_ARGS=(--disaggregation-mode decode); curl() { echo "CURL_CALLED"; return 1; }; cmd_test 2>&1) && pd_rc=0 || pd_rc=$?
check "test skips chat query for PD decode worker" "$pd_rc $(grep -c CURL_CALLED <<< "$pd_out" || true) $(grep -o 'SKIP chat test: --disaggregation-mode decode' <<< "$pd_out")" "0 0 SKIP chat test: --disaggregation-mode decode"
pd_out=$(ENGINE=sglang; SGLANG_ARGS=(--disaggregation-mode prefill); curl() { echo "CURL_CALLED"; return 1; }; cmd_test 2>&1) && pd_rc=0 || pd_rc=$?
check "test skips chat query for PD prefill worker" "$pd_rc $(grep -c CURL_CALLED <<< "$pd_out" || true) $(grep -o 'SKIP chat test: --disaggregation-mode prefill' <<< "$pd_out")" "0 0 SKIP chat test: --disaggregation-mode prefill"
check "status reads the served model and max_model_len from JSON" \
    "$(api() { echo '{"data": [{"id": "fixture", "max_model_len": 1000}]}'; } && served_model) $(api() { echo '{"data": [{"id": "fixture", "max_model_len": 1000}]}'; } && cmd_status 2> /dev/null | grep -oE '"max_model_len":[0-9]+')" \
    'fixture "max_model_len":1000'
gate() { printf '%s' "$1" > "$BASE/control.json" && (load_profile && DRY_RUN=1 && cmd_start) > /dev/null 2>&1 && echo pass || echo refused; }
check "allow_inference passes only when it is exactly true in valid JSON" \
    "$(gate '{"allow_inference": true}') $(gate '{"allow_inference":"true"}') $(gate '{"allow_inference": false}') $(gate '{"allow_inference": true')" \
    "pass refused refused refused"
echo '{"allow_inference": true}' > "$BASE/control.json"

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
    "env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY http_proxy=http://127.0.0.1:3128 https_proxy=http://127.0.0.1:3128 MODEL=$MODEL REVISION=$REVISION DOWNLOAD_ROUNDS=3 DOWNLOAD_WORKERS=4 DOWNLOAD_STALL_SECONDS=600 bash $BASE/dsctl.sh fetch"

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
PYTHON=python # the stub above, not the python load_profile found on this PC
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

# A profile's RECURSIVE reaches ram_stage.py as --recursive and accepts weights under a subfolder.
(
    fails=0 # the subshell reports only its own failures
    unset -f mkdir # stubbed out above, and cmd_stage needs the real one
    RECURSIVE=1
    SRC=$BASE/recursive
    mkdir -p "$SRC/FL2VA/transformer"
    echo x > "$SRC/FL2VA/transformer/a.safetensors"
    ready_stage() { return 1; }
    keepers() { :; } # no keeper yet, so cmd_stage launches one and then gives up waiting for it
    (real_cmd_stage) > /dev/null 2>&1 || true # its own subshell: cmd_stage ends in die, which exits
    mapfile -d '' staged < "$BASE/launch.txt"
    check "stage command with RECURSIVE" "${staged[0]} ${staged[*]: -3}" \
        "nice --source $SRC --recursive"
    exit "$fails"
) || fails=$((fails + $?))

# watch: a dead server is restarted after WATCH_FAILS checks, logs/stopped ends it, and a fourth
# restart within an hour is refused.
(
    fails=0
    WATCH_SECS=0 WATCH_FAILS=3 MODEL=fixture-sglang ENGINE=sglang
    api() { [ -e "$BASE/healthy" ]; }
    cmd_stop() { echo stop >> "$BASE/watch-calls"; }
    cmd_start() { echo start >> "$BASE/watch-calls"; touch "$BASE/logs/stopped"; }
    rm -f "$BASE/watch-calls" "$BASE/healthy"
    cmd_watch > /dev/null
    check "watch restarts once, then ends on logs/stopped" "$(tr '\n' ' ' < "$BASE/watch-calls")" "stop start "
    cmd_start() { echo start >> "$BASE/watch-calls"; }
    rm -f "$BASE/watch-calls"
    (cmd_watch) > /dev/null 2>&1 && code=0 || code=$?
    check "watch gives up after 3 restarts in an hour" "$code $(grep -c start "$BASE/watch-calls")" "1 3"
    # ensure_watch clears logs/stopped, spawns watch if missing, and skips when DSCTL_IN_WATCH=1.
    rm -f "$BASE/logs/watch.pid" "$BASE/logs/watch.log"
    touch "$BASE/logs/stopped"
    setsid() { echo "setsid $*" >> "$BASE/watch-spawn"; sleep 0.2 & }
    nohup() { :; }
    (MODEL=fixture-sglang && DSCTL_IN_WATCH=1 && real_ensure_watch)
    check "ensure_watch is a no-op inside watch" "$(test -e "$BASE/logs/stopped" && echo kept || echo cleared)" "kept"
    rm -f "$BASE/watch-spawn"
    (MODEL=fixture-sglang && real_ensure_watch) > /dev/null
    check "ensure_watch clears logs/stopped and records watch.pid" \
        "$(test -e "$BASE/logs/stopped" && echo left || echo cleared) $(test -s "$BASE/logs/watch.pid" && echo pid || echo nopid)" \
        "cleared pid"
    exit "$fails"
) || fails=$((fails + $?))

# pd-router.sh: managed start/status/stop and exact launch args.
router_rc=0
bash "$here/test_pd_router.sh" || router_rc=$?
[ "$router_rc" -eq 0 ] || fails=$((fails + 1))

if [ "$fails" -ne 0 ]; then
    echo "$fails check(s) failed; files in $BASE"
    exit 1
fi
echo "all dsctl checks passed; files in $BASE"