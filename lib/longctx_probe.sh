#!/usr/bin/env bash
# Long-context probe: send one retrieval prompt per prompt length to a profile's server, check the
# answers, and when a prompt stops making progress say whether the server hung on the device or
# raised in Python, capturing each rank's stack for the first case.
#
# Everything about the model and the engine comes from the profile that dsctl.sh loads, so this
# script holds no model settings. Pass them the way dsctl.sh expects:
#
#   MODEL=glm-5.3-flash-w8a8-int8-v2-sglang DCP_SIZE=8 GPU_MEM_UTIL=0.74 \
#     bash lib/longctx_probe.sh --lengths 128000,256000,1000000
#
# Writes one folder per length under OUT (default results/longctx-<date>) and prints one result line
# per length. Exit status is 0 only when every length answered correctly.
set -u

usage() {
    cat <<'EOF'
Usage: [MODEL=name] [profile variables] bash longctx_probe.sh [options]
  --lengths N[,N...]   prompt lengths in tokens (default 128000,256000)
  --requests N         concurrent requests per length (default 1)
  --out DIR            results folder, relative to the server directory
  --source FILE        context text in the lib folder (default rfc9293.txt)
  --idle-seconds N     no new prefill or decode log line for this long counts as stalled (default 60)
  --keep-running       leave the server up at the end instead of stopping it
Profile variables are passed through untouched: MODEL, DCP_SIZE, GPU_MEM_UTIL, MAX_BATCHED_TOKENS,
MAX_NUM_SEQS. PYTHON overrides the interpreter that runs bench_matrix.py.
EOF
}

lengths=128000,256000
requests=1
source_file=rfc9293.txt
idle_limit=60
keep_running=0
out=
while [ $# -gt 0 ]; do
    case $1 in
        --lengths) lengths=$2; shift 2 ;;
        --requests) requests=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        --source) source_file=$2; shift 2 ;;
        --idle-seconds) idle_limit=$2; shift 2 ;;
        --keep-running) keep_running=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

LIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${SERVER_DIR:-$(dirname "$LIB")}
PYTHON=${PYTHON:-/opt/conda/bin/python}
out=${out:-results/longctx-$(date +%Y%m%d-%H%M%S)}
[ -x "$BASE/dsctl.sh" ] || { echo "No dsctl.sh in $BASE; set SERVER_DIR" >&2; exit 2; }
cd "$BASE" || exit 2
mkdir -p "$out"

say() { echo "$(date -Is) $*" | tee -a "$out/probe.log"; }
# Seconds in a server log line's "[YYYY-MM-DD HH:MM:SS" stamp.
stamp_seconds() { sed -E 's/^\[([0-9-]+ [0-9:]+).*/\1/' | xargs -I{} date -d {} +%s; }

# The engine writes one log per start; the newest is the running server's.
server_log() { ls -t logs/sglang-*.log logs/vllm-*.log 2>/dev/null | head -n 1; }

# Python stacks from every rank. py-spy and the engine's own watchdog dump both need
# CAP_SYS_PTRACE, which these containers lack, but SGLang installs faulthandler, so SIGABRT makes
# each scheduler print its stack into the server log.
dump_stacks() {
    local i p
    for i in $(seq 0 "$(( ${DCP_SIZE:-${TP_SIZE:-8}} - 1 ))"); do
        p=$(pgrep -f "^sglang::scheduler_TP$i( .*)?\$" | head -n 1)
        say "  stack TP$i pid=${p:-none}"
        [ -n "$p" ] && kill -ABRT "$p"
        sleep 3
    done
}

# Did the answers contain the planted records? The prompt generator stores them under "expected"
# in the dataset's manifest, not in the prompt rows themselves.
check_answers() {
    "$PYTHON" - "$1" <<'EOF'
import json, pathlib, sys
run = pathlib.Path(sys.argv[1])
expected = {}
for manifest in run.glob("ctx/manifest.json"):
    expected = json.loads(manifest.read_text(encoding="utf-8")).get("expected", expected)
answers = sorted(run.glob("ctx-*/c*-requests.jsonl"))
if not expected or not answers:
    print("no answer recorded")
    sys.exit(1)
bad = 0
for path in answers:
    for line in path.open(encoding="utf-8"):
        got = json.loads(line).get("content") or ""
        missing = [v for v in expected.values() if v not in got]
        if missing:
            bad += 1
            print(f"missing {','.join(missing)} in {path.name}")
print(f"{len(expected)} records, all present" if not bad else f"{bad} wrong answers")
sys.exit(1 if bad else 0)
EOF
}

failed=0
for target in $(echo "$lengths" | tr ',' ' '); do
    if ! ./dsctl.sh status | grep -q '^UP:'; then
        say "start target=$target"
        ./dsctl.sh start > "$out/start-$target.log" 2>&1 || {
            say "FAIL start target=$target (see $out/start-$target.log)"
            failed=1
            continue
        }
        ./dsctl.sh test >> "$out/start-$target.log" 2>&1 || say "WARN short test did not pass"
    fi
    log=$(server_log)
    from_line=$(wc -l < "$log")
    say "RUN target=$target requests=$requests server_log=$log"

    (cd "$LIB" && exec "$PYTHON" -u bench_matrix.py --output "$BASE/$out/$target" \
        --short-levels "" --context-source "$source_file" --context-targets "$target" \
        --context-levels 1 --context-requests "$requests") > "$out/$target.log" 2>&1 &
    bench=$!

    stalled=0 idle=0
    while kill -0 "$bench" 2>/dev/null; do
        sleep 10
        progress=$(tail -n "+$((from_line + 1))" "$log" | grep -E 'Prefill batch|Decode batch' | tail -n 1)
        newest=$(tail -n "+$((from_line + 1))" "$log" | grep -E '^\[20' | tail -n 1)
        [ -n "$progress" ] || continue
        idle=$(( $(echo "$newest" | stamp_seconds) - $(echo "$progress" | stamp_seconds) ))
        [ "$idle" -ge "$idle_limit" ] && { stalled=1; break; }
    done

    if [ "$stalled" = 1 ]; then
        # An exception already in the log means the engine is unwinding, not spinning on a kernel:
        # the traceback is the diagnosis and the stacks would only show the shutdown path.
        if tail -n "+$((from_line + 1))" "$log" | grep -qE 'OutOfMemoryError|Scheduler hit an exception'; then
            say "FAIL target=$target raised after ${idle}s idle:"
            say "  last progress: ${progress:0:160}"
            # The engine's watchdog also logs failed py-spy attempts; the exception is the point.
            tail -n "+$((from_line + 1))" "$log" | grep -E '^[A-Za-z_.]+(Error|Exception):' |
                head -n 1 | sed 's/^/  /' | tee -a "$out/probe.log"
        else
            say "FAIL target=$target stalled ${idle}s with no exception: a kernel is still running."
            say "  last progress: ${progress:0:160}"
            command -v mx-smi > /dev/null && mx-smi | grep -oE '[0-9]+%  ' | tr '\n' ' ' |
                tee -a "$out/probe.log"
            echo
            say "  re-run this length with MACA_LAUNCH_BLOCKING=1 CUDA_LAUNCH_BLOCKING=1 to name the kernel"
            dump_stacks
        fi
        failed=1
        kill "$bench" 2>/dev/null
        wait "$bench" 2>/dev/null
        ./dsctl.sh stop >> "$out/probe.log" 2>&1
        continue
    fi

    wait "$bench"
    if [ $? != 0 ]; then
        say "FAIL target=$target benchmark exited nonzero; tail of $out/$target.log:"
        tail -n 3 "$out/$target.log" | sed 's/^/  /' | tee -a "$out/probe.log"
        failed=1
        continue
    fi
    verdict=$(check_answers "$out/$target") || failed=1
    seconds=$(sed -nE 's/.*"first_answer_p50_seconds": ([0-9.]+).*/\1/p' \
        "$out/$target"/ctx-*/c*-summary.json | tail -n 1)
    say "DONE target=$target first_answer=${seconds:-?}s $verdict"
done

[ "$keep_running" = 1 ] || ./dsctl.sh stop >> "$out/probe.log" 2>&1
say "$([ "$failed" = 0 ] && echo PASS || echo FAIL) results in $out"
exit "$failed"
