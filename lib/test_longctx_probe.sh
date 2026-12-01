#!/usr/bin/env bash
# Offline checks of longctx_probe.sh: a fake dsctl.sh, a fake bench_matrix.py and a hand-written
# server log stand in for the server. Run from the workspace root in Git Bash or Linux:
#   bash lib/test_longctx_probe.sh
# Writes only under .cache/quality/longctx-probe-tests/; removes nothing. Takes about a minute,
# because the probe polls the server log every 10 s.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
t=$PWD/.cache/quality/longctx-probe-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$t/base/logs" "$t/base/lib" "$t/bin"
bash -n "$here/longctx_probe.sh"

cp "$here/longctx_probe.sh" "$t/base/lib/"
cat > "$t/base/dsctl.sh" << 'EOF'
#!/usr/bin/env bash
case $1 in
    status) echo "${FAKE_STATUS:-UP: http://127.0.0.1:8000/v1}" ;;
    start | test | stop) echo "$1" >> "$FAKE_LOG" ;;
esac
EOF
chmod +x "$t/base/dsctl.sh"

# Appends FAKE_PROGRESS_LINES progress lines to the server log, then either finishes or, with
# FAKE_STALL set, keeps running while the log stays quiet.
cat > "$t/base/lib/bench_matrix.py" << 'EOF'
import json, os, pathlib, sys, time
out = pathlib.Path(sys.argv[sys.argv.index("--output") + 1])
target = sys.argv[sys.argv.index("--context-targets") + 1]
log = pathlib.Path(os.environ["FAKE_SERVER_LOG"])
def stamp(offset=0):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + offset))

# Progress stops two minutes before the newest line, which is what a stall looks like.
with log.open("a", encoding="utf-8") as handle:
    for _ in range(2):
        handle.write(f"[{stamp(-120)} TP0] Prefill batch, #new-token: 4096\n")
    if os.environ.get("FAKE_STALL"):
        handle.write(f"[{stamp()} TP0] KV cache usage: 0.58\n")
        if os.environ.get("FAKE_RAISE"):
            handle.write(f"[{stamp()} TP7] Scheduler hit an exception: x\n")
            handle.write("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.46 GiB\n")
            handle.write(f"[{stamp()}] Pyspy failed (py-spy dump). Error: Permission denied\n")
if os.environ.get("FAKE_STALL"):
    time.sleep(60)
(out / "ctx").mkdir(parents=True, exist_ok=True)
(out / f"ctx-{target}").mkdir(parents=True, exist_ok=True)
# Like prepare_context_cases: the rows hold only prompts, the manifest holds the answers.
(out / "ctx" / f"context-{target}.jsonl").write_text(
    json.dumps({"prompt": "x"}) + "\n", encoding="utf-8"
)
(out / "ctx" / "manifest.json").write_text(
    json.dumps({"expected": {"alpha": "RIVER-8427", "beta": "CEDAR-5193"}}), encoding="utf-8"
)
answer = "no records here" if os.environ.get("FAKE_WRONG") else "RIVER-8427 and CEDAR-5193"
(out / f"ctx-{target}" / "c1-requests.jsonl").write_text(
    json.dumps({"content": answer}) + "\n", encoding="utf-8"
)
(out / f"ctx-{target}" / "c1-summary.json").write_text(
    json.dumps({"first_answer_p50_seconds": 12.5}), encoding="utf-8"
)
EOF

export FAKE_LOG=$t/dsctl-calls.log FAKE_SERVER_LOG=$t/base/logs/sglang-test.log
export PYTHON=${PYTHON:-python3} PATH=$t/bin:$PATH
: > "$FAKE_SERVER_LOG"
command -v "$PYTHON" > /dev/null || { echo "SKIP: no $PYTHON"; exit 0; }

run() { # run NAME EXPECTED_STATUS -- extra env assignments...
    local name=$1 want=$2 status=0
    shift 3
    : > "$FAKE_SERVER_LOG"
    env "$@" bash "$t/base/lib/longctx_probe.sh" --lengths 4000 --idle-seconds 1 \
        --out "results/$name" > "$t/$name.out" 2>&1 || status=$?
    [ "$status" = "$want" ] || {
        echo "FAIL $name: exit $status, wanted $want"
        cat "$t/$name.out"
        exit 1
    }
    echo "ok $name"
}

run correct 0 --
grep -q 'records, all present' "$t/correct.out" || { echo "FAIL: no answer verdict"; cat "$t/correct.out"; exit 1; }
grep -q 'first_answer=12.5s' "$t/correct.out" || { echo "FAIL: no timing"; cat "$t/correct.out"; exit 1; }

run wrong 1 -- FAKE_WRONG=1
grep -q 'missing RIVER-8427' "$t/wrong.out" || { echo "FAIL: wrong answer not reported"; cat "$t/wrong.out"; exit 1; }

# A stall whose log already holds a traceback is reported as a raise, not as a device hang, and no
# stacks are collected.
run raised 1 -- FAKE_STALL=1 FAKE_RAISE=1
grep -q 'raised after' "$t/raised.out" || { echo "FAIL: exception not classified"; cat "$t/raised.out"; exit 1; }
grep -q 'OutOfMemoryError' "$t/raised.out" || { echo "FAIL: error line not shown"; cat "$t/raised.out"; exit 1; }
grep -q 'Pyspy failed' "$t/raised.out" && { echo "FAIL: watchdog noise shown instead of the exception"; exit 1; }
grep -q 'last progress' "$t/raised.out" || { echo "FAIL: no progress line"; cat "$t/raised.out"; exit 1; }
grep -q 'stack TP' "$t/raised.out" && { echo "FAIL: dumped stacks for a Python exception"; exit 1; }

# A stall with a quiet log is the device-hang case: it names the kernel-tracing re-run.
run stalled 1 -- FAKE_STALL=1 DCP_SIZE=1
grep -q 'a kernel is still running' "$t/stalled.out" || { echo "FAIL: hang not classified"; cat "$t/stalled.out"; exit 1; }
grep -q 'MACA_LAUNCH_BLOCKING=1' "$t/stalled.out" || { echo "FAIL: no next step"; cat "$t/stalled.out"; exit 1; }

# A profile that is down is started first, and the run stops the server at the end.
run fromdown 0 -- FAKE_STATUS=DOWN.
grep -qx start "$FAKE_LOG" && grep -qx stop "$FAKE_LOG" || { echo "FAIL: dsctl not driven"; cat "$FAKE_LOG"; exit 1; }

echo "All longctx_probe.sh checks passed ($t)"
