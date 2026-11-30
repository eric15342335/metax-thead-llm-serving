# GLM 5.3 Flash on eight ZW810: the two profiles kept after the 22 November experiments.
#  1. Throughput: baseline (0.86 static) + --mamba-radix-cache-strategy extra_buffer_lazy;
#     short C1 (4,096 cap) and C256 (4,096 cap), three replicates each.
#  2. Long context: 0.79 static, 160 Mamba slots, 4,096-token chunks, prefill graphs off,
#     900 s watchdog; single requests ramped 256K -> 512K -> 768K -> 999,392 -> 1,048,000
#     chat tokens. ppu-smi sampled every second; any PPU at or above 93,389 MiB (95%)
#     during a context case stops the server and ends the ramp. VRAM_LIMIT=off only logs,
#     so the ramp runs until a request or the server fails.
#  3. sweep: the throughput profile at C1-C256 after a warm-up wave (see phase_sweep).
#  4. soak: back-to-back waves on the server already running, kept as one log line each
#     (see phase_soak). Every phase that starts a server stops the previous one first.
# Usage, from the run folder: [PHASES="lazy ctx1m"] bash profiles.sh WAIT_PID OLD_LAUNCHER_PID
# (an earlier sweep to let finish, and the running server's launcher; both optional)
set -eu
set -C
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
base=/root/glm-ppu-validation
ram=$base/model-ram-glm-20261122-143629
keeper=7805
api=http://127.0.0.1:8000
repo=$PWD/inputs
limit=${VRAM_LIMIT:-93389}  # MiB, or off
log() { printf '%s %s\n' "$(date -Is)" "$*"; }
live() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null) || return 1; [[ -n $s && $s != Z* ]]; }

stop_server() {
  local pids workers i busy
  pids=$(pgrep -f '^[^ ]*/python[0-9.]* -m sglang.launch_server ' || true)
  workers=$(ps -eo pid=,comm= | awk '$2 ~ /^sglang::/ {print $1}')
  log "Stopping SGLang $pids (workers: $(echo $workers))"
  [[ -z $pids ]] || kill -TERM $pids
  for ((i=0; i<120; i++)); do
    busy=0
    for pid in $pids $workers ${launcher:-}; do if live "$pid"; then busy=1; fi; done
    ((busy)) || break
    sleep 2
  done
  ((busy==0)) || { log 'SGLang processes still alive after 240 s; stopping here'; exit 1; }
}

start_server() {
  local name=$1 began=$SECONDS
  shift
  stop_server
  kill -0 "$keeper" || { log "RAM keeper $keeper is gone; not loading from shared storage"; exit 1; }
  # The image launcher binds 0.0.0.0:8000 without SO_REUSEADDR, so wait out TIME_WAIT.
  until [[ -z $(ss -Htan '( sport = :8000 )') ]]; do
    ((SECONDS-began < 600)) || { log 'Port 8000 still busy after 600 s'; return 1; }
    sleep 5
  done
  setsid bash -c 'source /usr/local/PPU_SDK/envsetup.sh cuda; export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; unset NCCL_ALGO; exec python3 -B -u "$0" "$@"' \
    "$base/launch_from_ram.py" "$ram" --port 8000 --enable-metrics "$@" > "$name-start.log" 2>&1 < /dev/null &
  launcher=$!
  log "Launching $name: PID $launcher, args $*"
  until curl -fsS -m 4 "$api/health" > /dev/null 2>&1; do
    live "$launcher" || { log "$name launcher exited before health"; return 1; }
    ((SECONDS-began < 3600)) || { log "$name startup exceeded one hour"; return 1; }
    sleep 15
  done
  log "$name healthy after $((SECONDS-began)) s"
  mkdir "$name"
  curl -fsS "$api/get_server_info" > "$name/server-info.json"
}

run_case() {
  local data=$1 level=$2 cap=$3 result=$4
  curl -fsS -m 30 -X POST "$api/flush_cache" > "$result-flush.txt" || { log "FAILED flush $result"; return 1; }
  log "Case $result"
  python3 -B "$repo/lib/serving_sweep.py" --dataset "$data" --output "$result" --concurrency "$level" --max-output-tokens "$cap" --effort max || { log "FAILED $result"; return 1; }
}

while live "${1:-0}"; do sleep 10; done
launcher=${2:-}

lazy_flags=(--mem-fraction-static 0.86 --server-arg=--mamba-radix-cache-strategy --server-arg=extra_buffer_lazy)

# 1. Throughput profile
phase_lazy() {
start_server lazy "${lazy_flags[@]}"
# Exact chat-template prompts for the long-context ramp; tokenizer only, outside timed cases.
python3 -B "$repo/lib/prepare_context_cases.py" --source "$repo/projects/deepseek/results/rfc9293.txt" \
  --output exact-context --targets 262144,524288,786432,999392,1048000 --exact-chat > exact-prepare.log 2>&1 \
  || log 'Exact prompt calibration failed'
for rep in 1 2 3; do
  run_case baseline/short-c1.jsonl 1 4096 "lazy/short-c1-r$rep" || true
  run_case baseline/short-c256.jsonl 256 4096 "lazy/short-c256-r$rep" || true
done
stop_server
}

# 3. Warm concurrency sweep on the throughput profile: one unmeasured C256 wave first
#    (it drains through every decode batch size), then each level with max(16, C)
#    requests built like the baseline datasets, 4,096-token cap, reasoning effort max.
phase_sweep() {
start_server sweep "${lazy_flags[@]}"
python3 -B - "$repo/projects/deepseek/benchmarks/real_queries_20261027.jsonl" <<'PY'
import json
import sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
for level in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    name = f"sweep-c{level}"
    with Path("sweep", name + ".jsonl").open("x") as dataset:
        for index in range(max(16, level)):
            row = dict(rows[index % len(rows)])
            row["prompt"] = f"Run {name}, request {index}: " + row["prompt"]
            print(json.dumps(row), file=dataset)
PY
run_case baseline/short-c256.jsonl 256 4096 sweep/warmup-c256 || true
for level in 1 2 4 8 16 32 64 128 256; do
  run_case "sweep/sweep-c$level.jsonl" "$level" 4096 "sweep/c$level" || true
done
log 'Sweep server left running'
}

# 2. Long-context profile
#    CTX_FRACTION (default 0.79) sets the static fraction; CTX_NAME names the result folder.
phase_ctx1m() {
local ctx=${CTX_NAME:-ctx1m}
start_server "$ctx" --mem-fraction-static "${CTX_FRACTION:-0.79}" --server-arg=--max-mamba-cache-size --server-arg=160 \
  --server-arg=--chunked-prefill-size --server-arg=4096 --server-arg=--disable-prefill-cuda-graph \
  --server-arg=--watchdog-timeout --server-arg=900
[[ -r exact-context/manifest.json ]] || { log 'No exact prompts; long-context ramp skipped'; exit 1; }
for spec in 262144:16384 524288:16384 786432:16384 999392:16384 1048000:576; do
  IFS=: read -r target cap <<< "$spec"
  result=$ctx/exact-$target
  ( while :; do
      sample=$(timeout 3 ppu-smi --query-ppu=index,memory.used --format=csv,noheader,nounits) || { sleep 1; continue; }
      printf '%s %s\n' "$(date -Is)" "$(tr '\n' ';' <<< "$sample")"
      if [[ $limit != off ]] && awk -F, -v l="$limit" 'NF==2 && $2+0>=l {hit=1} END {exit !hit}' <<< "$sample"; then
        echo "STOP: VRAM reached $limit MiB"
        pkill -TERM -f '^[^ ]*/python[0-9.]* -m sglang.launch_server '
        exit 0
      fi
      sleep 1
    done ) > "$result-vram.log" 2>&1 &
  guard=$!
  run_case "exact-context/context-$target.jsonl" 1 "$cap" "$result" || true
  kill "$guard" 2>/dev/null || true
  wait "$guard" 2>/dev/null || true
  peak=$(grep -o -E ', [0-9]+' "$result-vram.log" | tr -d ', ' | sort -n | tail -1)
  log "Peak VRAM during $result: ${peak:-unknown} MiB"
  if grep -q STOP "$result-vram.log"; then log "VRAM guard stopped the server during $result"; break; fi
  curl -fsS -m 5 "$api/health" > /dev/null || { log "Server unhealthy after $result"; break; }
done
}

# 4. Soak: C${SOAK_LEVEL:-32} waves (4,096-token cap, reasoning effort max, cache flushed
#    first) on the server already running, back to back, until a file named STOP appears
#    in the run folder or the server fails health checks for five minutes. Each wave runs
#    in its own temporary folder, deleted once the wave's summary line is logged.
phase_soak() {
local level=${SOAK_LEVEL:-32} data=$PWD/${SOAK_DATA:-sweep/sweep-c32.jsonl} wave=0 misses tmp
log "Soak: C$level waves from $data until $PWD/STOP exists"
until [[ -e STOP ]]; do
  misses=0
  until curl -fsS -m 5 "$api/health" > /dev/null 2>&1; do
    ((++misses < 5)) || { log "Server unhealthy for five minutes after $wave waves; soak stopped"; return 1; }
    sleep 60
  done
  wave=$((wave+1))
  tmp=$(mktemp -d -p "$base/tmp" soak.XXXXXX)
  if run_case "$data" "$level" 4096 "$tmp/wave" > "$tmp/run.log" 2>&1; then
    log "Wave $wave: $(python3 -B -c 'import json, sys
s = json.load(open(sys.argv[1]))
print("%s tok/s, TPOT p50 %.1f ms, first text p50 %.2f s, %d done, %d capped" % (
    format(round(s["output_tokens_per_second"]), ","), s["estimated_tpot_p50_seconds"] * 1000,
    s["first_generated_text_p50_seconds"], s["completed"], s["output_limit_reached"]))' \
      "$tmp/wave/c$level-summary.json")"
  else
    log "Wave $wave FAILED: $(tail -1 "$tmp/run.log")"
  fi
  rm -rf "$tmp"
done
rm -f STOP  # the stop request has been acted on
log "Soak stopped by request after $wave waves"
}

for phase in ${PHASES:-lazy ctx1m}; do "phase_$phase"; done
log PROFILES_DONE
