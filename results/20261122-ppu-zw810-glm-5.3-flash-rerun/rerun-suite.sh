# Rerun of the 22 November ZW810 Phase 0 baseline workloads (baseline-suite.sh and the
# 32K prefix pairs of baseline-context.sh), same datasets, caps, effort and replicates.
# Run from the run folder; ./inputs links to the uploaded tools and corpora.
set -eu
set -C
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
url=http://127.0.0.1:8000
curl -fsS --max-time 5 "$url/health" > /dev/null
repo=$PWD/inputs
mkdir baseline
curl -fsS "$url/get_server_info" > baseline/server-info.json
python3 -B - "$repo/projects/deepseek/benchmarks/real_queries_20261027.jsonl" <<'PY'
import json
import sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
for name, count in (("short-c1", 16), ("short-c1-long", 4), ("short-c256", 256)):
    with Path("baseline", name + ".jsonl").open("x") as dataset:
        for index in range(count):
            row = dict(rows[index % len(rows)])
            row["prompt"] = f"Run {name}, request {index}: " + row["prompt"]
            print(json.dumps(row), file=dataset)
PY
retractions() {
  # Sample the TP0 retraction gauge while C256 runs; log only, never stop the server.
  while kill -0 "$1" 2>/dev/null; do
    sample=$(curl -fsS -m 3 "$url/metrics" | awk '/^sglang:num_retracted_reqs[{]/ && /tp_rank="0"/') || true
    printf '%s %s\n' "$(date -Is)" "$sample"
    sleep 1
  done
}
sweep() {
  local dataset=$1 level=$2 cap=$3 result=$4
  curl -fsS --max-time 30 -X POST "$url/flush_cache" > "$result-flush.txt" || return
  python3 -B "$repo/lib/serving_sweep.py" --dataset "$dataset" --output "$result" --concurrency "$level" --max-output-tokens "$cap" --effort max &
  local pid=$!
  if ((level > 1)); then retractions "$pid" > "$result-retractions.log" & fi
  wait "$pid"
}
for rep in 1 2 3; do
  for case in short-c1:1:4096 short-c1-long:1:16384 short-c256:256:4096; do
    IFS=: read -r name level cap <<< "$case"
    sweep "baseline/$name.jsonl" "$level" "$cap" "baseline/$name-r$rep" || echo "FAILED $case replicate $rep"
  done
done
python3 -B "$repo/lib/prepare_context_cases.py" --source "$repo/projects/deepseek/results/rfc9293.txt" --output baseline/contexts --targets 32768
collect() {
  python3 -B "$repo/lib/serving_sweep.py" --dataset baseline/contexts/context-32768.jsonl --output "baseline/$1" --concurrency 1 --max-output-tokens 16384 --effort max
}
for rep in 1 2 3; do
  if curl -fsS --max-time 30 -X POST "$url/flush_cache" > "baseline/prefix-r$rep-flush.txt" && collect "prefix-cold-r$rep"; then
    collect "prefix-warm-r$rep" || echo "FAILED prefix warm $rep"
  fi
done
echo SUITE_DONE
