#!/usr/bin/env bash
# Run finite, independent-prefix max-reasoning workloads against a healthy server.
set -euo pipefail
set -C
base=/root/glm-ppu-validation/benchmarks-20261029
source_data=$base/real_queries_20261027.jsonl
collector=$base/serving_sweep.py
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/health > /dev/null

for level in 4 8 16 32 64 128 256; do
    count=$level
    ((count >= 8)) || count=8
    dataset=$base/short-c$level.jsonl
    jq -n -c --slurpfile rows "$source_data" --argjson n "$count" --arg run "$level" \
        'range(0;$n) as $i | $rows[$i % ($rows|length)] |
         .prompt = ("Run " + $run + ", request " + ($i|tostring) + ": " + .prompt)' \
        > "$dataset"
    echo "START short concurrency=$level requests=$count $(date -Is)"
    python3 -B "$collector" --dataset "$dataset" --output "$base/short-c$level" \
        --concurrency "$level" --effort max --max-output-tokens 4096
done

head -n 2 "$source_data" > "$base/natural-two.jsonl"
echo "START short natural completion concurrency=1 $(date -Is)"
python3 -B "$collector" --dataset "$base/natural-two.jsonl" \
    --output "$base/short-natural-c1" --concurrency 1 --effort max \
    --max-output-tokens 16384

python3 -B "$base/prepare_context_cases.py" --source "$base/rfc9293.txt" \
    --output "$base/contexts"
cat "$base/contexts/context-32768.jsonl" "$base/contexts/context-32768.jsonl" \
    > "$base/prefix-repeat.jsonl"
echo "START repeated prefix concurrency=1 $(date -Is)"
python3 -B "$collector" --dataset "$base/prefix-repeat.jsonl" \
    --output "$base/prefix-repeat" --concurrency 1 --effort max \
    --max-output-tokens 2048
for size in 32768 131072 262144 1000000; do
    echo "START context=$size concurrency=1 $(date -Is)"
    python3 -B "$collector" --dataset "$base/contexts/context-$size.jsonl" \
        --output "$base/context-$size-c1" --concurrency 1 --effort max \
        --max-output-tokens 16384
done

capacity=$(grep -m 1 -o 'max_total_num_tokens=[0-9]*' "$base/profile-start.log")
capacity=${capacity#*=}
if ((capacity >= 2050000)); then
    dataset=$base/context-1000000-c2.jsonl
    jq -n -c --slurpfile rows "$base/contexts/context-1000000.jsonl" \
        'range(0;2) as $i | $rows[0] |
         .prompt = ("Independent request " + ($i|tostring) + ": " + .prompt)' \
        > "$dataset"
    echo "START context=1000000 concurrency=2 capacity=$capacity $(date -Is)"
    python3 -B "$collector" --dataset "$dataset" --output "$base/context-1000000-c2" \
        --concurrency 2 --effort max --max-output-tokens 16384
else
    echo "SKIP context=1000000 concurrency=2 capacity=$capacity"
fi

for spec in 131072:8 262144:4; do
    size=${spec%:*}
    level=${spec#*:}
    dataset=$base/context-$size-c$level.jsonl
    jq -n -c --slurpfile rows "$base/contexts/context-$size.jsonl" --argjson n "$level" \
        'range(0;$n) as $i | $rows[0] |
         .prompt = ("Independent request " + ($i|tostring) + ": " + .prompt)' \
        > "$dataset"
    echo "START context=$size concurrency=$level $(date -Is)"
    python3 -B "$collector" --dataset "$dataset" \
        --output "$base/context-$size-c$level" --concurrency "$level" --effort max \
        --max-output-tokens 16384
done
echo "COMPLETE $(date -Is)"
