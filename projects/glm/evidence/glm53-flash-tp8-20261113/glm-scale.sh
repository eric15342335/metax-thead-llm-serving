#!/usr/bin/env bash
# One-off context and concurrency checks on the running GLM server (eager); writes results only.
set -euo pipefail
cd /root/deepseek-w8a8/bench
out=scale-$(date +%Y%m%d-%H%M%S); mkdir "$out"
PY=/opt/conda/bin/python
$PY prepare_context_cases.py --source rfc9293.txt --output "$out/ctx" --targets 16000,120000
for t in 16000 120000; do
    $PY serving_sweep.py --dataset "$out/ctx/context-$t.jsonl" --output "$out/ctx-$t" --concurrency 1 --max-output-tokens 2000 2>&1 | tail -1
    $PY -I -c 'import json,sys; r=json.loads(open(sys.argv[1]).readline()); print("ANSWER", r.get("content") or r.get("text") or {k: v for k, v in r.items() if k != "reasoning"})' "$out/ctx-$t/"*requests.jsonl
done
for p in "Explain TCP slow start in about 150 words." "Explain the TCP three-way handshake in about 150 words." \
         "Explain TCP congestion avoidance in about 150 words." "Explain TCP fast retransmit in about 150 words."; do
    $PY -I -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1]}))' "$p"
done > "$out/short4.jsonl"
$PY serving_sweep.py --dataset "$out/short4.jsonl" --output "$out/conc" --concurrency 1,2,4 --max-output-tokens 256 2>&1 | tail -3
echo "$out"
