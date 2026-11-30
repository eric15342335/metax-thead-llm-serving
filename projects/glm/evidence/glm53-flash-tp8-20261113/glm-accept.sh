#!/usr/bin/env bash
# One-off Phase 6 acceptance requests against the running GLM server; writes raw responses only.
set -euo pipefail
cd /root/deepseek-w8a8/bench
out=accept-$(date +%Y%m%d-%H%M%S); mkdir "$out"
PY=/opt/conda/bin/python
$PY prepare_context_cases.py --source rfc9293.txt --output "$out/ctx" --targets 3000
body() { # name, max_tokens, prompt-file
    $PY -I -c 'import json,sys; print(json.dumps({"model":"glm-5.3-flash-w8a8","temperature":0,"max_tokens":int(sys.argv[1]),"logprobs":True,"chat_template_kwargs":{"reasoning_effort":"low"},"messages":[{"role":"user","content":open(sys.argv[2]).read()}]}))' "$2" "$3" > "$out/$1.req.json"
    s=$(date +%s.%N)
    curl -sS --noproxy '*' -H 'Content-Type: application/json' -d @"$out/$1.req.json" http://127.0.0.1:8000/v1/chat/completions > "$out/$1.resp.json"
    echo "$1 $(echo "$(date +%s.%N) - $s" | bc) s"
}
printf 'Compute 1234 * 5678. Reply with only the integer.' > "$out/arith.txt"
printf 'List the first 25 prime numbers in increasing order, separated by commas, and nothing else.' > "$out/primes.txt"
$PY -I -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["prompt"], end="")' "$out/ctx/context-3000.jsonl" > "$out/retrieval.txt"
body arith 1024 "$out/arith.txt"
body primes 1024 "$out/primes.txt"
body retrieval 1000 "$out/retrieval.txt"
for i in 1 2; do body "arith-repeat$i" 1024 "$out/arith.txt"; done
echo "$out"
