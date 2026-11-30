#!/usr/bin/env bash
# GLM context x concurrency benchmark against the running server (lib/serving_sweep.py, reasoning low,
# 256-token output cap). Every request starts with a distinct line, so prefix caching cannot reuse a
# previous request's prompt. Writes only under bench/bench-<time>/.
set -euo pipefail
cd /root/deepseek-w8a8/bench
out=bench-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
PY=/opt/conda/bin/python
$PY prepare_context_cases.py --source rfc9293.txt --output "$out/ctx" --targets 4000,16000,64000,120000
$PY -I - "$out" <<'PYEOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
topics = ["TCP slow start", "the TCP three-way handshake", "TCP congestion avoidance",
          "TCP fast retransmit", "the TCP sliding window", "TCP keepalive",
          "Nagle's algorithm", "TCP selective acknowledgment"]
with (out / "short.jsonl").open("w", encoding="utf-8") as f:
    for topic in topics:
        f.write(json.dumps({"prompt": f"Explain {topic} in about 150 words."}) + "\n")
for target in (4000, 16000, 64000, 120000):
    prompt = json.loads((out / "ctx" / f"context-{target}.jsonl").read_text(encoding="utf-8"))["prompt"]
    # One dataset per concurrency level: a level must not reuse another level's cached prompts.
    for level in (1, 2, 4):
        with (out / f"ctx{target}-c{level}.jsonl").open("w", encoding="utf-8") as f:
            for k in range(4):
                f.write(json.dumps({"prompt": f"Run c{level}, request {k + 1} of 4. " + prompt}) + "\n")
PYEOF
# Short prompts are shorter than one KV block, so the prefix cache cannot reuse them across levels.
$PY serving_sweep.py --dataset "$out/short.jsonl" --output "$out/short" --concurrency 1,2,4 \
    --max-output-tokens 256 2>&1 | grep -E "COMPLETED|Error|error" | cut -c1-120
for target in 4000 16000 64000 120000; do
    for level in 1 2 4; do
        $PY serving_sweep.py --dataset "$out/ctx$target-c$level.jsonl" --output "$out/ctx$target-c$level" \
            --concurrency "$level" --max-output-tokens 256 2>&1 | grep -E "COMPLETED|Error|error" | cut -c1-120
    done
done
echo "$out"
