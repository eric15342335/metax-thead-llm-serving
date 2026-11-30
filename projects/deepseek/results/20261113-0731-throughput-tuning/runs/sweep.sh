# usage: bash -s TAG C1 C2 ... ; single wave of C requests per level, prints tok/s, elapsed, TPOT, preemptions
cd /root/deepseek-w8a8/bench
tag=$1; shift
for c in "$@"; do
  head -n "$c" tput/tput-512.jsonl > tput/w$c.jsonl
  NO_PROXY="*" python3 serving_sweep.py --dataset tput/w$c.jsonl --output tput/$tag-w$c --concurrency $c --effort low --max-output-tokens 512 > tput/$tag-w$c.log 2>&1 || { tail -3 tput/$tag-w$c.log; continue; }
  p=$(grep -h "^vllm:num_preemptions_total" tput/$tag-w$c/c$c-before.prom tput/$tag-w$c/c$c-after.prom | awk '{print $2}' | paste -sd' ')
  python3 -c "import json;d=json.load(open('tput/$tag-w$c/c$c-summary.json'));print('$tag',$c,round(d['output_tokens_per_second']),round(d['elapsed_seconds'],1),round(d['estimated_tpot_p50_seconds'],4),'preempt','$p')"
done
