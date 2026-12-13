# Qwen3.8-27B BF16 on 4x MetaX C550: speculative decoding on vs. off

Two benchmark runs of the same server profile (`projects/deepseek/server/models/qwen3.8-27b.env`),
one with MTP speculative decoding and one without, on 1 December 2026. The question the runs
answer: at which concurrency does the draft model stop paying for itself?

## What ran

Both runs used SGLang 0.5.19+512ddff883.maca3.10.1.13 on MACA 3.10.1, four MetaX C550 cards,
tensor parallel 4, BF16 weights, BF16 KV cache and BF16 recurrent state, a 262,144-token context
and 128 running requests. Reasoning effort was `low` on every request.

| | Run A (`spec/`) | Run B (`nospec/`) |
| --- | --- | --- |
| Speculative decoding | NEXTN, 3 steps, top-k 1, 4 draft tokens, `--enable-linear-replayssm-spec` | off (`SPEC=0`) |
| KV cache the server holds | 1,225,785 tokens | 1,430,528 tokens |
| Per-card memory after the run | 60,636 / 60,548 / 60,548 / 60,548 MiB of 65,536 | 54,438 / 54,352 / 54,352 / 54,352 MiB of 65,536 |
| Short sweep | 1, 2, 4, 8, 16, 32, 64, 128 clients, 512-token output cap | same |
| Context stages | 4,000 / 16,000 / 64,000 / 131,072 / 260,000 tokens, 1, 2, 4 clients each, 256-token cap | 4,000 / 131,072 / 260,000, same levels and cap |

The draft model costs 204,743 tokens of KV pool, 14.3% of run B's pool.

Run A's context stages are split over two folders because the first attempt at 262,144 tokens was
rejected: that figure is prompt plus completion, and the generated prompt plus the 256-token cap
came to 262,149 tokens. The stage was rerun at 260,000 tokens into `spec/matrix-ctx260k/`.

## Result

Speculative decoding wins below 32 clients and loses above it.

| Clients | Total output, spec on | spec off | Per-request decode, spec on | spec off |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 97 | 74 | 98.1 | 75.7 |
| 8 | 540 | 472 | 74.8 | 59.9 |
| 16 | 878 | 856 | 59.8 | 54.6 |
| 32 | 1,272 | 1,498 | 43.7 | 48.7 |
| 128 | 1,986 | 2,862 | 17.3 | 28.3 |

Figures in tokens per second. Total output is SGLang's `output_throughput`; per-request decode is
1 ÷ median TPOT.

The crossover is between 16 and 32 clients on both measures. At one client speculative decoding is
worth 31% more output; at 128 clients it costs 31%. The reason is the accepted draft length: 2.33
to 2.55 tokens per step on short prompts, where a batch of 128 already keeps the cards busy, so the
extra draft work displaces real decoding.

On long prompts the accepted length rises to 3.23 to 3.59, and one client at 259,635 tokens decodes
at 87.2 tok/s with speculation against 49.9 without. Prefill pays for that: time to first token at
the same prompt is 150.0 s with speculation and 141.3 s without.

Long-context latency is prefill-bound in both runs. One client's time to first token goes 0.63 s at
4,075 tokens, 15.37 s at 63,946, 46.42 s at 131,048, 150.00 s at 259,635 (run A). Four clients at
259,635 tokens wait 373.2 s.

Neither run retracted or preempted a request, and neither logged an error.

## Reading the numbers

- `overlay/` overlays the two runs' short sweeps on one concurrency chart, with each run's own KV
  pool in the footnote. `overlay/tables.md` has every column of both runs.
- `spec/plots/` and `nospec/plots/` hold each run on its own, including the long-context chart.
- The "Preemptions / retractions" column is empty: the `.prom` snapshots carry no counter the
  plotter recognises. The server logs report zero retractions for both runs, so no run hit the
  limit; the column is unfilled, not zero-by-measurement.
- "Correct / finished" scores only the requests that stopped on their own. At 259,635 tokens most
  requests ran into the 256-token output cap while still reasoning, so little was left to score.

## Raw records

Per-request JSONL, Prometheus snapshots and the server logs sit beside this file and are
git-ignored. Left on the server, under
`/root/deepseek-w8a8/results/qwen3.8-27b-{spec-20261201-193540,nospec-20261201-204507}/`: the
telemetry logs (18, 28 and 40 MB) and the generated context prompts, plus run B's per-request
JSONL files.

## Commands

The benchmark, run on the server from `/root/deepseek-w8a8`:

```bash
python3 lib/bench_matrix.py --output RESULTS/matrix --effort low \
    --short-levels 1,2,4,8,16,32,64,128 --short-waves 2 --short-min-requests 16 \
    --short-words 400 --short-max-output 512 \
    --context-source rfc9293.txt --context-targets 4000,131072,260000 \
    --context-levels 1,2,4 --context-requests 4 --context-max-output 256
```

The charts, run on the PC from the workspace root:

```powershell
.\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/qwen38/results/bench-20261201-193540/spec/matrix projects/qwen38/results/bench-20261201-193540/nospec/matrix --series "MTP speculative decoding on" --series "off" --output projects/qwen38/results/bench-20261201-193540/overlay --name "Qwen3.8-27B BF16, 4x MetaX C550" --environment "TP4, BF16 KV and SSM state, 262,144-token context, 128 running requests" --utc-offset-hours 8
```

## What this does not settle

The short sweep stops at the profile's own 128-request limit, and total output was still rising
there in both runs, so neither run found the hardware's ceiling. The follow-ups ranked in
`projects/qwen38/research/sglang-launch-options.md` are untouched: the recurrent-state slot divisor,
`extra_buffer_lazy`, and the host-RAM cache ladder.
