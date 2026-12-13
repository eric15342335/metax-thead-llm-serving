# Qwen3.8-Flash-Next benchmark, 17 November 2026: 250K prompts with 2 and 4 clients

This run fills the two cases that the [partial run](../20261117-ppu-zw810-qwen3.8-flash-next-bench-1813/README.md) did not reach.
- Started at 23:10 (UTC+8).
- It used the same server, launch, RAM copy and tool versions (SHA-256 identical, see [manifest.json](manifest.json)).
- The prompts are byte-identical to that run's: `ctx/context-250000.jsonl` matches.
- Arguments: `--short-levels '' --context-source rfc9293.txt --context-targets 250000 --context-levels 2,4`. Other settings were defaults: 4 requests per case, output capped at 256 tokens.

## Results

| Prompt tokens | Clients | Prefill (input tok/s) | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Wall time (s) | Retrieval correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 249,361 | 1 (earlier run) | 14,409 | 16.86 | 16.88 | 9.2 | 69 | 4/4 |
| 249,361 | 2 | 7,595 | 49.48 | 66.24 | 348.5 | 131 | 4/4 |
| 249,361 | 4 | 7,680 | 81.51 | 124.18 | 828.2 | 130 | 4/4 |

There were no preemptions, and the prefix cache did not hit (0 of 997,444 prompt tokens).

**Concurrency halves the prefill rate at 250K.** Below 250K, more clients raised the prefill rate, from 14.8K to 17.8K tok/s at 64K. At 250K it falls from 14.4K to 7.6K tok/s with 2 or 4 clients. Four requests take 130 s concurrently, compared with 69 s one at a time.

Average PPU utilization fell to 59–73%, from 90–93% over the earlier run, so the devices sat partly idle. The cause is not yet identified.

**Practical consequence:** for prompts near 250K, one request at a time finishes all of them sooner. With 2 or more concurrent 250K prompts, each one waits about 50–80 s for its first token.

The combined [tables.md](tables.md) and [context.png](context.png) cover all 15 long-context cases from both runs. The chart header shows the first run's start time, because `lib/plot_bench.py` reads it from its first input.

## Devices (`ppu-smi`, 27 samples)

| PPU | Memory used (MiB of 98,304) | PPU util | Memory util | Power mean / max (W) | Temp max (°C) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 89,507 | 59% | 91% | 204 / 220 | 38 |
| 1 | 89,507 | 71% | 91% | 201 / 215 | 33 |
| 2 | 89,507 | 69% | 91% | 201 / 217 | 37 |
| 3 | 89,507 | 73% | 91% | 204 / 219 | 39 |

## Equivalent cost at Alibaba Cloud list price

The rates are the same as in the earlier report: ¥0.8 per million input tokens and ¥2.7 per million output tokens.
- 250K prompts with 2 clients: ¥21.9 per hour (¥0.36 per minute).
- 250K prompts with 4 clients: ¥22.1 per hour (¥0.37 per minute).
- For comparison, 1 client was ¥41.5 per hour.

## Files

- [tables.md](tables.md), `concurrency.png/.svg` and `context.png/.svg` come from `lib/plot_bench.py results/bench-20261117-181304 results/bench-20261117-231057 --output results/bench-20261117-231057 --utc-offset-hours 8`.
- `ctx-250000/c*-summary.json`, [manifest.json](manifest.json) and the run log [../bench-20261117-231057.log](run.log) are tracked.
- The request records, Prometheus snapshots, prompts and `telemetry.log` are git-ignored. Their SHA-256 hashes are in `../../raw-files.sha256`.
