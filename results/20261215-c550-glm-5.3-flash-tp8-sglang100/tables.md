## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 54 | 0.11 | 0.06 | 0.76 | 18.2 | 55.0 | 18.2 | 9.3 |  |
| 2 | 16 | 95 | 0.19 | 0.09 | 1.64 | 19.9 | 50.3 | 21.9 | 10.3 |  |
| 4 | 16 | 181 | 0.35 | 0.11 | 0.29 | 21.9 | 45.8 | 22.1 | 11.3 |  |
| 8 | 16 | 339 | 0.66 | 0.13 | 0.13 | 23.5 | 42.6 | 23.6 | 12.1 |  |
| 16 | 32 | 553 | 1.08 | 0.42 | 0.45 | 28.2 | 35.5 | 28.5 | 14.8 |  |
| 32 | 64 | 964 | 1.88 | 0.31 | 0.52 | 32.5 | 30.7 | 32.7 | 17.0 |  |
| 64 | 128 | 979 | 1.91 | 17.45 | 17.67 | 33.6 | 29.8 | 33.8 | 32.0 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,010 | 1 | 4 | 4.27 | 4.29 | 20.5 | 48.8 | 11 | 4/4 |  |
| 32,010 | 2 | 4 | 6.74 | 8.64 | 49.8 | 20.1 | 13 | 4/4 |  |
| 32,010 | 4 | 4 | 11.15 | 16.27 | 107.3 | 9.3 | 15 | 4/4 |  |
