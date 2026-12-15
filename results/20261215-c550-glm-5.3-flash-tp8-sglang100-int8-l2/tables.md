## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 52 | 0.10 | 0.21 | 0.91 | 18.4 | 54.4 | 18.5 | 9.6 |  |
| 2 | 16 | 93 | 0.18 | 0.31 | 1.10 | 20.4 | 49.1 | 21.8 | 10.7 |  |
| 4 | 16 | 168 | 0.33 | 0.41 | 0.42 | 23.0 | 43.4 | 23.1 | 12.2 |  |
| 8 | 16 | 302 | 0.59 | 0.39 | 0.41 | 25.8 | 38.8 | 26.0 | 13.6 |  |
| 16 | 32 | 479 | 0.94 | 0.55 | 0.67 | 32.4 | 30.9 | 32.4 | 17.1 |  |
| 32 | 64 | 759 | 1.48 | 0.48 | 0.62 | 41.3 | 24.2 | 41.4 | 21.6 |  |
| 64 | 128 | 1,130 | 2.21 | 0.85 | 1.29 | 54.7 | 18.3 | 55.8 | 29.0 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,010 | 1 | 4 | 4.51 | 4.52 | 19.0 | 52.7 | 11 | 4/4 |  |
| 32,010 | 2 | 4 | 4.83 | 8.40 | 78.9 | 12.7 | 11 | 4/4 |  |
| 32,010 | 4 | 4 | 11.76 | 17.67 | 125.2 | 8.0 | 13 | 4/4 |  |
