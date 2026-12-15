## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 67 | 0.13 | 0.17 | 0.20 | 14.5 | 69.0 | 14.6 | 7.6 |  |
| 2 | 16 | 116 | 0.23 | 0.31 | 0.32 | 16.6 | 60.3 | 16.7 | 8.8 |  |
| 4 | 16 | 213 | 0.42 | 0.32 | 0.33 | 18.1 | 55.2 | 18.3 | 9.6 |  |
| 8 | 16 | 350 | 0.69 | 0.34 | 0.35 | 21.9 | 45.7 | 22.3 | 11.5 |  |
| 16 | 32 | 595 | 1.16 | 0.34 | 0.35 | 26.3 | 38.1 | 26.3 | 13.8 |  |
| 32 | 64 | 928 | 1.81 | 0.35 | 0.37 | 33.8 | 29.5 | 33.9 | 17.6 |  |
| 64 | 128 | 1,299 | 2.54 | 0.48 | 0.59 | 48.3 | 20.7 | 48.5 | 25.2 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,991 | 1 | 4 | 5.60 | 11.84 | 14.6 | 68.4 | 11 | 4/4 |  |
| 31,991 | 2 | 4 | 5.96 | 15.24 | 47.0 | 21.3 | 12 | 4/4 |  |
| 31,991 | 4 | 4 | 14.80 | 26.35 | 180.6 | 5.5 | 10 | 4/4 |  |
