## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 65 | 0.13 | 0.20 | 0.53 | 14.9 | 67.1 | 15.1 | 7.8 |  |
| 2 | 16 | 119 | 0.23 | 0.38 | 2.11 | 14.8 | 67.4 | 17.0 | 8.0 |  |
| 4 | 16 | 223 | 0.43 | 0.39 | 0.63 | 17.0 | 58.7 | 17.4 | 9.2 |  |
| 8 | 16 | 443 | 0.87 | 0.54 | 0.67 | 17.0 | 58.8 | 17.1 | 9.2 |  |
| 16 | 32 | 691 | 1.35 | 1.40 | 2.65 | 20.2 | 49.5 | 20.3 | 11.9 |  |
| 32 | 64 | 1,249 | 2.44 | 1.23 | 2.05 | 23.2 | 43.0 | 23.3 | 13.1 |  |
| 64 | 128 | 1,805 | 3.54 | 2.26 | 4.05 | 30.3 | 33.0 | 31.7 | 18.1 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,991 | 1 | 4 | 3.28 | 9.60 | 15.0 | 66.5 | 14 | 4/4 |  |
| 31,991 | 2 | 4 | 5.08 | 11.57 | 29.8 | 33.6 | 17 | 4/4 |  |
| 31,991 | 4 | 4 | 8.60 | 17.51 | 128.6 | 7.8 | 15 | 4/4 |  |
