## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 64 | 0.13 | 0.19 | 0.20 | 15.2 | 65.9 | 15.2 | 7.9 |  |
| 2 | 16 | 124 | 0.24 | 0.36 | 0.38 | 15.5 | 64.6 | 15.6 | 8.3 |  |
| 4 | 16 | 210 | 0.41 | 0.36 | 0.37 | 18.3 | 54.5 | 18.4 | 9.7 |  |
| 8 | 16 | 413 | 0.81 | 0.36 | 0.37 | 18.7 | 53.4 | 18.7 | 9.9 |  |
| 16 | 32 | 657 | 1.28 | 0.38 | 0.39 | 23.6 | 42.3 | 23.6 | 12.5 |  |
| 32 | 64 | 1,129 | 2.21 | 0.38 | 0.39 | 27.6 | 36.2 | 27.7 | 14.5 |  |
| 64 | 128 | 1,621 | 3.17 | 0.42 | 0.45 | 38.7 | 25.9 | 38.9 | 20.1 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,991 | 1 | 4 | 3.66 | 4.49 | 15.3 | 65.4 | 18 | 4/4 |  |
| 31,991 | 2 | 4 | 5.61 | 7.40 | 32.2 | 31.1 | 22 | 4/4 |  |
| 31,991 | 4 | 4 | 9.68 | 14.26 | 71.7 | 13.9 | 23 | 4/4 |  |
