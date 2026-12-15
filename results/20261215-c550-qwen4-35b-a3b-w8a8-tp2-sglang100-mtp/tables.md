## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 119 | 0.23 | 0.21 | 0.22 | 8.0 | 125.7 | 8.5 | 4.3 |  |
| 2 | 16 | 221 | 0.43 | 0.22 | 0.23 | 8.4 | 118.7 | 9.1 | 4.5 |  |
| 4 | 16 | 361 | 0.71 | 0.24 | 0.38 | 10.3 | 97.1 | 11.6 | 5.5 |  |
| 8 | 16 | 616 | 1.20 | 0.31 | 0.39 | 11.5 | 87.2 | 13.9 | 6.2 |  |
| 16 | 32 | 949 | 1.85 | 0.32 | 0.39 | 15.9 | 63.0 | 18.9 | 8.4 |  |
| 32 | 64 | 1,427 | 2.81 | 0.42 | 0.57 | 20.2 | 49.6 | 24.6 | 10.7 |  |
| 64 | 128 | 1,905 | 3.73 | 0.46 | 0.58 | 31.5 | 31.7 | 39.1 | 16.4 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,991 | 1 | 4 | 3.90 | 4.08 | 4.8 | 207.4 | 18 |  |  |
| 31,991 | 2 | 4 | 4.16 | 7.42 | 46.4 | 21.6 | 18 |  |  |
| 31,991 | 4 | 4 | 10.33 | 15.20 | 62.3 | 16.1 | 23 |  |  |
