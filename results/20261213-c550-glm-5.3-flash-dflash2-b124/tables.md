## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 81 | 0.16 | 0.21 | 1.06 | 10.5 | 95.1 | 15.5 | 5.8 |  |
| 2 | 16 | 138 | 0.27 | 0.21 | 2.76 | 13.1 | 76.2 | 15.3 | 7.0 |  |
| 4 | 16 | 199 | 0.39 | 0.27 | 4.46 | 17.6 | 57.0 | 19.1 | 9.6 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,010 | 1 | 4 | 4.61 | 78.47 | 8.3 | 121.2 | 2 | 4/4 |  |
| 32,010 | 2 | 4 | 9.87 | 14.09 | 22.8 | 43.9 | 15 | 4/4 |  |
| 32,010 | 4 | 4 | 11.88 | 18.54 | 42.3 | 23.6 | 15 | 4/4 |  |
