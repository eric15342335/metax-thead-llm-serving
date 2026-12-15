## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 96 | 0.19 | 0.19 | 4.07 | 8.5 | 117.9 | 8.8 | 4.5 |  |
| 2 | 16 | 184 | 0.36 | 0.20 | 1.24 | 9.7 | 103.2 | 11.6 | 5.2 |  |
| 4 | 16 | 312 | 0.61 | 0.22 | 1.70 | 11.4 | 87.5 | 12.7 | 6.0 |  |
| 8 | 16 | 525 | 1.03 | 0.62 | 0.92 | 13.3 | 75.1 | 15.9 | 7.6 |  |
| 16 | 32 | 685 | 1.34 | 1.66 | 4.10 | 18.2 | 54.9 | 22.0 | 11.2 |  |
| 32 | 64 | 1,185 | 2.31 | 1.27 | 2.38 | 23.2 | 43.2 | 27.0 | 13.2 |  |
| 64 | 128 | 1,756 | 3.43 | 0.89 | 1.37 | 33.6 | 29.8 | 38.8 | 18.0 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,991 | 1 | 4 | 5.98 | 12.07 | 5.8 | 172.2 | 11 | 4/4 |  |
| 31,991 | 2 | 4 | 9.33 | 16.77 | 35.4 | 28.3 | 12 | 4/4 |  |
| 31,991 | 4 | 4 | 15.87 | 27.92 | 158.2 | 6.3 | 13 | 4/4 |  |
