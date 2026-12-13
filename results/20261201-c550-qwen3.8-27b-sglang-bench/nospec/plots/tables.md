## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 74 | 0.14 | 0.08 | 0.17 | 13.2 | 75.7 | 14.0 | 6.8 |  |
| 2 | 16 | 126 | 0.25 | 0.14 | 0.62 | 15.5 | 64.4 | 15.6 | 8.1 |  |
| 4 | 16 | 243 | 0.47 | 0.15 | 0.19 | 16.2 | 61.8 | 16.2 | 8.4 |  |
| 8 | 16 | 472 | 0.92 | 0.16 | 0.17 | 16.7 | 59.9 | 16.7 | 8.7 |  |
| 16 | 32 | 856 | 1.67 | 0.25 | 0.26 | 18.3 | 54.6 | 18.3 | 9.6 |  |
| 32 | 64 | 1,498 | 2.92 | 0.40 | 0.48 | 20.5 | 48.7 | 20.6 | 10.9 |  |
| 64 | 128 | 2,386 | 4.66 | 0.63 | 0.68 | 25.6 | 39.1 | 26.0 | 13.7 |  |
| 128 | 256 | 2,862 | 5.59 | 0.84 | 1.29 | 35.3 | 28.3 | 36.4 | 18.9 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,075 | 1 | 4 | 0.57 | 0.59 | 13.2 | 75.7 | 61 | 4/4 |  |
| 4,075 | 2 | 4 | 0.60 | 1.03 | 17.0 | 58.9 | 92 | 4/4 |  |
| 4,075 | 4 | 4 | 1.40 | 2.06 | 19.7 | 50.8 | 129 | 4/4 |  |
| 131,048 | 1 | 4 | 43.87 | 43.96 | 16.3 | 61.3 | 5 | 1/1 |  |
| 131,048 | 2 | 4 | 65.50 | 87.32 | 110.1 | 9.1 | 5 | 3/3 |  |
| 131,048 | 4 | 4 | 109.49 | 168.41 | 308.6 | 3.2 | 5 | 1/1 |  |
| 259,635 | 1 | 4 | 141.32 | 141.55 | 20.0 | 49.9 | 2 | 1/1 |  |
| 259,635 | 2 | 4 | 211.43 | 281.61 | 302.2 | 3.3 | 2 | 1/1 |  |
| 259,635 | 4 | 4 | 352.37 | 541.59 | 861.8 | 1.2 | 2 | 0/0 |  |
