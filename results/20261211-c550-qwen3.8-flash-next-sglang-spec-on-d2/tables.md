## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spec Off | 1 | 8 | 55 | 0.22 | 0.20 | 6.39 | 12.7 | 78.5 | 12.7 | 3.5 |  |
| Spec Off | 2 | 8 | 124 | 0.48 | 0.29 | 1.14 | 13.8 | 72.3 | 16.6 | 3.9 |  |
| Spec Off | 4 | 8 | 221 | 0.86 | 0.49 | 0.95 | 15.9 | 62.9 | 16.4 | 4.6 |  |
| Spec Off | 8 | 16 | 387 | 1.51 | 0.60 | 0.99 | 18.1 | 55.4 | 18.2 | 5.3 |  |
| Spec Off | 16 | 32 | 613 | 2.40 | 0.63 | 1.46 | 22.5 | 44.4 | 22.6 | 6.7 |  |
| Spec Off | 32 | 64 | 1,160 | 4.53 | 0.67 | 1.09 | 24.7 | 40.5 | 24.7 | 7.1 |  |
| Spec Off | 64 | 128 | 1,750 | 6.83 | 0.75 | 1.18 | 33.4 | 29.9 | 33.5 | 9.3 |  |
| Spec On (Draft=2, Steps=1) | 1 | 8 | 79 | 0.31 | 0.23 | 0.33 | 11.7 | 85.2 | 12.3 | 3.2 |  |
| Spec On (Draft=2, Steps=1) | 2 | 8 | 127 | 0.50 | 0.25 | 0.58 | 14.7 | 68.1 | 15.2 | 4.0 |  |
| Spec On (Draft=2, Steps=1) | 4 | 8 | 211 | 0.83 | 0.44 | 0.81 | 16.9 | 59.1 | 18.1 | 4.7 |  |
| Spec On (Draft=2, Steps=1) | 8 | 16 | 352 | 1.37 | 0.45 | 0.72 | 19.8 | 50.6 | 22.3 | 5.7 |  |
| Spec On (Draft=2, Steps=1) | 16 | 32 | 607 | 2.37 | 0.53 | 0.75 | 23.8 | 41.9 | 27.3 | 6.6 |  |
| Spec On (Draft=2, Steps=1) | 32 | 64 | 851 | 3.33 | 0.64 | 0.89 | 34.2 | 29.3 | 40.5 | 9.2 |  |
| Spec On (Draft=2, Steps=1) | 64 | 128 | 1,284 | 5.02 | 0.72 | 0.93 | 46.6 | 21.5 | 53.1 | 12.4 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
