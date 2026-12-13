## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spec Off | 1 | 8 | 29 | 0.11 | 0.15 | 0.75 | 33.1 | 30.2 | 33.2 | 8.6 | 0 |
| Spec Off | 2 | 8 | 42 | 0.16 | 0.23 | 2.91 | 43.4 | 23.0 | 53.9 | 11.3 | 0 |
| Spec Off | 4 | 8 | 70 | 0.27 | 0.53 | 4.44 | 48.4 | 20.7 | 64.5 | 14.6 | 0 |
| Spec Off | 8 | 16 | 98 | 0.38 | 2.01 | 9.81 | 61.4 | 16.3 | 70.3 | 20.9 | 0 |
| Spec Off | 16 | 32 | 179 | 0.70 | 2.79 | 5.96 | 75.2 | 13.3 | 93.2 | 22.8 | 0 |
| Spec Off | 32 | 64 | 277 | 1.08 | 1.67 | 10.72 | 94.3 | 10.6 | 94.4 | 29.5 | 0 |
| Spec Off | 64 | 128 | 420 | 1.64 | 7.60 | 8.08 | 124.6 | 8.0 | 133.4 | 39.0 | 0 |
| Spec On (MTP=3) | 1 | 8 | 19 | 0.07 | 0.15 | 0.40 | 51.9 | 19.3 | 51.9 | 13.4 | 0 |
| Spec On (MTP=3) | 2 | 8 | 26 | 0.10 | 0.29 | 8.31 | 63.0 | 15.9 | 94.5 | 16.4 | 0 |
| Spec On (MTP=3) | 4 | 8 | 43 | 0.17 | 0.57 | 7.12 | 79.7 | 12.5 | 111.3 | 24.0 | 0 |
| Spec On (MTP=3) | 8 | 16 | 78 | 0.30 | 1.00 | 5.08 | 92.0 | 10.9 | 108.0 | 26.2 | 0 |
| Spec On (MTP=3) | 16 | 32 | 113 | 0.44 | 1.22 | 8.50 | 123.2 | 8.1 | 124.6 | 36.1 | 0 |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
