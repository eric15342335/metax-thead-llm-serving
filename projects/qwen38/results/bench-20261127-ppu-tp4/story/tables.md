## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 108 | 0.21 | 0.07 | 0.53 | 8.9 | 112.8 | 9.0 | 4.6 | 0 |
| 2 | 16 | 152 | 0.30 | 0.09 | 1.21 | 11.8 | 85.1 | 14.2 | 6.1 | 0 |
| 4 | 16 | 293 | 0.58 | 0.09 | 0.82 | 13.0 | 76.6 | 13.4 | 6.8 | 0 |
| 8 | 16 | 534 | 1.05 | 0.16 | 0.21 | 14.6 | 68.4 | 14.9 | 7.6 | 0 |
| 16 | 32 | 807 | 1.59 | 0.25 | 2.12 | 17.4 | 57.5 | 17.8 | 9.8 | 0 |
| 32 | 64 | 1,395 | 2.74 | 0.46 | 0.59 | 22.0 | 45.5 | 22.4 | 11.6 | 0 |
| 64 | 128 | 2,214 | 4.34 | 0.46 | 0.91 | 27.9 | 35.9 | 28.2 | 14.7 | 0 |
| 128 | 256 | 3,790 | 7.45 | 1.26 | 1.56 | 31.2 | 32.1 | 32.9 | 17.1 | 0 |
| 256 | 512 | 4,893 | 9.65 | 0.90 | 3.00 | 48.9 | 20.5 | 53.3 | 25.8 | 0 |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,047 | 1 | 4 | 0.47 | 0.57 | 13.0 | 76.7 | 42 | 4/4 | 0 |
| 4,047 | 2 | 4 | 0.69 | 0.92 | 23.4 | 42.7 | 52 | 4/4 | 0 |
| 4,047 | 4 | 4 | 2.39 | 2.44 | 22.3 | 44.8 | 54 | 4/4 | 0 |
| 16,104 | 1 | 4 | 1.12 | 1.16 | 12.0 | 83.2 | 29 | 4/4 | 0 |
| 16,104 | 2 | 4 | 1.95 | 2.47 | 28.3 | 35.3 | 30 | 4/4 | 0 |
| 16,104 | 4 | 4 | 3.24 | 4.13 | 39.3 | 25.4 | 38 | 4/4 | 0 |
| 63,918 | 1 | 4 | 4.48 | 4.48 | 11.9 | 84.0 | 9 | 4/4 | 0 |
| 63,918 | 2 | 4 | 6.69 | 8.64 | 57.9 | 17.3 | 10 | 4/4 | 0 |
| 63,918 | 4 | 4 | 10.99 | 15.76 | 131.8 | 7.6 | 11 | 4/4 | 0 |
| 131,020 | 1 | 4 | 8.93 | 9.02 | 9.5 | 105.3 | 5 | 4/4 | 0 |
| 131,020 | 2 | 4 | 13.17 | 17.26 | 102.2 | 9.8 | 5 | 4/4 | 0 |
| 131,020 | 4 | 4 | 21.90 | 32.73 | 274.2 | 3.6 | 5 | 4/4 | 0 |
| 249,361 | 1 | 4 | 19.04 | 19.06 | 8.1 | 124.1 | 2 | 4/4 | 0 |
| 249,361 | 2 | 4 | 28.50 | 37.48 | 206.0 | 4.9 | 2 | 4/4 | 0 |
| 249,361 | 4 | 4 | 47.68 | 72.00 | 471.3 | 2.1 | 2 | 4/4 | 0 |
