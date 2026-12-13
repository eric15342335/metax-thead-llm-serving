## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 77 | 0.15 | 0.18 | 0.21 | 12.5 | 79.8 | 12.6 | 6.6 |  |
| 2 | 16 | 141 | 0.28 | 0.18 | 0.77 | 13.6 | 73.7 | 13.8 | 7.1 |  |
| 4 | 16 | 258 | 0.50 | 0.18 | 1.04 | 14.7 | 67.8 | 15.0 | 7.7 |  |
| 8 | 16 | 426 | 0.83 | 0.55 | 1.12 | 17.5 | 57.1 | 17.6 | 9.6 |  |
| 16 | 32 | 734 | 1.43 | 0.57 | 1.14 | 20.4 | 49.1 | 20.5 | 11.2 |  |
| 32 | 64 | 1,280 | 2.50 | 0.54 | 1.08 | 23.5 | 42.6 | 24.2 | 12.8 |  |
| 64 | 128 | 2,049 | 4.00 | 0.68 | 1.17 | 29.8 | 33.5 | 30.4 | 16.0 |  |
| 128 | 256 | 3,212 | 6.27 | 0.97 | 1.79 | 37.8 | 26.4 | 39.3 | 20.4 |  |
| 256 | 512 | 3,337 | 6.52 | 1.65 | 2.80 | 63.2 | 15.8 | 69.7 | 33.9 |  |
| 384 | 768 | 3,500 | 6.84 | 3.29 | 15.56 | 84.9 | 11.8 | 122.1 | 49.1 | 780 |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,986 | 1 | 4 | 0.40 | 0.72 | 12.6 | 79.3 | 51 | 4/4 | 0 |
| 3,986 | 2 | 4 | 0.57 | 0.75 | 15.5 | 64.5 | 89 | 4/4 | 0 |
| 3,986 | 4 | 4 | 1.28 | 1.47 | 17.0 | 58.7 | 113 | 4/4 | 0 |
| 16,120 | 1 | 4 | 1.55 | 4.12 | 12.8 | 78.3 | 30 | 4/4 | 0 |
| 16,120 | 2 | 4 | 1.75 | 2.88 | 19.9 | 50.2 | 51 | 4/4 | 0 |
| 16,120 | 4 | 4 | 4.19 | 5.86 | 30.7 | 32.5 | 63 | 4/4 | 0 |
| 64,104 | 1 | 4 | 7.03 | 7.80 | 13.2 | 75.6 | 17 | 4/4 | 0 |
| 64,104 | 2 | 4 | 7.29 | 12.99 | 32.9 | 30.4 | 21 | 3/3 | 0 |
| 64,104 | 4 | 4 | 18.11 | 27.02 | 109.1 | 9.2 | 18 | 4/4 | 0 |
| 131,132 | 1 | 4 | 17.44 | 18.50 | 14.3 | 69.9 | 10 | 3/3 | 0 |
| 131,132 | 2 | 4 | 17.92 | 32.05 | 97.3 | 10.3 | 8 | 3/3 | 0 |
| 131,132 | 4 | 4 | 43.73 | 66.23 | 135.9 | 7.4 | 12 | 3/3 | 0 |
| 262,020 | 1 | 4 | 46.32 | 48.27 | 14.7 | 68.0 | 3 | 4/4 | 0 |
| 262,020 | 2 | 4 | 69.23 | 92.61 | 105.1 | 9.5 | 5 | 2/2 | 0 |
| 262,020 | 4 | 4 | 114.47 | 175.34 | 293.9 | 3.4 | 4 | 3/3 | 0 |
