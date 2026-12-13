## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 58 | 0.11 | 0.19 | 0.24 | 16.9 | 59.0 | 17.1 | 8.9 |  |
| 2 | 16 | 105 | 0.20 | 0.19 | 0.83 | 18.5 | 54.0 | 18.7 | 9.7 |  |
| 4 | 16 | 188 | 0.37 | 0.38 | 0.63 | 20.6 | 48.7 | 20.7 | 10.9 |  |
| 8 | 16 | 342 | 0.67 | 0.39 | 0.77 | 22.6 | 44.3 | 22.6 | 12.0 |  |
| 16 | 32 | 555 | 1.08 | 0.47 | 0.79 | 27.9 | 35.9 | 27.9 | 14.8 |  |
| 32 | 64 | 917 | 1.79 | 0.64 | 0.85 | 33.7 | 29.7 | 33.7 | 17.9 |  |
| 64 | 128 | 1,444 | 2.83 | 0.74 | 1.23 | 42.2 | 23.7 | 42.9 | 22.3 |  |
| 128 | 256 | 2,077 | 4.06 | 1.02 | 1.09 | 59.8 | 16.7 | 60.3 | 31.5 |  |
| 256 | 512 | 2,887 | 5.64 | 1.54 | 1.77 | 85.8 | 11.7 | 87.2 | 45.3 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,106 | 1 | 4 | 0.74 | 3.83 | 18.4 | 54.4 | 15 | 4/4 |  |
| 4,106 | 2 | 4 | 4.90 | 8.58 | 19.5 | 51.3 | 14 | 4/4 |  |
| 4,106 | 4 | 4 | 2.22 | 2.22 | 20.1 | 49.7 | 47 | 4/4 |  |
| 16,080 | 1 | 4 | 2.23 | 5.23 | 18.7 | 53.5 | 12 | 4/4 |  |
| 16,080 | 2 | 4 | 6.17 | 8.06 | 20.0 | 49.9 | 11 | 4/4 |  |
| 16,080 | 4 | 4 | 6.60 | 8.41 | 35.0 | 28.6 | 26 | 4/4 |  |
| 64,076 | 1 | 4 | 9.04 | 9.08 | 18.6 | 53.6 | 5 | 4/4 |  |
| 64,076 | 2 | 4 | 19.44 | 21.18 | 19.7 | 50.7 | 4 | 4/4 |  |
| 64,076 | 4 | 4 | 35.00 | 35.00 | 21.2 | 47.2 | 6 | 4/4 |  |
| 131,108 | 1 | 4 | 19.11 | 25.14 | 19.6 | 51.0 | 3 | 4/4 |  |
| 131,108 | 2 | 4 | 19.48 | 34.77 | 226.2 | 4.4 | 3 | 4/4 |  |
| 131,108 | 4 | 4 | 74.01 | 74.02 | 21.7 | 46.2 | 2 | 4/4 |  |
| 249,903 | 1 | 4 | 37.67 | 37.70 | 19.9 | 50.3 | 1 | 4/4 |  |
| 249,903 | 2 | 4 | 74.07 | 74.10 | 20.2 | 49.4 | 1 | 4/4 |  |
