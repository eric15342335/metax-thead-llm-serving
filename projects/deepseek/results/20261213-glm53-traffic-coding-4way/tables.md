## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 block 8 | 1 | 16 | 129 | 0.25 | 0.21 | 1.31 | 7.0 | 142.6 | 8.4 | 4.0 |  |
| DFlash2 block 8 | 2 | 16 | 206 | 0.40 | 0.21 | 0.39 | 8.1 | 122.7 | 12.1 | 4.6 |  |
| DFlash2 block 8 | 4 | 16 | 295 | 0.58 | 0.23 | 0.45 | 11.5 | 87.1 | 16.0 | 6.2 |  |
| DFlash2 block 8 | 8 | 16 | 445 | 0.87 | 0.33 | 0.45 | 15.7 | 63.7 | 19.2 | 8.4 |  |
| DFlash2 block 8 | 16 | 32 | 551 | 1.08 | 0.38 | 0.57 | 23.5 | 42.5 | 34.0 | 12.4 |  |
| DFlash2 block 8 | 32 | 64 | 702 | 1.37 | 0.50 | 0.55 | 36.5 | 27.4 | 56.6 | 19.0 |  |
| DFlash2 block 8 | 64 | 128 | 848 | 1.66 | 0.82 | 2.37 | 62.3 | 16.0 | 85.8 | 32.7 |  |
| DSpark gamma 8 | 1 | 16 | 62 | 0.12 | 0.22 | 1.03 | 15.6 | 64.1 | 18.3 | 8.6 |  |
| DSpark gamma 8 | 2 | 16 | 107 | 0.21 | 0.22 | 0.39 | 17.5 | 57.3 | 21.6 | 9.1 |  |
| DSpark gamma 8 | 4 | 16 | 164 | 0.32 | 0.23 | 0.52 | 24.5 | 40.8 | 27.8 | 12.9 |  |
| DSpark gamma 8 | 8 | 16 | 237 | 0.46 | 0.32 | 0.53 | 29.5 | 33.9 | 37.7 | 15.5 |  |
| DSpark gamma 8 | 16 | 32 | 300 | 0.59 | 0.38 | 0.71 | 46.6 | 21.5 | 60.6 | 24.5 |  |
| DSpark gamma 8 | 32 | 64 | 376 | 0.74 | 0.49 | 0.71 | 75.8 | 13.2 | 97.3 | 39.4 |  |
| DSpark gamma 8 | 64 | 128 | 435 | 0.85 | 1.13 | 3.09 | 127.1 | 7.9 | 164.2 | 66.4 |  |
| MTP adaptive | 1 | 16 | 99 | 0.19 | 0.22 | 1.17 | 8.7 | 115.2 | 11.3 | 4.8 |  |
| MTP adaptive | 2 | 16 | 171 | 0.33 | 0.21 | 0.39 | 10.4 | 95.8 | 11.9 | 5.5 |  |
| MTP adaptive | 4 | 16 | 264 | 0.52 | 0.22 | 0.55 | 12.9 | 77.5 | 16.7 | 6.8 |  |
| MTP adaptive | 8 | 16 | 402 | 0.79 | 0.31 | 0.51 | 17.4 | 57.5 | 21.3 | 9.3 |  |
| MTP adaptive | 16 | 32 | 599 | 1.17 | 0.55 | 0.95 | 23.5 | 42.5 | 27.9 | 12.4 |  |
| MTP adaptive | 32 | 64 | 805 | 1.57 | 0.40 | 0.64 | 35.3 | 28.3 | 43.2 | 18.5 |  |
| MTP adaptive | 64 | 128 | 1,021 | 2.01 | 0.83 | 0.94 | 56.9 | 17.6 | 68.7 | 29.5 |  |
| No speculation | 1 | 16 | 58 | 0.11 | 0.20 | 0.40 | 16.2 | 61.7 | 18.4 | 8.5 |  |
| No speculation | 2 | 16 | 107 | 0.21 | 0.23 | 0.52 | 18.1 | 55.2 | 18.4 | 9.5 |  |
| No speculation | 4 | 16 | 189 | 0.37 | 0.23 | 0.39 | 20.7 | 48.2 | 20.8 | 10.8 |  |
| No speculation | 8 | 16 | 327 | 0.64 | 0.30 | 0.41 | 23.9 | 41.8 | 23.9 | 12.5 |  |
| No speculation | 16 | 32 | 497 | 0.97 | 0.58 | 0.86 | 31.0 | 32.2 | 31.1 | 16.5 |  |
| No speculation | 32 | 64 | 767 | 1.50 | 0.52 | 0.53 | 40.8 | 24.5 | 40.8 | 21.4 |  |
| No speculation | 64 | 128 | 1,110 | 2.17 | 0.75 | 0.79 | 56.3 | 17.8 | 56.3 | 29.5 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
