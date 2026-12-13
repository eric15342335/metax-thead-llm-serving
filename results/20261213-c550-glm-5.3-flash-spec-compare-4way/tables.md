## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 block 8 (0.82) | 1 | 16 | 92 | 0.18 | 0.21 | 0.23 | 10.3 | 96.9 | 11.4 | 5.5 |  |
| DFlash2 block 8 (0.82) | 2 | 16 | 141 | 0.27 | 0.21 | 0.36 | 13.6 | 73.7 | 14.9 | 7.1 |  |
| DFlash2 block 8 (0.82) | 4 | 16 | 223 | 0.44 | 0.22 | 0.36 | 17.1 | 58.5 | 18.8 | 9.0 |  |
| DFlash2 block 8 (0.82) | 8 | 16 | 329 | 0.64 | 0.30 | 0.35 | 22.7 | 44.0 | 25.3 | 11.8 |  |
| DFlash2 block 8 (0.82) | 16 | 32 | 436 | 0.85 | 0.37 | 0.42 | 34.6 | 28.9 | 39.2 | 18.0 |  |
| DFlash2 block 8 (0.82) | 32 | 64 | 545 | 1.06 | 0.46 | 0.50 | 55.1 | 18.2 | 61.9 | 28.5 |  |
| DFlash2 block 8 (0.82) | 64 | 128 | 613 | 1.20 | 0.62 | 1.67 | 93.1 | 10.7 | 106.9 | 48.6 |  |
| DSpark gamma 8 (0.78) | 1 | 16 | 55 | 0.11 | 0.22 | 1.29 | 17.0 | 58.7 | 19.4 | 9.0 |  |
| DSpark gamma 8 (0.78) | 2 | 16 | 93 | 0.18 | 0.22 | 0.55 | 21.0 | 47.6 | 22.5 | 11.0 |  |
| DSpark gamma 8 (0.78) | 4 | 16 | 143 | 0.28 | 0.23 | 1.13 | 26.1 | 38.3 | 28.4 | 13.8 |  |
| DSpark gamma 8 (0.78) | 8 | 16 | 209 | 0.41 | 0.35 | 1.14 | 36.0 | 27.8 | 39.7 | 19.3 |  |
| DSpark gamma 8 (0.78) | 16 | 32 | 268 | 0.52 | 0.52 | 1.33 | 55.6 | 18.0 | 63.6 | 29.2 |  |
| DSpark gamma 8 (0.78) | 32 | 64 | 347 | 0.68 | 0.64 | 1.33 | 86.3 | 11.6 | 99.3 | 45.0 |  |
| DSpark gamma 8 (0.78) | 64 | 128 | 371 | 0.72 | 1.67 | 2.72 | 152.0 | 6.6 | 177.9 | 79.5 |  |
| MTP adaptive (0.76) | 1 | 16 | 84 | 0.16 | 0.21 | 1.29 | 11.0 | 90.6 | 12.3 | 5.9 |  |
| MTP adaptive (0.76) | 2 | 16 | 151 | 0.29 | 0.21 | 0.44 | 12.5 | 79.8 | 13.9 | 6.7 |  |
| MTP adaptive (0.76) | 4 | 16 | 243 | 0.48 | 0.21 | 0.49 | 15.9 | 63.0 | 16.9 | 8.4 |  |
| MTP adaptive (0.76) | 8 | 16 | 343 | 0.67 | 0.34 | 1.86 | 20.4 | 49.0 | 23.2 | 11.1 |  |
| MTP adaptive (0.76) | 16 | 32 | 507 | 0.99 | 0.61 | 2.90 | 27.4 | 36.5 | 31.4 | 15.2 |  |
| MTP adaptive (0.76) | 32 | 64 | 748 | 1.46 | 1.28 | 1.81 | 39.3 | 25.5 | 45.4 | 21.1 |  |
| MTP adaptive (0.76) | 64 | 128 | 968 | 1.89 | 0.74 | 1.93 | 61.6 | 16.2 | 69.5 | 32.6 |  |
| No speculation (0.76) | 1 | 16 | 58 | 0.11 | 0.20 | 0.37 | 16.2 | 61.7 | 18.4 | 8.5 |  |
| No speculation (0.76) | 2 | 16 | 108 | 0.21 | 0.20 | 0.35 | 18.1 | 55.3 | 18.4 | 9.5 |  |
| No speculation (0.76) | 4 | 16 | 190 | 0.37 | 0.25 | 0.39 | 20.6 | 48.7 | 20.8 | 10.8 |  |
| No speculation (0.76) | 8 | 16 | 323 | 0.63 | 0.50 | 1.18 | 23.5 | 42.5 | 23.7 | 12.7 |  |
| No speculation (0.76) | 16 | 32 | 481 | 0.94 | 1.02 | 1.89 | 30.7 | 32.5 | 30.7 | 17.0 |  |
| No speculation (0.76) | 32 | 64 | 770 | 1.50 | 0.74 | 1.32 | 39.8 | 25.1 | 39.9 | 21.3 |  |
| No speculation (0.76) | 64 | 128 | 1,104 | 2.16 | 1.33 | 2.30 | 55.1 | 18.2 | 55.3 | 29.7 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Run | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,010 | DFlash2 block 8 (0.82) | 1 | 4 | 4.72 | 9.77 | 8.4 | 118.9 | 11 | 4/4 |  |
| 32,010 | DFlash2 block 8 (0.82) | 2 | 4 | 13.52 | 36.01 | 80.7 | 12.4 | 5 | 4/4 |  |
| 32,010 | DFlash2 block 8 (0.82) | 4 | 4 | 22.60 | 24.75 | 37.9 | 26.4 | 10 | 4/4 |  |
| 32,010 | DSpark gamma 8 (0.78) | 1 | 4 | 4.57 | 9.98 | 37.1 | 26.9 | 9 | 4/4 |  |
| 32,010 | DSpark gamma 8 (0.78) | 2 | 4 | 5.12 | 9.03 | 88.8 | 11.3 | 13 | 4/4 |  |
| 32,010 | DSpark gamma 8 (0.78) | 4 | 4 | 12.21 | 18.64 | 41.0 | 24.4 | 9 | 4/4 |  |
| 32,010 | MTP adaptive (0.76) | 1 | 4 | 4.77 | 9.78 | 9.4 | 106.1 | 10 | 4/4 |  |
| 32,010 | MTP adaptive (0.76) | 2 | 4 | 7.60 | 9.90 | 37.4 | 26.8 | 15 | 4/4 |  |
| 32,010 | MTP adaptive (0.76) | 4 | 4 | 12.32 | 18.05 | 96.8 | 10.3 | 14 | 4/4 |  |
| 32,010 | No speculation (0.76) | 1 | 4 | 4.50 | 9.36 | 18.1 | 55.3 | 12 | 4/4 |  |
| 32,010 | No speculation (0.76) | 2 | 4 | 7.26 | 9.52 | 46.6 | 21.5 | 14 | 4/4 |  |
| 32,010 | No speculation (0.76) | 4 | 4 | 11.73 | 17.12 | 132.0 | 7.6 | 14 | 4/4 |  |
