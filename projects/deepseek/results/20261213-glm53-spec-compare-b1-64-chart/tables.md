## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 block 8 (cap 32) | 1 | 16 | 85 | 0.17 | 0.21 | 0.70 | 10.9 | 91.9 | 13.4 | 5.9 |  |
| DFlash2 block 8 (cap 32) | 2 | 16 | 147 | 0.29 | 0.22 | 0.48 | 13.1 | 76.1 | 14.0 | 7.0 |  |
| DFlash2 block 8 (cap 32) | 4 | 16 | 219 | 0.43 | 0.23 | 0.45 | 17.2 | 58.1 | 19.4 | 9.1 |  |
| DFlash2 block 8 (cap 32) | 8 | 16 | 320 | 0.63 | 0.31 | 0.82 | 22.4 | 44.7 | 26.5 | 12.0 |  |
| DFlash2 block 8 (cap 32) | 16 | 32 | 414 | 0.81 | 1.00 | 1.55 | 35.9 | 27.9 | 41.0 | 19.0 |  |
| DFlash2 block 8 (cap 32) | 32 | 64 | 550 | 1.07 | 0.91 | 1.72 | 53.4 | 18.7 | 60.4 | 28.2 |  |
| MTP (NEXTN adaptive) | 1 | 16 | 84 | 0.16 | 0.21 | 1.29 | 11.0 | 90.6 | 12.3 | 5.9 |  |
| MTP (NEXTN adaptive) | 2 | 16 | 151 | 0.29 | 0.21 | 0.44 | 12.5 | 79.8 | 13.9 | 6.7 |  |
| MTP (NEXTN adaptive) | 4 | 16 | 243 | 0.48 | 0.21 | 0.49 | 15.9 | 63.0 | 16.9 | 8.4 |  |
| MTP (NEXTN adaptive) | 8 | 16 | 343 | 0.67 | 0.34 | 1.86 | 20.4 | 49.0 | 23.2 | 11.1 |  |
| MTP (NEXTN adaptive) | 16 | 32 | 507 | 0.99 | 0.61 | 2.90 | 27.4 | 36.5 | 31.4 | 15.2 |  |
| MTP (NEXTN adaptive) | 32 | 64 | 748 | 1.46 | 1.28 | 1.81 | 39.3 | 25.5 | 45.4 | 21.1 |  |
| MTP (NEXTN adaptive) | 64 | 128 | 968 | 1.89 | 0.74 | 1.93 | 61.6 | 16.2 | 69.5 | 32.6 |  |
| No speculation | 1 | 16 | 58 | 0.11 | 0.20 | 0.37 | 16.2 | 61.7 | 18.4 | 8.5 |  |
| No speculation | 2 | 16 | 108 | 0.21 | 0.20 | 0.35 | 18.1 | 55.3 | 18.4 | 9.5 |  |
| No speculation | 4 | 16 | 190 | 0.37 | 0.25 | 0.39 | 20.6 | 48.7 | 20.8 | 10.8 |  |
| No speculation | 8 | 16 | 323 | 0.63 | 0.50 | 1.18 | 23.5 | 42.5 | 23.7 | 12.7 |  |
| No speculation | 16 | 32 | 481 | 0.94 | 1.02 | 1.89 | 30.7 | 32.5 | 30.7 | 17.0 |  |
| No speculation | 32 | 64 | 770 | 1.50 | 0.74 | 1.32 | 39.8 | 25.1 | 39.9 | 21.3 |  |
| No speculation | 64 | 128 | 1,104 | 2.16 | 1.33 | 2.30 | 55.1 | 18.2 | 55.3 | 29.7 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Run | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,010 | DFlash2 block 8 (cap 32) | 1 | 4 | 4.59 | 9.64 | 8.7 | 115.2 | 10 | 4/4 |  |
| 32,010 | DFlash2 block 8 (cap 32) | 2 | 4 | 7.26 | 9.46 | 38.0 | 26.3 | 17 | 4/4 |  |
| 32,010 | DFlash2 block 8 (cap 32) | 4 | 4 | 15.96 | 18.00 | 31.9 | 31.4 | 15 | 4/4 |  |
| 32,010 | MTP (NEXTN adaptive) | 1 | 4 | 4.77 | 9.78 | 9.4 | 106.1 | 10 | 4/4 |  |
| 32,010 | MTP (NEXTN adaptive) | 2 | 4 | 7.60 | 9.90 | 37.4 | 26.8 | 15 | 4/4 |  |
| 32,010 | MTP (NEXTN adaptive) | 4 | 4 | 12.32 | 18.05 | 96.8 | 10.3 | 14 | 4/4 |  |
| 32,010 | No speculation | 1 | 4 | 4.50 | 9.36 | 18.1 | 55.3 | 12 | 4/4 |  |
| 32,010 | No speculation | 2 | 4 | 7.26 | 9.52 | 46.6 | 21.5 | 14 | 4/4 |  |
| 32,010 | No speculation | 4 | 4 | 11.73 | 17.12 | 132.0 | 7.6 | 14 | 4/4 |  |
