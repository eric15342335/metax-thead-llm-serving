## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NEXTN 1 step | 1 | 16 | 74 | 0.14 | 0.21 | 0.22 | 13.1 | 76.0 | 13.7 | 6.9 |  |
| NEXTN 1 step | 2 | 16 | 131 | 0.26 | 0.23 | 0.41 | 14.6 | 68.3 | 15.5 | 7.7 |  |
| NEXTN 1 step | 4 | 16 | 234 | 0.46 | 0.32 | 0.62 | 16.4 | 61.1 | 17.5 | 8.7 |  |
| NEXTN 1 step | 8 | 16 | 386 | 0.75 | 0.43 | 0.62 | 19.7 | 50.8 | 21.0 | 10.5 |  |
| NEXTN 1 step | 12 | 24 | 456 | 0.89 | 0.52 | 0.81 | 24.6 | 40.7 | 27.1 | 13.1 |  |
| NEXTN 1 step | 16 | 32 | 587 | 1.15 | 0.42 | 0.45 | 26.2 | 38.1 | 27.9 | 13.8 |  |
| NEXTN 1 step | 24 | 48 | 681 | 1.33 | 0.46 | 0.57 | 33.8 | 29.6 | 36.8 | 17.7 |  |
| NEXTN 1 step | 32 | 64 | 745 | 1.46 | 0.46 | 0.67 | 35.1 | 28.5 | 38.4 | 18.5 |  |
| NEXTN 2 steps (current) | 1 | 16 | 84 | 0.16 | 0.21 | 0.23 | 11.4 | 87.5 | 12.4 | 6.1 |  |
| NEXTN 2 steps (current) | 2 | 16 | 145 | 0.28 | 0.24 | 0.39 | 13.3 | 75.2 | 13.9 | 7.1 |  |
| NEXTN 2 steps (current) | 4 | 16 | 256 | 0.50 | 0.25 | 0.41 | 15.0 | 66.6 | 16.1 | 8.1 |  |
| NEXTN 2 steps (current) | 8 | 16 | 426 | 0.83 | 0.40 | 0.43 | 17.6 | 56.9 | 19.1 | 9.4 |  |
| NEXTN 2 steps (current) | 12 | 24 | 474 | 0.93 | 0.35 | 0.41 | 24.2 | 41.4 | 26.6 | 12.7 |  |
| NEXTN 2 steps (current) | 16 | 32 | 637 | 1.24 | 0.41 | 0.51 | 23.8 | 42.1 | 26.0 | 12.4 |  |
| NEXTN 2 steps (current) | 24 | 48 | 675 | 1.32 | 0.46 | 0.56 | 33.7 | 29.7 | 38.3 | 17.7 |  |
| NEXTN 2 steps (current) | 32 | 64 | 739 | 1.44 | 0.49 | 0.90 | 35.8 | 28.0 | 40.6 | 18.9 |  |
| NEXTN 3 steps | 1 | 16 | 86 | 0.17 | 0.21 | 0.22 | 11.2 | 89.4 | 12.1 | 5.9 |  |
| NEXTN 3 steps | 2 | 16 | 155 | 0.30 | 0.30 | 0.45 | 12.1 | 82.5 | 13.1 | 6.6 |  |
| NEXTN 3 steps | 4 | 16 | 250 | 0.49 | 0.25 | 0.63 | 14.7 | 67.9 | 16.5 | 7.9 |  |
| NEXTN 3 steps | 8 | 16 | 384 | 0.75 | 0.47 | 0.63 | 19.1 | 52.3 | 21.9 | 10.2 |  |
| NEXTN 3 steps | 12 | 24 | 433 | 0.85 | 0.53 | 0.60 | 25.9 | 38.7 | 29.0 | 13.6 |  |
| NEXTN 3 steps | 16 | 32 | 552 | 1.08 | 0.42 | 0.52 | 26.2 | 38.2 | 29.3 | 13.8 |  |
| NEXTN 3 steps | 24 | 48 | 597 | 1.17 | 0.45 | 0.53 | 37.9 | 26.4 | 43.8 | 19.8 |  |
| NEXTN 3 steps | 32 | 64 | 704 | 1.38 | 0.47 | 1.08 | 38.4 | 26.0 | 43.5 | 20.2 |  |
| NEXTN adaptive (from 3) | 1 | 16 | 86 | 0.17 | 0.22 | 0.26 | 11.3 | 88.3 | 11.7 | 6.0 |  |
| NEXTN adaptive (from 3) | 2 | 16 | 153 | 0.30 | 0.24 | 0.45 | 12.5 | 80.3 | 13.1 | 6.7 |  |
| NEXTN adaptive (from 3) | 4 | 16 | 249 | 0.49 | 0.25 | 0.51 | 14.9 | 66.9 | 16.6 | 7.9 |  |
| NEXTN adaptive (from 3) | 8 | 16 | 360 | 0.70 | 0.34 | 0.63 | 19.9 | 50.2 | 22.6 | 10.5 |  |
| NEXTN adaptive (from 3) | 12 | 24 | 423 | 0.83 | 0.53 | 0.82 | 25.8 | 38.7 | 30.4 | 13.8 |  |
| NEXTN adaptive (from 3) | 16 | 32 | 576 | 1.13 | 0.44 | 0.48 | 25.6 | 39.1 | 29.5 | 13.5 |  |
| NEXTN adaptive (from 3) | 24 | 48 | 698 | 1.36 | 0.45 | 0.58 | 32.7 | 30.5 | 35.5 | 17.2 |  |
| NEXTN adaptive (from 3) | 32 | 64 | 762 | 1.49 | 0.46 | 0.78 | 34.6 | 28.9 | 38.1 | 18.3 |  |
| No speculation | 1 | 16 | 56 | 0.11 | 0.20 | 0.32 | 17.4 | 57.5 | 17.5 | 9.1 |  |
| No speculation | 2 | 16 | 102 | 0.20 | 0.21 | 0.44 | 19.0 | 52.6 | 19.1 | 9.9 |  |
| No speculation | 4 | 16 | 185 | 0.36 | 0.33 | 0.76 | 20.9 | 47.8 | 21.1 | 11.0 |  |
| No speculation | 8 | 16 | 340 | 0.66 | 0.29 | 0.60 | 22.9 | 43.6 | 23.0 | 12.1 |  |
| No speculation | 12 | 24 | 422 | 0.82 | 0.68 | 0.97 | 27.1 | 36.8 | 27.2 | 14.5 |  |
| No speculation | 16 | 32 | 557 | 1.09 | 0.39 | 0.41 | 28.0 | 35.7 | 28.1 | 14.7 |  |
| No speculation | 24 | 48 | 630 | 1.23 | 0.44 | 0.46 | 37.3 | 26.8 | 37.4 | 19.5 |  |
| No speculation | 32 | 64 | 651 | 1.27 | 0.55 | 0.66 | 38.4 | 26.0 | 38.5 | 20.2 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
