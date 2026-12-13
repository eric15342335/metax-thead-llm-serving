## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 (block 8) | 1 | 16 | 81 | 0.16 | 0.21 | 1.06 | 10.5 | 95.1 | 15.5 | 5.8 |  |
| DFlash2 (block 8) | 2 | 16 | 138 | 0.27 | 0.21 | 2.76 | 13.1 | 76.2 | 15.3 | 7.0 |  |
| DFlash2 (block 8) | 4 | 16 | 199 | 0.39 | 0.27 | 4.46 | 17.6 | 57.0 | 19.1 | 9.6 |  |
| MTP (NEXTN adaptive) | 1 | 16 | 80 | 0.16 | 0.21 | 0.36 | 11.4 | 88.1 | 16.2 | 6.0 |  |
| MTP (NEXTN adaptive) | 2 | 16 | 145 | 0.28 | 0.21 | 0.85 | 12.5 | 80.2 | 14.8 | 6.7 |  |
| MTP (NEXTN adaptive) | 4 | 16 | 232 | 0.45 | 0.27 | 1.62 | 15.9 | 62.8 | 17.0 | 8.5 |  |
| No speculation | 1 | 16 | 58 | 0.11 | 0.20 | 0.80 | 16.4 | 61.2 | 18.2 | 8.6 |  |
| No speculation | 2 | 16 | 104 | 0.20 | 0.21 | 0.95 | 18.3 | 54.6 | 18.9 | 9.6 |  |
| No speculation | 4 | 16 | 178 | 0.35 | 0.31 | 0.78 | 21.6 | 46.2 | 21.9 | 11.5 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Run | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,010 | DFlash2 (block 8) | 1 | 4 | 4.61 | 78.47 | 8.3 | 121.2 | 2 | 4/4 |  |
| 32,010 | DFlash2 (block 8) | 2 | 4 | 9.87 | 14.09 | 22.8 | 43.9 | 15 | 4/4 |  |
| 32,010 | DFlash2 (block 8) | 4 | 4 | 11.88 | 18.54 | 42.3 | 23.6 | 15 | 4/4 |  |
| 32,010 | MTP (NEXTN adaptive) | 1 | 4 | 4.81 | 9.92 | 8.5 | 117.7 | 9 | 4/4 |  |
| 32,010 | MTP (NEXTN adaptive) | 2 | 4 | 7.45 | 9.70 | 40.2 | 24.9 | 13 | 4/4 |  |
| 32,010 | MTP (NEXTN adaptive) | 4 | 4 | 12.04 | 18.41 | 73.0 | 13.7 | 11 | 4/4 |  |
| 32,010 | No speculation | 1 | 4 | 4.45 | 9.15 | 18.3 | 54.7 | 9 | 4/4 |  |
| 32,010 | No speculation | 2 | 4 | 7.12 | 9.29 | 47.2 | 21.2 | 14 | 4/4 |  |
| 32,010 | No speculation | 4 | 4 | 11.36 | 18.39 | 52.0 | 19.2 | 13 | 4/4 |  |
