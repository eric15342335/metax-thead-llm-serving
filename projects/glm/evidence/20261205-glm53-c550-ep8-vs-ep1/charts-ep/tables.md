## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP8+DCP8, EP off | 1 | 16 | 84 | 0.16 | 0.21 | 0.28 | 11.6 | 86.4 | 12.2 | 6.2 |  |
| TP8+DCP8, EP off | 2 | 16 | 147 | 0.29 | 0.23 | 0.47 | 12.9 | 77.2 | 13.9 | 6.9 |  |
| TP8+DCP8, EP off | 4 | 16 | 261 | 0.51 | 0.25 | 0.41 | 14.7 | 68.2 | 15.8 | 7.8 |  |
| TP8+DCP8, EP off | 8 | 16 | 424 | 0.83 | 0.37 | 0.42 | 17.7 | 56.4 | 19.4 | 9.4 |  |
| TP8+DCP8, EP off | 16 | 32 | 617 | 1.21 | 0.59 | 0.66 | 23.7 | 42.1 | 26.3 | 12.5 |  |
| TP8+DCP8, EP off | 32 | 64 | 739 | 1.44 | 0.71 | 1.05 | 35.4 | 28.3 | 39.7 | 18.9 |  |
| TP8+DCP8, EP off | 48 | 96 | 776 | 1.52 | 3.01 | 18.11 | 35.3 | 28.3 | 40.6 | 21.0 |  |
| TP8+DCP8, EP off | 64 | 128 | 763 | 1.49 | 20.72 | 22.86 | 37.8 | 26.5 | 43.0 | 39.6 |  |
| TP8+DCP8, EP off | 96 | 192 | 763 | 1.49 | 40.81 | 52.53 | 38.5 | 25.9 | 42.6 | 60.4 |  |
| TP8+DCP8, EP off | 128 | 256 | 755 | 1.47 | 61.90 | 75.86 | 39.6 | 25.2 | 44.1 | 82.1 |  |
| TP8+EP8+DCP8 | 1 | 16 | 69 | 0.13 | 0.22 | 0.25 | 14.1 | 71.2 | 14.7 | 7.4 |  |
| TP8+EP8+DCP8 | 2 | 16 | 124 | 0.24 | 0.25 | 0.39 | 15.5 | 64.4 | 16.1 | 8.2 |  |
| TP8+EP8+DCP8 | 4 | 16 | 216 | 0.42 | 0.26 | 0.39 | 17.6 | 57.0 | 19.8 | 9.3 |  |
| TP8+EP8+DCP8 | 8 | 16 | 369 | 0.72 | 0.34 | 0.45 | 20.5 | 48.9 | 22.5 | 10.9 |  |
| TP8+EP8+DCP8 | 16 | 32 | 525 | 1.03 | 0.46 | 0.55 | 27.7 | 36.1 | 31.6 | 14.6 |  |
| TP8+EP8+DCP8 | 32 | 64 | 662 | 1.29 | 0.51 | 1.08 | 39.1 | 25.6 | 44.9 | 20.8 |  |
| TP8+EP8+DCP8 | 48 | 96 | 679 | 1.33 | 3.77 | 20.35 | 40.0 | 25.0 | 46.2 | 24.6 |  |
| TP8+EP8+DCP8 | 64 | 128 | 672 | 1.31 | 23.16 | 25.53 | 42.7 | 23.4 | 47.8 | 44.6 |  |
| TP8+EP8+DCP8 | 96 | 192 | 694 | 1.36 | 44.36 | 59.12 | 42.3 | 23.6 | 47.3 | 66.2 |  |
| TP8+EP8+DCP8 | 128 | 256 | 677 | 1.32 | 69.30 | 84.13 | 43.8 | 22.8 | 49.4 | 91.6 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
