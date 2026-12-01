## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU prefix cache (132 Mamba slots) | 1 | 16 | 86 | 0.17 | 0.20 | 0.23 | 11.2 | 89.4 | 12.1 | 5.9 |  |
| GPU prefix cache (132 Mamba slots) | 2 | 16 | 149 | 0.29 | 0.23 | 0.64 | 12.8 | 77.9 | 13.7 | 6.8 |  |
| GPU prefix cache (132 Mamba slots) | 4 | 16 | 253 | 0.49 | 0.24 | 0.43 | 14.6 | 68.5 | 16.0 | 7.7 |  |
| GPU prefix cache (132 Mamba slots) | 8 | 16 | 433 | 0.84 | 0.42 | 0.45 | 17.2 | 58.1 | 19.0 | 9.1 |  |
| GPU prefix cache (132 Mamba slots) | 16 | 32 | 603 | 1.18 | 0.60 | 0.71 | 24.7 | 40.4 | 27.6 | 13.0 |  |
| GPU prefix cache (132 Mamba slots) | 32 | 64 | 724 | 1.41 | 0.86 | 14.48 | 30.7 | 32.6 | 35.6 | 17.5 |  |
| GPU prefix cache (132 Mamba slots) | 48 | 96 | 738 | 1.44 | 16.19 | 17.88 | 31.9 | 31.3 | 37.3 | 31.8 |  |
| GPU prefix cache (132 Mamba slots) | 64 | 128 | 740 | 1.45 | 21.26 | 34.33 | 33.8 | 29.6 | 39.5 | 38.2 |  |
| GPU prefix cache (132 Mamba slots) | 96 | 192 | 727 | 1.42 | 40.88 | 52.92 | 33.9 | 29.5 | 38.4 | 58.5 |  |
| GPU prefix cache (132 Mamba slots) | 128 | 256 | 734 | 1.43 | 69.90 | 73.93 | 34.3 | 29.2 | 37.8 | 87.3 |  |
| GPU prefix cache (264 Mamba slots) | 1 | 16 | 84 | 0.16 | 0.20 | 0.23 | 11.5 | 87.2 | 11.9 | 6.1 |  |
| GPU prefix cache (264 Mamba slots) | 2 | 16 | 145 | 0.28 | 0.23 | 0.61 | 12.9 | 77.7 | 14.1 | 6.9 |  |
| GPU prefix cache (264 Mamba slots) | 4 | 16 | 263 | 0.51 | 0.25 | 0.61 | 14.3 | 70.1 | 15.6 | 7.6 |  |
| GPU prefix cache (264 Mamba slots) | 8 | 16 | 423 | 0.83 | 0.40 | 0.44 | 17.6 | 56.8 | 19.9 | 9.4 |  |
| GPU prefix cache (264 Mamba slots) | 16 | 32 | 644 | 1.26 | 0.41 | 0.57 | 24.0 | 41.6 | 26.2 | 12.7 |  |
| GPU prefix cache (264 Mamba slots) | 32 | 64 | 852 | 1.66 | 0.48 | 0.60 | 35.3 | 28.3 | 40.4 | 18.5 |  |
| GPU prefix cache (264 Mamba slots) | 48 | 96 | 945 | 1.85 | 0.55 | 0.72 | 48.3 | 20.7 | 54.5 | 25.3 |  |
| GPU prefix cache (264 Mamba slots) | 64 | 128 | 913 | 1.78 | 1.95 | 23.32 | 50.1 | 20.0 | 58.3 | 27.8 |  |
| GPU prefix cache (264 Mamba slots) | 96 | 192 | 955 | 1.87 | 25.52 | 27.13 | 49.9 | 20.0 | 56.6 | 49.6 |  |
| GPU prefix cache (264 Mamba slots) | 128 | 256 | 963 | 1.88 | 31.99 | 52.46 | 52.0 | 19.2 | 59.1 | 57.2 |  |
| GPU prefix cache (396 Mamba slots) | 1 | 16 | 84 | 0.16 | 0.21 | 0.24 | 11.5 | 86.9 | 12.0 | 6.1 |  |
| GPU prefix cache (396 Mamba slots) | 2 | 16 | 148 | 0.29 | 0.23 | 0.36 | 13.1 | 76.6 | 13.9 | 6.9 |  |
| GPU prefix cache (396 Mamba slots) | 4 | 16 | 257 | 0.50 | 0.30 | 0.42 | 14.7 | 68.3 | 15.8 | 7.8 |  |
| GPU prefix cache (396 Mamba slots) | 8 | 16 | 428 | 0.84 | 0.32 | 0.43 | 17.4 | 57.5 | 19.3 | 9.2 |  |
| GPU prefix cache (396 Mamba slots) | 16 | 32 | 631 | 1.23 | 0.44 | 0.54 | 24.0 | 41.7 | 27.0 | 12.7 |  |
| GPU prefix cache (396 Mamba slots) | 32 | 64 | 840 | 1.64 | 0.48 | 0.64 | 35.5 | 28.2 | 41.3 | 18.6 |  |
| GPU prefix cache (396 Mamba slots) | 48 | 96 | 871 | 1.70 | 0.55 | 0.64 | 52.2 | 19.2 | 58.0 | 27.2 |  |
| GPU prefix cache (396 Mamba slots) | 64 | 128 | 1,083 | 2.11 | 0.60 | 0.70 | 56.2 | 17.8 | 63.3 | 29.3 |  |
| GPU prefix cache (396 Mamba slots) | 96 | 192 | 1,046 | 2.04 | 1.98 | 30.72 | 65.9 | 15.2 | 73.8 | 36.3 |  |
| GPU prefix cache (396 Mamba slots) | 128 | 256 | 1,066 | 2.08 | 7.95 | 33.83 | 67.8 | 14.8 | 76.2 | 43.6 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
