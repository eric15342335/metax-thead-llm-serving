## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spec Off | 1 | 8 | 55 | 0.22 | 0.20 | 6.39 | 12.7 | 78.5 | 12.7 | 3.5 |  |
| Spec Off | 2 | 8 | 124 | 0.48 | 0.29 | 1.14 | 13.8 | 72.3 | 16.6 | 3.9 |  |
| Spec Off | 4 | 8 | 221 | 0.86 | 0.49 | 0.95 | 15.9 | 62.9 | 16.4 | 4.6 |  |
| Spec Off | 8 | 16 | 387 | 1.51 | 0.60 | 0.99 | 18.1 | 55.4 | 18.2 | 5.3 |  |
| Spec Off | 16 | 32 | 613 | 2.40 | 0.63 | 1.46 | 22.5 | 44.4 | 22.6 | 6.7 |  |
| Spec Off | 32 | 64 | 1,160 | 4.53 | 0.67 | 1.09 | 24.7 | 40.5 | 24.7 | 7.1 |  |
| Spec Off | 64 | 128 | 1,750 | 6.83 | 0.75 | 1.18 | 33.4 | 29.9 | 33.5 | 9.3 |  |
| Spec On (Adaptive) | 1 | 8 | 51 | 0.20 | 0.22 | 8.47 | 12.1 | 82.4 | 15.0 | 3.3 |  |
| Spec On (Adaptive) | 2 | 8 | 95 | 0.37 | 0.25 | 2.85 | 16.5 | 60.5 | 25.3 | 4.6 |  |
| Spec On (Adaptive) | 4 | 8 | 182 | 0.71 | 0.63 | 1.32 | 18.3 | 54.6 | 22.9 | 5.2 |  |
| Spec On (Adaptive) | 8 | 16 | 251 | 1.01 | 0.68 | 1.80 | 27.1 | 37.0 | 30.6 | 7.4 |  |
| Spec On (Adaptive) | 16 | 32 | 419 | 1.64 | 0.87 | 2.91 | 30.5 | 32.8 | 38.4 | 9.3 |  |
| Spec On (Adaptive) | 32 | 64 | 735 | 2.87 | 0.70 | 1.43 | 37.8 | 26.5 | 46.6 | 10.8 |  |
| Spec On (Adaptive) | 64 | 128 | 1,045 | 4.08 | 0.78 | 1.50 | 54.9 | 18.2 | 65.0 | 14.9 |  |
| Spec On (Fixed 3) | 1 | 8 | 73 | 0.29 | 0.22 | 0.24 | 13.1 | 76.6 | 13.5 | 3.6 |  |
| Spec On (Fixed 3) | 2 | 8 | 120 | 0.47 | 0.24 | 0.58 | 15.2 | 65.8 | 16.5 | 4.2 |  |
| Spec On (Fixed 3) | 4 | 8 | 189 | 0.74 | 0.34 | 0.67 | 18.7 | 53.4 | 20.3 | 5.1 |  |
| Spec On (Fixed 3) | 8 | 16 | 333 | 1.30 | 0.35 | 0.64 | 21.8 | 45.8 | 25.0 | 5.9 |  |
| Spec On (Fixed 3) | 16 | 32 | 495 | 1.93 | 0.55 | 0.77 | 28.8 | 34.7 | 35.1 | 7.9 |  |
| Spec On (Fixed 3) | 32 | 64 | 721 | 2.86 | 0.64 | 0.71 | 40.1 | 24.9 | 49.0 | 10.6 |  |
| Spec On (Fixed 3) | 64 | 128 | 973 | 3.84 | 0.74 | 0.77 | 60.3 | 16.6 | 73.9 | 16.1 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
