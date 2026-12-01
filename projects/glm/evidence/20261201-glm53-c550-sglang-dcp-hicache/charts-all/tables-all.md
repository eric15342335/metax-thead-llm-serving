## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A-nospec: DCP, no cache, spec off | 1 | 16 | 57 | 0.11 | 0.19 | 0.21 | 17.3 | 57.8 | 17.4 | 9.0 |  |
| A-nospec: DCP, no cache, spec off | 2 | 16 | 103 | 0.20 | 0.20 | 0.38 | 18.9 | 52.9 | 19.1 | 9.9 |  |
| A-nospec: DCP, no cache, spec off | 4 | 16 | 187 | 0.37 | 0.22 | 0.60 | 20.8 | 48.1 | 20.9 | 10.9 |  |
| A-nospec: DCP, no cache, spec off | 8 | 16 | 342 | 0.67 | 0.38 | 0.39 | 22.7 | 44.0 | 22.9 | 12.0 |  |
| A-nospec: DCP, no cache, spec off | 16 | 32 | 553 | 1.08 | 0.49 | 0.61 | 28.0 | 35.7 | 28.1 | 14.8 |  |
| A-nospec: DCP, no cache, spec off | 32 | 64 | 811 | 1.58 | 0.46 | 0.49 | 38.6 | 25.9 | 38.8 | 20.2 |  |
| A-nospec: DCP, no cache, spec off | 48 | 96 | 901 | 1.76 | 0.51 | 0.54 | 52.2 | 19.1 | 52.5 | 27.2 |  |
| A-nospec: DCP, no cache, spec off | 64 | 128 | 1,217 | 2.38 | 0.54 | 0.58 | 51.6 | 19.4 | 51.9 | 26.9 |  |
| A-nospec: DCP, no cache, spec off | 96 | 192 | 1,492 | 2.91 | 0.78 | 0.87 | 62.9 | 15.9 | 63.3 | 32.9 |  |
| A-nospec: DCP, no cache, spec off | 128 | 256 | 1,687 | 3.30 | 0.90 | 0.97 | 74.1 | 13.5 | 74.3 | 38.8 |  |
| A: DCP, no cache, NEXTN | 1 | 16 | 86 | 0.17 | 0.20 | 0.23 | 11.2 | 89.0 | 12.0 | 5.9 |  |
| A: DCP, no cache, NEXTN | 2 | 16 | 148 | 0.29 | 0.23 | 0.62 | 12.7 | 78.7 | 13.4 | 6.7 |  |
| A: DCP, no cache, NEXTN | 4 | 16 | 262 | 0.51 | 0.27 | 0.63 | 14.4 | 69.6 | 15.9 | 7.7 |  |
| A: DCP, no cache, NEXTN | 8 | 16 | 423 | 0.83 | 0.41 | 0.67 | 17.3 | 57.9 | 19.0 | 9.2 |  |
| A: DCP, no cache, NEXTN | 16 | 32 | 634 | 1.24 | 0.53 | 0.65 | 24.0 | 41.7 | 25.8 | 12.6 |  |
| A: DCP, no cache, NEXTN | 32 | 64 | 866 | 1.69 | 0.47 | 0.57 | 35.0 | 28.6 | 40.0 | 18.3 |  |
| A: DCP, no cache, NEXTN | 48 | 96 | 866 | 1.71 | 0.53 | 0.63 | 52.7 | 19.0 | 58.6 | 27.4 |  |
| A: DCP, no cache, NEXTN | 64 | 128 | 1,088 | 2.12 | 0.57 | 0.68 | 55.2 | 18.1 | 61.9 | 28.8 |  |
| A: DCP, no cache, NEXTN | 96 | 192 | 1,238 | 2.42 | 0.81 | 0.97 | 72.7 | 13.8 | 81.1 | 38.0 |  |
| A: DCP, no cache, NEXTN | 128 | 256 | 1,380 | 2.70 | 0.91 | 1.11 | 88.7 | 11.3 | 99.0 | 46.0 |  |
| Host cache, selective | 1 | 16 | 86 | 0.17 | 0.20 | 0.22 | 11.2 | 89.2 | 11.9 | 5.9 |  |
| Host cache, selective | 2 | 16 | 150 | 0.29 | 0.22 | 0.35 | 12.8 | 78.0 | 13.7 | 6.8 |  |
| Host cache, selective | 4 | 16 | 270 | 0.53 | 0.22 | 0.38 | 13.8 | 72.5 | 15.7 | 7.4 |  |
| Host cache, selective | 8 | 16 | 449 | 0.88 | 0.32 | 0.41 | 16.7 | 59.8 | 18.8 | 8.8 |  |
| Host cache, selective | 16 | 32 | 712 | 1.39 | 0.40 | 0.48 | 20.8 | 48.2 | 22.8 | 10.9 |  |
| Host cache, selective | 32 | 64 | 873 | 1.71 | 1.10 | 11.70 | 24.9 | 40.1 | 29.2 | 14.3 |  |
| Host cache, selective | 48 | 96 | 905 | 1.77 | 13.02 | 14.67 | 26.3 | 38.0 | 31.1 | 25.8 |  |
| Host cache, selective | 64 | 128 | 915 | 1.79 | 17.06 | 27.34 | 27.0 | 37.0 | 31.5 | 30.3 |  |
| Host cache, selective | 96 | 192 | 894 | 1.75 | 33.18 | 42.45 | 27.1 | 36.9 | 30.6 | 46.7 |  |
| Host cache, selective | 128 | 256 | 905 | 1.77 | 56.09 | 60.29 | 27.8 | 35.9 | 31.8 | 70.6 |  |
| Host cache, write_through | 1 | 16 | 87 | 0.17 | 0.19 | 0.22 | 11.1 | 89.7 | 11.9 | 5.9 |  |
| Host cache, write_through | 2 | 16 | 150 | 0.29 | 0.20 | 0.39 | 12.8 | 78.1 | 13.4 | 6.7 |  |
| Host cache, write_through | 4 | 16 | 263 | 0.51 | 0.28 | 0.56 | 14.3 | 69.8 | 15.8 | 7.6 |  |
| Host cache, write_through | 8 | 16 | 443 | 0.87 | 0.32 | 0.38 | 17.0 | 59.0 | 18.4 | 9.0 |  |
| Host cache, write_through | 16 | 32 | 705 | 1.38 | 0.60 | 0.67 | 21.1 | 47.4 | 23.6 | 11.3 |  |
| Host cache, write_through | 32 | 64 | 863 | 1.70 | 1.15 | 11.24 | 25.2 | 39.7 | 28.9 | 14.4 |  |
| Host cache, write_through | 48 | 96 | 918 | 1.79 | 12.77 | 14.30 | 25.6 | 39.0 | 29.5 | 25.7 |  |
| Host cache, write_through | 64 | 128 | 912 | 1.78 | 17.33 | 27.39 | 27.2 | 36.8 | 31.5 | 30.7 |  |
| Host cache, write_through | 96 | 192 | 877 | 1.71 | 34.62 | 43.73 | 27.8 | 36.0 | 32.3 | 48.6 |  |
| Host cache, write_through | 128 | 256 | 896 | 1.75 | 56.34 | 60.84 | 28.4 | 35.3 | 32.3 | 71.1 |  |
| Radix 132: GPU cache, 132 Mamba slots | 1 | 16 | 86 | 0.17 | 0.20 | 0.23 | 11.2 | 89.4 | 12.1 | 5.9 |  |
| Radix 132: GPU cache, 132 Mamba slots | 2 | 16 | 149 | 0.29 | 0.23 | 0.64 | 12.8 | 77.9 | 13.7 | 6.8 |  |
| Radix 132: GPU cache, 132 Mamba slots | 4 | 16 | 253 | 0.49 | 0.24 | 0.43 | 14.6 | 68.5 | 16.0 | 7.7 |  |
| Radix 132: GPU cache, 132 Mamba slots | 8 | 16 | 433 | 0.84 | 0.42 | 0.45 | 17.2 | 58.1 | 19.0 | 9.1 |  |
| Radix 132: GPU cache, 132 Mamba slots | 16 | 32 | 603 | 1.18 | 0.60 | 0.71 | 24.7 | 40.4 | 27.6 | 13.0 |  |
| Radix 132: GPU cache, 132 Mamba slots | 32 | 64 | 724 | 1.41 | 0.86 | 14.48 | 30.7 | 32.6 | 35.6 | 17.5 |  |
| Radix 132: GPU cache, 132 Mamba slots | 48 | 96 | 738 | 1.44 | 16.19 | 17.88 | 31.9 | 31.3 | 37.3 | 31.8 |  |
| Radix 132: GPU cache, 132 Mamba slots | 64 | 128 | 740 | 1.45 | 21.26 | 34.33 | 33.8 | 29.6 | 39.5 | 38.2 |  |
| Radix 132: GPU cache, 132 Mamba slots | 96 | 192 | 727 | 1.42 | 40.88 | 52.92 | 33.9 | 29.5 | 38.4 | 58.5 |  |
| Radix 132: GPU cache, 132 Mamba slots | 128 | 256 | 734 | 1.43 | 69.90 | 73.93 | 34.3 | 29.2 | 37.8 | 87.3 |  |
| Radix 264: GPU cache, 264 Mamba slots | 1 | 16 | 84 | 0.16 | 0.20 | 0.23 | 11.5 | 87.2 | 11.9 | 6.1 |  |
| Radix 264: GPU cache, 264 Mamba slots | 2 | 16 | 145 | 0.28 | 0.23 | 0.61 | 12.9 | 77.7 | 14.1 | 6.9 |  |
| Radix 264: GPU cache, 264 Mamba slots | 4 | 16 | 263 | 0.51 | 0.25 | 0.61 | 14.3 | 70.1 | 15.6 | 7.6 |  |
| Radix 264: GPU cache, 264 Mamba slots | 8 | 16 | 423 | 0.83 | 0.40 | 0.44 | 17.6 | 56.8 | 19.9 | 9.4 |  |
| Radix 264: GPU cache, 264 Mamba slots | 16 | 32 | 644 | 1.26 | 0.41 | 0.57 | 24.0 | 41.6 | 26.2 | 12.7 |  |
| Radix 264: GPU cache, 264 Mamba slots | 32 | 64 | 852 | 1.66 | 0.48 | 0.60 | 35.3 | 28.3 | 40.4 | 18.5 |  |
| Radix 264: GPU cache, 264 Mamba slots | 48 | 96 | 945 | 1.85 | 0.55 | 0.72 | 48.3 | 20.7 | 54.5 | 25.3 |  |
| Radix 264: GPU cache, 264 Mamba slots | 64 | 128 | 913 | 1.78 | 1.95 | 23.32 | 50.1 | 20.0 | 58.3 | 27.8 |  |
| Radix 264: GPU cache, 264 Mamba slots | 96 | 192 | 955 | 1.87 | 25.52 | 27.13 | 49.9 | 20.0 | 56.6 | 49.6 |  |
| Radix 264: GPU cache, 264 Mamba slots | 128 | 256 | 963 | 1.88 | 31.99 | 52.46 | 52.0 | 19.2 | 59.1 | 57.2 |  |
| Radix 396: GPU cache, 396 Mamba slots | 1 | 16 | 84 | 0.16 | 0.21 | 0.24 | 11.5 | 86.9 | 12.0 | 6.1 |  |
| Radix 396: GPU cache, 396 Mamba slots | 2 | 16 | 148 | 0.29 | 0.23 | 0.36 | 13.1 | 76.6 | 13.9 | 6.9 |  |
| Radix 396: GPU cache, 396 Mamba slots | 4 | 16 | 257 | 0.50 | 0.30 | 0.42 | 14.7 | 68.3 | 15.8 | 7.8 |  |
| Radix 396: GPU cache, 396 Mamba slots | 8 | 16 | 428 | 0.84 | 0.32 | 0.43 | 17.4 | 57.5 | 19.3 | 9.2 |  |
| Radix 396: GPU cache, 396 Mamba slots | 16 | 32 | 631 | 1.23 | 0.44 | 0.54 | 24.0 | 41.7 | 27.0 | 12.7 |  |
| Radix 396: GPU cache, 396 Mamba slots | 32 | 64 | 840 | 1.64 | 0.48 | 0.64 | 35.5 | 28.2 | 41.3 | 18.6 |  |
| Radix 396: GPU cache, 396 Mamba slots | 48 | 96 | 871 | 1.70 | 0.55 | 0.64 | 52.2 | 19.2 | 58.0 | 27.2 |  |
| Radix 396: GPU cache, 396 Mamba slots | 64 | 128 | 1,083 | 2.11 | 0.60 | 0.70 | 56.2 | 17.8 | 63.3 | 29.3 |  |
| Radix 396: GPU cache, 396 Mamba slots | 96 | 192 | 1,046 | 2.04 | 1.98 | 30.72 | 65.9 | 15.2 | 73.8 | 36.3 |  |
| Radix 396: GPU cache, 396 Mamba slots | 128 | 256 | 1,066 | 2.08 | 7.95 | 33.83 | 67.8 | 14.8 | 76.2 | 43.6 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
