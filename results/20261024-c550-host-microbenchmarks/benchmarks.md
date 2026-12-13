# CPU, RAM, and GPU benchmark report — 24 October 2026

## Scope and AIDA64 availability

AIDA64 Extreme requires Windows; this server runs Ubuntu inside a container. Its GPGPU suite uses OpenCL. AIDA64 itself was therefore not run, and the measurements below are independent Linux microbenchmarks, **not AIDA64 scores**. No software was installed for these tests. [Official AIDA64 requirements](https://www.aida64.com/products/aida64-extreme), [GPGPU methodology](https://www.aida64.com/user-manual/benchmarks/gpgpu-benchmark?language_content_entity=en).

## Method

- GPU: MetaX PyTorch 2.10.0+metax3.8.2.2; all eight MetaX C550 devices tested individually, sequentially. Results use two warmups and seven timed repetitions, reporting the median. CPU matrix products use five timed repetitions.
- GPU wall-clock timing synchronizes the device before and after each sample, including host launch/synchronization overhead. [PyTorch synchronization documentation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize).
- Square matrix multiplication uses N=4096 and 2×N³ floating-point operations. Inputs are all ones; every output is checked to be finite and equal to 4096. This is an execution/correctness smoke check, not a numerical-error characterization with random matrices.
- FP32 tests request `torch.backends.cuda.matmul.allow_tf32=False`; open question: how the proprietary MetaX implementation selects internal arithmetic under that flag.
- Device copy/fill use 256 MiB buffers. Copy GB/s counts one read plus one write (2×buffer bytes); fill counts one write. Pinned host-to-device/device-to-host rates count payload once. Rates use decimal GB/s.
- CPU GEMM thread counts are explicitly set to 1/8/32/64. RAM uses three 1 GiB arrays (3 GiB working set), OpenMP, one warmup plus five measured iterations, with sampled triad correctness checks.
- Default scheduler and NUMA placement were used; no affinity, NUMA rebinding, clock/power changes, or sustained thermal stress tests. These are bounded application-path samples, not guaranteed peak bandwidth or model tokens/second.

## GPU results

| GPU | FP32 TFLOP/s | FP16 TFLOP/s | BF16 TFLOP/s | Device copy GB/s | Device fill GB/s | H2D GB/s | D2H GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35.05 | 254.44 | 252.99 | 1201.27 | 1199.93 | 44.57 | 52.46 |
| 1 | 34.97 | 253.85 | 253.72 | 1161.20 | 1196.20 | 44.76 | 52.29 |
| 2 | 35.00 | 254.10 | 251.62 | 1181.21 | 1084.98 | 45.81 | 52.56 |
| 3 | 35.00 | 253.65 | 253.02 | 1172.12 | 1182.38 | 45.62 | 52.38 |
| 4 | 35.07 | 253.05 | 253.83 | 1200.81 | 1087.83 | 45.12 | 56.39 |
| 5 | 34.75 | 254.47 | 254.61 | 1145.58 | 1092.64 | 46.73 | 56.40 |
| 6 | 35.05 | 250.15 | 246.58 | 1196.87 | 1052.37 | 44.61 | 56.40 |
| 7 | 35.18 | 253.08 | 253.84 | 1192.08 | 1198.55 | 44.52 | 56.64 |

Independent GPU throughputs must not be added to claim simultaneous 8-GPU or model throughput. All GPUs expose 64 GiB memory. Timing-process allocated GPU peaks were under 2 GiB per device.

## CPU results

| Threads | FP32 GEMM median ms | TFLOP/s |
|---:|---:|---:|
| 1 | 1035.70 | 0.133 |
| 8 | 134.27 | 1.024 |
| 32 | 35.24 | 3.900 |
| 64 | 34.97 | 3.931 |

Single-thread SHA-256 of a 64 MiB buffer: **1.464 GB/s**, median 45.85 ms over seven runs. This measures the installed OpenSSL/hashlib path, potentially using CPU cryptographic instructions.

## RAM results

| Threads | Copy GB/s (read+write) | Write GB/s | Triad GB/s (two reads+write) |
|---:|---:|---:|---:|
| 1 | 11.78 | 8.81 | 13.04 |
| 8 | 80.51 | 60.92 | 93.87 |
| 32 | 135.64 | 103.42 | 159.54 |
| 64 | 136.63 | 105.40 | 143.95 |

Copy counts 2×array bytes; write 1×; triad 3×. Algorithmic byte counts exclude extra cache write-allocation traffic. First-touch placement began with the 1-thread initialization; consequently these results are not a balanced dual-socket STREAM certification.

## Multi-GPU collective correctness

**PASS:** all eight ranks completed a 1 MiB FP32 all-reduce through the installed `nccl`-named backend. Every output element was 36 (sum of rank values 1–8). This verifies this small collective path, not large-model distributed compatibility or interconnect peak speed.

All-reduce latency and the MetaXLink topology were measured separately on 7 December 2026 and are in [interconnect.md](interconnect.md).

## Reproducibility and files

All remote files are under `/root/codex-audit-2026-10-24/benchmarks/`. Existing shared project paths were not used. Generated scripts contain no file-deletion operations. The reusable launch scripts pin temporary/cache paths under the same `/root/` directory.

During collection, updating the launcher file while its first bash process was still running caused bash to reread changed bytes and start a second pass. The extra pass was stopped by terminating only the exact benchmark processes, and process absence was verified. Initial CPU/RAM JSON files downloaded before that event are retained at this directory's top level and are the reported CPU/RAM sources. `remote-results/` preserves later remote artifacts separately. GPU rows use the completed per-device JSON snapshots; timestamps and all sample durations are retained there. No result files were deleted.

The initial gcc compile used its default temporary directory before the launcher cache environment was strengthened. Subsequent launches explicitly use `/root/` for temporary/cache paths.

Reproduce with `bash /root/codex-audit-2026-10-24/benchmarks/run-benchmarks.sh`; run the small collective separately with `bash /root/codex-audit-2026-10-24/benchmarks/run-collective.sh`. Do not edit a launcher while its bash process is executing it.

Skipped: native AIDA64, peak/vendor performance validation, long thermal stress, disk benchmarks, RAM latency, FP64/integer/AES GPU tests, and large-model inference/training. Model compatibility is a separate question, answered by the model runs under `results/`.
