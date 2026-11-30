# Batch-1 decode utilization and profiling

Research date: 14 November 2026. Scope: DeepSeek V4 Flash 0731 W8A8, TP8, eight C550; no server actions taken.

## Evidence and estimate

Latest benchmark: ../results/20261113-0731-comprehensive/README.md. Short-prompt TPOT is 15.5 ms (64.5 decode tok/s); 63 tok/s includes prefill. At 1M context TPOT is 17.3 ms. Peak aggregate throughput is 3,815 tok/s at 384 clients, which is a different objective.

Official model card: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 . Flash has about 13B active parameters. The local official-config.json has 43 layers, 256 routed experts, six selected plus one shared expert per layer. The adjacent config.json in the reduced-model research directory is a two-layer toy and must not be used for full-model estimates.

A first-order short-context active-weight roofline assumes 13 GB INT8 weight reads per token, perfect eight-way balance, and no communication/launch/KV overhead. This is an approximation: mixed precision, embedding access, scales, replication, cache reuse and extra kernels alter actual traffic.

Audit bandwidth: ../../server-audit/benchmarks/benchmarks.md, 1.146–1.201 TB/s per device on copy. Extrapolated ideal eight-device bandwidth is 9.16–9.61 TB/s (not measured simultaneously). Weight-only floor = 13 GB / bandwidth = 1.35–1.42 ms/token; ceiling = 705–739 tok/s. At 15.5 ms/token, implied useful weight bandwidth is 0.839 TB/s node-wide or 8.7–9.2% of that extrapolated ceiling. This is useful-byte efficiency, NOT measured HBM bandwidth utilization or a realistic promised speedup. Layer serialization and small GEMV inefficiency make this roofline optimistic.

Parameter-matmul work estimate: 2*13B / 0.0155 = 1.68 TFLOP-equivalent/s across the node, excluding attention and other work. Relative to eight extrapolated ~250-TFLOP/s BF16 GEMMs, this is ~0.084%; that is an illustrative BF16 reference, NOT W8A8 hardware MFU. A matching INT8 peak and executed-operation accounting are needed for that. The simple W8A8 weight arithmetic intensity is ~2 operations/byte, explaining why batch-1 cannot approach large-GEMM compute utilization.

Do not divide the entire ~297 GB checkpoint by each token time: inactive experts stay resident but are not all read per token. Memory allocated, sampled Xcore activity, memory bandwidth, occupancy and compute utilization are distinct quantities.

## Existing profiling and next experiment

Old eager traces already exist in ../results/eager-20261027-2048/. allreduce-summary.csv has 1,392 calls/rank; rank 3 averaged 10.59 us versus 1,872–1,939 us for the others. The historical report found rank 3 arriving ~1.93 ms late and nearly aligned completion times. This is evidence for arrival skew in that old eager capture, not proof of slow interconnect or the current graph-mode bottleneck. The old PID-attach mcTracer attempt failed; the later torch-profiler capture succeeded.

First use the existing vLLM torch-profiler integration on the actual graph-enabled tuned profile. Preserve graph mode, TP8, quantization and scheduling; warm up first, then start profiling during an already running single request and capture 16–32 steady decode steps on all eight workers. Disable stack/shapes initially to reduce perturbation; verify traces actually contain GPU kernels and graph replay internals. Compare against unprofiled TPOT before and after. Existing capture example: ../deployment/profile_capture_eager_20261027_2048.sh; reuse its endpoint pattern, not its old eager launcher/model name/cancellation behavior blindly. Prefer a bounded request which completes normally. Confirm exact profiler options against installed v0.28 CLI/source.

Time-account each token on the critical rank: GPU idle gaps; quantized attention projections and MoE kernels; routing, mHC and normalization; attention/indexer; collectives and inter-rank arrival skew; CPU dispatch. Align ranks rather than summing collective durations across devices. Inspect graph padding and GEMV/grouped-MoE shapes. Repeat at batch 1/2/4/8 and short/64K context with no competing prefill. Use existing serving_sweep.py/bench_matrix.py rather than a new benchmark implementation.

Tools, in order:
1. vLLM torch profiler + MACA PyTorch collector, view exported Chrome traces in Perfetto. This path has local evidence of success. PyTorch reference: https://docs.pytorch.org/docs/stable/profiler . vLLM reference (newer v0.29; installed flags still need checking): https://docs.vllm.ai/en/v0.29.0/contributing/profiling/ .
2. Matching-SDK mcTracer if graph kernels/API timing are missing. Vendor describes Runtime API and kernel activity capture plus a viewer: https://developer.metax-tech.com/doc?category_ids=61 . Do not repeat the failed attach method without diagnosing its failure.
3. Matching-SDK mcProfiler on the dominant kernels for hardware counters, memory/computing/scheduling and roofline views. Official manual: https://developer.metax-tech.com/api/client/document/file/211/preview/?file_type=pdf . This older manual describes Windows GUI/Linux sampling and libmcToolsExt linkage; confirm requirements with the installed SDK version. The catalog currently advertises 3.9.1 documentation, while this serving stack is 3.8.2.6: no SDK upgrade implied. Counter collection is a separate diagnostic run, not a speed benchmark.
4. If host gaps/skew dominate, use Linux perf sched/record and NUMA/thread-placement inspection. If hardware calibration is needed, vendor mxvs covers memory bandwidth and compute tests; representative read/GEMV and small-message collective latency matter more than large-copy bandwidth alone.

Decision rules: idle gaps -> graph/dispatch/host scheduling; late rank -> find its pre-collective critical path; weight kernels -> read bandwidth, launch granularity, fusion and quantization; communication after simultaneous arrival -> small-message collective optimization; long-context growth -> attention/KV. W4A8 plus TP4 is a separate measured experiment to reduce traffic and rank count, with runtime compatibility and correctness established first. DSpark remains promising but the previous research records unsupported-runtime failures; it is not the first profiling step. CPU offload and serving routers do not address this resident-model decode question.
