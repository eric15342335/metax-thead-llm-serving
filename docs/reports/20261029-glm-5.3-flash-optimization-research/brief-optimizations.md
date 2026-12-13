
## Your assignment: other inference-time optimizations

Find the inference-time optimizations, other than parallelism layout and speculative decoding, that are worth trying for this model on these cards. Cover at least:

- Cache and state precision: KV cache dtype options (FP8 needs FP8 compute; is there an INT8 KV path on SAIL?), the DSA indexer cache dtype (the roadmap mentions MXFP4/BF16/INT8 indexer caches), `mamba_ssm_dtype` (bfloat16 halves KDA state; accuracy impact for KDA?), `enable_mamba_cache_stochastic_rounding`.
- Memory budget: `mem_fraction_static`, `mamba_full_memory_ratio`, `max_mamba_cache_size`, `max_running_requests`, page size, and how to trade KV tokens against recurrent-state slots for long-context versus high-concurrency profiles.
- Caching: radix/prefix cache for hybrid models (how SGLang caches KDA state at prefix boundaries, `mamba_max_states_per_path`), HiCache (`enable_hierarchical_cache`, `hicache_*`) to spill KV into the 1.5 TB host RAM (is it validated on SAIL? the roadmap says not yet), and `schedule_policy` (for example lpm) for agentic workloads with shared prefixes.
- Scheduling and batching: chunked prefill size and max prefill tokens versus long-context first-token latency, `enable_mixed_chunk`, overlap scheduler, priority scheduling, decode batch limits.
- Kernels and graphs: CUDA graph settings (piecewise graphs, prefill graphs, max batch sizes), `enable_torch_compile`, DSA backends (current `tilelang` vs `flashmla_sparse` used in T-Head's card), DSA top-k backends, mamba backend, `enable_fused_moe_sum_all_reduce`, shared-expert fusion (disabled), custom all-reduce (disabled on SAIL), MoE GEMM paths (ACEXT, SAIL DeepGEMM, Triton fused-MoE tuned configs for PPU-ZW810, the DeepGEMM INT8 autotuner `tune_deepgemm_int8.py`), and SAIL environment flags (`SGLANG_SAIL_*`, for example ACEXT HGGC, DeepGEMM dense/MoE, FUSEDMOE_OPT, FLA_HGGC). Find which are on by default in this fork and which could still help.
- Quantization alternatives on ZW810: W4A8 INT4-expert MoE through ACEXT (`mixed_precision_w4` in the roadmap) and whether any GLM-5.3-Flash W4A8 checkpoint exists; MXFP4/FP8 checkpoints on SM80.
- Request-side levers: `reasoning_effort` low/high/max, output caps, structured output overhead, stream interval, and cache-aware routing if two replicas are ever used.
- Robustness: the one-off 300 s watchdog timeout on a repeated 32K prompt; settings that change watchdog or distributed timeouts, and known SGLang issues that match.

For each item give: expected benefit (with sources or clearly marked estimates), memory impact, risk, support evidence for upstream SGLang / the T-Head fork / PPU, exact flags or environment variables, and how to measure it. Rank them.
