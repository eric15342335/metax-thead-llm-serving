# Other inference-time optimizations

## 1. Bottom line

1. **Try BF16 KDA state first, with an accuracy gate.** The pinned fork accepts `--mamba-ssm-dtype bfloat16`; the local state formula predicts about **9.9 GiB/card saved** at the current pool size. Accuracy impact for this model is an open question, so test quality before using the savings to add cache slots. [verified: `exec_.py` in the pinned fork](https://raw.githubusercontent.com/t-head/sglang-for-sail/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/fields/exec_.py) [inferred from `memory-arithmetic-20261028.md`]

2. **Tune KDA slots, KV capacity, and request caps as one budget.** Current memory is already tight: the near-1M-token run peaked at roughly 95–96 GiB/card. Keep `--mem-fraction-static` at or below the measured 0.86 until a safer margin is demonstrated. [verified: `benchmark-20261029.md`, `speed-memory-20261028.md`]

3. **A/B the DSA backend and MoE kernels.** TileLang is live now; the T-Head model-card example uses `flashmla_sparse`, but the exact card page could not be opened here. The fork’s SAIL MoE acceleration environment flags default off in source; test one at a time and confirm the selected kernel in logs. [verified: local `vendor-server-args.txt`; [fork environment registry](https://raw.githubusercontent.com/t-head/sglang-for-sail/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/environ.py)] [unknown: exact deployed backend behavior]

4. **Tune chunked prefill for the workload mix.** Sweep the current 8192-token chunk against smaller chunks for interactive contention; measure long-prompt first-token latency and total prefill time separately. [inferred; current settings verified in `vendor-server-args.txt`]

5. **Keep radix caching on; tune state retention and policy for shared-prefix traffic.** Test `extra_buffer_lazy`, a bounded `--mamba-max-states-per-path`, and `lpm` only with a representative agentic workload; watch cold-request fairness. [verified: local `benchmark-20261029.md`; [SGLang Mamba state-cap PR](https://github.com/sgl-project/sglang/pull/31230)] [inferred]

6. **Right-size CUDA graph batches before disabling graphs.** Graphs already consume about 4.23 GiB/card. Try a decode graph cap aligned to the request cap; retain graphs unless profiling shows capture memory or graph failures are the bottleneck. [verified: local `speed-memory-20261028.md`, `vendor-server-args.txt`]

7. **Use request-side controls for output work.** Hold output caps constant in benchmarks; compare `reasoning_effort` levels as a product-quality/compute tradeoff. It is a request field, not a server flag. [verified: [GLM-5.3-Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)]

8. **Defer HiCache, FP8 KV, stochastic rounding, and W4A8 on this PPU stack.** HiCache is explicitly not yet validated on SAIL in the roadmap. [verified: [T-Head SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519)] [unknown: full INT8 latent KV support on SAIL]

## 2. Ranked options

`Args-list` means checked against the captured `vendor-server-args.txt`; CLI flags below are present unless explicitly marked absent. Environment variables and request fields are not server CLI flags.

| Option | What changes / expected effect | Memory per card | Support evidence | Risk | Priority |
|---|---|---:|---|---|---:|
| BF16 KDA state | More state/KV headroom at the same memory budget; possible KDA quality loss. | Estimated saving **~9.9 GiB** at current 1,188 slots. | Fork accepts `bfloat16`; PPU accuracy unvalidated. | Numerical drift over long decode. | 1 |
| KDA/KV budget profile | Trades recurrent-state slots against KV tokens and caps admitted requests. | Current: 20.43 GiB state + 21.80 GiB KV. | Fork args and local memory measurements. | OOM or admission/cache pressure if mis-sized. | 2 |
| DSA/MoE kernels | May improve decode throughput or prefill time if a better kernel is supported. | Usually kernel/workspace dependent; measure. | TileLang live; fork exposes alternatives; roadmap has caveats. | Kernel incompatibility, regressions, workspace spikes. | 3 |
| Chunking/scheduling | Smaller chunks can reduce prefill interference; mixed chunking may improve batching. | Mostly transient/workspace; measure peak. | Args available; current overlap schedule is on. | More scheduling overhead or longer total prefill. | 4 |
| Radix/Mamba cache policy | Retains or reuses prefix/KDA states; `lpm` favors shared prefixes. | Depends on retained state count; extra state uses pool. | Local prefix reuse measured; fork supports state cap/strategies. | Cache miss regressions; `lpm` can hurt cold-request fairness. | 5 |
| CUDA graph sizing | Fewer captured batch shapes may reduce graph memory; graph coverage may shrink. | Current graph allocation ~4.23 GiB/card. | Graph controls are present; graphs currently enabled. | Eager fallback or lower throughput at uncaptured sizes. | 6 |
| Request controls | Lower reasoning/output work can reduce generated tokens and total request time. | No persistent server-pool change. | GLM cookbook documents reasoning levels; output cap is request-side. | Quality/answer-length change; streaming cadence changes. | 7 |
| Indexer-cache precision | Could reduce DSA indexer-cache footprint; likely modest beside latent KV. | Indexer is about 0.35 GiB/card at 1M tokens in local arithmetic. | Fork has indexer controls, but accepted values/effective dtype are unclear. | Unsupported dtype or recall/quality changes. | 8 |
| HiCache / FP8 / W4A8 | Potential capacity or weight savings if the stack and checkpoint support them. | Unknown on SAIL; HiCache uses host RAM and transfer path. | Roadmap says HiCache not validated; no SM80 FP8 compute per roadmap. | Correctness, unsupported kernels, or latency regressions. | Defer |
| Watchdog and robustness | Raising watchdog permits longer stalls before termination; does not fix a hang. | None expected. | `--watchdog-timeout` is present; root cause of observed timeout is unknown. | Masks hangs and delays recovery. | Diagnostic only |

## 3. Details and exact settings

### Memory and KDA state

- **KDA state precision.** Try `--mamba-ssm-dtype bfloat16` (args-list: present). The local formula gives 18,452,480 bytes/slot/card at current FP32 SSM precision; BF16 SSM with the same convolution state gives 9,539,584 bytes/slot/card. At 1,188 slots, that is about 9.9 GiB saved before allocator overhead. [verified: `memory-arithmetic-20261028.md`; fork `exec_.py`](https://raw.githubusercontent.com/t-head/sglang-for-sail/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/fields/exec_.py)  
  **Measure:** compare fixed-seed KDA-heavy prompts, long decode, and answer quality before changing pool sizes.  
  **Do not enable** `--enable-mamba-cache-stochastic-rounding`: the fork source requires FP16 and, for Triton, SM100; these cards report compute capability 8.0. The flag exists in the args list, but the stated hardware requirement makes it unsuitable here. [verified: fork `exec_.py`; local hardware description]

- **Budget profiles.** Current `--mem-fraction-static 0.86`, `--mamba-full-memory-ratio 0.9`, page size 256, and current state/KV allocations are recorded in the local files. [verified: `vendor-server-args.txt`, `speed-memory-20261028.md`] Sweep `--mamba-full-memory-ratio`, `--max-mamba-cache-size`, and `--max-running-requests` together; each flag is in the args list. The local formula implies about 18.45 MB per KDA slot/card at current precision: 64 requests × 5 slots is roughly 5.5 GiB/card; 128 requests × 5 slots is roughly 11 GiB/card. Those are payload estimates. [inferred from `memory-arithmetic-20261028.md`]  
  For long-context profiles, preserve enough KV for the target context and cap running requests. For high-concurrency profiles, reserve enough KDA slots for the target request cap, accepting fewer KV tokens. Do not raise the current 0.86 memory fraction until peak-memory margin is established: a near-1M run sampled 95,796–96,416 MiB/card. [verified: `benchmark-20261029.md`]

- **Page size.** Test `--page-size 128` (args-list: present), keeping the Mamba tracking interval aligned; the fork docs require the tracking interval to divide page size. Smaller pages may reduce tail waste but can increase page-management overhead. [verified: [SGLang server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)] [inferred: performance direction] Measure cache fragmentation, tokens in the KV pool, prefill/decode throughput, and memory.

### Caching and scheduling

- **Radix/Mamba cache.** Keep radix cache enabled. Current `mamba_radix_cache_strategy=extra_buffer`; test `--mamba-radix-cache-strategy extra_buffer_lazy` and `--mamba-max-states-per-path 3` (both args-list: present) on workloads that revisit long shared prefixes. The cap prunes eligible interior state checkpoints; it is a soft cache-retention bound, not a limit on live requests. [verified: fork `exec_.py`; [SGLang Mamba cap PR](https://github.com/sgl-project/sglang/pull/31230)]  
  `--enable-int8-mamba-checkpoint` (args-list: present) compresses radix-cached states, not live KDA states. Upstream describes roughly doubled cached-prefix capacity at fixed memory, but PPU accuracy/performance is unvalidated. [verified: fork `exec_.py`; upstream PR] Measure prefix hit rate, first-token latency, cache memory, and output agreement.

- **Schedule policy.** For repeated agent prefixes, compare `--schedule-policy lpm` with current `fcfs` (args-list: present). LPM may select requests with longer cache reuse; test p95 latency for cold requests because LPM can starve them under high cache-hit pressure. [verified: [SGLang hyperparameter tuning docs](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning)] [risk evidence: [SGLang issue #31953](https://github.com/sgl-project/sglang/issues/31953)]  
  `--enable-priority-scheduling` is present but off; test only if clients actually send priorities. Measure per-class p95 and starvation, not just aggregate throughput.

- **HiCache.** Flags such as `--enable-hierarchical-cache`, `--hicache-size`, `--hicache-ratio`, and `--hicache-io-backend` are in the args list, and upstream documents host-backed KV caching. However, the SAIL roadmap says HiCache is not yet fully validated on SAIL. Defer until a known-good SAIL validation exists. [verified: [HiCache docs](https://docs.sglang.io/docs/advanced_features/hicache); [T-Head SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519)]

### Kernels, batching, and graphs

- **DSA.** Current DSA prefill/decode uses `tilelang`; `--dsa-prefill-backend` and `--dsa-decode-backend` support these args-list entries. A/B `tilelang` against `flashmla_sparse` only after confirming the pinned runtime actually selects and runs that backend on ZW810. The T-Head launch example uses `flashmla_sparse`, while the SAIL roadmap describes architecture-specific limitations and ongoing work; the model-card page could not be opened in this research session. [verified: local `vendor-server-args.txt`; [T-Head SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519)] [unknown: exact-card validation on this image]  
  Keep `--dsa-topk-backend sgl-kernel` as baseline; compare another backend only if the pinned fork documents it for this hardware. Measure prefill tokens/s, decode TPOT, and peak memory.

- **MoE paths.** The pinned fork environment registry defaults `SGLANG_SAIL_FUSEDMOE_OPT`, `SGLANG_SAIL_USE_ACEXT_CUDA`, `SGLANG_SAIL_DEEPGEMM_DENSE`, and `SGLANG_SAIL_DEEPGEMM_MOE` to false. [verified: [fork environment registry](https://raw.githubusercontent.com/t-head/sglang-for-sail/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/environ.py)]  
  If kernel logs and the roadmap confirm availability, test each SAIL environment variable separately. Do not substitute roadmap terms such as `SGLANG_SAIL_USE_ACEXT_HGGC` or `SGLANG_SAIL_FLA_HGGC`: those names were not found in the pinned fork’s registry. `--enable-fused-moe-sum-all-reduce` is present but off; test only if supported with PCCL. Keep custom all-reduce disabled given the deployment’s `/dev/shm` workaround. [verified: local `vendor-server-args.txt`; fork registry]  
  The roadmap discusses SAIL DeepGEMM and an INT8 autotuner. Treat tuning scripts as a later, vendor-confirmed experiment. [verified: [T-Head SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519)]

- **Shared-expert fusion.** The current launch disables it. A/B removing `--disable-shared-experts-fusion` (args-list: present) only after the fork’s kernel path is confirmed. [verified: local `vendor-server-args.txt`; model-card launch details in task brief]

- **Chunking and overlap.** Sweep `--chunked-prefill-size` at 4096, 8192, and 16384 while holding `--max-prefill-tokens` constant or sweeping it separately. Both flags are in the args list. Smaller chunks are an [inferred] way to reduce prefill interference; they may increase total prompt-processing time. `--enable-mixed-chunk` is present but off; test it as a separate change. The overlap scheduler is already enabled; turning it off with `--disable-overlap-schedule` is a diagnostic comparison, not an expected speedup. [verified: local `vendor-server-args.txt`; [SGLang server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)]

- **CUDA graphs and compile.** Compare `--cuda-graph-max-bs-decode 256` with the current capture configuration if the actual cap exceeds the 237-request limit; optionally lower prefill graph cap for memory pressure. These args are present. Retain prefill/decode graphs unless the A/B shows a benefit to disabling one. `--enable-torch-compile` is present but off and experimental upstream. [verified: local `vendor-server-args.txt`; SGLang server arguments]  
  **Do not use** `--disable-piecewise-cuda-graph`: it is absent from the vendor args list, despite appearing in the task’s model-card launch example. [verified: local `vendor-server-args.txt`]

### Precision, quantization, and request-side levers

- **KV/indexer precision.** Keep BF16 main KV. The SAIL roadmap says SM80/89 lack FP8 compute for the relevant path. [verified: [T-Head SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519)] The local arithmetic estimates the DSA indexer cache at about 0.35 GiB/card for 1M tokens versus roughly 11.36 GiB/card for the latent cache, so indexer compression has limited total-memory upside. [verified: `memory-arithmetic-20261028.md`]  
  `--qsa-indexer-dtype` exists in the args list, and its accepted values and GLM behavior are open questions. The fork defaults are `SGLANG_OPT_USE_FP4_INDEXER_CACHE=True` and `SGLANG_SAIL_BF16_INDEXER=False`. Do not change these without confirming runtime dtype and correctness. [verified: fork environment registry] [unknown: effective GLM indexer dtype]  
  No source reviewed established an INT8 **main latent KV** path on SAIL; distinguish that from INT8/FP4 indexer-cache work. [unknown]

- **Weight quantization.** Open questions: the T-Head MXFP4 checkpoint on ZW810, and a T-Head GLM-5.3-Flash W4A8 checkpoint. A third-party GLM W4A8 card targets SM90-class hardware. [unknown: T-Head MXFP4/W4A8 on ZW810] [secondary: [third-party W4A8 model card](https://huggingface.co/gpustack/GLM-5.3-W4A8)] Defer until the vendor confirms both checkpoint and kernel compatibility.

- **Request shape.** GLM-5.3-Flash supports request-level `reasoning_effort` values `low`, `high`, and `max`; the cookbook says `max` is the default. This is a chat-template request field, not a server CLI flag. Use identical output caps, prompts, sampling, and effort for performance comparisons; lower reasoning may reduce output work, but its quality tradeoff must be evaluated. [verified: [GLM-5.3-Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)]  
  `--stream-interval` is present and currently 1. Compare 1 versus 4 for event overhead and perceived streaming cadence. For multiple replicas in a future deployment, SGLang Router’s `cache_aware` policy can route to the worker with the longest cached prefix; this is router configuration, not a server flag, and does not apply to the current single TP8 server. [verified: local `vendor-server-args.txt`; [SGLang Router README](https://github.com/sgl-project/sglang/blob/main/experimental/sgl-router/README.md)]

### Watchdog event

The repeated 32K-prompt run once hit the 300-second watchdog on all ranks and exited; after restart, the repeated prompt completed and reused most of the prefix. Open question: the root cause. [verified: `benchmark-20261029.md`] A related upstream Mamba radix-cache issue documents prefix reuse edge cases, but does not match this watchdog failure. [verified: [SGLang issue #22935](https://github.com/sgl-project/sglang/issues/22935)]  
For a controlled long-context reproduction, `--watchdog-timeout 600` is in the args list; raising it only delays failure detection. Leave `--dist-timeout` unchanged absent evidence of a collective timeout. Stop if logs show no forward progress. No exact issue matching this SAIL failure was found. [unknown]

## 4. Ordered test plan

Use one variable per launch and repeat the same prompt set, tokenization, output cap, reasoning effort, and sampling. Record C1 TTFT/TPOT; C64/C128/C256 aggregate output tokens/s and p95 completion time; 128K/256K/near-1M TTFT, prefill rate, peak memory, cache hits, and restarts. The current local baselines are in `benchmark-20261029.md`. [verified]

1. **Capture baseline and reproduce the 32K cache case.** Record rank logs and cache-hit counters across cold and warm runs. Stop on any rank hang or restart.
2. **Test BF16 KDA state** with a fixed quality set before changing pool allocations. Fail on material answer-quality regression, numerical error, or stability issue.
3. **Test memory profiles** by varying state budget/request cap, then page size. Stop on OOM or peak memory above a chosen operational ceiling; a 95% VRAM ceiling is a conservative proposed gate. [inferred]
4. **A/B DSA and MoE kernels** one at a time. Require successful backend selection in logs and no correctness failures; compare decode throughput and long-prefill rate.
5. **Sweep chunking and mixed chunking.** Judge interactive TTFT and long-context total prefill separately; stop if either target workload regresses materially.
6. **Test cache strategy and `lpm`** on repeated shared-prefix traffic, including cold requests; reject policies that cause unacceptable p95 starvation.
7. **Adjust graph caps and request-side controls.** Compare graph memory and throughput by batch; compare reasoning levels with quality scoring.
8. **Run unsupported-path investigations only after vendor confirmation** for HiCache, indexer dtypes, or quantized checkpoints.

Suggested pass gate: at least 5% improvement in the targeted metric or a meaningful memory saving, no correctness regression, no watchdog/OOM, and no material p95 regression. These thresholds are proposed experiment criteria. [inferred]

## 5. Unknowns

- Effective SAIL environment values and actual selected MoE/DSA kernels in the running process.
- Whether `flashmla_sparse` works for this checkpoint on the pinned commit and ZW810.
- KDA quality impact from BF16 state, especially long decode.
- Accepted `qsa_indexer_dtype` values and effective GLM indexer-cache dtype.
- Any full latent-KV INT8 path on SAIL; HiCache validation on this frozen image.
- ZW810 support for T-Head MXFP4 checkpoint or a T-Head GLM W4A8 checkpoint.
- Root cause of the isolated 32K watchdog exit.

## 6. Sources

**Primary:** [T-Head fork environment registry](https://raw.githubusercontent.com/t-head/sglang-for-sail/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/environ.py), [T-Head fork argument fields](https://raw.githubusercontent.com/t-head/sglang-for-sail/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/fields/exec_.py), [SGLang server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments), [GLM-5.3-Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx), [T-Head SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519), [Mamba state-cap PR](https://github.com/sgl-project/sglang/pull/31230), [SGLang Router README](https://github.com/sgl-project/sglang/blob/main/experimental/sgl-router/README.md).

**Local deployment evidence:** `vendor-server-args.txt`, [`benchmark-20261029.md`](../20261029-glm-5.3-flash-ppu-benchmark.md), [`memory-arithmetic-20261028.md`](../20261028-glm-5.3-flash-memory-arithmetic.md), [`speed-memory-20261028.md`](../20261028-glm-5.3-flash-speed-memory.md).

**Secondary:** [third-party GLM W4A8 model card](https://huggingface.co/gpustack/GLM-5.3-W4A8). The T-Head ModelScope card could not be opened in this research session; its launch example is treated as supplied task context.