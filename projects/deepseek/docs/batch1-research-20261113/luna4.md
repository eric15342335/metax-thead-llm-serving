**Verdict:** orchestration stacks do not replace single-node decode optimization. For one request, only a working speculative decoder or a faster runtime/kernel path is a plausible route below your measured 15.5 ms TPOT. Of these projects, **xLLM is the most relevant runtime to investigate**; no public benchmark matches your C550, W8A8 checkpoint, and MACA 3.8.2.6.

### MTP, DSpark, and V2

The exact `KeyError: 'model.layers.43.mtp_block.main_norm.weight'` is tracked upstream. The issue’s proposed explanation is that DeepSeek-V4-Flash-0731’s `mtp.*` drafter is **DSpark**, but `method=mtp` routes it to `DeepSeekV4MTPModel`. A follow-up commit proposes detecting DSpark from `dspark_*` config keys and rejecting explicit MTP; it was on a fork, not merged upstream as of access date. So this looks like **wrong drafter routing, not a missing weight-name remap or known config knob**. `[Issue #52111 — opened 2026-08-13](https://github.com/vllm-project/vllm/issues/52111), [proposed fork commit — 2026-08-17](https://github.com/xuebwang/vllm/commit/111426368881deea5c959bbe2aeed3cf5360d327)`

Upstream DSpark support requires `method=dspark`; the reported checkpoint’s `dspark_block_size` is 5. Its implementation uses Model Runner V2. MetaX’s v0.28 release includes DSpark fixes, and MetaX PR #337 fixes W8A8 `main_proj` handling. I found no public MetaX release or PR declaring V2 usable on MACA or registering MetaX DSpark on that runner. The v0.29 port PR was still open. `[Upstream DSpark PR #46995 — merged 2026-07-01](https://github.com/vllm-project/vllm/pull/46995), [MetaX PR #337 — merged 2026-09-04](https://github.com/MetaX-MACA/vLLM-metax/pull/337), [MetaX v0.28 release — 2026-10-15](https://github.com/MetaX-MACA/vLLM-metax/releases), [v0.29 port PR #339 — opened 2026-09-14](https://github.com/MetaX-MACA/vLLM-metax/pull/339)`

### CPU KV offload

The 120-GiB startup hang has a close upstream analogue: vLLM issue #46933 reports asynchronous host pinning racing CUDA graph capture, followed by the same shared-memory broadcast timeout. That is a plausible match, not a confirmed MACA root cause. I found no exact public match for the 240-GiB OOM. vLLM’s current offload guide says the CPU tier uses pinned memory automatically and lists CUDA, ROCm, and XPU support; it documents no pinning flag for MetaX. `[Issue #46933 — opened 2026-06-27](https://github.com/vllm-project/vllm/issues/46933), [KV-offload guide — undated](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md)`

**LMCache has stronger MACA evidence:** its MACA build PR and verification report describe CPU/disk offload and multiprocess tests passing on 8× C500 with MACA 3.8.2.1 and vLLM 0.26. The self-build uses `BUILD_WITH_MACA=1`; LMCache server-to-vLLM IPC requires `MACA_MPS_MODE=1`. This does not verify your C550/vLLM 0.28 stack. LMCache CPU RAM can retain repeated prefixes and reduce prefill work; cold misses and KV reloads add transfers, so it is not a free batch-1 decode speedup. `[MACA build PR #4606 — merged 2026-08-31](https://github.com/LMCache/LMCache/pull/4606), [MACA roadmap/report #4833 — opened 2026-08-31](https://github.com/LMCache/LMCache/issues/4833)`

### Project landscape

All cited pages were accessed **2026-11-13**. Dates below are source dates; `undated` means none was visible.

| Project | Main job; fit for one-node batch 1 | MetaX evidence |
|---|---|---|
| [llm-d — PD guide, undated](https://github.com/llm-d/llm-d/blob/main/guides/pd-disaggregation/README.md) | Kubernetes routing, P/D disaggregation, KV offload. No TPOT gain for one request on one replica. | Public C500X compatibility overlay; not C550 validation. |
| [NVIDIA Dynamo — routing guide, undated](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/cli/kv-aware-routing/overview.mdx) | KV-aware routing and P/D orchestration across workers. Not a single-request decode optimization. | Unknown. |
| [SGLang — docs, undated](https://docs.sglang.ai/) | Runtime with prefix caching, batching, parallelism, and P/D. Could be a runtime alternative; no upstream MetaX support found. | Unknown. |
| [Mooncake — README, integration list checked 2026-10-15](https://github.com/kvcache-ai/Mooncake/blob/main/README.md) | KV transfer and shared DRAM/SSD pool for P/D and reuse. Helps cache movement, not decode kernels. | MACA transfer support listed; vLLM C550 compatibility unknown. |
| [LMCache — roadmap, opened 2026-08-31](https://github.com/LMCache/LMCache/issues/4833) | Tiered CPU/disk/remote KV reuse and P/D transfer. Useful for repeated prefixes and capacity, not one-shot TPOT. | C500 validation on vLLM 0.26; exact stack unknown. |
| [KTransformers — README, latest dated update 2026-10-15](https://github.com/kvcache-ai/ktransformers) | CPU/GPU MoE expert offload. Could use host RAM, but model already fits; CPU-side expert work risks worse TPOT. | Unknown. |
| [AIBrix — gateway docs, undated](https://aibrix.readthedocs.io/latest/designs/aibrix-gateway.html) | Kubernetes routing, autoscaling, P/D, and KV management. Fleet infrastructure, not local decode speed. | Unknown. |
| [vLLM production-stack — README, undated](https://github.com/vllm-project/production-stack/blob/main/README.md) | Helm deployment, routing, observability, and KV reuse. No single-node kernel benefit. | Unknown. |
| [xLLM — README; DeepSeek-V4 news dated 2026-04-24](https://github.com/xLLM-AI/xllm/blob/main/README.md) | Runtime plus dynamic P/D and global KV cache. Worth screening as a runtime alternative. | Explicit MetaX **C500** and DeepSeek-V4 support; C550/W8A8 performance unknown. |

Other Chinese-stack context: vLLM-Ascend targets Huawei NPUs; Mooncake lists LMDeploy, FastDeploy, and Chitu integrations. Those integrations do not establish MetaX engine support. `[vLLM-Ascend repo — undated](https://github.com/vllm-project/vllm-ascend), [Mooncake integration list — checked 2026-10-15](https://github.com/kvcache-ai/Mooncake/blob/main/README.md)`

**So: no, single-node flag tuning is not reinventing these wheels.** These stacks solve routing, KV reuse, and multi-node scaling; local kernel/runtime work solves TPOT. For batch ≥64, the orchestration projects matter more when you add replicas or nodes. **Next:** ask MetaX for a C550 build with a supported V2 DSpark path, or benchmark xLLM on your exact checkpoint.