Access date for all links: **2026-11-13**. “Date unknown” means the source gives no publication or update date.

## Decode latency and MTP

**CPU RAM reuse won’t lower ongoing decode TPOT.** A cache hit skips prefill; the KV must be loaded to GPU before generation. The measured gains are in TTFT and throughput for repeated prefixes, not per-token decode.

Your MTP error is known upstream. [Issue #52111](https://github.com/vllm-project/vllm/issues/52111) (opened 2026-08-13) records the same `KeyError`. [Commit `1114263`](https://github.com/vllm-project/vllm/commit/1114263) (referenced 2026-08-17) says the public 0731 checkpoint’s `mtp.*` tensors are three DSpark stages; its proposed fix detects `dspark_*` config keys and rejects `method=mtp`. That matches the `main_proj` clue, but your MetaX W8A8 variant may differ. The patch is not merged: the issue remains open.

The upstream [v0.28.0 MTP loader](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/models/deepseek_v4/nvidia/mtp.py) (page date unknown) remaps `mtp.{i}.*` into model-layer names; its [speculative config](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/config/speculative.py) (page date unknown) routes `deepseek_v4` to MTP. I found no merged fix for genuine MTP weight-name mapping or config knob. [MetaX v0.28.0](https://github.com/MetaX-MACA/vLLM-metax/releases) (released 2026-10-15) lists DSpark BF16-KV and `main_proj` fixes, but no MTP remap fix. No public MetaX release or PR I found declares V2 usable on MACA or registers its DSpark path. **No public upgrade path currently supports MTP/DSpark on this stack well enough to promise lower TPOT.**

## RAM options

- **Native KV offload:** `--kv-offloading-size <GiB> --kv-offloading-backend native` selects `OffloadingConnector`; flags were targeted for v0.14.0 and are present in upstream v0.28.0 ([vLLM docs](https://docs.vllm.ai/en/v0.28.0/configuration/engine_args/), date unknown; [vLLM offload blog](https://vllm-project.github.io/2026/01/08/kv-offloading-connector.html), 2026-01-08). It uses pinned host memory; I found no pinned-memory flag that fixes your failure. `VLLM_USE_SIMPLE_KV_OFFLOAD=1` selects a different connector, but is not a documented MACA fix. Upstream reports a related pinned-memory allocation bug: about **1.92×** requested shared memory on a different v0.26 deployment ([issue #53042](https://github.com/vllm-project/vllm/issues/53042), opened 2026-08-20). That is not proof of your exact OOM/hang. Current connector docs list CUDA, ROCm and XPU, not MACA. Your failures plus no MACA support evidence make native offload unsuitable to retry as a production setting.

- **LMCache CPU prefix cache:** In upstream v0.28, `--kv-offloading-backend lmcache` routes to `LMCacheMPConnector`; its pool size comes from LMCache, not `--kv-offloading-size` ([vLLM v0.28 API](https://docs.vllm.ai/en/v0.28.0/api/vllm/config/vllm/), date unknown). Current LMCache docs use `lmcache server --l1-size-gb <GiB> --eviction-policy LRU`; L1 is pinned CPU DRAM by default ([MP quickstart](https://docs.lmcache.ai/mp/quickstart.html), date unknown). Their Qwen3-8B long-document example reports mean TTFT **757→185 ms** and benchmark duration **23.47→13.79 s**; not C550 or decode TPOT ([LMCache benchmark](https://docs.lmcache.ai/getting_started/benchmarking.html), date unknown).

- **Mooncake Store:** Upstream v0.28 docs provide `MOONCAKE_CONFIG_PATH=...` plus `--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'`; pool capacity is configured separately, with `global_segment_size` per GPU and `local_buffer_size` ([vLLM v0.28 guide](https://docs.vllm.ai/en/v0.28.0/features/mooncake_store_connector_usage/), date unknown). Requires a Mooncake master and compatible SDK. vLLM reported **3.8× throughput** and **46× lower P50 TTFT** on 12 GB200 GPUs with agent traces, not this single-node MACA workload ([Mooncake results](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-05-06-mooncake-store.md), 2026-05-06). MACA support is unverified.

- **Expert weight offload:** Upstream v0.28 exposes `--cpu-offload-gb`, `--cpu-offload-params experts`, `--offload-backend prefetch`, `--offload-params experts`, and grouping flags. First version unknown; all appear in [v0.28 engine args](https://docs.vllm.ai/en/v0.28.0/configuration/engine_args/) (date unknown). UVA reads host weights during forward passes and requires a fast GPU link. KTransformers uses custom kernels; its paper’s DeepSeek decode results are different models and hardware ([SOSP ’25 paper](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf), 2025-10). Your weights already fit on GPU; offload has no demonstrated batch-1 benefit here.

## Two cache candidates

1. **LMCache, unverified on MACA:** start with a bounded 256 GiB pool:
   ```sh
   export PYTHONHASHSEED=0
   lmcache server --l1-size-gb 256 --eviction-policy LRU --chunk-size 256
   ```
   Add to vLLM: `--kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"localhost","lmcache.mp.port":5555}}'`. Requires a compatible LMCache build and working MACA host-memory pinning. Helps repeated chats/documents and preemption recovery; **not TPOT**.

2. **Mooncake Store, unverified on MACA:** add `MOONCAKE_CONFIG_PATH=mooncake.json` and the connector flag above; set a bounded CPU pool in the JSON. Requires Mooncake master/client and MACA-compatible buffer registration. More useful for shared prefixes across instances than your one-instance workload.

Next: test LMCache with the bounded pool only after confirming its MACA connector and pinning work. **Risk:** neither candidate has public C550 validation or evidence of reducing 15.5 ms TPOT.