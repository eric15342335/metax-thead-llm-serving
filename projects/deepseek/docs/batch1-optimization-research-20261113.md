# Where batch-1 decode speed can still come from

Date: 13 November 2026. Target: DeepSeek V4 Flash 0731 W8A8 on eight MetaX C550, MetaX vLLM 0.28.0, plugin `vllm_metax 0.28.0+g666b8f.d20260929.maca3.8.2.401.torch2.10.0`, TP8, BF16 KV.

Measured starting point: 62.6 to 63.2 output tok/s at batch 1, TPOT p50 15.5 ms, 512-token answers. Aggregate at 384 concurrent requests: 3,753 tok/s.

Five GPT-6 Luna researchers at xhigh effort covered vendor sources, the Chinese-language community, single-stream decode methodology, the serving-project landscape and host-RAM use. Their reports are in the session scratchpad (`research2/luna1.md` to `luna5.md`); this file keeps the conclusions and the source links that matter.

## The checkpoint's `mtp.*` weights are DSpark draft weights

vLLM issue [#52111](https://github.com/vllm-project/vllm/issues/52111) (opened 13 August 2026, open at access) reports the exact error this workspace hit, `KeyError: 'model.layers.43.mtp_block.main_norm.weight'`, for the same checkpoint. The proposed fix in [PR #52165](https://github.com/vllm-project/vllm/pull/52165) explains that DeepSeek-V4-Flash-0731 ships three DSpark drafter stages under `mtp.*`, not a conventional MTP head, and that `num_nextn_predict_layers: 1` misleads generic MTP detection. The fix rejects `method=mtp` and points at DSpark instead; it adds no weight-name mapping.

This checkpoint's `config.json` agrees: `dspark_block_size: 5`, `dspark_target_layer_ids: [40, 41, 42]`, `dspark_markov_rank: 256`, `dspark_noise_token_id: 128799`.

So `method=mtp` is a dead end by design, and `method=dspark` is the intended path.

## Why DSpark fails here

Two routes exist, and both are blocked in this build.

**V1 engine (default).** The V1 proposer reads `self.model.mask_hidden` (`vllm/v1/spec_decode/llm_base_proposer.py:1420`). MetaX's own `vllm_metax/models/deepseek_v4/metax/dspark.py` never defines that attribute, which is the 30 October `AttributeError: 'DSparkDeepseekV4ForCausalLM' object has no attribute 'mask_hidden'`. The released v0.28.0 copy of that file also contains no `mask_hidden`, so simply installing the release would not fix this route. `parallel_drafting` is forced to `True` for `method` in `("dflash", "dspark")` (`vllm/config/speculative.py:1046`), so no flag avoids that code path; `draft_sample_method` does not control it.

**V2 model runner.** MetaX disables it: `vllm_metax/platform.py` overrides `VLLM_USE_V2_MODEL_RUNNER` to `False`, "v2 model runner is still under development and not fully tested on Maca platform". Forced on with `VLLM_USE_V2_MODEL_RUNNER=1`, DSpark gets further and loads 93 draft params, but the model it builds is vLLM's own `vllm/models/deepseek_v4/nvidia/dspark.py`, not MetaX's. That class sets `use_fp8_ds_mla_layout = True` (`vllm/models/deepseek_v4/attention.py:144`) while MetaX's sets it `False` (`vllm_metax/models/deepseek_v4/attention.py:149`, "MetaX DeepSeek V4 only supports the plain BF16 paged-cache layout"). Hence the BF16 assertion. Adding `--kv-cache-dtype fp8` satisfies it, and the run then dies inside `vllm/model_executor/kernels/mhc/tilelang.py` with `AttributeError: 'NoneType' object has no attribute 'dynamic'` followed by illegal memory access on all eight workers, because that NVIDIA kernel has no MACA quantization config.

Searches of the MetaX repository found no issue or PR mentioning `mask_hidden` or `V2_MODEL_RUNNER`, and no release note claiming the V2 runner works on MACA. Registering MetaX's DSpark model for that runner is vendor work.

## The one encouraging data point

MetaX [PR #344](https://github.com/MetaX-MACA/vLLM-metax/pull/344) ("DSpark: load ignore-listed mtp wo_a/main_proj weights unquantized", opened 21 October, rebased 8 November, still open, one file, +49/-0 in `metax/dspark.py`) fixes [issue #342](https://github.com/MetaX-MACA/vLLM-metax/issues/342): the ignore-listed `mtp.*` `wo_a` and `main_proj` tensors ship in BF16 without a `weight_scale` and were being loaded into int8 modules, giving near-zero draft acceptance. Its reported result, on **four C550 with TP4, DeepSeek-V4-Flash-0731-W4A8** and `{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}` in image `sber2b/vllm-metax:0.28.0`:

- draft acceptance 0 to 0.6% becomes 62 to 70% at position 0, 1.87 accepted tokens per draft
- single-stream decode **55 tok/s becomes 123 to 148 tok/s**

A MetaX maintainer has asked for a rebase to merge it. The author states the exact HEAD patch is unbenchmarked, and the numbers come from an equivalent fix.

This is the same GPU model as ours and roughly a 2.4x single-stream gain, which is far larger than anything flag tuning produced. It is also a different quantization (W4A8), a different TP size, and a third-party image, and it says nothing about `mask_hidden`. What it does establish is that DSpark runs on C550 with a 0.28.0-generation plugin in somebody's working configuration.

## What this rules out

- **Speculative decoding by flags alone:** no. MTP is misrouted by design, DSpark needs vendor code, GPU n-gram drafting measured 8.7 tok/s against 62.6 with 2.9% acceptance on free-form prose.
- **MetaX env knobs:** no. `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0` and `VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK=1` both landed within noise at batch 1.
- **Smaller tensor parallelism:** the W8A8 checkpoint is about 297 GB, so TP4 needs roughly 74 GiB per 64 GiB card. TP8 is the capacity floor for this checkpoint. PR #344's TP4 run uses W4A8, a different checkpoint.
- **Expert or weight offload to host RAM:** the weights already fit in GPU memory, and moving experts to the CPU adds work on the slower side.
- **Serving frameworks for a single node and single stream:** llm-d, NVIDIA Dynamo, AIBrix and vLLM production-stack solve Kubernetes routing, KV-aware request routing and prefill/decode disaggregation across replicas. With one node, one replica and one request in flight there is nothing for them to route. Mooncake and LMCache are KV-reuse tiers, which cut time to first token on repeated prefixes rather than per-token decode time. They operate above the engine, and batch-1 TPOT is set by kernels and collectives inside it.

## Host RAM: what it is actually good for

The container has 1,399 GiB with about 1 TiB free beside the 277 GiB model copy, and `/dev/shm` offers 1.4 TB. Every researcher reached the same conclusion: a KV tier in host RAM skips prefill on a repeated prefix and cannot speed up ongoing decode, because the KV still has to be read from GPU memory each step. Its payoff is time to first token in multi-turn chats and repeated documents.

vLLM 0.28's own [offloading guide](https://docs.vllm.ai/en/v0.28.0/features/kv_offloading_usage/) lists CUDA, ROCm and XPU for `OffloadingConnector`, not MACA. The two attempts here failed (GPU out of memory at util 0.90, startup hang at 0.85; see `../results/20261113-0731-throughput-tuning/batch1-attempts.md`). Upstream issue [#46933](https://github.com/vllm-project/vllm/issues/46933) describes the same `No available shared memory broadcast block` timeout from asynchronous host pinning racing graph capture, on different hardware.

LMCache has the better MACA evidence: its [MACA build PR #4606](https://github.com/LMCache/LMCache/pull/4606) (merged 31 August 2026) and [report #4833](https://github.com/LMCache/LMCache/issues/4833) describe CPU and disk offload passing on eight C500 with MACA 3.8.2.1 and vLLM 0.26, built with `BUILD_WITH_MACA=1` and needing `MACA_MPS_MODE=1` for its IPC. That is a different card, MACA version and vLLM version, so it is a lead rather than a supported configuration.

## Ranked directions

1. **A second runtime venv with the released v0.28.0 plugin plus MetaX PR #344, then `method=dspark`.** The only route with a credible 2x batch-1 gain. The workspace already has the mechanism: `dsctl.sh` takes `RUNTIME=` and `install-glm-runtime.sh` shows how to build an isolated venv from uploaded wheels while leaving `/opt/conda` untouched, which matters because the MetaX index is unreachable from the instance. Risks: `mask_hidden` is absent from the released plugin too, so the V1 route may still fail and the V2 route may still need vendor registration; and this means running patched vendor code, which `AGENTS.md` puts behind the user's authorization.
2. **Ask MetaX directly**, on issue #342 or a new issue: whether `method=dspark` is expected to work with W8A8 and BF16 KV on the V1 engine, which plugin version registers MetaX's DSpark model for the V2 runner, and whether a C550 W8A8 TP8 reference configuration exists. Cheap, and it is the only route to a supported answer.
3. **LMCache as a CPU prefix tier**, for time to first token in long chats rather than decode speed, built with `BUILD_WITH_MACA=1` against this stack. Treat as an experiment; the native connector already hangs here.
4. **Expert parallelism for the batch-64-and-up target only.** MetaX's v0.26 notes list DeepEP on MACA including W8A8 paths, and DeepSeek's own guidance uses EP for large-scale serving. No C550 benchmark exists, and the community A800 report shows the EP benefit appearing at high concurrency, not at single-stream.
5. **Another engine**: MetaX release notes mention a MACA 3.8.2.7 package with SGLang 0.5.12 and V4 W8A8 support, and xLLM advertises MetaX C500 plus DeepSeek V4 support. Both are large efforts with no published C550 numbers.

## Negative results worth keeping

- No public benchmark was found for DeepSeek V4 on C550 at any batch size, in English or Chinese sources. A C500 report gives 63.3 tok/s at batch 1 for Qwen3.5-9B BF16, a far smaller model, which is not comparable.
- The community A800 report (TP4/EP4, FP8 KV, BF16 compute) self-reports 111-128 tok/s rising to 221-235 with DSpark at 3 tokens. Different hardware and precision; useful only as a sign that DSpark is where the single-stream gains are.
- `vllm_metax` 0.28.0 is the newest release (15 October 2026). v0.29 exists only as open PR #339. Nothing newer is available for MACA 3.8.x.
