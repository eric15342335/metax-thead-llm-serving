## 1. Bottom line

1. **Try the checkpoint’s native MTP/EAGLE path first**, at the T-Head model-card setting `5 steps / top-k 1 / 6 draft tokens`, initially with the overlap scheduler disabled. The model card gives that recipe, upstream SGLang recommends it for low latency, and T-Head’s SAIL roadmap lists MTP support. [verified: [SGLang GLM-5.3-Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx), [T-Head SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519); verified: user-provided ModelScope card excerpt; the ModelScope page could not be opened]

2. **Sweep shallower MTP settings before raising concurrency.** Keep top-k at 1 and test 1, 2, 3, then 5 steps. The Flash cookbook recommends disabling speculation for sustained high-throughput batches because draft and verify overhead can outweigh its benefit. [verified: [SGLang GLM-5.3-Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)]

3. **Treat KDA state capacity and memory as first-class gates.** One extra recurrent-state slot is 18,452,480 bytes per card; two extra slots per request across 237 requests would cost about 8.1 GiB per card. That is a conditional arithmetic estimate. The fork’s exact MTP slot requirement is an open question. [verified: local `memory-arithmetic-20261028.md`; inferred]

4. **Consider the GLM-5.3-Flash DFlash2 drafter only if the PPU image supports its required attention backend.** A separate 1B BF16 Flash drafter is published, but its model card calls for `fa4`, and I found no evidence that this backend runs on ZW810. The Flash card reports no completed performance results. [verified: [Flash DFlash2 model card](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2); unknown: PPU `fa4` support]

5. **Defer EAGLE-3 and DSpark.** I found no published GLM-5.3-Flash EAGLE-3 drafter. SGLang’s DSpark path expects DSpark draft metadata, and I found no matching Flash checkpoint. [unknown: no matching checkpoint found in the [SpecForge repository](https://github.com/sgl-project/SpecForge) or Hugging Face search]

6. **Use n-gram speculation only for repetitive workloads.** Upstream describes it as cache/corpus-based, but its CUDA-only documentation does not establish compatibility with the PPU implementation. [verified: [SGLang speculative decoding docs](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/speculative_decoding.md); unknown: PPU support]

7. **Do not expect speculation to speed long-context prefill.** Measure TTFT separately; current evidence and the SGLang recipes support decode-latency experiments. [inferred]

## 2. Ranked options

| Option | What changes | Expected effect | Memory per card | Support evidence | Risk | Priority |
|---|---|---|---|---|---|---|
| Native MTP/EAGLE, top-k 1 | Drafts with the checkpoint’s MTP/NEXTN layer; verify with the target. Use 5 steps and 6 draft tokens as the starting point. [verified: [SGLang Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)] | Potentially lower single-request decode latency; no reliable PPU gain number. High-batch benefit may disappear. [inferred; verified: SGLang cookbook] | Checkpoint layer-45 group is 7,501,159,040 bytes. If evenly sharded, that is about 0.87 GiB/card; actual loaded delta is unknown. Extra draft KV, recurrent-state checkpoints, graph captures, and work buffers are also unknown. [verified: local `memory-arithmetic-20261028.md`; inferred] | T-Head card provides an EAGLE recipe; roadmap lists MTP for SAIL. Roadmap does not name GLM-5.3-Flash on ZW810. [verified: [SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519); model-card excerpt] | Loader may not consume layer 45 as expected; KDA state or graph memory may cut concurrency. [unknown] | **1** |
| MTP depth sweep | Keep top-k 1; sweep steps and draft-token count. | Finds the latency/throughput crossover for this model and runtime. [inferred] | Lower depth should require fewer draft states/work buffers, but exact savings are unknown. [inferred] | Same MTP evidence; exact PPU measurements absent. [verified: SAIL roadmap; unknown: PPU performance] | More steps can increase verification, KDA-state, and graph costs. [inferred] | **2** |
| Adaptive EAGLE | Selects draft depth based on batch size and observed acceptance. | Could retain low-load latency while reducing wasted work at larger batches. [verified: [SGLang adaptive speculation docs](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx)] | Multiple step tiers can require additional graph/runtime states; PPU memory cost unknown. [verified: SGLang adaptive docs; unknown: PPU cost] | Upstream supports adaptive EAGLE/EAGLE-3; local argument list contains both adaptive flags. Open question: fork and PPU behavior. [verified: upstream docs; local `vendor-server-args.txt`] | More graph tiers and startup work; test only after static MTP. [verified: SGLang adaptive docs] | **3** |
| GLM-5.3-Flash DFlash2 | Loads a separate block-diffusion draft checkpoint instead of using the native MTP path. | Worth a conditional comparison; Flash-specific gain is unpublished. [verified: [Flash DFlash2 card](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)] | 1B BF16 drafter implies roughly 2 GB raw weights before sharding/overhead; per-card placement, draft KV, and KDA-state cost are unknown. [verified: HF card; inferred; unknown] | Card’s SGLang example uses `fa4`; no evidence found for PPU `fa4`. [verified: HF card; unknown: PPU backend support] | Backend incompatibility, gated weights, KDA-state pressure. [unknown] | **4, conditional** |
| N-gram / external corpus | Drafts matches from prior output or a supplied corpus. | Could help highly repetitive prompts or output formats; unlikely to help general reasoning. [inferred] | No draft model weights; cache/corpus memory depends on configuration and data. [verified: SGLang docs; unknown: PPU allocation] | Upstream documents the method; PPU support not established. [verified: SGLang docs; unknown: PPU support] | Potential incompatibility with PPU kernels; poor match rate on varied reasoning text. [inferred] | **5, workload-dependent** |
| DSpark or external EAGLE-3 | Uses a specifically trained draft path/model. | No defensible gain estimate for GLM-5.3-Flash. [unknown] | Draft-dependent; unknown. | No matching Flash checkpoint found; DSpark expects model/config metadata for its draft. [verified: [DSpark config source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/dspark_components/dspark_config.py); unknown: matching checkpoint] | Enabling flags alone does not create a trained draft. [verified: DSpark config source] | **Defer** |

## 3. Details and flag audit

**Recommended first command-line delta for native MTP:**

```text
--speculative-algorithm EAGLE
--speculative-num-steps 5
--speculative-eagle-topk 1
--speculative-num-draft-tokens 6
--disable-overlap-schedule
```

All five flag names appear in the supplied `vendor-server-args.txt`. The values match the user-provided T-Head model-card recipe. [verified: local `vendor-server-args.txt`; verified: user-provided card excerpt]

The vendor card’s `--disable-piecewise-cuda-graph` and `--cuda-graph-max-bs` do **not** appear in the live argument list; do not copy them into this image’s launch command. The local list instead includes `--cuda-graph-max-bs-decode` and `--cuda-graph-max-bs-prefill`. [verified: local `vendor-server-args.txt`]

### Native MTP: loading, acceptance, and memory

- The local checkpoint arithmetic identifies a layer-45 tensor group of 7,501,159,040 bytes. Confirm the loaded layer and weight count from startup logs before comparing performance. [verified: local `memory-arithmetic-20261028.md`; unknown: loader behavior]
- Upstream SGLang describes GLM-5.3-Flash as containing MTP/NEXTN and recommends 5 steps, top-k 1, and 6 draft tokens for low latency. Its cookbook also recommends no speculation for high-throughput service. [verified: [SGLang Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)]
- No reliable acceptance-length or speedup measurement specific to GLM-5.3-Flash on ZW810 was found. For context only, an NVIDIA Dynamo GLM-5.2/5.3 document reports MTP acceptance length 2.69 with draft length 3 on its own setup. [verified: [NVIDIA Dynamo GLM-5.2 recipe](https://docs.nvidia.com/dynamo/dev/recipes/glm-5-2); inferred: not transferable to PPU]
- A vLLM user issue reports GLM-5.3-Flash MTP acceptance around 2.6–2.8 on one 8-GPU setup, but reports a different build with zero acceptance. [verified: [vLLM issue #59724](https://github.com/vllm-project/vllm/issues/59724); primary user report, not vendor benchmark]
- The model config’s `index_share_for_mtp_iteration=true` is intended to share DSA indexer work across MTP iterations; upstream’s worker path says this sharing applies only at top-k 1. Keep `--speculative-eagle-topk 1` for the first sweep. [verified: [SGLang EAGLE worker](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/eagle_worker_v2.py); verified: supplied model configuration]
- Local memory arithmetic gives 18,452,480 bytes of KDA state per slot per card. If the implementation needs additional state checkpoints, they can become the limiting resource before KV memory. Exact MTP slots/request and the fork’s `mamba_max_states_per_path` semantics are open questions. [verified: local `memory-arithmetic-20261028.md`; unknown: fork’s MTP slot requirement]
- SGLang issue/release history shows hybrid speculation has needed fixes for recurrent-state tracking at checkpoint boundaries. That demonstrates a real implementation risk. [verified: [issue #36889](https://github.com/sgl-project/sglang/issues/36889), [SGLang releases](https://github.com/sgl-project/sglang/releases); unknown: status in deployed commit]

### Other methods and controls

- **DFlash:** `--speculative-algorithm DFLASH`, `--speculative-draft-model-path`, `--speculative-draft-attention-backend`, and `--speculative-dflash-block-size` are present in the live argument list. Upstream implementation requires a draft model; the block size should follow its checkpoint metadata. [verified: local `vendor-server-args.txt`; [SGLang speculative hook](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/speculative_hook.py); [Flash DFlash2 card](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2); unknown: PPU `fa4`]
- **DSpark:** `--speculative-dspark-block-size`, `--speculative-dspark-confidence-sts-path`, `--speculative-dspark-sps-table-path`, and `--speculative-dspark-align-verify-tokens-to-graph-tier` exist locally. Upstream config requires DSpark-specific draft metadata; no GLM-5.3-Flash DSpark draft was found. Do not treat these as generic MTP tuning switches. [verified: local `vendor-server-args.txt`; [DSpark config source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/dspark_components/dspark_config.py); unknown: Flash draft]
- **N-gram:** `--speculative-algorithm NGRAM` and `--speculative-ngram-external-corpus-path` are present locally; the argument list also contains the n-gram capacity, corpus budget/limit, match, BFS, and trie-depth options. Upstream docs describe a CUDA implementation and constraints. [verified: local `vendor-server-args.txt`; [SGLang speculative docs](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/speculative_decoding.md); unknown: PPU support]
- **Adaptive:** `--speculative-adaptive` and `--speculative-adaptive-config` exist locally. Upstream adaptive speculation is for EAGLE/EAGLE-3 and uses batch size and observed acceptance to choose candidate depths; it is a second-stage experiment after the static sweep. [verified: local `vendor-server-args.txt`; [adaptive docs](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx)]
- **Sampling and thresholds:** `--speculative-use-rejection-sampling`, `--speculative-accept-threshold-single`, and `--speculative-accept-threshold-acc` exist locally. Keep the default thresholds for the first run; do not lower them to chase throughput without checking output-distribution effects. [verified: local `vendor-server-args.txt`; [SGLang EAGLE sampling source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/eagle_utils.py); unknown: PPU benefit]
- **Attention and draft controls:** `--speculative-attention-mode`, `--speculative-draft-attention-backend`, `--speculative-dsa-topk-backend`, `--speculative-draft-kv-cache-dtype`, `--speculative-moe-runner-backend`, and `--speculative-draft-model-quantization` all appear in the local list. Leave defaults for native MTP initially; current target DSA backends are already configured as `tilelang` and top-k as `sgl-kernel`. For an external drafter, tune its attention backend, KV dtype, MoE runner, and quantization only with that drafter’s documented PPU-compatible settings. [verified: local `vendor-server-args.txt`; verified: supplied current deployment settings; unknown: PPU-specific overrides]

## 4. Ordered test plan

These are proposed gates, not vendor-published thresholds. [inferred]

1. **Capture a matched no-spec baseline** at C1, C8, C16, and C32 for short prompts and reasoning-effort-max outputs; include the production sampling settings (temperature 1.0, top-p 0.95). Record output tokens/s per request and aggregate, TTFT, peak memory per card, active-request cap, and watchdog/crash behavior. [verified: supplied baseline and sampling settings]
2. **MTP smoke test:** start at 1 step / top-k 1 / 2 draft tokens, then test 2/1/3, 3/1/4, and 5/1/6. First use greedy decoding to check output consistency, then repeat with production sampling. Keep overlap disabled initially as in the T-Head card recipe. [verified: SGLang cookbook; inferred: sweep order]
3. **Measure acceptance and memory** at C1, C2, C4, then C8, C16, C32, and C64. Record accepted tokens per verification, per-request and aggregate throughput, TTFT, KDA-state capacity, graph capture status, and peak per-card memory. Extend above C64 only if capacity and memory remain healthy. [inferred]
4. **Select by workload:** keep speculation only where it improves the target metric. Proposed pass gate: at least 5% repeatable single-request decode-latency or aggregate-throughput improvement, without more than 5% regression on the other metric. Stop a configuration after two repeat runs show a loss, acceptance near one token, OOM, state-capacity collapse, watchdog exit, or output inconsistency. [inferred]
5. **Long-context check last:** compare no-spec and best MTP setting at 128K and 256K first; only try near 1M if measured headroom remains. Track TTFT and peak memory separately from decode speed. The baseline near-1M prefill peaks around 94 GiB/card, leaving little safety margin on 96-GiB devices. [verified: local `benchmark-20261029.md`; inferred: order]
6. **Only after static MTP is stable:** compare overlap on/off; then test adaptive depth. Try DFlash2 only after confirming its required draft backend works on SAIL; try N-gram only on a replay set with meaningful repeated text. [inferred]

## 5. Unknowns to resolve

- Whether the deployed T-Head commit loads the layer-45 tensor group as MTP weights and reports it in startup logs. [unknown]
- EAGLE MTP’s exact extra KDA states per request and `mamba_max_states_per_path` behavior in commit `e62cdd0`. [unknown]
- ZW810 support for `fa4`, DFlash2’s required kernels, and the Flash drafter’s per-rank memory footprint. [unknown]
- GLM-5.3-Flash MTP acceptance and speedup on this exact PPU stack, especially at temperature 1.0/top-p 0.95 and higher batch sizes. [unknown]
- A published GLM-5.3-Flash EAGLE-3 or DSpark draft checkpoint. [unknown]

## 6. Sources

Primary sources: [SGLang GLM-5.3-Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx), [SGLang speculative decoding docs](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/speculative_decoding.md), [SGLang adaptive speculation docs](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx), [T-Head SAIL roadmap issue](https://github.com/sgl-project/sglang/issues/37519), [Flash DFlash2 model card](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2), [SpecForge](https://github.com/sgl-project/SpecForge), [NVIDIA Dynamo GLM-5.2 recipe](https://docs.nvidia.com/dynamo/dev/recipes/glm-5-2).

Primary but user-reported measurement/issue: [vLLM issue #59724](https://github.com/vllm-project/vllm/issues/59724), [SGLang hybrid-state issue #36889](https://github.com/sgl-project/sglang/issues/36889).

Local evidence: supplied `vendor-server-args.txt`, `memory-arithmetic-20261028.md`, `benchmark-20261029.md`, and the user-provided T-Head ModelScope card excerpt.