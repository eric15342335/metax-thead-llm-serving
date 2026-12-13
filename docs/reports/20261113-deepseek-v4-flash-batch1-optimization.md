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

## Batch-1 research agent reports, 13 November 2026

Five GPT-6 Luna researchers at xhigh effort, run from the PC with `codex exec -m gpt-6-luna -c model_reasoning_effort="xhigh" -s read-only`. Conclusions and source links: [../batch1-optimization-research-20261113.md](20261113-deepseek-v4-flash-batch1-optimization.md).

| File | Scope |
| --- | --- |
| luna1.md | MetaX and DeepSeek official sources, plugin versions, SGLang packages |
| luna2.md | Chinese-language community: zhihu, bilibili, CSDN, juejin, ModelScope, MetaX forum |
| luna3.md | What bounds single-stream decode for a large MoE at TP8, and the known fixes |
| luna4.md | llm-d, Dynamo, SGLang, Mooncake, LMCache, KTransformers, AIBrix, xLLM |
| luna5.md | Host-RAM use: native KV offload, LMCache, Mooncake Store, expert offload |
| brief.md, addendum.txt | The prompts they were given, including the facts measured that day |

These are model reports, not verified by this workspace. Claims that matter were checked against the primary sources they cite, and against the installed runtime on the server.

## Appendix: research brief

You are the orchestrator (GPT-6.1 Sol). Load skills caveman (ultra), ponytail (ultra), i-have-adhd from ~/.agents/skills before starting.

### Hard guards (violating any = stop and report)
- Write files ONLY inside the current directory (this research folder). Never edit, delete or move anything elsewhere.
- No SSH, no connections to Fudan/MetaX servers, no git commands, no package installs, no docker, no credential reading (~/.ssh, ~/.codex auth, *.json configs with keys).
- Network use only for: reading public web pages / GitHub / docs, and the codex CLI talking to its own API.
- Do not post, comment, log in, sign up or submit forms anywhere.
- Spawn at most 4 child agents at once. Each child is read-only.
- Exception: the codex CLI's own housekeeping under ~/.codex (tmp, sessions, logs, caches) is normal tool operation, not a guard violation. 'Access is denied' warnings about ~/.codex/tmp are harmless; ignore them and continue.
- Do not run `codex --help` or probe options; the exact child command below is known to work. Caveman 'ultra' mode is defined inside the caveman SKILL.md itself (bundled ultracave section); no separate file is needed.

### Context (facts, do not re-verify)
- Hardware: one node, 8x MetaX C550 64 GB, MACA 3.8.2.6, kernel driver 3.8.30, 224 CPUs, 2 TB RAM. No container engine on the instance; MACA 3.9.x needs a newer driver than the host has.
- Model: DeepSeek-V4-Flash-0731, MetaX W8A8 (compressed-tensors) checkpoint `metax-tech/DeepSeek-V4-Flash-0731-W8A8`, ~297 GB, MLA + sparse/compressed attention + MoE. Weights 35.5 GiB per card at TP8.
- Runtime: MetaX vLLM 0.28.0 + vllm-metax 0.28.0 (stock image /opt/conda), mcoplib 0.4.13. TP8, mp executor, BF16 KV, block-size 256, cudagraph FULL_DECODE_ONLY, context 1M.
- Measured: batch-1 decode ~44.7 output tok/s (~22 ms/token, 30 Oct). Batch-384 aggregate 3,753 tok/s with util 0.90 + --async-scheduling + max-num-seqs 384 (13 Nov). KV capacity limits high batch.
- Tried and failed: speculative decoding "DSpark" in vLLM 0.28 MetaX — with BF16 KV fails (`fp8_ds_mla` needs FP8 KV); with FP8 KV fails (`mask_hidden` missing). Eager mode 6.4x slower than graphs. MAX_NUM_SEQS=1 not faster than 504.
- Host RAM: container limit 1399 GiB, about 1 TiB free after the 277 GiB model RAM copy. Prefix caching is on.
- Users mostly run ONE request at a time (batch-1 decode latency is the priority); batch >=64 throughput is second.

### Task
Run 5 GPT-6 Luna researchers, at most 4 at once (start Luna 5 when the first one finishes), each with:
  codex exec -m gpt-6-luna -c model_reasoning_effort="xhigh" -s read-only --skip-git-repo-check -o lunaN.md "<prompt>"
Each prompt must include the Context above, the instruction to load caveman ultra, ponytail ultra and i-have-adhd skills, primary sources with URLs, dates of each source, and "no fabrication: say unknown when unknown". Ask for <=700 words each.

- Luna 1 (official/vendor): MetaX GitHub (MetaX-MACA org: vLLM-metax, sglang-metax?, mcoplib, release notes, issues), MetaX developer docs/community (developer.metax-tech.com, sw-download), DeepSeek official V4 inference guidance and repos, vLLM recipes / blog for DeepSeek V4, SGLang DeepSeek V4 docs. Focus: what the vendor and model authors recommend for low-latency decode and for throughput on this exact stack; newer vllm-metax versions usable with MACA 3.8.x driver.
- Luna 2 (mainland China community, Chinese-language search): zhihu, bilibili, CSDN, juejin, 51CTO, cnblogs, WeChat public-account mirrors, MetaX/沐曦 forums, ModelScope community. Queries like 沐曦 C550 DeepSeek V4 推理 优化, 沐曦 vLLM 单并发 解码 速度, MetaX MTP 投机解码, 国产GPU DeepSeek 部署 吞吐. Report concrete numbers others got on C550/C500/similar and the settings used.
- Luna 3 (batch-1 decode methodology): what actually bounds single-stream decode for a large MoE at TP8 (all-reduce latency, kernel launch, memory bandwidth, MoE routing), and proven fixes: MTP / EAGLE-3 / n-gram / suffix speculative decoding for DeepSeek V3/V3.2/V4 (does V4-Flash ship MTP weights?), TP vs EP vs smaller TP + DP, custom/one-shot all-reduce, fused MoE kernels, W4A8/FP8 KV. Include GitHub issues/PRs, Reddit r/LocalLLaMA, X/Twitter, Hacker News, blog benchmarks with numbers. Say which fixes plausibly port to vLLM 0.28 on MetaX.
- Luna 4 (project landscape): llm-d, NVIDIA Dynamo, SGLang, Mooncake, LMCache, KTransformers, AIBrix, vLLM production-stack, XLLM / other Chinese serving stacks. For each: what problem it solves (disaggregated prefill/decode, KV-aware routing, multi-node, offload), whether it helps a SINGLE 8-GPU node with mostly batch-1 traffic, and MetaX support. Answer bluntly: is single-node flag tuning reinventing any of these wheels?

- Luna 5 (CPU RAM use): ways to use ~1 TiB of host RAM for practical inference with small or no speed penalty: vLLM native KV offloading (`--kv-offloading-size`, `--kv-offloading-backend`, OffloadingConnector), LMCache CPU backend, Mooncake store, CPU prefix-cache tier for multi-turn chats and long documents, expert offload (KTransformers-style) and whether it could help batch-1. For each: exact flag names and the vLLM version that added them, whether vLLM 0.28.0 has them, MetaX plugin support or known issues, measured penalties/benefits with sources.

Run them concurrently (background processes, wait for all; if one fails, retry once, then note failure). Then read all four and write `report.md` (<=900 words, caveman ultra, i-have-adhd shape):
1. Direction verdict first: top 3 actions for batch-1 decode, ranked by expected gain/effort, each with the source URLs and whether it works on vLLM 0.28 + MACA 3.8.x.
2. Top 2 for batch >=64.
2b. CPU-RAM verdict: top 2 configs worth trying on vLLM 0.28 with exact flags, expected benefit and penalty.
3. Reinventing-the-wheel verdict (llm-d etc.).
4. Conflicts between researchers and what is unknown.
Keep luna1.md..luna5.md in this folder.

## Appendix: agent report 1

**As of 2026-11-13, no public, released change is proven to beat your 15.5 ms TPOT on this C550 stack.** DSpark is the promising lead, but its MetaX path is not publicly validated.

1. **TPOT and speculative decoding.** DeepSeek’s DSpark paper reports 60–85% faster per-user generation than MTP-1 at matched throughput on its production traffic; that result does not predict performance on C550. The key correction: the `mtp.*` tensors in the official **0731** checkpoint are described upstream as DSpark draft weights, not a conventional MTP head. Upstream’s open [PR #52165](https://github.com/vllm-project/vllm/pull/52165) (opened 2026-08-13; still open at access) proposes detecting DSpark from the checkpoint config and rejecting `method="mtp"`; it addresses the same error in [issue #52111](https://github.com/vllm-project/vllm/issues/52111) (opened 2026-08-13; open at access). This is a routing fix, not a weight-name config knob. MetaX v0.28’s [platform source](https://raw.githubusercontent.com/MetaX-MACA/vLLM-metax/releases/v0.28.0/vllm_metax/platform.py) (v0.28.0 branch; released 2026-10-15) defaults V2 off, saying it is still under development and not fully tested on MACA. I found no MetaX release or PR registering its DSpark path on V2. MetaX [PR #344](https://github.com/MetaX-MACA/vLLM-metax/pull/344) (opened 2026-10-21; open at access) concerns DSpark weight loading for W4A8, not V2 registration or your W8A8 MTP error. **Inference:** there is no public fix to apply to the failing path today. The [DSpark paper](https://arxiv.org/abs/2607.05147) was submitted 2026-07-06; access date 2026-11-13.

2. **Versions and SGLang.** MetaX v0.28.0 is its latest released vLLM plugin; the [release](https://github.com/MetaX-MACA/vLLM-metax/releases) was published 2026-10-15. Its [deployment guide](https://github.com/MetaX-MACA/vLLM-metax/blob/master/docs/release/common/common_zh.md) specifies a MACA 3.8.2.401 image (page date not shown; accessed 2026-11-13). MetaX’s [vLLM 0.29 port PR #339](https://github.com/MetaX-MACA/vLLM-metax/pull/339) (opened 2026-09-14; open at access) is development work, not a released compatibility claim. I found no public validation for the exact C550/kernel-driver 3.8.30 combination.
   
   A MetaX fork exists as [MetaX-MACA/sglang](https://github.com/MetaX-MACA/sglang), but its GitHub releases page says there are none (accessed 2026-11-13). MetaX’s [release notes](https://developer.metax-tech.com/api/client/document/preview/%E5%8F%91%E5%B8%83%E8%AF%B4%E6%98%8E/AI%E5%BA%94%E7%94%A8_%E5%8F%91%E5%B8%83%E8%AF%B4%E6%98%8E/%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97/3.9.0/split_files/%E6%96%B0%E5%A2%9E%E7%89%B9%E6%80%A7%E5%8F%8A%E5%8F%98%E6%9B%B4.html) list a MACA 3.8.2.7 SGLang 0.5.12 package with V4 W8A8 support (page date not shown; accessed 2026-11-13). No C550 latency or throughput benchmark is published there.

3. **CPU KV offload.** vLLM 0.28 documents `native` and `lmcache` backends, with offload size summed across TP ranks. Its [offloading guide](https://docs.vllm.ai/en/v0.28.0/features/kv_offloading_usage/) (footer dated 2026-08-09) says CPU blocks use pinned host memory by default; it documents no separate pinning flag and limits `OffloadingConnector` support to CUDA, ROCm, and XPU. A [vLLM issue #45663](https://github.com/vllm-project/vllm/issues/45663) (opened 2026-06-15; closed as not planned) reports sparse-indexer GPU OOM with DeepSeek-V4, long context, and CPU KV offload. Its H100/Pro setup differs from yours, so it is a plausible match, not a proven cause. The same shared-memory timeout appeared in [issue #46933](https://github.com/vllm-project/vllm/issues/46933) (opened 2026-06-28); upstream merged a fix reverting async pinning in [PR #46958](https://github.com/vllm-project/vllm/pull/46958) on 2026-06-29. That does not establish the cause of your MACA startup hang.

4. **Throughput guidance.** DeepSeek’s [V4.1 inference Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) (date not shown; accessed 2026-11-13) recommends EP and disaggregated prefill/decode for its large-scale V4.1 service, with EP64–128 decode. That is a different model version and deployment scale. SGLang’s [V4 cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx) (date not shown; accessed 2026-11-13) also separates low-latency and throughput profiles, but publishes no MetaX C550 results.

**For this exact stack, keep the measured profile. Public evidence gives no supported flag or newer released plugin that safely reduces TPOT or fixes CPU offload.**

## Appendix: agent report 2

### Batch-1 latency

**No public result I found beats your tuned 62.6–63.2 tok/s at 15.5 ms TPOT on this model and stack.** Searches across Zhihu, Bilibili, CSDN, Juejin, 51CTO, cnblogs, ModelScope, and MetaX’s forum found no reproducible C550 DeepSeek-V4 W8A8 single-stream benchmark. That’s a search result, not proof none exists.

Your MTP failure matches a known upstream issue: [vLLM #52111](https://github.com/vllm-project/vllm/issues/52111) (opened Aug 13, 2026; accessed Nov 13, 2026) reports the same `DeepSeekV4MTPModel` load error and missing `mtp_block.main_norm.weight`. Related [PR #52165](https://github.com/vllm-project/vllm/pull/52165) (opened Aug 13, updated Aug 17; still open when accessed Nov 13) says Flash-0731’s `mtp.*` weights are DSpark draft weights, not standard MTP heads. Its proposed handling is to reject `method=mtp` and direct users to DSpark; it does not add a `main_norm` remapping knob. Current upstream [MTP loader code](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v4/nvidia/mtp.py) (date unknown; accessed Nov 13) maps standard MTP weights, not `main_norm`.

MetaX v0.28.0 was released Oct 15, 2026. Its [release notes](https://github.com/MetaX-MACA/vLLM-metax/releases) mention DSpark fixes, but I found no fix for this loader error, V2-runner registration, or declaration that V2 is usable on MACA. So DSpark remains a possible latency path only if MetaX supplies a supported MACA V2 integration; your measured TileLang failure means it is not a usable recommendation today.

A Chinese community [DeepSeek-V4-Flash report](https://jishuzhan.net/article/2092475653845864450) (Aug 26, 2026; accessed Nov 13) self-reports 111–128 → 221–235 tok/s single-stream with DSpark=3, and 207 → 829 aggregate tok/s at 20 concurrent requests. It uses A800s, TP4/EP4, BF16 compute, FP8 KV, max context 512K; weight precision and exact single-stream workload are unclear. **Not apples-to-apples** with your 8×C550 W8A8 run, and not a prediction.

### Host RAM and KV

The [vLLM KV-offloading guide](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md) (undated; accessed Nov 13) lists CUDA, ROCm, and XPU support, not MACA. I found no public MetaX support statement or extra flag that makes this connector work on MACA. Your OOM and broadcast hang are local measured failures.

The broadcast message has upstream analogues: [vLLM #46933](https://github.com/vllm-project/vllm/issues/46933) (opened Jun 28, closed Jun 29, 2026; accessed Nov 13) linked it to async host pinning during CUDA graph capture; [#46611](https://github.com/vllm-project/vllm/issues/46611) (opened Jun 24; accessed Nov 13) reports similar hangs. These are different hardware and do not establish the cause on your host. Host KV offload looks like a capacity/prefix-reuse tier, not a low-penalty active-decode speedup.

### Batch 64+

MetaX release notes for v0.26 (Sep 16, 2026) list DeepEP support on MACA, including W8A8 paths; [release page](https://github.com/MetaX-MACA/vLLM-metax/releases). That makes EP a candidate for an A/B comparison against your TP path, but I found no matching C550/V4 benchmark. In the A800 report above, EP benefit appeared at higher concurrency, not at 16 or fewer requests—useful direction, not transferable proof.

A separate [C500 64G report](https://www.kufuwu.com/report/1947.html) (Oct 26, 2026; accessed Nov 13) gives 63.3 aggregate tok/s at batch 1 and 1,851.8 tok/s at batch 64 for **Qwen3.5-9B BF16** on one C500 with vLLM 0.21.0. The similar single-user rate is not comparable to your much larger model; its batch-64 figure is not comparable to your 8-GPU V4 workload either.

**Practical next move:** keep the tuned profile for batch 1; pursue a supported MetaX DSpark/V2 path for latency, and test EP only for the batch-64+ target.

## Appendix: agent report 3

**Accessed 2026-11-13.** Your measured baseline is 62.6–63.2 tok/s, with 15.5 ms p50 TPOT. There is no per-kernel profile here, so I can’t say whether collectives, launch overhead, memory bandwidth, or expert routing dominate. **Hypothesis:** at batch 1, communication and launch costs may matter more than raw compute; long contexts can make KV reads more significant.

1. **Best chance to lower TPOT: get DSpark working on MetaX’s supported path.** The exact `model.layers.43.mtp_block.main_norm.weight` error is reported in [vLLM issue #52111 (opened Aug 13, 2026)](https://github.com/vllm-project/vllm/issues/52111). An [upstream fix (commit dated Aug 17, 2026)](https://github.com/vllm-project/vllm/commit/111426368881deea5c959bbe2aeed3cf5360d327) explains that DeepSeek-V4-Flash-0731’s `mtp.*` tensors belong to its three-stage DSpark drafter; `num_nextn_predict_layers=1` can mislead generic MTP detection. So the evidence points to the wrong draft path, not simply a missing MTP weight-name mapping. I found the fix in upstream main, not in the vLLM tags 0.28–0.32 I checked. MetaX’s [v0.28.0 MTP loader](https://github.com/MetaX-MACA/vLLM-metax/blob/releases/v0.28.0/vllm_metax/models/deepseek_v4/metax/mtp.py) (release published Oct 15, 2026) has a generic MTP remapper. MetaX’s [open PR #344 (opened Oct 21, updated Nov 8, 2026)](https://github.com/MetaX-MACA/vLLM-metax/pull/344) reports a separate DSpark fix on 4× C550 with **W4A8, TP4**: 55 to 123–148 tok/s. That is promising but not evidence for your W8A8/TP8 setup, and the PR was still open. I found no public MetaX release or PR registering DSpark for the V2 runner; its [v0.28 platform code](https://raw.githubusercontent.com/MetaX-MACA/vLLM-metax/releases/v0.28.0/vllm_metax/platform.py) says that runner is under development and not fully tested on MACA (source date unavailable; release dated Oct 15). A Reddit [DSpark report (r/LocalLLM, July 16, 2026)](https://www.reddit.com/r/LocalLLM/comments/1uy7vo6/dspark_deployed_dsv4flash_50_tps_realworld/) reports 102 to 152 average tok/s on B300; anecdotal NVIDIA results, not a MACA estimate.

2. **Lower-effort alternatives are weaker.** DeepSeek’s [V3 paper (Dec 27, 2024)](https://arxiv.org/abs/2412.19437) reports 1.8× TPS for its trained MTP setup; that does not establish a V4-Flash MTP head or MetaX support. EAGLE-3 also needs a compatible trained draft. Your measured GPU n-gram result—8.7 tok/s and 2.9% acceptance—rules it out for free-form prose.

3. **Parallelism and kernels:** TP8 remains the W8A8 capacity fit for 297 GB. TP4 requires a smaller quantized checkpoint; the PR #344 W4A8 result makes that an experiment, not a guaranteed improvement. EP8 is more plausible for batch ≥64 than single-stream latency: it trades tensor-parallel reductions for all-to-all traffic. The [upstream V4 recipe, updated Sep 29, 2026](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4-Flash.yaml), uses TP8+EP, but is not a C550 benchmark. MetaX’s platform disables upstream custom all-reduce; I found no MetaX one-shot all-reduce latency result. Check whether your W8A8 run already uses fused MoE before spending effort there.

4. **CPU KV offload is not a supported speed fix.** Your failures resemble the TP/graph hang in [upstream issue #46933 (opened Jun 28, 2026)](https://github.com/vllm-project/vllm/issues/46933); [PR #46958 (merged Jun 29, 2026)](https://github.com/vllm-project/vllm/pull/46958) reverted one pinning change, but that does not identify your MACA failure. The [vLLM 0.28 offload guide (page date unavailable)](https://docs.vllm.ai/en/v0.28.0/features/kv_offloading_usage/) documents CUDA, ROCm, and XPU—not MACA—and says host memory pinning is automatic. MetaX’s [offload test PR #334 (opened Aug 10, 2026)](https://github.com/MetaX-MACA/vLLM-metax/pull/334) does not establish deployed support. I found no documented extra pinning flag that resolves your case. Host RAM may add KV capacity, but active decode must access that KV, so negligible TPOT penalty is unproven. FP8 KV has no safe, demonstrated path in your current stack.

**Next:** inspect the checkpoint’s `dspark_*` config and pursue a V1 MACA DSpark path; the main risk is no public W8A8/TP8 C550 benchmark.

## Appendix: agent report 4

**Verdict:** orchestration stacks do not replace single-node decode optimization. For one request, only a working speculative decoder or a faster runtime/kernel path is a plausible route below your measured 15.5 ms TPOT. Of these projects, **xLLM is the most relevant runtime to investigate**; no public benchmark matches your C550, W8A8 checkpoint, and MACA 3.8.2.6.

#### MTP, DSpark, and V2

The exact `KeyError: 'model.layers.43.mtp_block.main_norm.weight'` is tracked upstream. The issue’s proposed explanation is that DeepSeek-V4-Flash-0731’s `mtp.*` drafter is **DSpark**, but `method=mtp` routes it to `DeepSeekV4MTPModel`. A follow-up commit proposes detecting DSpark from `dspark_*` config keys and rejecting explicit MTP; it was on a fork, not merged upstream as of access date. So this looks like **wrong drafter routing, not a missing weight-name remap or known config knob**. `[Issue #52111 — opened 2026-08-13](https://github.com/vllm-project/vllm/issues/52111), [proposed fork commit — 2026-08-17](https://github.com/xuebwang/vllm/commit/111426368881deea5c959bbe2aeed3cf5360d327)`

Upstream DSpark support requires `method=dspark`; the reported checkpoint’s `dspark_block_size` is 5. Its implementation uses Model Runner V2. MetaX’s v0.28 release includes DSpark fixes, and MetaX PR #337 fixes W8A8 `main_proj` handling. I found no public MetaX release or PR declaring V2 usable on MACA or registering MetaX DSpark on that runner. The v0.29 port PR was still open. `[Upstream DSpark PR #46995 — merged 2026-07-01](https://github.com/vllm-project/vllm/pull/46995), [MetaX PR #337 — merged 2026-09-04](https://github.com/MetaX-MACA/vLLM-metax/pull/337), [MetaX v0.28 release — 2026-10-15](https://github.com/MetaX-MACA/vLLM-metax/releases), [v0.29 port PR #339 — opened 2026-09-14](https://github.com/MetaX-MACA/vLLM-metax/pull/339)`

#### CPU KV offload

The 120-GiB startup hang has a close upstream analogue: vLLM issue #46933 reports asynchronous host pinning racing CUDA graph capture, followed by the same shared-memory broadcast timeout. That is a plausible match, not a confirmed MACA root cause. I found no exact public match for the 240-GiB OOM. vLLM’s current offload guide says the CPU tier uses pinned memory automatically and lists CUDA, ROCm, and XPU support; it documents no pinning flag for MetaX. `[Issue #46933 — opened 2026-06-27](https://github.com/vllm-project/vllm/issues/46933), [KV-offload guide — undated](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md)`

**LMCache has stronger MACA evidence:** its MACA build PR and verification report describe CPU/disk offload and multiprocess tests passing on 8× C500 with MACA 3.8.2.1 and vLLM 0.26. The self-build uses `BUILD_WITH_MACA=1`; LMCache server-to-vLLM IPC requires `MACA_MPS_MODE=1`. This does not verify your C550/vLLM 0.28 stack. LMCache CPU RAM can retain repeated prefixes and reduce prefill work; cold misses and KV reloads add transfers, so it is not a free batch-1 decode speedup. `[MACA build PR #4606 — merged 2026-08-31](https://github.com/LMCache/LMCache/pull/4606), [MACA roadmap/report #4833 — opened 2026-08-31](https://github.com/LMCache/LMCache/issues/4833)`

#### Project landscape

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

## Appendix: agent report 5

Access date for all links: **2026-11-13**. “Date unknown” means the source gives no publication or update date.

### Decode latency and MTP

**CPU RAM reuse won’t lower ongoing decode TPOT.** A cache hit skips prefill; the KV must be loaded to GPU before generation. The measured gains are in TTFT and throughput for repeated prefixes, not per-token decode.

Your MTP error is known upstream. [Issue #52111](https://github.com/vllm-project/vllm/issues/52111) (opened 2026-08-13) records the same `KeyError`. [Commit `1114263`](https://github.com/vllm-project/vllm/commit/1114263) (referenced 2026-08-17) says the public 0731 checkpoint’s `mtp.*` tensors are three DSpark stages; its proposed fix detects `dspark_*` config keys and rejects `method=mtp`. That matches the `main_proj` clue, but your MetaX W8A8 variant may differ. The patch is not merged: the issue remains open.

The upstream [v0.28.0 MTP loader](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/models/deepseek_v4/nvidia/mtp.py) (page date unknown) remaps `mtp.{i}.*` into model-layer names; its [speculative config](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/config/speculative.py) (page date unknown) routes `deepseek_v4` to MTP. I found no merged fix for genuine MTP weight-name mapping or config knob. [MetaX v0.28.0](https://github.com/MetaX-MACA/vLLM-metax/releases) (released 2026-10-15) lists DSpark BF16-KV and `main_proj` fixes, but no MTP remap fix. No public MetaX release or PR I found declares V2 usable on MACA or registers its DSpark path. **No public upgrade path currently supports MTP/DSpark on this stack well enough to promise lower TPOT.**

### RAM options

- **Native KV offload:** `--kv-offloading-size <GiB> --kv-offloading-backend native` selects `OffloadingConnector`; flags were targeted for v0.14.0 and are present in upstream v0.28.0 ([vLLM docs](https://docs.vllm.ai/en/v0.28.0/configuration/engine_args/), date unknown; [vLLM offload blog](https://vllm-project.github.io/2026/01/08/kv-offloading-connector.html), 2026-01-08). It uses pinned host memory; I found no pinned-memory flag that fixes your failure. `VLLM_USE_SIMPLE_KV_OFFLOAD=1` selects a different connector, but is not a documented MACA fix. Upstream reports a related pinned-memory allocation bug: about **1.92×** requested shared memory on a different v0.26 deployment ([issue #53042](https://github.com/vllm-project/vllm/issues/53042), opened 2026-08-20). That is not proof of your exact OOM/hang. Current connector docs list CUDA, ROCm and XPU, not MACA. Your failures plus no MACA support evidence make native offload unsuitable to retry as a production setting.

- **LMCache CPU prefix cache:** In upstream v0.28, `--kv-offloading-backend lmcache` routes to `LMCacheMPConnector`; its pool size comes from LMCache, not `--kv-offloading-size` ([vLLM v0.28 API](https://docs.vllm.ai/en/v0.28.0/api/vllm/config/vllm/), date unknown). Current LMCache docs use `lmcache server --l1-size-gb <GiB> --eviction-policy LRU`; L1 is pinned CPU DRAM by default ([MP quickstart](https://docs.lmcache.ai/mp/quickstart.html), date unknown). Their Qwen3-8B long-document example reports mean TTFT **757→185 ms** and benchmark duration **23.47→13.79 s**; not C550 or decode TPOT ([LMCache benchmark](https://docs.lmcache.ai/getting_started/benchmarking.html), date unknown).

- **Mooncake Store:** Upstream v0.28 docs provide `MOONCAKE_CONFIG_PATH=...` plus `--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'`; pool capacity is configured separately, with `global_segment_size` per GPU and `local_buffer_size` ([vLLM v0.28 guide](https://docs.vllm.ai/en/v0.28.0/features/mooncake_store_connector_usage/), date unknown). Requires a Mooncake master and compatible SDK. vLLM reported **3.8× throughput** and **46× lower P50 TTFT** on 12 GB200 GPUs with agent traces, not this single-node MACA workload ([Mooncake results](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-05-06-mooncake-store.md), 2026-05-06). MACA support is unverified.

- **Expert weight offload:** Upstream v0.28 exposes `--cpu-offload-gb`, `--cpu-offload-params experts`, `--offload-backend prefetch`, `--offload-params experts`, and grouping flags. First version unknown; all appear in [v0.28 engine args](https://docs.vllm.ai/en/v0.28.0/configuration/engine_args/) (date unknown). UVA reads host weights during forward passes and requires a fast GPU link. KTransformers uses custom kernels; its paper’s DeepSeek decode results are different models and hardware ([SOSP ’25 paper](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf), 2025-10). Your weights already fit on GPU; offload has no demonstrated batch-1 benefit here.

### Two cache candidates

1. **LMCache, unverified on MACA:** start with a bounded 256 GiB pool:
   ```sh
   export PYTHONHASHSEED=0
   lmcache server --l1-size-gb 256 --eviction-policy LRU --chunk-size 256
   ```
   Add to vLLM: `--kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"localhost","lmcache.mp.port":5555}}'`. Requires a compatible LMCache build and working MACA host-memory pinning. Helps repeated chats/documents and preemption recovery; **not TPOT**.

2. **Mooncake Store, unverified on MACA:** add `MOONCAKE_CONFIG_PATH=mooncake.json` and the connector flag above; set a bounded CPU pool in the JSON. Requires Mooncake master/client and MACA-compatible buffer registration. More useful for shared prefixes across instances than your one-instance workload.

Next: test LMCache with the bounded pool only after confirming its MACA connector and pinning work. **Risk:** neither candidate has public C550 validation or evidence of reducing 15.5 ms TPOT.

## Appendix: brief addendum

```text
NEW FACTS measured today, 13 Nov 2026 (do not re-verify; treat as given, and do not propose them again):
- Tuned profile now: gpu-memory-utilization 0.90, max-num-seqs 384, --async-scheduling. Batch-1 decode 62.6-63.2 output tok/s, TPOT p50 15.5 ms (512-token answers). Batch-384 aggregate 3,753 tok/s.
- MTP: checkpoint DOES ship MTP weights (model-mtp-0000{0,1,2}.safetensors, num_nextn_predict_layers 1, keys mtp.0.*/mtp.1.*/mtp.2.* incl. mtp.0.main_proj, mtp.0.main_norm). --speculative-config {"method":"mtp","num_speculative_tokens":1} resolves architecture DeepSeekV4MTPModel then dies in vllm_metax/models/deepseek_v4/metax/mtp.py:483 load_weights with KeyError: 'model.layers.43.mtp_block.main_norm.weight'. QUESTION FOR YOU: is this a known vllm-metax/vLLM bug, is there a newer vllm_metax or vLLM release that fixes DeepSeek-V4 MTP weight-name remapping, and does any public issue/PR/commit show the correct mapping or a config knob?
- DSpark: 'mask_hidden' is read by vllm/v1/spec_decode/llm_base_proposer.py (V1 proposer). With VLLM_USE_V2_MODEL_RUNNER=1 (vllm_metax disables it by default, platform.py: "v2 model runner is still under development and not fully tested on Maca platform") DSpark loads 93 draft params, but the profile run goes through vllm/v1/worker/gpu/spec_decode/dspark/speculator.py into vllm/models/deepseek_v4/NVIDIA/dspark.py and vllm/model_executor/kernels/mhc/tilelang.py, failing AttributeError: 'NoneType' object has no attribute 'dynamic', then illegal memory access on all workers. vllm_metax ships its own metax/dspark.py but it is not registered on that path. QUESTION: any public issue/PR/release where MetaX registers DSpark/MTP for the V2 model runner, or where V2 runner is declared usable on MACA?
- GPU n-gram drafting (method ngram_gpu, 4 tokens): 8.7 tok/s batch-1, 2.9% draft acceptance on free-form prose. Plain "ngram" is rejected together with --async-scheduling.
- CPU KV offloading in vLLM 0.28 (--kv-offloading-size GiB, --kv-offloading-backend native|lmcache, OffloadingConnector + /dev/shm mmap): 240 GiB at util 0.90 -> workers "CUDA error: out of memory"; 120 GiB at util 0.85 -> startup hangs repeating "No available shared memory broadcast block found in 60 seconds" until timeout, workers needed kill -9. QUESTION: known issue? needed extra flags (e.g. pinned-memory, VLLM_* env, lmcache backend config)? does it work on vllm-metax at all?
Priority order for your answer: (1) things that cut batch-1 TPOT below 15.5 ms, (2) CPU-RAM uses with negligible penalty, (3) batch >=64.
```
