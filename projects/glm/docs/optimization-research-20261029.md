# GLM-5.3-Flash optimization research for 8 PPUs — 29 October 2026

Experiments to try later on the eight ZW810 PPUs, ranked within each group:
parallelism layouts, speculative decoding and other runtime settings. Four
read-only Codex agents did the research: GPT-6.1-Sol at
reasoning effort xhigh for parallelism, and GPT-6 Luna at max for speculative
decoding, other optimizations and platform support. Their main claims were then
checked against the sources at the end and our own launch log. Prompts and
reports are in
[evidence/optimization-research-20261029](../evidence/optimization-research-20261029/README.md).

Every flag named here exists in the image's server arguments
(`vendor-server-args.txt` in that folder). Speeds measured on other hardware
are context, not predictions for PPU.

## Starting point

From the [29 October benchmark](benchmark-20261029.md) and its
`--mem-fraction-static 0.86` launch log (`profile-retry-20261029.log` in
`long-results-retry-20261029.tar.gz`):

- TP8, W8A8 INT8, BF16 KV, DSA prefill and decode on TileLang, no speculative
  decoding. Chunked prefill 8192, page size 256, schedule policy fcfs, radix
  cache and overlap scheduler on, custom all-reduce off.
- 46.31 output tokens/s for one request; 2,760.75 tokens/s at concurrency 256.
- A 999,392-token prompt reached first text after 298.44 s (about 3,350 prompt
  tokens/s) and finished after 307.98 s.
- Memory per card: weights 38.17 GiB, recurrent (KDA) state 20.43 GiB, KV
  21.80 GiB (2,012,672 tokens), CUDA graphs 4.23 GiB.
- The state pool has 1,188 slots at 5 per request, which caps running requests
  at 237. Decode graphs are captured up to the same 237.
- KV costs 11,630 bytes per token per card, because every TP rank holds a full
  copy of the DSA latent cache ([memory arithmetic](memory-arithmetic-20261028.md)).
- One 32K request hit the 300 s watchdog and the server exited. The cause is
  unknown.

## Before any experiment

- [launch_from_ram.py](../../../serve/ppu-zw810/glm-5.3-flash/launch_from_ram.py) passes only
  `--mem-fraction-static` and `--enable-metrics` to the image launcher. Each
  experiment first needs an option there that passes extra server args
  through, checked with `tools/quality/check.ps1`.
- The image launcher asserts 8 PPUs and TP8. PP2×TP4, two TP4 copies and the
  prefill/decode split change that, so they need approval before the launcher
  changes.
- Compare every change with a fresh TP8 run using the same tool
  ([serving_sweep.py](../../../lib/serving_sweep.py)) and cases: one request,
  concurrency 256, and the 128K, 256K and 1M prompts. Keep
  `--mem-fraction-static` at 0.86 unless memory is what is being tested.
- When a change can alter outputs (MTP, BF16 state, kernel flags), compare
  answers first: a fixed prompt set at temperature 0, plus an accuracy set
  such as the cookbook's GSM8K check.

## Speculative decoding

1. **Native MTP, first.** The checkpoint has one MTP layer (the
   7,501,159,040-byte layer-45 tensor group in the
   [memory arithmetic](memory-arithmetic-20261028.md)), so no draft model is
   needed. T-Head's INT8 model card launches with:

   ```text
   --speculative-algorithm EAGLE --speculative-num-steps 5
   --speculative-eagle-topk 1 --speculative-num-draft-tokens 6
   --max-running-requests 64 --disable-overlap-schedule
   ```

   - The captured image's tested profile turns speculation off
     ([research.md](research.md)), so check in the startup log that the MTP
     layer actually loads.
   - Sweep steps/topk/draft tokens at 1/1/2, 2/1/3, 3/1/4 and 5/1/6. The
     cookbook's low-latency profile is 5/1/6, but in its TPU run 3/1/4 beat it
     at the same acceptance length.
   - Keep topk at 1. The model config shares DSA indexer work across MTP steps
     (`index_share_for_mtp_iteration`), and upstream only does that at topk 1.
   - Always set `--max-running-requests`: with MTP on, SGLang otherwise lowers
     it to 48. MTP may also need extra recurrent-state slots per request, which
     would lower the 237 cap; the startup log reports the cap.
   - Read the acceptance length from the server log or metrics before looking
     at speed. Two non-PPU data points: a user report on 8× RTX PRO 6000
     ([vllm-project/vllm#59724](https://github.com/vllm-project/vllm/issues/59724))
     shows acceptance 2.6–2.8 and decode rising from about 80 to 159–190
     tokens/s, while another build in the same issue accepted nothing; NVIDIA's
     Dynamo GLM-5.2 recipe reports acceptance 2.69 with 3 draft tokens.
   - Compare outputs with MTP on and off. Speculation on hybrid models has
     needed upstream fixes for recurrent-state tracking
     ([sgl-project/sglang#36889](https://github.com/sgl-project/sglang/issues/36889)).
   - It is a latency setting. The cookbook's high-throughput profile turns
     speculation off, and MTP cannot be combined with DP attention or the
     prefill/decode split.
   - If MTP fails in the image, compare with
     [sgl-project/sglang#45946](https://github.com/sgl-project/sglang/pull/45946),
     merged on 29 October, which adds SAIL hooks for MLA with MTP/EAGLE
     support.
2. **Adaptive draft depth** (`--speculative-adaptive`), once a fixed setting
   works.
3. **N-gram** (`--speculative-algorithm NGRAM`) needs no extra weights but only
   helps when the output repeats the input, such as code edits or quoted
   retrieval text.
4. **Not now.** DFlash2 (`incoai/GLM-5.3-Flash-DFlash2`) needs FlashAttention
   4, which the SAIL PR above lists as unsupported. EAGLE-3 and DSpark have no
   trained drafts for this model.

## Parallelism

Sol's ranking keeps one TP8 model copy as the base. EP and DP attention are
the plausible throughput experiments.

### Flag changes only

1. **EP8 for the experts.**

   ```text
   --tp-size 8 --ep-size 8 --moe-a2a-backend none
   ```

   Each card holds 36 whole experts instead of an eighth of all 288; the
   all-reduce pattern and memory stay about the same. The cookbook's B300 run
   used TP8 with EP8. If experts load unevenly, EPLB (`--enable-eplb`,
   `--ep-num-redundant-experts`) can rebalance them at the cost of memory for
   the extra copies.
2. **DP attention**, size 2 first, then 4 and 8.

   ```text
   --tp-size 8 --attn-dp-size 2 --dp-size 1 --ep-size 1
   --moe-a2a-backend none --moe-dp-size 1
   ```

   At size 2, the default card order makes each attention group one fully
   connected four-card clique. Each group keeps KV only for its own requests,
   so total KV capacity grows with the DP size; the 237-request cap and the
   longest single request should stay about the same. It rules out MTP. Later
   knobs to try one at a time: `--enable-dp-lm-head` and
   `--moe-dense-tp-size 1`.

### Need new software or a launcher change (ask first)

3. **DeepEP all-to-all, then overlap.**

   ```text
   --moe-a2a-backend deepep --deepep-mode auto --moe-runner-backend deep_gemm
   --deepep-dispatcher-output-dtype int8
   ```

   About 0.86 GiB more per card. Then try `--enable-single-batch-overlap` or
   `--enable-two-batch-overlap`. The fork has PPU DeepEP code and a Qwen3.5
   test configuration combining DeepEP, DP attention and NEXTN (MTP), but no
   published passing run. Alibaba's
   [DeepEP guide](https://help.aliyun.com/en/document_detail/3031987.html)
   (v2.1) names 真武810E (ZW810E), not our ZW810, and needs a separate
   `deep_ep` wheel, which would be a change to the frozen image. The PPU
   [SDK notes](https://help.aliyun.com/en/document_detail/2878029.html) warn
   that simultaneous PCCL communicators can occasionally deadlock and suggest
   `NCCL_MIN_NCHANNELS` of 16 or less; stop on any hang.
4. **PP2×TP4.**

   ```text
   --tp-size 4 --pp-size 2 --disable-overlap-schedule
   ```

   Put stage 0 on cards 0–3 and stage 1 on cards 6, 7, 4, 5 in that order, so
   TP traffic stays inside a fully connected clique and each stage-to-stage
   hop is a direct cross link (0-6, 1-7, 2-4, 3-5). Each card holds half the
   DSA layers, so KV capacity roughly doubles, while recurrent state per
   request per card is unchanged. Pipeline bubbles cost speed when few
   requests are running.
5. **Two TP4 copies** (`--base-gpu-id 0` and `--base-gpu-id 4`) behind SGLang
   Model Gateway with cache-aware routing. No traffic crosses between the two
   cliques, but the estimated TP4 weights of 75.4–76.3 GiB per card leave only
   18.6–19.5 GiB: roughly 256K context per request at low concurrency with
   `--mem-fraction-static 0.90`. Best for many short requests.

### Not ready yet

6. **Prefill context parallel** would target the 298 s first-text time of a 1M
   prompt.

   ```text
   --attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave
   --moe-dense-tp-size 8
   ```

   The fork leaves its CP code inactive on SAIL, and its GLM-5.2 CP test does
   not cover this hybrid model. The cookbook allows EP only at 1 or at the CP
   size, and no CP together with the prefill/decode split.
7. **Decode context parallel** (`--dcp-size 2` or `4`) stripes the latent KV
   across cards instead of copying it; index keys stay replicated. Sol
   estimates 11,264/c + 363 bytes per token per card for DCP size c: 5,995 at
   DCP2 and 3,179 at DCP4, against 11,630 now. The flag exists, but the
   GLM-Flash NoPE fix it depends on
   ([sgl-project/sglang#39117](https://github.com/sgl-project/sglang/pull/39117))
   is still open, and PPU support is unknown.
8. **Prefill/decode split (4+4) or PDMux**, last. The cookbook calls PD a
   mechanical preview with dummy weights, speculative decoding doesn't start
   under PD, both the DSA KV and the recurrent state would have to transfer,
   and each half has the TP4 memory limit. Whether SAIL supports the Green
   Context streams PDMux uses is unknown.

## Other runtime settings

1. **BF16 recurrent state.** `--mamba-ssm-dtype bfloat16` halves the 19.74 GiB
   SSM state (the 0.69 GiB conv state stays), freeing about 9.9 GiB per card.
   That allows about twice the running requests (the launch log itself
   suggests this to lift the 237 cap) or about 0.9M more KV tokens. Check
   long-context answers against the FP32-state baseline before keeping it.
2. **An explicit memory split.** The log's other suggestions for the cap are
   `--mamba-full-memory-ratio` (0.9 now; the cookbook calls it a generic
   default) and `--max-mamba-cache-size`, together with
   `--max-running-requests`. Decode graphs follow the running-request cap
   automatically (the image's graph config goes up to batch 512), so no graph
   flag is needed, but graph memory grows with the cap.
3. **SAIL MoE environment flags**, one at a time: `SGLANG_SAIL_FUSEDMOE_OPT`,
   `SGLANG_SAIL_USE_ACEXT_CUDA`, `SGLANG_SAIL_DEEPGEMM_DENSE` and
   `SGLANG_SAIL_DEEPGEMM_MOE`. All default to off and none is set in our logs;
   the ACEXT INT8 GEMM runs anyway. The `SGLANG_SAIL_USE_ACEXT_HGGC` and
   `SGLANG_SAIL_FLA_HGGC` names from the roadmap are not in the pinned fork.
4. **DSA prefill backend.** T-Head's model card runs DSA prefill and decode on
   `flashmla_sparse`; our image chose TileLang for BF16 KV. Try
   `--dsa-prefill-backend flashmla_sparse` first, leaving decode on TileLang.
   The card also uses `--nsa-decode-backend`, `--cuda-graph-max-bs` and
   `--disable-piecewise-cuda-graph`, which this image doesn't have, so its
   command (written for T-Head SGLang 0.5.18) can't be used as is.
5. **Prefill chunk size**: 8192 now, with `--max-prefill-tokens` 16384. Try
   4096 and 16384, each with and without `--enable-mixed-chunk`. Keep 4096 in
   the sweep because the log reports an ACEXT token limit of 4096.
6. **Prefix cache**, for shared system prompts and agent loops: keep the radix
   cache on, and try `--mamba-radix-cache-strategy extra_buffer_lazy`,
   `--mamba-max-states-per-path 3`, `--enable-int8-mamba-checkpoint` and
   `--schedule-policy lpm`.
7. **Small ones**: `--stream-interval` above 1 at high concurrency, and a
   `reasoning_effort` below max where shorter thinking is acceptable.

Present in the image but low priority or not researched:
`--enable-fused-moe-sum-all-reduce` (only if PCCL supports it),
`--enable-torch-compile` (experimental upstream, no SAIL evidence),
`--enable-quant-communications`, `--num-continuous-decode-steps`,
`--enable-dynamic-chunking` and `--enable-linear-replayssm-spec`.

## Leave for now

- **FP8 KV**: compute capability 8.0 has no FP8 compute, and the fork's FP8
  check needs 8.9 or higher.
- **HiCache**: the T-Head roadmap says it isn't validated on SAIL, and memory
  is not short.
- **Stochastic rounding of the state cache**: needs SM100.
- **W4A8 or MXFP4 weights**: neither T-Head's MXFP4 checkpoint nor any GLM
  W4A8 checkpoint is verified on ZW810.
- **A longer `--watchdog-timeout`** (300 s now): only useful while diagnosing
  the 32K exit; it doesn't fix it.

## Suggested order

1. Launcher pass-through, then a fresh TP8 baseline.
2. MTP sweep; separately, BF16 state with an explicit memory split.
3. EP8, then DP attention 2, 4 and 8.
4. SAIL flags, chunk sizes, DSA prefill backend, prefix-cache settings.
5. After approval: DeepEP and overlap, PP2×TP4, two TP4 copies.
6. Context parallel, DCP and the prefill/decode split once support lands.

## Open questions

- Does our fork build already contain the SAIL MLA and MTP code from
  sgl-project/sglang#45946, and does it load the MTP layer?
- Does DeepEP work on ZW810, and is a matching `deep_ep` wheel available?
- What caused the 32K watchdog exit?
- ZW810's own HBM and ICN figures. We measured 4 active ICN links at 50 GB/s
  per card; Alibaba's published 810E figures (2,765 GB/s HBM, 700 GB/s ICN)
  may not apply to this card.

## Sources

- [SGLang GLM-5.3-Flash cookbook](https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash)
- SGLang docs: [server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments),
  [DP attention](https://docs.sglang.io/docs/advanced_features/dp_dpa_smg_guide),
  [prefill context parallel](https://docs.sglang.io/docs/advanced_features/prefill_cp),
  [DCP](https://docs.sglang.io/docs/advanced_features/dcp)
- [SGLang EAGLE worker](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/eagle_worker_v2.py):
  indexer sharing only at topk 1
- [sgl-project/sglang#45946](https://github.com/sgl-project/sglang/pull/45946):
  SAIL FA3/FlashMLA hooks for MLA, MTP/EAGLE support, no FA4
- [sgl-project/sglang#39117](https://github.com/sgl-project/sglang/pull/39117):
  GLM-Flash NoPE fix for DCP, open
- [sgl-project/sglang#37519](https://github.com/sgl-project/sglang/issues/37519):
  T-Head SAIL roadmap
- [sgl-project/sglang#36889](https://github.com/sgl-project/sglang/issues/36889):
  hybrid-model speculation state fixes
- [vllm-project/vllm#59724](https://github.com/vllm-project/vllm/issues/59724):
  user report of GLM-5.3-Flash MTP acceptance, not a vendor benchmark
- [NVIDIA Dynamo GLM-5.2 recipe](https://docs.nvidia.com/dynamo/dev/recipes/glm-5-2):
  MTP acceptance 2.69, not PPU
- [T-Head fork at the deployed commit](https://github.com/t-head/sglang-for-sail/tree/e62cdd0084212b7cb535b7de645fc985df9c3dca)
  and its [CP code on SAIL](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/cp/base.py)
- [T-Head INT8 checkpoint](https://www.modelscope.cn/models/T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken)
  and its model card
- Alibaba Cloud: [DeepEP guide](https://help.aliyun.com/en/document_detail/3031987.html),
  [PPU SDK notes](https://help.aliyun.com/en/document_detail/2878029.html),
  [PPU overview with 810E specs](https://help.aliyun.com/zh/document_detail/2864586.html)

Each agent report cites its own sources in more detail.
