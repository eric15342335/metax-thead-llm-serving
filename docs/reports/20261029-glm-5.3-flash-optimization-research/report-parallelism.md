## 1. Bottom line

**Prioritize layouts that retain one TP8 model copy. DPA and EP are plausible throughput experiments; CP/DCP support is insufficient for this pinned PPU deployment.** [inferred]

Ranked order:

1. **Retain TP8 as the latency and long-context control.**
2. **Try EP8 without all-to-all:** change expert partitioning while retaining existing collectives.
3. **Try attention-DP2 with attention-TP4;** advance to DP4/DP8 only after correctness and memory checks.
4. **Try adapted DeepEP EP8**, then combine with the winning DPA layout and test overlap separately.
5. **Try PP2×TP4**, after launcher approval, placing each TP group inside one ICN clique.
6. **Consider two TP4 replicas for shorter contexts**, subject to a restrictive memory budget.
7. **Defer GLM prefill CP8** until T-Head supports the hybrid CP implementation on SAIL.
8. **Defer DCP2→DCP4** until GLM-Flash NoPE cache-addressing fixes and PPU qualification exist.
9. **Put 4+4 PD disaggregation and PDMux last:** duplicated weights and open device-API questions weaken their case here. [inferred]

No server connections, inference, or file modifications were performed.

## 2. Comparison

Effects and unmeasured memory estimates below are **[inferred]**, not performance predictions. “State” retains the supplied five-slot policy.

| Option | What changes | Expected effect | Memory per card | Support evidence | Risk | Priority |
|---|---|---|---|---|---|---|
| TP8 | Current layout | Established C1 and near-1M control | W38.17 GiB; supplied KV21.80/state20.43 GiB | Local measurements | Existing watchdog uncertainty | Control |
| TP8 + EP8, A2A none | 36 complete routed experts/rank instead of 288 sliced experts | May improve MoE GEMM efficiency; C1 load imbalance possible; KV unchanged | Approximately baseline | [verified: fork standard dispatcher](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/moe/token_dispatcher/standard.py) | Medium | First mutation |
| TP8 + DPA2/4/8 | Attention TP4/2/1; independent request subsets | Best capacity-driven throughput candidate; single-request prefill can worsen | W increases; balanced KV approximately 21.8/d GiB; state approximately unchanged | [verified: fork parallel resolution](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/parallel_hook.py) | Medium | High |
| DeepEP EP8, optionally DPA | Dispatch/combine replaces replicated-token expert execution | Potential batched MoE/prefill gains; small-batch communication cost | Baseline + approximately 0.86 GiB shared weights + unknown communication/workspace allocation | [verified: fork W8A8 implementation](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/quantization/w8a8_int8.py) | Library/transport qualification | High, conditional |
| PP2×TP4 | Layers split between cliques | Potential sustained-batch/prefill gains; C1 bubbles | Average W near38 GiB; roughly half DSA KV; state near baseline | [verified: model PP paths](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/models/glm5_next.py) | Unqualified hybrid PP; scheduler change | Medium |
| Two TP4 replicas | Two full model copies | Independent batching/cache locality; uncertain aggregate advantage | W≈76.34 GiB; approximately19 GiB remaining before caches/workspaces | [verified: SMG architecture](https://docs.sglang.io/docs/advanced_features/dp_dpa_smg_guide) | Severe cache/state pressure | Low |
| Prefill CP8 | DSA query/indexer sequence sharding; KDA remains TP8 | Targets long-context TTFT | DSA weights replicated; KV not automatically divided; state unchanged | Upstream implementation exists; SAIL CP-v2 disabled | Unsupported composition | Defer |
| DCP2/4 | Stripe latent KV by token position | Capacity gain; sparse-attention speed gain uncertain | KV≈11.24/5.96 GiB at baseline logical capacity; state unchanged | GLM-Flash repair PR remains open | Incorrect reads/OOB | Defer |
| PD4+4 / PDMux | Separate pools / spatial compute partitioning | Primarily mixed-load isolation | PD: TP4 weight budget on both sides; PDMux extra buffers unknown | Generic paths, incomplete model/device qualification | High | Last |

The baseline throughput of 2,760.75 output tokens/s is the highest observed result, not an established ceiling. [verified: local `benchmark-20261029.md`]

## 3. Details and exact flags

**Argument audit:** every server flag below exists in local `vendor-server-args.txt`. Presence establishes a recognized name, not model/backend compatibility. Gateway-only exceptions are explicitly marked.

### TP8 and topology

Keep `--tp-size 8 --ep-size 1 --attn-dp-size 1 --pp-size 1` as the control. TP row-parallel outputs require repeated cross-rank reductions. With custom all-reduce disabled, PCCL collective latency and topology are plausible limitations; 100% CU utilization does **not** prove a communication bottleneck. [verified: local `speed-memory-20261028.md`; inferred]

The DSA latent cache remains replicated under attention TP. More TP ranks therefore do not divide its memory. [verified: local `memory-arithmetic-20261028.md`]

For topology:

- Keep four-rank attention/TP groups on physical **0–3** and **4–7**.
- An ICN-only Hamiltonian ring exists: **0→1→2→3→5→4→7→6→0**.
- Inspect collective traces before forcing any transport setting. [verified: local `ppu-topology-icn-commands.txt`; inferred]

### EP8 without an all-to-all dependency

First delta:

```text
--tp-size 8 --ep-size 8 --moe-a2a-backend none
```

Leave `--moe-runner-backend auto` initially. The standard dispatcher maps selected experts into each rank’s local expert range; expert outputs still need their normal reduction. This tests expert layout/GEMM shapes without requiring DeepEP transport. [verified: [standard dispatcher](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/moe/token_dispatcher/standard.py)]

With 288 experts, EP8 assigns **36 routed experts/rank**; MoE-TP becomes1. Routed-weight payload remains approximately the TP8 payload because complete-expert partitioning replaces intermediate-dimension partitioning. [verified: [expert allocation](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/moe/fused_moe_triton/layer.py); inferred]

### Attention DP: start with two clique-local groups

First delta:

```text
--tp-size 8 --attn-dp-size 2 --dp-size 1
--ep-size 1 --moe-a2a-backend none --moe-dp-size 1
```

Then independently test `--attn-dp-size 4` and8. DPA does not require EP. In this fork, legacy `--dp-size 2 --enable-dp-attention` resolves to attention-DP2 and model-DP1; prefer the explicit spelling above. DPA also divides configured chunked-prefill size by its width, so record the resolved value. [verified: [parallel resolution](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/parallel_hook.py)]

**Memory distinction:** for DPA width \(d\), attention TP is \(8/d\). Each rank stores KV only for its assigned requests, but each KDA state slot becomes \(d\) times larger because that rank owns more heads. At balanced fixed global concurrency, fewer requests and larger states cancel: **DPA does not inherently divide total KDA state/card**. Attention weights also become less sharded. [verified: [runtime topology and linear-attention widths](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/runtime_context.py); inferred]

Let \(A\) be the baseline per-card attention-weight allocation that follows attention TP. Then approximately:

```text
weights = 38.17 GiB + (d−1)A
KV = 11,630 × local-request tokens
state/slot = 18.45248 MB × d
```

Exact \(A\) needs a tensor-placement census. One 1M-token request still occupies one attention replica and gains no DPA cache division. [verified: local `memory-arithmetic-20261028.md`; inferred]

Hybrid DPA has implementation paths and historical correctness failures; test skewed/idle ranks, dense layers and mHC carefully. Keep speculation off in these trials. [verified: [original mHC/DPA failure report](https://github.com/sgl-project/sglang/issues/36879)]

### Adapted DeepEP, then overlap

Conditional launch delta:

```text
--tp-size 8 --ep-size 8
--moe-a2a-backend deepep --deepep-mode auto
--moe-runner-backend deep_gemm
--deepep-dispatcher-output-dtype int8
```

The pinned W8A8 implementation explicitly selects SAIL DeepGEMM for DeepEP and constructs INT8 per-channel MoE quantization information. The dispatcher preserves INT8 on SAIL. [verified: [W8A8 path](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/quantization/w8a8_int8.py), [DeepEP dispatcher](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/moe/token_dispatcher/deepep.py)]

Top-8 means eight expert assignments per token, not288. A naive BF16 expert-copy accounting is \(8×4096×2=64\) KiB per token per direction per MoE layer; actual wire traffic depends on destination-rank deduplication, quantization and combine aggregation. [inferred]

DeepEP replicates the separate shared expert in this implementation. Its raw INT8 weight increase is approximately **0.861 GiB/card**, excluding scales/packing. Communication buffers are additional and unquantified. [verified: [shared-expert placement](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/models/deepseek_v2.py); inferred]

After passing, combine with DPA2. Then test independently:

```text
--enable-single-batch-overlap
```

and:

```text
--enable-two-batch-overlap
```

SBO has SAIL-specific signaling code. TBO has GLM model paths; without an EP A2A backend, validation requires DPA. Neither is an unconditional TP8-only acceleration. [verified: [SBO implementation](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/batch_overlap/single_batch_overlap.py), [TBO validation](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/validation_hook.py)]

`--fuseep-mode` controls **Ascend** FuseEP; it is not a PPU fallback. Mooncake EP exists, but its normal mode is unimplemented and this PPU combination is unqualified. [verified: [argument definitions](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/fields/exec_.py), [Mooncake EP](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/moe/token_dispatcher/mooncake.py)]

### PP2×TP4 and two replicas

PP delta, requiring owner-approved launcher changes:

```text
--tp-size 4 --pp-size 2 --disable-overlap-schedule
```

Use physical stage0 **[0,1,2,3]**, stage1 **[6,7,4,5]** so corresponding pipeline ranks use the four direct cross-links. PP requires disabling the overlap scheduler. [verified: local topology; [fork PP validation](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/validation_hook.py); inferred mapping]

An illustrative 24/21 layer partition balances routed-expert layer counts. It gives KDA-layer counts18/16 and DSA counts6/5: approximately **21.63/19.23 GiB state** and **11.89/9.91 GiB KV**, at baseline global capacities. Exact stage weights and activation peaks are open questions. [inferred]

For replicas, launch separate workers with `--tp-size 4 --base-gpu-id 0` and `--tp-size 4 --base-gpu-id 4`, on separate `--port` values. Under balanced C256 and five slots/request, KDA state alone is about 22 GiB/card—already exceeding the approximately19 GiB remaining after weights. Start with shorter contexts and substantially lower concurrency. [inferred]

SMG supports cache-aware routing. Its `--worker-urls` and `--policy cache_aware` are **gateway flags, absent from the vendor server list**. [verified: [SMG guide](https://docs.sglang.io/docs/advanced_features/dp_dpa_smg_guide)]

### CP, DCP and disaggregation: gates before experiments

- **Prefill CP:** intended delta is `--attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave --moe-dense-tp-size 8`. Upstream GLM uses DSA sequence sharding and KDA TP, but the fork explicitly leaves CP-v2 dormant on SAIL. Its GLM-5.2 legacy CP test does not qualify this hybrid. [verified: [hybrid CP hook](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py), [SAIL exclusion](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/layers/cp/base.py)]
- **LayerSplit:** `--enable-dsa-cache-layer-split` distributes cache **layers**, not token positions. Generic support is PD-prefill-only; the GLM hybrid CP hook rejects it. [verified: [prefill-CP documentation](https://docs.sglang.io/docs/advanced_features/prefill_cp)]
- **DCP:** `--dcp-size` stripes latent KV; index keys remain replicated. GLM-Flash’s NoPE repair PR is still open. Future payload estimate is \(11,264/c+363\) bytes/token/card; KDA state is unchanged. `--dcp-comm-backend` offers `ag_rs`, `a2a`, `fi_a2a`; `--dcp-replicate-q-proj` trades weight replication for removing query gathering and requires an A2A backend. Open question: PPU compatibility. [verified: [repair PR](https://github.com/sgl-project/sglang/pull/39117), [DCP documentation](https://docs.sglang.io/docs/advanced_features/dcp); inferred arithmetic]
- **PD4+4:** separate TP4 workers use `--disaggregation-mode prefill` / `decode` and `--disaggregation-transfer-backend mooncake`. Both DSA KV and KDA state must transfer. The model cookbook labels PD a dummy-weight mechanical preview; PPU qualification is an open question. [verified: [GLM cookbook](https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash)]
- **PDMux:** `--enable-pdmux --chunked-prefill-size -1 --disable-overlap-schedule` partitions compute through Green Context streams; it is distinct from 4+4 PD. Open question: the SAIL implementation of those APIs. [verified: [PDMux source](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/multiplex/pdmux_context.py)]

Other knobs: `--moe-dense-tp-size 1` replicates dense FFNs; `--enable-dp-lm-head` changes vocabulary placement under DPA. Test them individually later. `--shared-experts-tp-size` is explicitly Kimi-K3-only. `--moe-dp-size` is not request-DP and has CP/topology constraints. `--disable-attn-tp-gather` changes padding/gather contracts; leave it off without a model-specific reason. [verified: [parallel fields and validation](https://github.com/t-head/sglang-for-sail/blob/e62cdd0084212b7cb535b7de645fc985df9c3dca/python/sglang/srt/arg_groups/parallel_hook.py)]

## 4. Ordered test plan

All thresholds are proposed **[inferred]** acceptance criteria.

1. **Re-establish control:** same prompts, reasoning effort, output cap and cache state; three repetitions. Record first-text latency, TPOT, output throughput, pool capacities, retractions and peak memory.
2. **Correctness gate per layout:** short answers, tool schemas, skewed request lengths, idle DPA ranks, prefix reuse and repeated allocations. Require all planted retrieval values and no new schema failures or repetition collapse.
3. **Performance:** C1→C16→C64→C128→C256. Promote a throughput layout only for repeatable ≥10% improvement—approximately3,037 tokens/s against the supplied baseline—with acceptable tail latency. Require ≤5% C1 regression for a general-purpose replacement.
4. **Long context:** 32K→128K→256K→999,392 tokens, then concurrent long prompts. Compare uncached TTFT and prompt tokens/s; require ≥10% improvement for a prefill-specialized layout.
5. **Mixed-load soak:** interleave long prefills, short decodes and prefix hits; repeatedly fill and recycle pools.

**Stop immediately** on watchdog, OOM, collective failure, corrupted output or device error. Preserve logs and investigate before continuing; do not hide a failure by increasing timeouts.

## 5. Unknowns

- Installed adapted DeepEP version, transport prerequisites, IPC behavior and INT8 normal/low-latency qualification. The guessed public `t-head/DeepEP-for-sail` and `t-head/DeepEP` repositories returned404.
- Exact replicated attention-weight allocation and layout-specific graph/workspace peaks.
- Real-weight GLM W8A8 correctness under DPA, overlap, PP and PD on SDK2.2.
- Whether saved launcher changes for TP4/PP are approved.

Resolve these with vendor wheel/source manifests, tensor-placement/startup allocation logs, and the staged tests above. [unknown]

## 6. Sources

**Primary:** pinned T-Head source linked above; local benchmark, memory-arithmetic, speed-memory and topology files; [T-Head roadmap](https://github.com/sgl-project/sglang/issues/37519); [DeepGEMM-for-SAIL](https://github.com/t-head/DeepGEMM-for-sail); SGLang documentation; original issue/PR reports.

Cross-checks: [vLLM GLM recipe](https://github.com/vllm-project/recipes/blob/main/models/zai-org/GLM-5.3-Flash.yaml), [Z.ai overview](https://docs.z.ai/guides/vlm/glm-5.3-flash), [Kimi Linear guide](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-Linear).

**Secondary sources:** none used for recommendations.