
## Your assignment: what the T-Head PPU stack actually supports

The other agents cover parallelism, speculative decoding and other optimizations in general. Your job is the platform evidence that decides which of those can run on PPU-ZW810 today. Cover at least:

- T-Head's SGLang upstreaming roadmap (https://github.com/sgl-project/sglang/issues/37519) and every PR or commit it links: what is merged, open or pending, and which features (TP, EP/DeepEP, DP attention, PD disaggregation, EAGLE/MTP, CUDA graphs incl. piecewise, context parallelism, DSA sparse prefill, HiCache) are validated on which card (ZW810, ZW810E, ZW-M890P) and with which quantization.
- The `t-head/sglang-for-sail` repository: branches, tags, docs (for example a SAIL hardware-platform page), `test/sail` or `test/registered/sail` cases, and anything specific to GLM-5.x, DSA or KDA models. Which SAIL environment flags exist and their defaults.
- Communication: T-Head PCCL (https://github.com/t-head/pccl or similar): supported collectives and algorithms, ICN usage, tuning environment variables, shared-memory requirements, any all-to-all support suitable for expert parallelism; DeepEP or another EP dispatcher on PPU; how the ICN topology (two 4-card fully linked groups with 4 cross links) should shape rank placement.
- Hardware facts with primary sources: ZW810 HBM bandwidth, INT8/BF16 throughput, FP8/FP4 support, ICN bandwidth, and how ZW810 differs from ZW810E and ZW-M890P.
- Vendor and cloud guidance: Alibaba Cloud documentation for running large MoE models on PPU (for example PAI or ACS PPU instance docs), recommended parallelism and speculative settings, published PPU benchmarks for GLM-5.x, DeepSeek-V3.2/V4 or Kimi models.
- Other T-Head ModelScope model cards (https://www.modelscope.cn/organization/T-HEAD) for similar models, for example `T-HEAD/DeepSeek-V4.1-Flash-1017-Quant-W-INT8-PerChannel-A-INT8-PerToken`, `T-HEAD/DeepSeek-V4.1-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken`, `T-HEAD/Qwen3.8-Flash-Next-MoE-Quant-W-INT8-PerChannel-A-INT8-PerToken`, `T-HEAD/GLM-5.3-Quant-W-INT8-PerChannel-A-INT8-PerToken`, and all three GLM-5.3-Flash variants: collect their launch commands and note which use EP, DP attention, speculative decoding or other non-default flags.
- Known PPU or SAIL limitations and bugs relevant to these features (open issues in sglang-for-sail or upstream with a PPU/SAIL label).

Deliver a support matrix (feature x evidence of support on ZW810 x source) in addition to the standard report sections, and say plainly where the evidence is missing.
