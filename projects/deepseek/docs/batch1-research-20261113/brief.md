You are the orchestrator (GPT-6.1 Sol). Load skills caveman (ultra), ponytail (ultra), i-have-adhd from ~/.agents/skills before starting.

## Hard guards (violating any = stop and report)
- Write files ONLY inside the current directory (this research folder). Never edit, delete or move anything elsewhere.
- No SSH, no connections to Fudan/MetaX servers, no git commands, no package installs, no docker, no credential reading (~/.ssh, ~/.codex auth, *.json configs with keys).
- Network use only for: reading public web pages / GitHub / docs, and the codex CLI talking to its own API.
- Do not post, comment, log in, sign up or submit forms anywhere.
- Spawn at most 4 child agents at once. Each child is read-only.
- Exception: the codex CLI's own housekeeping under ~/.codex (tmp, sessions, logs, caches) is normal tool operation, not a guard violation. 'Access is denied' warnings about ~/.codex/tmp are harmless; ignore them and continue.
- Do not run `codex --help` or probe options; the exact child command below is known to work. Caveman 'ultra' mode is defined inside the caveman SKILL.md itself (bundled ultracave section); no separate file is needed.

## Context (facts, do not re-verify)
- Hardware: one node, 8x MetaX C550 64 GB, MACA 3.8.2.6, kernel driver 3.8.30, 224 CPUs, 2 TB RAM. No container engine on the instance; MACA 3.9.x needs a newer driver than the host has.
- Model: DeepSeek-V4-Flash-0731, MetaX W8A8 (compressed-tensors) checkpoint `metax-tech/DeepSeek-V4-Flash-0731-W8A8`, ~297 GB, MLA + sparse/compressed attention + MoE. Weights 35.5 GiB per card at TP8.
- Runtime: MetaX vLLM 0.28.0 + vllm-metax 0.28.0 (stock image /opt/conda), mcoplib 0.4.13. TP8, mp executor, BF16 KV, block-size 256, cudagraph FULL_DECODE_ONLY, context 1M.
- Measured: batch-1 decode ~44.7 output tok/s (~22 ms/token, 30 Oct). Batch-384 aggregate 3,753 tok/s with util 0.90 + --async-scheduling + max-num-seqs 384 (13 Nov). KV capacity limits high batch.
- Tried and failed: speculative decoding "DSpark" in vLLM 0.28 MetaX — with BF16 KV fails (`fp8_ds_mla` needs FP8 KV); with FP8 KV fails (`mask_hidden` missing). Eager mode 6.4x slower than graphs. MAX_NUM_SEQS=1 not faster than 504.
- Host RAM: container limit 1399 GiB, about 1 TiB free after the 277 GiB model RAM copy. Prefix caching is on.
- Users mostly run ONE request at a time (batch-1 decode latency is the priority); batch >=64 throughput is second.

## Task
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
