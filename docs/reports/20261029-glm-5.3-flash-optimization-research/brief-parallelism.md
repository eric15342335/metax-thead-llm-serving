
## Your assignment: parallelism layouts on 8 PPUs

Find which parallelism layouts are worth trying for this model on these 8 cards, and in what order. Cover at least:

- TP8 (current) as the baseline, and what limits it (per-layer all-reduces over 50 GB/s ICN with no custom all-reduce, replicated DSA latent cache).
- Expert parallelism: TP8 attention with EP8 MoE (`ep_size`, `moe_a2a_backend`, `deepep_mode`, `fuseep_mode`, `moe_runner_backend`). Does DeepEP or another all-to-all backend exist for SAIL/PPU, and with INT8 W8A8 MoE? Effect of 288 experts / top-8 on all-to-all volume.
- DP attention (`enable_dp_attention`, `dp_size`, `attn_dp_size`, `moe_dp_size`), including what happens to the replicated DSA cache (each rank would hold only its own requests) and to the KDA state, versus replicated attention weights. Whether it works with hybrid linear-attention models in SGLang.
- Context parallelism: decode context parallel (`dcp_size`, `dcp_comm_backend`, `dcp_replicate_q_proj`), attention CP (`attn_cp_size`), prefill CP (`enable_prefill_cp`), and `enable_dsa_cache_layer_split`. Find what each actually does in SGLang source or docs (the fork may be ahead of upstream), and whether it applies to DSA + KDA hybrids. DCP in particular could shard the replicated latent cache.
- Pipeline parallelism (`pp_size`) and its interaction with the two 4-card ICN cliques.
- Two replicas of TP4 (data parallel across replicas, with a router such as sgl-model-gateway cache-aware routing). Note the INT8 checkpoint at TP4 leaves only about 19 GiB per card after weights.
- Prefill/decode disaggregation on one node (for example 4 + 4 cards), and `enable_pdmux`.
- Overlap features: `enable_two_batch_overlap`, `enable_single_batch_overlap`, and whether they need EP/DP attention.
- Other sharding knobs present in the list: `moe_dense_tp_size`, `shared_experts_tp_size`, `enable_dp_lm_head`, `disable_attn_tp_gather`.

For each layout, estimate memory per card (weights, KV, recurrent state) and which workload it helps: single-request latency, high-concurrency throughput (beyond 2,760 tokens/s at C256), or long-context prefill (about 3,350 tokens/s now). Map layouts onto the ICN topology (which ranks should share which groups). Look for official guidance: the SGLang GLM-5.3-Flash cookbook page, SGLang docs on expert parallelism / DP attention / context parallelism / PD disaggregation, the vLLM GLM-5.3-Flash recipe, Z.ai's own deployment notes, DeepSeek-V3.2/V4 and Kimi Linear serving guides (same attention types), and T-Head's SAIL roadmap and its linked PRs. Rank what to try first and give the exact launch flags for each.
