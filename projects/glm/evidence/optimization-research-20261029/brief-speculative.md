
## Your assignment: speculative decoding

Find which speculative decoding methods are worth trying for this model on these cards, and how. Cover at least:

- The model's own MTP layer through SGLang's EAGLE path (as in T-Head's model card: 5 steps, top-k 1, 6 draft tokens, overlap scheduler disabled). What acceptance length and speedup Z.ai, SGLang, vLLM or others report for GLM-5.x / GLM-5.3-Flash MTP. Memory cost per card (MTP layer about 7.5 GB in INT8, plus draft KV and extra recurrent-state slots). Whether the vendor image's checkpoint includes the MTP weights in a loadable form (it has a layer 45 tensor group).
- EAGLE-3 or other trained draft heads/models published for GLM-5.3-Flash or GLM-5.x (Hugging Face, SpecForge).
- The fork's other methods: DFlash (`speculative_dflash_block_size`), DSpark (`speculative_dspark_*`), n-gram/lookup speculation (`speculative_ngram_*`, including an external corpus), adaptive speculation (`speculative_adaptive`, `speculative_adaptive_config`), rejection sampling (`speculative_use_rejection_sampling`), accept thresholds, `speculative_attention_mode`, `speculative_draft_attention_backend`, `speculative_dsa_topk_backend`, `speculative_draft_kv_cache_dtype`, `speculative_moe_runner_backend`, `speculative_draft_model_quantization`. Find what each does in source or docs; the fork may be ahead of upstream.
- Hybrid linear attention specifics: how SGLang handles KDA/mamba recurrent state when draft tokens are rejected (state checkpointing per draft step, `mamba_max_states_per_path`, extra state slots), and the DSA indexer during verification (`index_share_for_mtp_iteration` is true in the model config). Known bugs or limits for speculative decoding with hybrid models.
- Interaction with CUDA graphs, the overlap scheduler, high concurrency (where speculation stops paying off), long outputs from reasoning_effort=max, and temperature 1.0 / top_p 0.95 sampling versus greedy.
- Whether speculative decoding is validated on T-Head PPU (the SAIL roadmap lists "EAGLE(E3) & MTP speculative decoding"; find the evidence and any PPU-specific flags or fixes).

Give a concrete sweep: which methods, which step / top-k / draft-token settings, at which concurrency levels, what to measure (acceptance length, output tokens/s per request and aggregate, time to first token, memory), and when to stop. Expected gains must come from sources or be clearly marked as estimates.
