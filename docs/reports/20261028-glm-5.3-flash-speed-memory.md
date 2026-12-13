# GLM concurrency-one speed and VRAM — 28 October 2026

Live measurement on SSH31317, API8000, eight ZW810 96 GiB cards. Server 53840 and RAM keeper 4273 retained. No restart or configuration change.

## Speed

Native /generate, temperature 0, ignore_eos=true, 14 prompt tokens, exactly 512 output tokens per request, three sequential requests after one 512-token warmup. cached_tokens=0, num_retractions=0. curl wall times 10.545514, 10.493808, 10.432706 seconds: 48.55, 48.79, 49.08 output tokens/s; aggregate 48.81 tokens/s. Server e2e latency 10.542368, 10.491036, 10.430217 seconds. Steady scheduler decode 49.4–49.5 tokens/s. End-to-end figure includes short prefill; not a TTFT benchmark. Synthetic raw text continuation.

## Memory

ppu-smi 82906–83034 MiB/card = 80.96–81.09 GiB out of 96 GiB (~84.4%); all eight ~648 GiB. Idle CU utilization 0%; during decoding observed 100% CU/core and roughly 155–178 W/card. Two-second sampling, 25 samples per card; overall 61.78% includes idle samples before/after the 32-second test. Memory stayed flat. The monitor mem%=84 reflects occupancy in this output; do not treat it as memory bandwidth utilization or compute efficiency.

Rank 0 startup memory log (GB constant checked in installed memory_pool.py:1024^3):

| Component | GiB/card, approximate | Evidence/meaning |
|---|---:|---|
| Weights / load-time device allocation |38.17|Measured load-weight memory delta; includes quantization metadata/layout, not tensor-by-tensor census.|
| BF16 KV pool |18.50|1708288 token slots, allocated at startup.|
| Recurrent state cache |17.36|SGLang calls this Mamba cache: 0.59 conv +16.77 ssm, 1009 slots, 5 slots/request, admission capped 201 requests. Architecture state, not another model.|
| Request-token mapping |0.79|Explicit startup reservation, influenced by 1M request limit and request capacity.|
| Captured graphs |4.21|2.24 prefill +1.97 decode measured allocation deltas; graph buffers/workspaces included.|
| Residual allocations |~2.0|Balance to device total: contexts, PCCL, other buffers, allocator reservation/fragmentation; cannot split reliably externally.|
| Total |~81|Per card; components are approximate and rank 0-based.|

Additionally 0.10 GiB was budgeted for multimodal feature/embedding allocations; actual usage is not separately measured and belongs in residual, not an extra exact allocation.

Weights are largest (~47%); KV+recurrent caches together ~44%; captured graphs ~5%. mem_fraction_static 0.79135, mamba_full_memory_ratio 0.9. The 1,048,576 context setting permits a long request, while the cache pool reserves 1,708,288 aggregate token slots. Approximate 1M KV contribution using average pool bytes/slot: 11.36 GiB/card at 1048576 tokens. This is capacity arithmetic, not a validated full-context request and may be affected by model-specific layout. Recurrent state capacity is separate from per-token KV and also sized for concurrency/prefix states. Lowering context alone does not guarantee a corresponding drop in VRAM if memory-budget cache sizing still fills the pool.

RAM memfd checkpoint is host memory and is excluded from PPU VRAM. W8A8 concerns model/activation quantization; current KV is BF16.

## Reproduce and evidence

Minimal recipe: projects/glm/server/measure-c1.sh (bash -n passed). It repeats the measured curl payload, warmup, sequential 512 token requests, checks 512 completion tokens with jq, and samples ppu-smi. No custom Python or dependency installation. Recipe has not itself been executed end-to-end; its constituent measurement commands were executed successfully.

Remote evidence under /root/glm-ppu-validation/: speed-c1-warmup.json, speed-c1-run-{1,2,3}.json, speed-c1-utilization.txt, inference-root-ipc-20261028.log. The saved benchmark-help failure is bench-help.txt; bundled sglang.bench_serving failed importing datasets dependency, so native curl was used. No vendor environment modified.

Official allocation explanation: https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning . Vendor fork's live logs are the primary evidence for this deployment.
