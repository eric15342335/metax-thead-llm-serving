# Reproducible DeepSeek V4 context-capacity calculation

## Result

**The old 49K figure was not a context ceiling.** The 27 October calculation estimated 9.014 GiB of KV per GPU for one 1,048,576-token request. The 8K configuration then had a 15.37 GiB KV budget per GPU. Those numbers showed a mathematical fit.

This calculation describes the 8×64 GiB setup at **27 October, 22:13 HKT**. It does not account for every runtime workspace, graph or kernel allocation.

### Later results, recorded 29 October

- Later 1M runs reserved about **14.45 GiB of KV per card**. See the [serving report](20261027-deepseek-v4-flash-comprehensive-serving.md) for snapshots.
- The profile now sets a 1M context limit and four sequences. vLLM was last observed stopped on **28 October at 14:53 HKT**.
- One synthetic ~1M prompt failed to answer correctly. Open question: the four-request ~300K validation.
- Open question: four simultaneous full-length requests. The log's equivalent token capacity and the four configured slots are configuration, not a run.

Run from the workspace:

```powershell
& projects/deepseek/benchmarks/calculate_context_capacity.ps1
```

Saved output: `../results/context-capacity-calculation-20261027.json`.

## Inputs and derivation

Installed MetaX vLLM 0.28, TP8, BF16 main MLA cache, INT8 indexer, block 256, sliding window 128, max batched tokens 4096, one in-flight scheduler batch and no speculative decoding. The first 43 configured compression ratios give 21 C4 layers, 20 C128 layers and 2 uncompressed layers. Every layer also has sliding-window cache. These inputs must be rechecked if configuration or installed code changes.

Per-layer page bytes:

- C4 attention: `(256/4)*512*2 = 65536`.
- C4 indexer: `(256/4)*(128+4) = 8448` (128 INT8 elements and 4 scale bytes).
- C128 attention: `(256/128)*512*2 = 2048`.
- SWA: `64*512*2 = 65536`.
- C4 attention compressor: `4*(2*2*512)*4 = 32768`; indexer compressor: `4*(2*2*128)*4 = 8192`.
- C128 compressor: `8*(2*512)*4 = 32768`.

Group tuple counts 21, 43, 21, 20 select 22 as the grouping/padding size via the installed approximate-GCD rule. SWA splits into two groups. Physical pool block stride is the maximum dense group footprint, here the full compressed-cache group:

`S = 21*65536 + 21*8448 + 20*2048 = 1594624 bytes`.

The separate conservative startup estimator pads all groups to 22 tuples with a common tuple footprint:

`T = 22*(65536+8448+2048) = 1672704 bytes`.

For request length L, block demand is:

```text
F(L)    = ceil(L/256)
W(L)    = ceil(min(L,127+4096)/64)+1
C4(L)   = ceil(min(L,7+4096)/4)+1
C128(L) = ceil(min(L,127+4096)/8)+1
D(L)    = F(L)+2*W(L)+C4(L)+C128(L)
```

For L>=4223, this simplifies to `D(L)=ceil(L/256)+1690`.

Physical cache demand is `D(L)*S`. Conservative startup demand is `D(L)*T`. Both are per GPU: this MLA/indexer cache is replicated across TP ranks, so do not divide by 8 again.

The observed capacity log obeys `int(B*8192/1722)=49213`. This uniquely reconstructs integer pool count `B=10345`; the calculator asserts this reproduction. Physical allocated pool is therefore `B*S =15.363456GiB/GPU`, consistent with the rounded 15.37 GiB profiled budget allowing for allocation rounding and rank differences. B is inferred from the log, not obtained by inspecting live tensor descriptors.

For L=1048576: `D=4096+1690=5786`; physical demand 8.592843 GiB/GPU, conservative startup demand 9.013587 GiB/GPU. One such request fits the current cache budget mathematically.

## Why the49K interpretation was wrong

Installed `get_kv_cache_capacity` returns `int(max_concurrency*max_model_len)`, with `max_concurrency=B/D(L)`. Thus 49213 is an equivalent capacity at 8K, not the single-request token ceiling. The large fixed sliding/compressor admission reserve makes bytes/token fall as L grows. The earlier linear 2.56 MiB/token extrapolation is superseded.

## Installed source references

All paths below are beneath `/opt/conda/lib/python3.10/site-packages/`:

- `vllm_metax/models/deepseek_v4/attention.py`: main and indexer cache specifications, compression ratios and indexer 132 byte layout.
- `vllm_metax/v1/attention/backends/mla/sparse_swa.py`: SWA block 64, window 128 and BF16 page layout.
- `vllm/models/deepseek_v4/compressor.py`: FP32 compressor states, C4 block 4/window 8, C128 block 8/window 128.
- `vllm/v1/kv_cache_interface.py`: page bytes, compressed storage block size and sliding-window admission formula.
- `vllm/v1/core/kv_cache_utils.py`: tuple grouping, packed pool layout, conservative startup estimate and reported equivalent capacity.
- `vllm/config/vllm.py`: max_in_flight_tokens equals concurrent scheduler batches times max batched tokens.

No GPU service configuration was changed for this calculation. Current live service was verified healthy on remote loopback port 8000 on 27 October 2026 at 22:13 HKT, serving the RAM checkpoint at 8K context.
