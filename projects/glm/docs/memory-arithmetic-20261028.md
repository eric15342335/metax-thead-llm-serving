# Exact tensor arithmetic: GLM TP8, C1, 1,048,576 tokens

28 October 2026. Model is deployed T-HEAD GLM-5.3-Flash W8A8, revision 9f7ff65febc8bb3f423972561030366e0a6e8dfa. User confirmed concurrency 1 and context 1048576. No restart or configuration change performed; RAM keeper preserved.

## Exact scope

An exact production minimum is NOT established. Exact tensor payload arithmetic is possible. Full VRAM must also cover rank-specific loaded weights after packing/replication, metadata, communication, temporary kernel buffers, graph capture, activations, allocator granularity and peak allocations. Rounded startup logs cannot yield an exact byte count for these. A production floor requires a defined execution policy and successful peak-memory workload validation.

## Inputs checked in live pinned checkpoint and installed vendor source

text_config: 45 layers, 34 KDA and 11 DSA. KDA 64 heads, 128 head dimension, convolution width 4. TP8 yields 8 heads/rank. State default FP32, convolution BF16, no dtype overrides present. KimiLinearStateShape and MambaPool in installed configs/mamba_utils.py and mem_cache/memory_pool.py give shapes: temporal[34,slots,8,128,128], convolution[34,slots,3,3072]. MambaPool allocates configured size+1 for guard. Runtime current size 1009, hence 1010 physical slots. Current state policy 5 slots/request; 6 physical slots is illustrative C1 with same policy plus guard, not a launched/tested reduced pool.

Per slot/rank:
Temporal =34*8*128*128*4 =17825792 bytes.
Convolution =34*3*(3*8*128)*2 =626688 bytes.
Total =18452480 bytes.
One logical sequence needs one persistent state; execution may need additional scratch/copy slots.
Six physical slots =110714880 bytes/rank; 885719040 bytes across TP8.
Current 1010 slots =18637004800 bytes/rank; 149096038400 bytes across TP8.

DSA KV: 11 layers, latent 512, rope 0, BF16. Cache is replicated across TP ranks in this layout, so do not divide by 8. Indexer 128 INT8/FP8 bytes+4 scale bytes, pooled 4:1. All configured indexers are full, not shared; no BF16 indexer environment override. Logical payload excludes guards and tails:
Main =11*1048576*512*2 =11811160064 bytes/rank.
Index =11*(1048576/4)*(128+4) =380633088 bytes/rank.
Logical attention cache total =12191793152 bytes/rank.
Add one logical KDA state =12210245632 bytes/rank.
This subtotal excludes ALL weights and execution overhead.

Installed main pool guard page 256: main=11*(1048576+256)*512*2.
Installed index pages=(1048576+256+1)//256=4097; per page 64*(128+4) bytes/layer.
Main+index guarded payload =12194769664 bytes/rank.
Add illustrative six KDA slots =12305484544 bytes/rank.
Still excludes index compression tail buffers, pointer tensors, mappings, weights and execution overhead. These are subtotals, not minimum production VRAM.

## Checkpoint payload census

Checked only safetensors JSON headers through already sealed live RAM links. No weights recopied or loaded onto devices.
Exact full checkpoint tensor payload 328658647928 bytes; file/container bytes 328697665988 is a different quantity. Name group containing .layers.45. contributes 7501159040 bytes; all other tensors 321157488888 bytes. Grouping is lexical, not a complete runtime inclusion/placement audit. No MTP runtime does not by itself prove every such tensor's load behavior; vision tensors and sharding also require tracking. Therefore dividing either total by 8 does not establish exact per rank weight memory. Observed weight-load delta 38.17 GiB/rank is rounded and cannot supply missing exact term.

## DeepSeek comparison

Prior deployed DeepSeekV4FlashPreview/0731W8A8 MetaX runtime used sparse/compressed attention caches, with no KDA state pool. It still needs compressor state and sliding-window buffers: absence of a MambaPool label does not mean no auxiliary sequence state. See ../deepseek/docs/context-capacity-20261027.md (relative from projects root; actual file projects/deepseek/docs/context-capacity-20261027.md).
Prior source-derived C1/1M physical cache estimate 5786*1594624=9226494464 bytes/rank; conservative estimator 5786*1672704=9678265344 bytes/rank. This includes its pool grouping/sliding/compressor reserve and is not directly equivalent to GLM logical payload. Different hardware/runtime; not a full VRAM or speed comparison.

## Reproduction

.venv-benchmark-checks/Scripts/python.exe -B projects/glm/scripts/memory_arithmetic.py (deleted on 13 December 2026: [projects/glm/scripts/memory_arithmetic.py](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/scripts/memory_arithmetic.py))
Optional positional checkpoint path adds safetensors payload census. Remote version first executed after full local quality gate. Ruff/import sorting/format, Pylint 10/10, strict mypy, pyscn PASS. Arithmetic includes independent known-result assertions. Header inventory consumed real 62 shard headers successfully. Local output [projects/glm/evidence/memory-arithmetic-20261028.txt](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/memory-arithmetic-20261028.txt); remote initial census /root/glm-ppu-validation/memory-arithmetic-20261028.json (contains KDA and checkpoint census; later KV arithmetic executed locally).

Primary architecture references:
https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json
https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json
https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning
Installed vendor source is authoritative for the byte formulas used here; upstream code may differ.
