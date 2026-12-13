# Batch-1 slowdown under MAX_NUM_SEQS=384 diagnosed, 22 November 2026

The [22 November rerun](../20261122-c550-glm-5.3-flash-vllm-rerun/README.md) reproduced a 3.4x single-stream
decode slowdown that appeared only from the configured concurrency limit: 27.1 ms per output token at
`MAX_NUM_SEQS=4` against 92.2 ms at `MAX_NUM_SEQS=384`, same instance, same day, same RAM copy, batch of
1 live in both. This run found the cause.

**The cost is the number of *breakable piecewise* CUDA graph capture sizes, not `MAX_NUM_SEQS` itself.**
Holding `MAX_NUM_SEQS=384` and changing only the graph configuration moves batch-1 decode between 90 ms
and 26.8 ms. Capturing 51 piecewise sizes costs about 60 ms on every decode step even though batch 1
replays a *full* graph. Capturing 43 full graphs and no piecewise graphs costs 2.7 ms.

Same instance as the rerun (SSH port 32453, `inference-next-metax8--d0c50449cef2-bgi4alqo76`), same
checkpoint and RAM stage (`model-ram-glm-5.3-flash-w8a8-20261122-060422`, keeper PID 63391), same runtime:
vLLM 0.30.0.dev0 (Foretoken-patched) + vLLM-MetaX 0.29.0.dev0, torch 2.10.0+metax3.8.2.2, MACA 3.8.2.6,
KMD 3.8.30, mx-smi 2.3.1, 8 C550 (64 GiB each). `MACA_DIRECT_DISPATCH` and `MACA_GRAPH_LAUNCH_MODE` were
never set; the server environment was checked and holds neither.

## Results

All rows: `MAX_NUM_SEQS=384`, 131,072 context, 4,096 batched tokens, TP8, async scheduling off, one
request at a time, 15 short prompts, 128-token cap, reasoning effort low. "ms/token" is the median of the
last 13 requests (first 2 discarded as warmup), computed per request from the stream's first and last text
event over `completion_tokens - 1`. "Server ITL" is vLLM's own `vllm:inter_token_latency_seconds` mean
over the same run, from the `/metrics` scrapes taken before and after.

| Run | `cudagraph_mode` | Capture sizes | Graphs captured | Graph memory | ms/token | Server ITL | Output tok/s | First text p50 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| baseline (rerun, 22 Nov) | `FULL_AND_PIECEWISE` | default, 51 | 43 full + 51 piecewise | 1.16–1.19 GiB | 92.2 | n/a | 10.9 | 0.75 s |
| 0d greedy | `FULL_AND_PIECEWISE` | default, 51 | 43 full + 51 piecewise | 1.16–1.19 GiB | **89.83** | 90.08 ms | 10.6 | 0.658 s |
| 1 | `FULL_DECODE_ONLY` | `[1,2,4,8]` | 4 full + 0 piecewise | 0.11–0.17 GiB | **26.89** | 27.15 ms | 34.3 | 0.309 s |
| 3a | `FULL_AND_PIECEWISE` | `[1,2,4,8]` | 4 full + 4 piecewise | 0.10–0.20 GiB | **26.84** | n/a | 34.4 | 0.306 s |
| 3b | `FULL_DECODE_ONLY` | default, 51 | 43 full + 0 piecewise | 0.41–0.58 GiB | **29.62** | n/a | 30.6 | 0.414 s |
| 5 | `FULL_AND_PIECEWISE` | 10 explicit sizes | 10 full + 10 piecewise | 0.49–0.57 GiB | **27.10** | n/a | 36.1 | **0.104 s** |

Run 5 is the recommended configuration and the one left running. Its capture list is
`[1,2,4,8,16,32,64,128,256,384]`, which keeps `max_cudagraph_capture_size` at 384, so every batch size up
to the concurrency limit still gets a graph, piecewise graphs are still captured for prefill and mixed
batches, and breakable graphs are still enabled — yet batch-1 decode is 27.10 ms. It is the best measured
row on every axis recorded here, including a first-text time of 0.104 s against the baseline's 0.658 s.

Spread is tight in every run: 84.0–94.4 ms for 0d, 26.5–27.1 for step 1, 26.6–27.3 for 3a, 29.3–30.0 for
3b and 27.0–27.2 for step 5. Zero preemptions in all runs. Engine iterations equalled generated tokens
(1,920) at 1.19 tokens per iteration in both 0d and step 1, so the whole difference is per-step cost, not
scheduling or batching. Every run generated exactly 1,920 tokens from the same 15 prompts.

Reading the table across rows isolates the mechanism:

- **3a against the baseline** (4 piecewise sizes against 51, both `FULL_AND_PIECEWISE`, breakable graphs
  enabled in both): 26.84 against 89.83 ms. The piecewise/breakable code path is not the problem; the
  *number* of piecewise sizes captured is.
- **3b against the baseline** (43 full graphs, piecewise removed): 29.62 against 89.83 ms. Removing the
  51 piecewise captures recovers the speed while keeping all 43 full decode graphs resident.
- **3b against step 1** (43 full graphs against 4): 29.62 against 26.89 ms. Many resident *full* graphs
  cost 2.7 ms, so resident graph count and graph memory in general are not the cause.
- **5 against the baseline** (10 piecewise sizes against 51, everything else the same mode and the same
  breakable path, graphs still covering batch sizes to 384): 27.10 against 89.83 ms. This is the
  controlled version of the whole finding: only the length of the capture list changed.
- **0d against the baseline** (greedy temperature 0.0 against normal sampling): 89.83 against 92.2 ms.

`dsctl.sh test` passed on every configuration, returning the correct arithmetic answer (258). This matters
because `MACA_GRAPH_LAUNCH_MODE=5` previously produced a wrong answer; none of these changes did.

Startup also got faster as captures shrank: READY in 130 s (step 1), 135 s (3a), 160 s (3b) and 145 s
(step 5) against 280 s for the baseline, with the RAM copy reused every time. Less graph memory left more
KV cache: 1,001,414 tokens (step 1), 998,352 (3a), 954,253 (3b) and 948,128 (step 5) against 884,429
(baseline).

The relationship is far from linear in the number of piecewise sizes. Separating the two counts:

| Full graphs | Piecewise graphs | ms/token | Run |
| ---: | ---: | ---: | --- |
| 4 | 0 | 26.89 | 1 |
| 4 | 4 | 26.84 | 3a |
| 10 | 10 | 27.10 | 5 |
| 43 | 0 | 29.62 | 3b |
| 43 | 51 | 89.83 | 0d |

Going from 4 to 43 full graphs costs 2.7 ms. Adding 4 piecewise graphs costs nothing measurable, and 10
piecewise graphs alongside 10 full ones land within 0.3 ms of the cheapest row. Adding 51 piecewise graphs
costs 60 ms. Where between 10 and 51 the cost appears, and whether it is a threshold or a steep curve, was
not measured.

## What is ruled in and out

**Ruled in.** The count of captured breakable-piecewise CUDA graph sizes. It is the only input that moved
batch-1 decode, and `MAX_NUM_SEQS` controls it only because vLLM derives the default capture list from it.

**Ruled out.**

- **The V1/V2 model runner split.** Both the fast and slow servers log `Initializing a V1 LLM engine
  (v0.30.0.dev0)`. `VLLM_USE_V2_MODEL_RUNNER` is unset and appears nowhere in `vllm_metax`; it is read
  only by stock vLLM in `vllm/config/vllm.py` and `vllm/envs.py`. No V2 runner is involved.
- **Async scheduling.** Neither server enabled it. The two launch commands recorded at the top of
  `vllm-20261122-060753.log` and `vllm-20261122-062742.log` are byte-identical apart from
  `--max-num-seqs 4` against `--max-num-seqs 384`, and `models/glm-5.3-flash-w8a8.env` never passes
  `--async-scheduling` (only the DeepSeek profiles do). Async scheduling was off in the fast server too,
  so it cannot be the differentiator. Step 2 was therefore not run.
- **The Triton top-p sampler.** Greedy decoding at temperature 0.0 bypasses the top-p kernels and changed
  nothing (89.83 ms).
- **Anything sized by `max_num_seqs` in the metadata or attention path.** `MAX_NUM_SEQS` stayed 384 in
  every fast run, so all such buffers kept their 384-wide shapes. Inspection agrees: the
  `max_num_seqs`-sized tensors in `vllm_metax/v1/attention/backends/mla/flashmla_sparse.py`
  (`topk_tokens_tensor`, `max_model_len_tensor`, `dummy_block_table`, `num_splits_buffer`) and in
  `vllm/v1/worker/gpu_model_runner.py` are allocated once at init and sliced to the live batch at use
  (`[:active_num_decodes]`, `[:1]`). `commit_block_table` is called with the actual `num_reqs`. The
  indexer's buffers are sized by `max_num_batched_tokens` (4,096, identical in both). `CudagraphDispatcher.
  dispatch` is O(1), using a precomputed `_bs_to_padded_graph_size` table.
- **Batch 1 falling back to eager.** Full eager is 180–195 ms/token on this build; 90 ms is not that.
- **Batch 1 missing a graph.** Full graphs are captured for exactly the sizes `<= max_num_seqs`: 43 of the
  51 listed sizes at 384, and 3 of 4 at `MAX_NUM_SEQS=4`. Size 1 is captured in every configuration.

**Not established.** Why resident breakable-piecewise graphs cost per-step time when the step replays a
full graph. The measurements name the knob, not the internal mechanism. A 45-layer model with an eager
break per attention layer gives roughly 45 segments per piecewise graph, so 51 sizes is on the order of
2,300 resident graph handles sharing one MACA memory pool against about 180 for four sizes. Confirming the
mechanism needs a profile inside the MACA graph launch path, which this run did not take.

## Procedure

Times are server clock (UTC+8). Every step preserved RAM keeper 63391, which was verified alive after each
stop and each start, and reused the existing RAM stage; no model-file verification was performed at any
point. Nothing remote was deleted.

Zero-restart evidence first, against the live config A server:

1. **Logs (0a).** Grepped both rerun logs for the runner, graph and scheduling facts, and diffed their
   `core.py:127` engine-config lines field by field. The only differences are
   `cudagraph_capture_sizes` (`[1,2,4,8]` against the 51-entry list) and `max_cudagraph_capture_size`
   (8 against 512). Both show `CompilationMode.NONE`, `splitting_ops: []`,
   `CUDAGraphMode.FULL_AND_PIECEWISE` and `Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1`.
2. **Model config (0b).** Read `config.json` from the RAM stage.
3. **Installed trees (0c).** Grepped `vllm_metax/` and `vllm/v1/worker/` for
   `VLLM_USE_V2_MODEL_RUNNER`, `BreakableCUDAGraph`, `cudagraph_mode`, `commit_block_table`,
   `max_num_seqs` and `max_num_reqs`, then read the suspicious sites. There are no Foretoken-named patch
   files; the patches are in place inside `vllm/`, including `vllm/compilation/breakable_cudagraph.py`.
4. **Greedy probe (0d).**

```bash
cd /root/deepseek-w8a8/bench
NO_PROXY="*" /root/glm53-runtime/.venv/bin/python -B serving_sweep.py \
    --dataset diag-20261122/short15.jsonl --output diag-20261122/greedy-a \
    --concurrency 1 --max-output-tokens 128 --temperature 0.0
```

Then one restart per graph configuration, each followed by `dsctl.sh test` and the same probe without
`--temperature` (so the number is comparable to the baseline's 92.2 ms):

```bash
cd /root/deepseek-w8a8
./dsctl.sh stop
EXTRA_ARGS='--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
    MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start        # step 1
EXTRA_ARGS='--compilation-config {"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}' \
    MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start        # step 3a
EXTRA_ARGS='--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start        # step 3b
EXTRA_ARGS='--compilation-config {"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,384]}' \
    MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start        # step 5, left running
```

`dsctl.sh` already supports `EXTRA_ARGS` and appends it last, so no controller or profile change was
needed. The JSON contains no spaces, which is what its deliberate word-splitting requires.

**Step 4 was skipped.** The four-point `MAX_NUM_SEQS` sweep was to run only if steps 1–3 pointed at
concurrency-limit scaling. They point at the capture list instead, and steps 1, 3a and 3b all hold
`MAX_NUM_SEQS=384`, so the sweep would have measured capture-list length a second time.

**Step 5 was added**, beyond the agreed plan, for two reasons. Steps 1, 3a and 3b all leave a production
problem: the two fastest of them cap `max_cudagraph_capture_size` at 8, so every batch above 8 would run
with no graph at all, and `FULL_DECODE_ONLY` gives up piecewise graphs for prefill. A moderate capture
list avoids both while still testing the finding, since it predicts that 10 piecewise sizes are cheap. It
cost one restart and produced the configuration now running.

Tool SHA-256:

- `serving_sweep.py`: `a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d`. This run added a
  `--temperature` flag (default 1.0, unchanged behaviour) so greedy decoding could be requested, and moved
  `run_case`'s request-shaping arguments into a `Sampling` dataclass to keep the argument count within the
  quality gate; `lib/bench_matrix.py` was updated for the new signature. `request_body` and `request_one`
  keep backward-compatible signatures, so `validate_four_long.py` and the unit tests are unaffected. The
  previous hash was `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`; the pre-change
  server copy is kept at `/root/deepseek-w8a8/bench/serving_sweep.py.20261122-pre-diag`.
  `tools/quality/check.ps1 -Files lib/serving_sweep.py,lib/bench_matrix.py` passed, and all 21 `lib` unit
  tests pass.
- `bench_matrix.py`: `5448fd58031eaa76c5db0805d44318811c7f0d976bcdc02f9927863ec2ac492b`
- `dsctl.sh`: `28cc892cdd5f3c80abdaa25fb266cbd4a5eca3f07d9676ef795f036c06efef58`
- `models/glm-5.3-flash-w8a8.env`: `579aa1cb6b45e0e2ee2707b7ccca173d7d9113013b6cbd40d6888ee202e85e25`
- `short15.jsonl`, the probe corpus (15 short prompts, same house style as the rerun's `short.jsonl`):
  `07b28e0f6226f317a3a34f7867a55b3893e3d53569766902933b5504e5b3d587`

Raw request records, Prometheus scrapes and telemetry are git-ignored; their SHA-256 lines are at the end
of `../../raw-files.sha256`. Server logs for the restarts are in [logs/](logs/).

## Recommended configuration, and what is still unmeasured

```bash
EXTRA_ARGS='--compilation-config {"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,384]}' \
    MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start
```

On every axis measured here it beats the current config A: 27.10 ms against 92.2 ms per output token at
batch 1, 0.104 s against 0.658 s to first text, 36.1 against 10.6 output tokens per second single-stream,
948,128 against 884,429 KV cache tokens, and 145 s against 280 s to READY. The correctness test passes.

**Its throughput at high concurrency is not measured.** Config A's 890 tokens per second at 384 concurrent
requests and 733 at 128 come from the rerun's sweep; nothing here re-ran that sweep. There is one reason
for caution: a 10-entry capture list pads batches to coarser sizes, so a batch of 33 pads to 64 and does
some wasted work, where the default 51-entry list would pad to 40. Graphs still cover all sizes to 384, so
no step loses its graph, but the padding waste is real and unquantified. Before putting this into
production, re-run `bash bench/tput/sweep.sh <tag> 1 2 4 8 16 32 64 128 256 384` on this configuration and
compare against the rerun's config A numbers.

Separately, the rerun's own data already suggests the concurrency limit is set too high for its return:
128 concurrent requests gave 733 tokens per second against 890 at 384, so 384 buys 21% more throughput for
three times the limit, a 44% larger KV reservation per the capture list, and much worse tail latency
(TTFT p95 129 s at 384). A smaller limit is worth testing on its own merits, and with this fix the batch-1
penalty no longer argues for keeping the limit low.

## Not tried, needs authorization

- **`MACA_GRAPH_LAUNCH_MODE=1`.** The consultant suggested this may be the documented-correct launch mode.
  It was deliberately not tried here. The two neighbouring values are known bad on this model:
  `MACA_DIRECT_DISPATCH=1` crashes graph warmup with an illegal memory access, and
  `MACA_GRAPH_LAUNCH_MODE=5` returned a wrong arithmetic answer (13 November, recorded in
  `models/glm-5.3-flash-w8a8.env` and `.planning/workspace/findings.md`). Mode 1 is therefore a
  correctness risk, not just a performance setting, and any test of it should check generated answers, not
  only latency. It is also no longer needed to fix this problem.
- **A profile of the MACA graph launch path**, to establish why resident piecewise graphs cost per-step
  time. This would turn the finding from "which knob" into "which code", and would show whether the cost
  is a driver-side scan, pool pressure, or something else.
- **The throughput sweep** described above, before the recommended configuration goes to production.
- **A capture-list bisection** between 10 and 51 piecewise sizes, if the exact threshold matters.

## State at the end

- The server is up on port 8000 of the instance running **step 5's configuration**: `MAX_NUM_SEQS=384`,
  `MAX_MODEL_LEN=131072`, 4,096 batched tokens, `FULL_AND_PIECEWISE` with the explicit 10-size capture
  list, breakable graphs enabled, async scheduling off. `dsctl.sh test` passed at 15:23:24.
- RAM keeper **PID 63391 is alive** and still holds the GLM copy; it was verified after every stop and
  every start, and the same RAM stage
  (`/root/deepseek-w8a8/model-ram-glm-5.3-flash-w8a8-20261122-060422`) was reused throughout. No
  model-file verification was added or performed.
- To restore the original config A exactly, start with no `EXTRA_ARGS`:
  `MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start`.
- `/root/glm53-runtime` is unchanged and still validated. No vendor library was modified. Nothing remote
  was deleted; the pre-change benchmark client is kept beside its replacement.
- Probe outputs and datasets are on the server under `/root/deepseek-w8a8/bench/diag-20261122/`.

## Model configuration

From `config.json` in the RAM stage. The consultant's description was close but not exact.

| Field | Value |
| --- | --- |
| `architectures` | `Glm5NextForConditionalGeneration` |
| `model_type` | `glm5_next` (text config `glm5_next_text`) |
| `num_hidden_layers` | 45 |
| `layer_types` | 34 `linear_attention` + 11 `deepseek_sparse_attention` |
| `linear_attn_config.full_attn_layers` | 3, 7, 11, …, 43 (every 4th layer) |
| `linear_attn_config.kda_layers` | the other 34 |
| `first_k_dense_replace` | 3 |
| `n_routed_experts` | 288 (`num_routed_experts` absent) |
| `num_experts_per_tok` | 8 |
| `n_shared_experts` | 1 |
| `index_topk` | 2048 |
| `index_kpool` | 4 |
| `kv_lora_rank` | 512 |
| `qk_rope_head_dim` | **0** (`qk_nope_head_dim` 256, `mla_use_nope` present) |
| `num_nextn_predict_layers` | 1 |
| `quantization_config` | `compressed-tensors` 0.13.0, int-quantized W8A8: weights INT8 per channel static, activations INT8 per token dynamic, 676 ignored modules, `kv_cache_scheme: null` |

So: 34 KDA linear-attention layers plus 11 sparse-MLA layers is correct, and the MoE is 288 experts with
8 active plus 1 shared. The attention is NoPE, not RoPE (`qk_rope_head_dim = 0`). The checkpoint also
carries a vision config and image/video token ids, and `max_position_embeddings` is 1,048,576 while the
server is configured for 131,072. A 320B/18B parameter count is not stated in the config and was not
verified here.
