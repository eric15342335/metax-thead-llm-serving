# DSpark with --max-running-requests 384 on 8x MetaX C550: 128 is not a graph-only limit

27 November 2026 (host clock 2026-11-26 21:46 to 21:47 UTC+08:00). Remote host SSH port 31002. Model DeepSeek-V4-Flash-0731 W8A8, SGLang 0.5.19, TP8, DSpark.

## Answer

**Yes, 128 is a practical hard limit on this stack.** The cap was not only for CUDA-graph capture. With the cap raised to 384 (graphs still capped at 128), the server handled a C1 smoke request, then crashed under a 256-client burst once running requests reached 165 to 168. The crash came from the eager (non-graph) draft-block prefill path, not from graph capture. The exact threshold between 129 and 164 was not measured.

## Result

- C1 smoke: correct (`123 + 135` answered as 258, 26 completion tokens).
- C256 burst (256 short prompts, effort low, max output 512): **failed**. `serving_sweep.py` exited with `RemoteDisconnected`. `c256-requests.jsonl` is empty (no completed request was recorded).
- Server log at 21:47:31: `RuntimeError: Triton Error [MACA]: memory size or pointer value too large to fit in 32 bit` on TP4 and TP6, then the scheduler exited. Last prefill line before the crash: `#running-req: 168`, `#queue-req: 85`, `cuda graph: False`.
- Error location: `dspark_worker_v2.py` `_forward_decode` -> `dspark_draft.py` `propose` -> `model_runner._forward_raw` -> `eager_runner._execute_extend` -> `deepseek_v4_backend.py` `init_forward_metadata_dspark_draft_block` (line 1176) -> `init_forward_metadata_prefill` (line 1024) -> `expand_prefill_casually` -> Triton kernel `_expand_prefill_causally_kernel`. The MCR log line reads: private memory required is greater than the system maximum of 4 KB/thread.
- Server state after crash: `/health` refused, no `sglang.launch_server` process. The RAM keeper (PID 2156, `ram_stage.py`) is still alive.

## Exact repro

Launch script (`launch.sh`, SHA-256 `b79eac96430d3b797f99e2d98b6dbb7b32bf19cebbf45482ab14046aef4b4963`). It is the T3 launch with model paths set to `/root/dspark-cap/model-ram-0731`, log set to `/root/dspark-cap/logs/sglang-dspark-cap384.log`, and `--max-running-requests 384` (`--cuda-graph-max-bs 128` kept):

```bash
export PATH=/opt/conda/bin:$PATH
export MACA_SMALL_PAGESIZE_ENABLE=1
export SGLANG_DSV4_INDEX_CACHE_TYPE=int8
export SGLANG_DSPARK_KERNEL_SOFTMAX_TEMP=triton
export MX_DSV4_PAGED_MQA_LOGITS_BACKEND=maca_c
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export CUDA_PATH=/opt/maca/tools/cu-bridge
python -m sglang.launch_server --model-path /root/dspark-cap/model-ram-0731 \
  --served-model-name deepseek-v4-flash-0731-w8a8 --host 127.0.0.1 --port 8000 --tp 8 \
  --trust-remote-code --kv-cache-dtype bfloat16 --context-length 1048576 \
  --mem-fraction-static 0.85 --chunked-prefill-size 4096 \
  --cuda-graph-max-bs 128 --max-running-requests 384 \
  --reasoning-parser deepseek-v4 --tool-call-parser deepseekv4 --enable-metrics \
  --speculative-algorithm DSPARK --speculative-draft-model-path /root/dspark-cap/model-ram-0731
```

Burst: dataset built with `bench_matrix.short_prompts(256, 256, 400)` written to `burst-c256.dataset.jsonl`, then:

```bash
python3 bench/serving_sweep.py --dataset /root/dspark-cap/results/burst-c256.dataset.jsonl \
  --output /root/dspark-cap/results/burst-c256 --concurrency 256 --effort low --max-output-tokens 512
```

Tool SHA-256 (remote, unchanged from T3): `bench_matrix.py` 5448fd58031eaa76c5db0805d44318811c7f0d976bcdc02f9927863ec2ac492b; `serving_sweep.py` a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d; `prepare_context_cases.py` 004c1d95da55dffe5a42634bf44b6a6de22c74fcd5738b1a230469e0605b9656; `ram_stage.py` c59bfe696c56a71ac0b9eef61c43e3d7f194335b0b144efe80bb2510af8f0f36.

## Not run

- Step 3b short sweep (`--short-levels 128,192,256,384`) was not run, because the burst failed (3a branch).
- No plot was made: there is no sweep data.
- No CUDA-graph or kernel probe at 129 to 164 was run, so the true eager threshold is unknown.

## Files

- [launch.sh](launch.sh), `sglang-dspark-cap384.log`, `burst-c256.log`, `burst-c256.dataset.jsonl`, [burst-c256/](burst-c256/).
- Raw-file hashes appended to `../../raw-files.sha256` (verified with `sha256sum -c` from `projects/deepseek`).
