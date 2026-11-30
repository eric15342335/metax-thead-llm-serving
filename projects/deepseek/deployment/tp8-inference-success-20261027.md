# TP8 inference success — 27 October 2026

Started at 01:09 HKT, API ready at 01:23:11 HKT. Eight C550 GPUs detected. Existing vLLM 0.28.0 MetaX environment, TP8, compressed-tensors W8A8, BF16 KV, 4096 context, max_num_seqs=1, eager mode, no speculative decoding. Checkpoint is preview/MTP metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8, not 0731.

Shared checkpoint: $MODEL_STORE/deepseek-v4-flash-preview-w8a8

All 30 shards loaded successfully in 665.27 seconds. Rank0 model memory 35.51 GiB; available KV cache 15.37 GiB; KV token capacity 25,167. Engine initialization/profile/KV/warmup 94.88 seconds. No OOM or fatal runtime failure occurred.

Health HTTP 200. Chat completions HTTP 200: prompt 'What is 2 + 2? Answer briefly.', max_tokens 128, temperature 0. Returned final answer 4, finish_reason stop, 94 prompt tokens 27 completion tokens, 16.7 seconds client elapsed (~1.62 completion tokens/sec end-to-end; not steady-state decode benchmark). Raw content includes reasoning and </think> before answer, because reasoning parser is not configured. Successful startup and generation are demonstrated; quality, sustained throughput, longer contexts, concurrency, and 0731 remain untested.

Server remains running in tmux deepseek-inference after SSH logout. Local-only endpoint http://127.0.0.1:8000, served model deepseek-v4-flash-w8a8. API server PID 1764, engine 2418, workers 3541–3548 at observation. Log /root/deepseek-w8a8/logs/tp8-20261027.log; response /root/deepseek-w8a8/inference-response-tp8-20261027.json. allow_inference=true. No additional checkpoint download or environment changes.
