# DeepSeek V4 Flash 0731 DSpark attempt

Date: 30 October 2026 (Asia/Hong_Kong). Instance: SSH port 32627, eight MetaX C550 GPUs, MACA 3.8.2.6, vLLM-MetaX 0.28.0 / mcoplib 0.4.13. Model profile max sequences 504, max model length 1,048,576.

## No-spec loopback controls

Used the unchanged `lib/serving_sweep.py` (SHA-256 `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`), low reasoning, 64-token cap. These are quick single-pass samples; all requests stopped naturally.

| Concurrency | Requests | Generated tok/s | p50 latency |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 45.49 | 0.73 s |
| 32 | 32 | 846.11 | 1.25 s |
| 448 | 448 | 2,870.89 | 4.94 s |

Server-side artifacts: `/root/deepseek-w8a8/results-20261030-maxseq504-dspark-ab/`. The 448 sample is 4.6% below the prior 3,008 tok/s loopback run, so comparisons are directional.

## DSpark startup attempt

Tried `--speculative-config {"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}` using block size 5 from this checkpoint's `config.json`. No benchmark traffic was sent. Engine startup failed on all workers with:

`AssertionError: DeepseekV4 fp8_ds_mla layout only supports fp8 kv-cache, got bfloat16`

Log: `/root/deepseek-w8a8/logs/vllm-20261030-045820.log`.

The validated profile was restored without speculative decoding. `dsctl.sh test` returned 258/PASS; server is UP at max sequences 504; RAM keeper PID 7993 remains READY.

The workspace's `AGENTS.md` directs stopping for substantive failures or unsupported-runtime workarounds; no cache-dtype workaround was attempted.

## FP8 KV follow-up

At the user's direction, retried with the temporary overrides `--kv-cache-dtype fp8` and the same DSpark configuration. The log confirms FP8 was selected and the DSpark draft weights loaded (`93 params`), but worker initialization failed before API readiness with:

`AttributeError: 'DSparkDeepseekV4ForCausalLM' object has no attribute 'mask_hidden'`

No DSpark benchmark traffic was sent. Log: `/root/deepseek-w8a8/logs/vllm-20261030-050613.log`. This identifies a vLLM/MetaX model-runtime incompatibility beyond the KV dtype; no additional workaround was attempted.

Restored BF16 no-spec serving from the READY RAM copy. Final smoke test returned 258/PASS, server UP at 504 max sequences and 1,048,576 max model length, RAM keeper PID 7993 READY.
