# GLM C550 near-limit prefill memory

24 November 2026. Orca GLM-5.3-Flash W8A8 v2, eight C550 GPUs, TP8, BF16 KV, 384 sequence limit, 4,096 batched tokens, `gpu_memory_utilization=0.85`, 262,144-token context limit. The existing READY RAM checkpoint was reused.

One cold-prefix request used 259,691 prompt tokens and 34 output tokens. It returned all three planted records correctly in 84.62 seconds, with first generated text at 83.73 seconds. The before/after metrics showed no preemptions; the server remained healthy. This is a single-request test, not a concurrent-load or full-limit test.

The existing `serving_sweep.py` sampled `mx-smi` approximately every 10 seconds. Across nine samples and eight GPUs, the maximum observed was **63,346 / 65,536 MiB per GPU** (96.66%), leaving 2,190 MiB (2.14 GiB). Sampling can miss shorter peaks. The first sample was 58,472 MiB. Keep the memory fraction at 0.85: a 0.05 increase corresponds to roughly 3.2 GiB per 64 GiB GPU before accounting for other changes, exceeding the sampled free margin.

Preparation used `prepare_context_cases.py --source input/rfc9293.txt --output <run>/input-raw --targets 260000`; serving used `serving_sweep.py --dataset <run>/input-raw/context-260000.jsonl --output <run>/results --concurrency 1 --effort low --max-output-tokens 256 --temperature 0`. Tool SHA-256: prepare `004c1d95da55dffe5a42634bf44b6a6de22c74fcd5738b1a230469e0605b9656`; sweep `a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d`. Initial exact-chat preparation failed because `/v1/tokenize` returned HTTP 404; raw-token calibration was used instead, and the server reported the actual chat token count.

Raw prompt, response, telemetry and metrics are in the ignored `memory-prefill-20261124-061834/` directory; their hashes are recorded in `projects/glm/raw-files.sha256`. The corresponding remote directory is `/root/orca-glm53-bench/memory-prefill-20261124-061834`.
