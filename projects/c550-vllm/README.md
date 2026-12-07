# Gemma 4 and Qwen 3.8 on MetaX C550 with vLLM 0.23.0

This note records serving tests for two models, Gemma 4 26B A4B and Qwen 3.8 27B. The tests ran on
a different machine from the GLM and DeepSeek server on SSH port 30253. The machine used for these
tests is a MetaX C550 instance at SSH port 30181, with 64 GiB of memory on each card.

Terms used below:
- **C550** is the GPU model made by MetaX. The machine has 8 of these cards.
- **MACA** is the MetaX software stack that the GPUs run on. These tests used MACA 3.8.
- **vLLM** is the inference server program used for these tests. These tests used vLLM 0.23.0 with
  the MetaX plugin.
- **CUDA graph mode** means the server records the GPU work once and replays it, which makes decoding
  faster. The opposite is **eager mode**, which runs without recording and is slower.
- **KV cache** is the GPU memory that holds the attention state of the tokens being processed. Its
  size sets how many tokens the server can hold at once.
- **tok/s** means output tokens per second.
- **Tensor parallel 1** means each model runs on one card.

Every result in this note comes from that port 30181 machine. These numbers are not results for the
port 30253 server, and they should not be read as its numbers.

## Test setup

- Date of the tests: 7 December 2026, between 00:50 and 01:25 China Standard Time.
- Software: vLLM 0.23.0 (MetaX plugin), transformers 5.8.1, torch 2.10.0+metax3.8.0.10.
- Each model was read directly from the tenant drive, not copied into RAM first. The model folders are:
  - `/inspire/store/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_public/gemma-4-26B-A4B-it`
    (Gemma 4, 30 layers, 128 experts, bf16 weights, 49 GB).
  - `/inspire/store/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_public/Qwen3.8-27B`
    (Qwen 3.8, 64 layers, dense, 52 GB).
- Each run used one card, `--max-model-len 8192` and `--gpu-memory-utilization 0.92`.
- Before starting, the run sourced a profile that sets `MACA_MPS_MODE=1` and `HF_HUB_OFFLINE=1`.

## Start commands that worked

Gemma 4, CUDA graph mode:

```bash
MACA_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 vllm serve <dir>/gemma-4-26B-A4B-it \
  --served-model-name gemma-4-26B-A4B-it --port 8100 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 \
  --attention-backend FLASH_ATTN
```

Qwen 3.8, CUDA graph mode:

```bash
MACA_VISIBLE_DEVICES=1 CUDA_VISIBLE_DEVICES=1 vllm serve <dir>/Qwen3.8-27B \
  --served-model-name Qwen3.8-27B --port 8101 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 \
  --max-num-seqs 64
```

Eager mode runs use the same commands with `--enforce-eager` added.

## Why some flags are needed

- **Gemma 4 needs `--attention-backend FLASH_ATTN`.** Without it, the server starts, then dies on the
  first request with `triton.runtime.errors.OutOfResources: out of resource: shared memory, Required:
  148480, Hardware limit: 65536`. The error comes from Triton, the GPU kernel compiler, in its
  unified attention kernel.
- **Qwen 3.8 needs `--max-num-seqs 64` in CUDA graph mode.** Qwen 3.8 is a hybrid model: most layers
  use a state cache like Mamba, a different type of layer. Without this flag, startup fails with
  `ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (89)`. With it, the KV cache is
  5.02 GiB.

## Results

Decode speed. The prompt was about 60 tokens, the output about 250 tokens, temperature 0.7, and
thinking was off.

| Model | Mode | 1 request | 64 parallel requests (total) |
| --- | --- | --- | --- |
| Gemma 4 26B A4B | CUDA graph | 48 tok/s | 1,237 tok/s |
| Qwen 3.8 27B | CUDA graph | 17 tok/s | 327 tok/s |
| Qwen 3.8 27B | Eager | 13 tok/s | 193 tok/s |

KV cache sizes:

| Model | Mode | KV cache | Tokens |
| --- | --- | --- | --- |
| Gemma 4 26B A4B | Eager, FLASH_ATTN | 5.51 GiB | 54,334 |
| Qwen 3.8 27B | Eager | 4.26 GiB | 52,077 |
| Qwen 3.8 27B | CUDA graph, max 64 sequences | 5.02 GiB | not recorded |

Other checks:
- Both models gave the same sensible answer on a 1 to 5 rubric test prompt.
- 64 parallel chat calls with about 130 prompt tokens and 2 output tokens finished in 0.7 s for
  Gemma 4 (eager mode, FLASH_ATTN) and in 5.7 s for Qwen 3.8 (eager mode, default attention backend).
- The Gemma 4 runs above use eager mode for the KV cache numbers. Eager decoding speed for Gemma 4
  with long outputs was not measured.

## What was not tested

- The SGLang server was not tested with either model on this machine. SGLang may support both models.
- Only one card per model was used, so these numbers say nothing about tensor parallel or multi-card
  runs.
