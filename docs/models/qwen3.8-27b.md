# Qwen3.8-27B

This deployment serves Qwen3.8-27B in BF16 with SGLang 0.5.19 (MACA 3.10.1) on four MetaX C550 cards (tensor parallel 4) through the `qwen3.8-27b` profile of `dsctl.sh` ([serve/c550/models/qwen3.8-27b.env](../../serve/c550/models/qwen3.8-27b.env), status experimental). Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).

- [20261201-c550-qwen3.8-27b-sglang-bench](../../results/20261201-c550-qwen3.8-27b-sglang-bench/README.md): MTP speculative decoding on and off, 1 to 128 clients and contexts up to 260,000 tokens, 1 December 2026.
- [20261201-c550-qwen3.8-27b-sglang-smoke](../../results/20261201-c550-qwen3.8-27b-sglang-smoke/README.md): the profile's first start and test through `dsctl.sh`.
- [20261207 vLLM report](../reports/20261207-c550-vllm-gemma-4-qwen3.8-27b.md): Gemma 4 and Qwen3.8-27B under vLLM on the C550.

The profile's `test` request uses `low` reasoning effort. With thinking off, the model guessed the arithmetic answer wrong (10 of 10 answered 248 at temperature 0); with `low` effort, it answered 258 every time.

## Qwen3.8-27B under SGLang

The `qwen3.8-27b` profile serves the BF16 checkpoint on four C550 cards using SGLang 0.5.19, with images and speculative decoding from the checkpoint's own draft layer. It needs the same image as the GLM SGLang profiles and remains `experimental` until a start and test on the hardware have passed.

```bash
./dsctl.sh start qwen3.8-27b
./dsctl.sh test qwen3.8-27b
```

`SPEC=0` turns speculative decoding off. `MAX_MAMBA` sets the number of recurrent state slots (default five per request in `MAX_NUM_SEQS`).

