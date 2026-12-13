# Qwen3.8-27B

Qwen3.8-27B in BF16, served by SGLang 0.5.19 (MACA 3.10.1) on four MetaX C550 cards, tensor parallel 4, through the `qwen3.8-27b` profile of `dsctl.sh` ([serve/c550/models/qwen3.8-27b.env](../../serve/c550/models/qwen3.8-27b.env), status experimental). Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).

- [20261201-c550-qwen3.8-27b-sglang-bench](../../results/20261201-c550-qwen3.8-27b-sglang-bench/README.md): MTP speculative decoding on and off, 1 to 128 clients and contexts up to 260,000 tokens, 1 December 2026.
- [20261201-c550-qwen3.8-27b-sglang-smoke](../../results/20261201-c550-qwen3.8-27b-sglang-smoke/README.md): the profile's first start and test through `dsctl.sh`.
- [20261207 vLLM report](../reports/20261207-c550-vllm-gemma-4-qwen3.8-27b.md): Gemma 4 and Qwen3.8-27B under vLLM on the C550.

The profile's `test` request uses `low` reasoning effort: with thinking off the model guessed the arithmetic answer wrong (10 of 10 answered 248 at temperature 0), while `low` effort answered 258 every time.
