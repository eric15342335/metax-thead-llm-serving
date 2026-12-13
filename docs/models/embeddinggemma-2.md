# EmbeddingGemma 2 on CPU

Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).

llama.cpp's `llama-server` serves Google's EmbeddingGemma 2 on a GPU node's CPU from the official `ggml-org/embeddinggemma-2-GGUF` on ModelScope. It loads Q8_0 weights and the Q8_0 projector for images, matching n100's `ai-stack-embed-1` so both can sit behind one load balancer. SGLang 0.5.21 cannot serve it, and text-embeddings-inference does not support it. The official vLLM CPU wheels from 0.30 on need glibc 2.39 while the image's Ubuntu 22.04 has 2.35; the 0.21 to 0.29 wheels need 2.34, and whether any of them supports EmbeddingGemma 2 is untested.

On the node, from a folder holding `setup.sh` and a flat copy of `lib/ram_stage.py`:

```bash
./setup.sh "$MODEL_STORE"     # llama-server in ./llama.cpp, GGUF in $MODEL_STORE/embeddinggemma-2-GGUF
setsid nohup .venv/bin/python -u ram_stage.py /root/ram-embeddinggemma-2-gguf \
    --source "$MODEL_STORE/embeddinggemma-2-GGUF" > logs/stage-gguf.log 2>&1 &
# wait for READY in logs/stage-gguf.log, then:
R=/root/ram-embeddinggemma-2-gguf
OMP_NUM_THREADS=48 setsid nohup llama.cpp/build/bin/llama-server \
    -m $R/embeddinggemma-2-Q8_0.gguf --mmproj $R/mmproj-embeddinggemma-2-Q8_0.gguf \
    --image-max-tokens 280 --embeddings --host 127.0.0.1 --port 8001 -a embeddinggemma-2 \
    -t 48 -tb 48 -np 1 -c 8192 -ub 8192 -b 8192 > logs/llama-server.log 2>&1 &
```

The server answers OpenAI's `/v1/models` and `/v1/embeddings` with 768-dimension, L2-normalized vectors. It does not add EmbeddingGemma's task prompts: clients prefix queries with `task: search result | query: ` and documents with `title: none | text: `. `-t 48` leaves about 29 CPUs of the pod's quota for the SGLang server and the system.

Pass images as `{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}` items of `input`. The full projector also holds the audio encoder; n100 strips it to save 315 MiB of RAM while producing identical embeddings.

On 11 December 2026, on the 31295 node, the query "Which planet is known as the Red Planet?" scored 0.853 against the Mars sentence and 0.681 against the Venus sentence. Sentence-transformers in BF16 gave 0.853 and 0.677, and n100's server gave 0.8526. The pod's cgroup allows 77 CPUs (`cpu.max`) of the host's 224, and SGLang uses about 9 of them.

A Q8_0 thread sweep on the same day sent about 5,000-token inputs from n100 through the tunnel, measuring inputs per minute at 1 and 2 concurrent requests: `-t 8` gave 9.0 and 9.5, `-t 16` 15.8 and 17.2, `-t 32` 24.9 at 1, `-t 48` 31.9 and 38.3 (2,651 tokens/s at 1), and `-t 64` 32.1 and 39.6. Speed stops growing at about 48 threads, and `cpu.stat` showed no throttling at any step.
