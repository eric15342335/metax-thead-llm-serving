# EmbeddingGemma 2 on CPU

Google's EmbeddingGemma 2 served by llama.cpp's `llama-server` on a GPU node's CPU, from the official `ggml-org/embeddinggemma-2-GGUF` (BF16, text only) on ModelScope. SGLang 0.5.21 cannot serve it, the official vLLM CPU wheels are unreachable from the node, and text-embeddings-inference does not support it.

On the node, from a folder holding `setup.sh` and a flat copy of `lib/ram_stage.py`:

```bash
./setup.sh "$MODEL_STORE"     # llama-server in ./llama.cpp, GGUF in $MODEL_STORE/embeddinggemma-2-GGUF
setsid nohup .venv/bin/python -u ram_stage.py /root/ram-embeddinggemma-2-gguf \
    --source "$MODEL_STORE/embeddinggemma-2-GGUF" > logs/stage-gguf.log 2>&1 &
# wait for READY in logs/stage-gguf.log, then:
OMP_NUM_THREADS=32 setsid nohup llama.cpp/build/bin/llama-server \
    -m /root/ram-embeddinggemma-2-gguf/embeddinggemma-2-BF16.gguf --embeddings \
    --host 127.0.0.1 --port 8001 -a embeddinggemma-2 -t 32 -c 8192 -ub 8192 -b 8192 \
    > logs/llama-server.log 2>&1 &
```

It answers OpenAI's `/v1/models` and `/v1/embeddings` with 768-dimension, L2-normalized vectors. It does not add EmbeddingGemma's task prompts: clients prefix queries with `task: search result | query: ` and documents with `title: none | text: `. `-t 32` keeps it from competing with the SGLang server's CPU threads.

On 11 December 2026, on the 31295 node, the query "Which planet is known as the Red Planet?" scored 0.853 against the Mars sentence and 0.681 against the Venus one; sentence-transformers in BF16 gave 0.853 and 0.677.
