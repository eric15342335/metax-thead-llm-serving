# EmbeddingGemma 2 on CPU

Google's EmbeddingGemma 2 (`google/embeddinggemma-2` on ModelScope) on a GPU node's CPU. SGLang 0.5.21 cannot serve it, and it needs transformers 5.19 or later, so it gets its own environment and leaves `/opt/conda` alone.

On the node, from a folder holding these files and a flat copy of `lib/ram_stage.py`:

```bash
./setup.sh "$MODEL_STORE"     # venv in ./.venv, model in $MODEL_STORE/embeddinggemma-2
setsid nohup .venv/bin/python -u ram_stage.py /root/ram-embeddinggemma-2 \
    --source "$MODEL_STORE/embeddinggemma-2" --recursive > logs/stage.log 2>&1 &
# wait for READY in logs/stage.log, then:
OMP_NUM_THREADS=32 .venv/bin/python embedding_smoke.py /root/ram-embeddinggemma-2
```

`OMP_NUM_THREADS=32` keeps it from competing with the SGLang server's CPU threads. On 11 December 2026, on the 31295 node, it returned 768-dimension vectors, ranked the matching document first (0.85 against 0.68 and 0.70) and encoded about 333 short texts a second in bf16.
