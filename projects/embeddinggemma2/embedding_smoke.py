"""Check that EmbeddingGemma 2 ranks the matching document first; time CPU encoding."""

import argparse
import importlib.metadata
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

QUERY = "Which planet is known as the Red Planet?"
DOCUMENTS = [
    "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
    "Venus is often called Earth's twin because of its similar size.",
    "Jupiter is the largest planet in our solar system.",
]


def main() -> None:
    """Load the model from a RAM copy, rank DOCUMENTS for QUERY and time a batch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="RAM copy made by ram_stage.py")
    parser.add_argument("--texts", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not (args.model / "RAM_STAGE_READY.json").is_file():
        parser.error(
            f"{args.model} is not a READY RAM copy; stage it with ram_stage.py first"
        )

    for package in ("torch", "transformers", "sentence-transformers"):
        print(package, importlib.metadata.version(package))
    print("torch threads", torch.get_num_threads())

    started = time.perf_counter()
    model = SentenceTransformer(
        str(args.model), device="cpu", model_kwargs={"torch_dtype": torch.bfloat16}
    )
    print(f"load {time.perf_counter() - started:.1f}s")

    query = model.encode_query([QUERY])
    documents = model.encode_document(DOCUMENTS)
    scores = model.similarity(query, documents)[0].tolist()
    print("dims", query.shape[1], "scores", [round(score, 3) for score in scores])
    if max(range(len(scores)), key=scores.__getitem__) != 0:
        raise SystemExit("FAIL: the matching document did not rank first")

    texts = [
        f"Sentence {i} about embeddings, retrieval and search on CPU."
        for i in range(args.texts)
    ]
    # Warm-up batch, so the timing below excludes first-call setup.
    model.encode_document(texts[: args.batch_size], batch_size=args.batch_size)
    started = time.perf_counter()
    model.encode_document(texts, batch_size=args.batch_size)
    seconds = time.perf_counter() - started
    rate = len(texts) / seconds
    print(f"bf16: {len(texts)} short texts in {seconds:.1f}s = {rate:.0f} texts/s")


if __name__ == "__main__":
    main()
