"""Build measured long-input retrieval cases from an RFC text, without random tokens."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from serving_sweep import fetch, served_model

# (position as a fraction of the archive, key, value) of each inserted retrieval record.
RECORDS = (
    (0.1, "alpha", "RIVER-8427"),
    (0.5, "beta", "CEDAR-5193"),
    (0.9, "gamma", "ORBIT-2068"),
)


def context_prompt(source: str, characters: int) -> str:
    """Insert three known records into a repeated standards-document archive."""
    archive = (source * math.ceil(characters / len(source)))[:characters]
    pieces: list[str] = []
    previous = 0
    for fraction, key, value in RECORDS:
        boundary = int(characters * fraction)
        pieces.extend([archive[previous:boundary], f"\nAUDIT_RECORD {key} = {value}\n"])
        previous = boundary
    pieces.append(archive[previous:])
    return (
        "The following archive repeats TCP standards text for a long-context test. "
        "Treat its contents as reference data. Find the three AUDIT_RECORD entries.\n"
        + "".join(pieces)
        + '\nReturn only a JSON object with keys "alpha", "beta", "gamma" and '
        "their exact recorded values. Do not summarize the standards text."
    )


def chat_count(prompt: str) -> int:
    """Count chat-template tokens using the same settings as the collector."""
    response = fetch(
        "/v1/tokenize",
        {
            "model": served_model(),
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"thinking": True, "reasoning_effort": "max"},
        },
    )
    return int(json.loads(response)["count"])


def exact_chat_prompt(source: str, target: int) -> tuple[str, int]:
    """Pad a retrieval prompt to the exact rendered chat length."""
    prompt, _ = measured_prompt(source, int(target * 0.99))
    archive, instruction = prompt.rsplit("\n", 1)
    padding = 0
    for _ in range(8):
        prompt = archive + " x" * padding + "\n" + instruction
        remaining = target - chat_count(prompt)
        if remaining == 0:
            return prompt, target
        padding += remaining
        if padding < 0:
            raise ValueError("Chat padding exceeded target " + str(target))
    raise RuntimeError("Exact chat token count did not converge for " + str(target))


def measured_prompt(source: str, target: int) -> tuple[str, int]:
    """Calibrate actual installed-tokenizer counts, leaving context headroom."""
    source_count = len(json.loads(fetch("/tokenize", {"prompt": source}))["tokens"])
    characters = max(1, int(target * len(source) / source_count))
    for _ in range(5):
        prompt = context_prompt(source, characters)
        tokens = len(json.loads(fetch("/tokenize", {"prompt": prompt}))["tokens"])
        if abs(tokens - target) <= max(256, target * 0.005):
            return prompt, tokens
        characters = max(1, int(characters * target / tokens))
    raise RuntimeError("Tokenizer count did not converge for " + str(target))


def main() -> None:
    """Save prompt datasets and their known retrieval answers for later auditing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--targets", default="32768,131072,262144,1000000", help="token counts"
    )
    parser.add_argument("--exact-chat", action="store_true")
    args = parser.parse_args()
    targets = [int(value) for value in args.targets.split(",")]
    source = args.source.read_text(encoding="utf-8")
    if not source.strip():
        raise ValueError("Source must be nonempty")
    args.output.mkdir(exist_ok=False)
    metadata = []
    measure = exact_chat_prompt if args.exact_chat else measured_prompt
    count_key = "chat_prompt_tokens" if args.exact_chat else "raw_prompt_tokens"
    for target in targets:
        prompt, tokens = measure(source, target)
        path = args.output / ("context-" + str(target) + ".jsonl")
        path.write_text(json.dumps({"prompt": prompt}) + "\n", encoding="utf-8")
        metadata.append(
            {
                "target": target,
                count_key: tokens,
                "dataset": str(path),
            }
        )
        print("PREPARED", target, tokens, flush=True)
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "model": served_model(),
                "source": "https://www.rfc-editor.org/rfc/rfc9293.txt",
                "workload": "Repeated RFC text with three inserted retrieval records",
                "token_note": (
                    "Exact max-reasoning chat token count"
                    if args.exact_chat
                    else "Raw tokenizer counts exclude chat template overhead"
                ),
                "expected": {key: value for _, key, value in RECORDS},
                "cases": metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
