"""Translate a speculators-format DSpark draft checkpoint for SGLang.

RedHatAI publishes DSpark speculators (``speculators_model_type: "dspark"``)
with the backbone fields nested under ``transformer_layer_config``, no
``model_type`` key, and an ``auto_map`` whose key is ``""`` instead of
``"AutoConfig"``. ``AutoConfig`` cannot parse that: there is no model type to
dispatch on and the empty ``auto_map`` key never matches ``AutoConfig``.

SGLang does not need any of it. ``DSparkDraftModel`` reads its fields straight
off the top-level config object -- ``build_markov_head`` wants
``config.vocab_size`` / ``hidden_size`` / ``markov_rank`` /
``markov_head_type``, ``DSparkDraftMixin.__init__`` wants
``config.num_hidden_layers``, and ``parse_dspark_draft_config`` has an
unprefixed path that reads ``markov_rank``, ``markov_head_type``,
``mask_token_id`` and ``block_size`` from the draft config directly (the
prefixed ``dspark_*`` form is only for checkpoints that bundle the draft into
the target, as DeepSeek-V4-Flash does).

So the translation is: flatten ``transformer_layer_config`` to the top level,
keep the DSpark head fields beside it, rename ``aux_hidden_state_layer_ids`` to
the ``target_layer_ids`` that ``parse_dflash_draft_config`` looks for, and drop
the speculators scaffolding. The weights need no renaming at all.

The ``.safetensors`` files are symlinked, never copied or rewritten, so the
original checkpoint is left untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

# Read top-level by build_markov_head, build_confidence_head,
# get_dspark_sample_from_anchor and parse_dspark_draft_config.
DSPARK_HEAD_FIELDS = (
    "block_size",
    "confidence_head_with_markov",
    "draft_vocab_size",
    "enable_confidence_head",
    "markov_head_type",
    "markov_rank",
    "mask_token_id",
    "sample_from_anchor",
    "sliding_window_non_causal",
    "target_hidden_size",
)

# Speculators scaffolding that SGLang never reads; dropping auto_map is what
# makes the checkpoint loadable without trust_remote_code.
DROPPED_FIELDS = (
    "auto_map",
    "speculators_config",
    "speculators_model_type",
    "speculators_version",
    "transformer_layer_config",
)

WEIGHT_SUFFIXES = (".safetensors", ".safetensors.index.json")


def translate(raw: dict[str, Any]) -> dict[str, Any]:
    """Return the flat SGLang-readable config for a speculators DSpark draft."""
    backbone = raw.get("transformer_layer_config")
    if not isinstance(backbone, dict):
        raise ValueError(
            "not a speculators DSpark draft config: no transformer_layer_config"
        )
    config = dict(backbone)

    for field in DSPARK_HEAD_FIELDS:
        if field in raw:
            config[field] = raw[field]

    layer_ids = raw.get("aux_hidden_state_layer_ids")
    if layer_ids is None:
        raise ValueError("no aux_hidden_state_layer_ids to map to target_layer_ids")
    config["target_layer_ids"] = list(layer_ids)

    # is_dspark_draft() compares the architecture string exactly.
    config["architectures"] = ["DSparkDraftModel"]
    config["torch_dtype"] = raw.get("dtype", "bfloat16")

    # Transformers 5.x nests rope under rope_parameters; SGLang's attention
    # still reads config.rope_theta.
    rope = config.get("rope_parameters") or {}
    config.setdefault("rope_theta", rope.get("rope_theta", 10000.0))
    config.setdefault("rope_scaling", None)

    for field in DROPPED_FIELDS:
        config.pop(field, None)
    return config


def stage(source: str, destination: str) -> list[str]:
    """Write the translated config into `destination` and symlink the weights."""
    with open(os.path.join(source, "config.json"), encoding="utf-8") as handle:
        config = translate(json.load(handle))

    os.makedirs(destination, exist_ok=True)
    with open(os.path.join(destination, "config.json"), "w", encoding="utf-8") as out:
        json.dump(config, out, indent=2, sort_keys=True)
        out.write("\n")

    linked: list[str] = []
    for name in sorted(os.listdir(source)):
        if not name.endswith(WEIGHT_SUFFIXES):
            continue
        link = os.path.join(destination, name)
        if not os.path.islink(link):
            os.symlink(os.path.join(source, name), link)
        linked.append(name)
    return linked


def main() -> int:
    """Stage a translated draft checkpoint and print what it resolved to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="the downloaded speculators checkpoint")
    parser.add_argument("destination", help="staging directory to create")
    args = parser.parse_args()

    linked = stage(args.source, args.destination)
    with open(
        os.path.join(args.destination, "config.json"), encoding="utf-8"
    ) as handle:
        config = json.load(handle)

    layer_ids = config["target_layer_ids"]
    print(f"model_type        = {config.get('model_type')}")
    print(f"hidden_size       = {config.get('hidden_size')}")
    print(f"vocab_size        = {config.get('vocab_size')}")
    print(f"num_hidden_layers = {config.get('num_hidden_layers')}")
    print(f"target_layer_ids  = {layer_ids} -> fc expects K={len(layer_ids)}")
    print(f"block_size (gamma)= {config.get('block_size')}")
    print(
        f"markov            = {config.get('markov_head_type')} "
        f"rank {config.get('markov_rank')}"
    )
    print(f"mask_token_id     = {config.get('mask_token_id')}")
    print(f"symlinked         = {linked}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
