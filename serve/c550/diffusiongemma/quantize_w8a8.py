"""Quantize Google's DiffusionGemma MoE checkpoint to int8 W8A8 for vLLM.

The naive recipe -- ``AutoModelForCausalLM`` plus ``targets="Linear"`` -- does
almost nothing to this model, for two reasons.

``DiffusionGemmaForBlockDiffusion`` is not a causal LM. It is a block-diffusion
encoder-decoder with its own vision tower, so ``AutoModelForCausalLM`` has no
mapping for ``model_type: diffusion_gemma`` and raises before anything loads.

More importantly, ``DiffusionGemmaTextExperts`` keeps all 128 experts in two 3-D
``nn.Parameter`` tensors, ``gate_up_proj`` and ``down_proj``. Those are not
``nn.Linear`` modules, so a ``Linear`` target skips them -- and they are 22.8 of
the model's 25.8 billion parameters. What is left to quantize is attention and
the dense MLPs, under a tenth of the weights.

``llmcompressor.modeling.moe.linearize.load_quantizable_moe`` is the fix: the
experts class carries transformers' ``@use_experts_implementation`` decorator,
which satisfies
``FusedExpertsProtocol``, so the post-load ``linearize_moe`` pass rewrites each
3-D tensor into per-expert 2-D linears that ``QuantizationModifier`` can reach.
``diffusion_gemma`` has no entry in llmcompressor's ``conversion_mappings``, so
loading takes that post-load path rather than reading pre-linearized weights.

vLLM serves the result through ``CompressedTensorsW8A8Int8MoEMethod``, and its
``diffusion_gemma`` model accepts a ``compressed-tensors`` quantization config.
"""

from __future__ import annotations

import argparse

import torch
from llmcompressor import oneshot  # type: ignore[import-not-found]  # pylint: disable=import-error
from llmcompressor.modeling.moe.linearize import load_quantizable_moe  # type: ignore[import-not-found]  # pylint: disable=import-error
from llmcompressor.modifiers.quantization import QuantizationModifier  # type: ignore[import-not-found]  # pylint: disable=import-error
from transformers import AutoProcessor
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaForBlockDiffusion,
)

# Every name below was read off the model's own named_modules(), not guessed.
# The vision tower is a separate encoder whose activations never see the text
# experts; the routers choose experts and an int8 router changes which expert
# runs, not just how precisely it runs; the self-conditioning MLP runs once per
# denoising step on the whole canvas. lm_head is tied to the input embedding.
IGNORE = (
    "lm_head",
    "re:.*vision_tower.*",
    "re:.*embed_vision.*",
    "re:.*router.*",
    "re:.*self_conditioning.*",
)


def build_recipe() -> QuantizationModifier:
    """Per-channel int8 weights with per-token dynamic int8 activations."""
    return QuantizationModifier(
        targets="Linear",
        scheme="W8A8",
        ignore=list(IGNORE),
    )


def quantize(source: str, destination: str, device_map: str) -> None:
    """Load, linearize the experts, quantize in one shot, and save."""
    with load_quantizable_moe(DiffusionGemmaForBlockDiffusion):
        model = DiffusionGemmaForBlockDiffusion.from_pretrained(
            source,
            dtype=torch.bfloat16,
            device_map=device_map,
        )

    oneshot(model=model, recipe=build_recipe())

    model.save_pretrained(destination, save_compressed=True)
    AutoProcessor.from_pretrained(source).save_pretrained(destination)  # type: ignore[no-untyped-call]


def main() -> int:
    """Quantize one checkpoint and report where it landed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="the bf16 DiffusionGemma checkpoint")
    parser.add_argument("destination", help="where to write the W8A8 checkpoint")
    parser.add_argument(
        "--device-map",
        default="auto",
        help="accelerate device map; 'cpu' keeps it off the GPUs",
    )
    args = parser.parse_args()

    quantize(args.source, args.destination, args.device_map)
    print(f"wrote {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
