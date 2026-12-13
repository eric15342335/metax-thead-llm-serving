# The GLM-5.3-Flash DSpark speculator loads into SGLang — 8 December 2026

RedHatAI's DSpark draft for GLM-5.3-Flash
(`eric310/RedHatAI-GLM-5.3-Flash-speculator.dspark`, revision
`f10b5b151c50f0d0e6e5212b504f50b6bba87bca`) ships in speculators format, which
`AutoConfig` cannot parse. The checkpoint itself is fine: translate the config
and **every weight lands, with no renaming and no missing parameters.**

Nothing here touched a GPU beyond one card for the import and a 2.5 GiB
instantiation on GPU 4. The original checkpoint was not modified — the staging
directory holds a rewritten `config.json` and a symlink to the shards.

## Result

| Check | Result |
| --- | --- |
| `AutoConfig.from_pretrained` on the translated config | **PASS** — `Qwen3Config`, `model_type=qwen3` |
| SGLang `get_config(trust_remote_code=False)` | **PASS** — no `trust_remote_code` needed |
| `is_dspark_draft` | **PASS** — True |
| `parse_dspark_draft_config` | **PASS** — gamma 8, markov vanilla/256, mask 154856 |
| `resolve_runtime_config` (gamma from config, and `--speculative-num-draft-tokens 9`) | **PASS** — both give gamma 8, verify window 9 |
| `ModelRegistry.resolve_model_cls(["DSparkDraftModel"])` | **PASS** — `sglang.srt.models.dspark.DSparkDraftModel` |
| `ModelConfig(model_path=...)` | **PASS** — 64 heads, head_dim 64, hidden 4096, vocab 154880, 5 layers, bfloat16 |
| `DSparkDraftModel(...)` instantiation on one card | **PASS** — K=6 context features, gamma 8, num_stages 5 |
| `load_weights` over the real `model.safetensors` | **PASS** — no error |

Weight keys, 64 tensors in the checkpoint against 47 model parameters:

| | Count | Keys |
| --- | ---: | --- |
| Mapped onto a parameter | 62 | all `layers.*`, `fc`, `hidden_norm`, `norm`, `markov_head.*`, `confidence_head.*` |
| Skipped by design | 2 | `embed_tokens.weight`, `lm_head.weight` — supplied by the target via `attach_shared_modules` |
| **Unmatched** | **0** | — |
| **Model parameters with no weight** | **0** | — |

**No prefix or rename mapping is needed.** The checkpoint already uses SGLang's
own names. The only transforms are the ones `DFlashDraftModel.load_weights`
already performs for every draft: `q_proj`/`k_proj`/`v_proj` fuse into
`qkv_proj` (3 × 4096 → 12288) and `gate_proj`/`up_proj` into `gate_up_proj`
(2 × 12288 → 24576).

## What the translation actually is

Three problems, in the order they bite:

1. **No `model_type`.** The speculators config has none, so `AutoConfig` has
   nothing to dispatch on. The real backbone type, `qwen3`, is buried in
   `transformer_layer_config.model_type`.
2. **`auto_map` has the wrong key.** It reads `{"": "config.DSparkSpeculatorConfig"}`
   — an empty string, not `"AutoConfig"` — so the remote-code path never fires
   even with `trust_remote_code=True`. And `config.py` opens with
   `from speculators import SpeculatorModelConfig`, a package the node's mirrors
   do not carry.
3. **The fields are nested.** SGLang reads them off the top-level config object:
   `build_markov_head` wants `config.vocab_size` / `hidden_size` /
   `markov_rank` / `markov_head_type`, `build_confidence_head` wants
   `config.hidden_size` / `confidence_head_with_markov`, and
   `DSparkDraftMixin.__init__` wants `config.num_hidden_layers`. In the
   speculators file the backbone half of those live under
   `transformer_layer_config`.

So the translation is: flatten `transformer_layer_config` to the top level,
keep the DSpark head fields beside it, rename `aux_hidden_state_layer_ids` to
`target_layer_ids`, set `architectures: ["DSparkDraftModel"]`, and drop the
speculators scaffolding including `auto_map`. The result needs no
`trust_remote_code` and no `speculators` package.

[dspark_speculators_to_sglang.py](../../../../serve/c550/glm-5.3-flash/dspark_speculators_to_sglang.py)
does it; [config.json](config.json) is what it produced, and the script
reproduces that file byte for byte.

### The field that had to be renamed, and why it is right

`parse_dflash_draft_config` looks for `target_layer_ids`; the speculators file
calls the same list `aux_hidden_state_layer_ids`. Both name the target layers
whose hidden states are concatenated and projected by the draft's `fc`.

That rename is not a guess — the checkpoint proves it. With
`target_layer_ids = [20, 28, 32, 36, 40, 44]`, `DFlashDraftModel` builds
`num_context_features = 6` and therefore `fc: 6 × 4096 → 4096`. The
checkpoint's `fc.weight` is exactly `[4096, 24576]`. `load_weights` raises on a
mismatch here, with a message that names the expected shape, so a wrong K would
have failed loudly rather than loading garbage.

### The prefixed `dspark_*` form is for bundled drafts, not this one

`checkpoint_bundles_dspark_draft` returns **False** for this checkpoint, which
is correct: it tests for `dspark_block_size` / `dspark_markov_rank` /
`dspark_noise_token_id` / `dspark_target_layer_ids` on the *target* config.
That is how DeepSeek-V4-Flash-0731-W8A8 ships DSpark — draft bundled into the
same checkpoint, the form the working 27 November DSpark run used. GLM's draft
is a separate checkpoint, so it takes the unprefixed path in
`parse_dspark_draft_config`, which reads `markov_rank`, `markov_head_type`,
`mask_token_id` and `block_size` off the draft config directly.

## One thing worth knowing before serving

**The trained confidence head is off by default.** `build_confidence_head`
returns `None` when `read_ragged_verify_mode()` is `STATIC`, and
`SGLANG_RAGGED_VERIFY_MODE` defaults to `"static"` (`environ.py:1325`). In that
mode the model has 45 parameters, and `load_weights` **silently drops**
`confidence_head.proj.{weight,bias}` — `if self.confidence_head is None:
continue`, no warning.

With `SGLANG_RAGGED_VERIFY_MODE=cap-accept` or `=compact` the model has 47
parameters, `confidence_head.proj.weight` is `[1, 4352]` (4096 hidden + 256
markov rank, matching `confidence_head_with_markov: true`), and all 62 keys
load. The checkpoint carries trained confidence weights, so leaving the default
in place discards them.

Both modes were run and both loaded clean; the 45-parameter default is not an
error, just a quieter model than the checkpoint was trained as.

## What this does *not* establish

- **No inference ran.** This is a config-parse and weight-load check. Nothing
  here says the draft produces correct tokens, what its accept rate is, or
  whether `--speculative-algorithm DSPARK` starts against the W8A8 target.
- **TP1, not TP8.** The instantiation used one rank. The real server runs
  `tp_size 8`, where `qkv_proj` and `gate_up_proj` shard across cards; the
  shard-aware loaders are the same code path, but that path was not exercised.
- **The target side is untested.** DSpark needs the target to export hidden
  states at layers 20, 28, 32, 36, 40 and 44 and to hand the draft its
  `embed_tokens` and `lm_head`. All six ids exist in the target's 45 layers and
  the hidden size and vocabulary match, but no run has confirmed the target
  actually taps them.
- **`mask_token_id` was checked against 154880 by arithmetic**, taken from the
  draft's own `vocab_size`, not read from the live target config.

## Reproducing

From the staged checkpoint directory:

```bash
python projects/glm/scripts/dspark_speculators_to_sglang.py \
  "$MODEL_STORE/glm-5.3-flash-speculator-dspark" ./staging
```

Then, on the instance, with one healthy card:

```bash
CUDA_VISIBLE_DEVICES=4 MACA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 \
  python verify_config.py ./staging
CUDA_VISIBLE_DEVICES=4 MACA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 \
  SGLANG_RAGGED_VERIFY_MODE=compact python verify_load.py ./staging
```

[verify_config.py](verify_config.py) runs the nine config checks;
[verify_load.py](verify_load.py) instantiates the draft and loads the real
weights. [verify-load-compact.log](verify-load-compact.log) is the
confidence-head-enabled run's output. `CUDA_VISIBLE_DEVICES=""` does not work:
`sglang/srt/utils/common.py:1364` calls `torch.cuda.get_device_name(0)` at
import, so one visible card is the minimum even for a CPU-only check.

Measured on SGLang `0.5.19+512ddff883.maca3.10.1.13`, transformers 5.16.1.
