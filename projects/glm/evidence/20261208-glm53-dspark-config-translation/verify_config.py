import json, sys, traceback
STAGING = sys.argv[1]
TARGET_VOCAB = 154880

def step(label, fn):
    try:
        out = fn()
        print("PASS  %-34s %s" % (label, out))
        return out
    except Exception as exc:
        print("FAIL  %-34s %s: %s" % (label, type(exc).__name__, exc))
        traceback.print_exc()
        return None

from transformers import AutoConfig
hf = step("AutoConfig.from_pretrained", lambda: AutoConfig.from_pretrained(STAGING))
if hf is not None:
    print("      type=%s model_type=%s arch=%s" % (type(hf).__name__, hf.model_type, hf.architectures))
    for f in ("hidden_size","vocab_size","num_hidden_layers","markov_rank",
              "markov_head_type","mask_token_id","block_size","target_layer_ids",
              "enable_confidence_head","confidence_head_with_markov","sample_from_anchor"):
        print("      %-28s %r" % (f, getattr(hf, f, "<MISSING>")))

from sglang.srt.utils.hf_transformers_utils import get_config
sgl = step("sglang get_config", lambda: type(get_config(STAGING, trust_remote_code=False)).__name__)
cfg = get_config(STAGING, trust_remote_code=False)

from sglang.srt.configs.model_config import is_dspark_draft
step("is_dspark_draft", lambda: is_dspark_draft(cfg))

from sglang.srt.speculative.dspark_components.dspark_config import (
    parse_dspark_draft_config, resolve_runtime_config, checkpoint_bundles_dspark_draft,
    get_dspark_sample_from_anchor,
)
step("checkpoint_bundles_dspark_draft", lambda: checkpoint_bundles_dspark_draft(cfg))
step("parse_dspark_draft_config", lambda: parse_dspark_draft_config(draft_hf_config=cfg))
step("get_dspark_sample_from_anchor", lambda: get_dspark_sample_from_anchor(cfg))
step("resolve_runtime_config(gamma=cfg)",
     lambda: resolve_runtime_config(draft_hf_config=cfg, speculative_num_draft_tokens=None,
                                    target_vocab_size=TARGET_VOCAB))
step("resolve_runtime_config(ndt=9)",
     lambda: resolve_runtime_config(draft_hf_config=cfg, speculative_num_draft_tokens=9,
                                    target_vocab_size=TARGET_VOCAB))

from sglang.srt.models.registry import ModelRegistry
step("ModelRegistry resolve arch", lambda: ModelRegistry.resolve_model_cls(["DSparkDraftModel"]))

from sglang.srt.configs.model_config import ModelConfig
mc = step("ModelConfig.from_server_args-ish",
          lambda: ModelConfig(model_path=STAGING, trust_remote_code=False))
if mc is not None:
    print("      num_attention_heads=%s head_dim=%s hidden=%s vocab=%s layers=%s dtype=%s" % (
        mc.num_attention_heads, getattr(mc, "head_dim", None), mc.hidden_size,
        mc.vocab_size, mc.num_hidden_layers, mc.dtype))
