import json, os, struct, sys, traceback
import torch

STAGING = sys.argv[1]
CKPT = os.path.join(STAGING, "model.safetensors")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29703")

from sglang.srt.server_args import ServerArgs
from sglang.srt import runtime_context as rc

sa = ServerArgs(model_path=STAGING, tp_size=1, trust_remote_code=False,
                dtype="bfloat16", attention_backend="triton")
rc.publish(sa, role="test")
print("published runtime context; tp_size =", rc.get_parallel().tp_size)

from sglang.srt.distributed import (
    init_distributed_environment, initialize_model_parallel,
)
from sglang.srt.utils.hf_transformers_utils import get_config

init_distributed_environment(world_size=1, rank=0, local_rank=0,
    distributed_init_method="tcp://127.0.0.1:29703", backend="nccl")
initialize_model_parallel(tensor_model_parallel_size=1)
torch.cuda.set_device(0)

cfg = get_config(STAGING, trust_remote_code=False)
from sglang.srt.models.dspark import DSparkDraftModel

torch.set_default_dtype(torch.bfloat16)
model = DSparkDraftModel(config=cfg, quant_config=None, prefix="").to("cuda")
print("INSTANTIATED ok; num_context_features=%s gamma=%s num_stages=%s block_size=%s"
      % (model.num_context_features, model.gamma, model.num_stages, model.block_size))
print("markov_head=%s confidence_head=%s"
      % (type(model.markov_head).__name__, type(model.confidence_head).__name__))

params = dict(model.named_parameters())
print("\n=== model named_parameters (%d) ===" % len(params))
for k in sorted(params):
    print("  %-52s %s" % (k, tuple(params[k].shape)))

with open(CKPT, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
hdr.pop("__metadata__", None)
ckpt_keys = sorted(hdr)

STACK = [("qkv_proj", "q_proj", "q"), ("qkv_proj", "k_proj", "k"),
         ("qkv_proj", "v_proj", "v"), ("gate_up_proj", "gate_proj", 0),
         ("gate_up_proj", "up_proj", 1)]
SKIP = ("lm_head.", "rotary_emb.")

print("\n=== checkpoint key routing ===")
shared, unmatched, covered = [], [], set()
for k in ckpt_keys:
    norm = k.removeprefix("model.")
    if any(norm.startswith(p) for p in SKIP) or norm.startswith("embed_tokens."):
        shared.append(k); continue
    hit = False
    for pn, wn, sid in STACK:
        if f".{wn}." in k:
            c = k.replace(wn, pn)
            if c in params:
                covered.add(c); hit = True
            break
    if not hit:
        if k in params:
            covered.add(k); hit = True
    if not hit:
        unmatched.append(k)
print("  mapped   : %d" % (len(ckpt_keys) - len(shared) - len(unmatched)))
print("  skipped  : %d  %s" % (len(shared), shared))
print("  unmatched: %d  %s" % (len(unmatched), unmatched))
missing = sorted(set(params) - covered)
print("  model params with no checkpoint weight: %d  %s" % (len(missing), missing))

print("\n=== real load_weights dry run ===")
from safetensors.torch import load_file
try:
    model.load_weights(list(load_file(CKPT, device="cpu").items()))
    print("LOAD PASS: load_weights returned without error")
except Exception as exc:
    print("LOAD FAIL: %s: %s" % (type(exc).__name__, exc))
    traceback.print_exc()
