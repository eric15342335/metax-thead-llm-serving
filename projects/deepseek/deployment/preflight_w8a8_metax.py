"""Bounded vendor W8A8 test. No installs, downloads, or cleanup."""
import json
import traceback
from pathlib import Path

import torch
from vllm.plugins import load_general_plugins

# A standalone harness must perform the same plugin registration as a worker.
load_general_plugins()

from vllm.v1.worker.workspace import init_workspace_manager
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
)
from vllm_metax.model_executor.layers.fused_moe.oracle.int8 import (
    select_int8_moe_backend, make_int8_moe_quant_config, make_int8_moe_kernel,
)

RESULT = Path('/root/w8a8-preflight/vendor-result.json')
r = {'weights_downloaded': False, 'stage': 'config', 'ok': False}


def config(experts, hidden, intermediate):
    parallel = FusedMoEParallelConfig(
        tp_size=1, pcp_size=1, dp_size=1, ep_size=1, tp_rank=0,
        pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1, use_ep=False,
        all2all_backend='naive', enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=experts, experts_per_token=6, hidden_dim=hidden,
        intermediate_size=intermediate, num_local_experts=experts,
        num_logical_experts=experts, activation=MoEActivation.SILU,
        device=torch.device('cuda:0'), routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=parallel, in_dtype=torch.bfloat16, moe_backend='auto',
    )


def reference(x, w1, w2, s1, s2, ids, routing):
    # Float32 reference with the same quantized weights; activation rounding
    # differs from W8A8, so compare relative RMS with a declared 5% tolerance.
    x, w1, w2 = x.float().cpu(), w1.float().cpu(), w2.float().cpu()
    s1, s2, ids, routing = s1.cpu(), s2.cpu(), ids.cpu(), routing.cpu()
    out = torch.zeros_like(x)
    for m in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[m, j])
            h = (w1[e] * s1[e]) @ x[m]
            gate, up = h.chunk(2)
            h = torch.nn.functional.silu(gate) * up
            out[m] += routing[m, j] * ((w2[e] * s2[e]) @ h)
    return out


try:
    torch.manual_seed(731)
    init_workspace_manager(torch.device('cuda:0'))
    with set_current_vllm_config(VllmConfig()):
        r['stage'] = 'model_shape_selector'
        backend, cls = select_int8_moe_backend(config(256, 4096, 2048))
        r['selector'] = {'backend': backend.value, 'class': cls.__module__ + '.' + cls.__name__,
                         'experts': 256, 'top_k': 6, 'hidden': 4096, 'intermediate': 2048,
                         'tp': 1, 'kernel_executed_at_model_shape': False}
        print('MODEL_SELECTOR_PASS', r['selector'], flush=True)
        r['stage'] = 'small_kernel_construct'
        E, H, I, M = 8, 128, 128, 4
        c = config(E, H, I)
        backend, cls = select_int8_moe_backend(c)
        x = torch.randn(M, H, device='cuda', dtype=torch.bfloat16) * 0.5
        w1 = torch.randint(-16, 17, (E, 2*I, H), device='cuda', dtype=torch.int8)
        w2 = torch.randint(-16, 17, (E, H, I), device='cuda', dtype=torch.int8)
        s1 = torch.full((E, 2*I, 1), 1/(16*H**0.5), device='cuda')
        s2 = torch.full((E, H, 1), 1/(16*I**0.5), device='cuda')
        routing, ids = torch.softmax(torch.randn(M, E, device='cuda'), dim=-1).topk(6)
        routing = (routing / routing.sum(-1, keepdim=True)).contiguous()
        ids = ids.to(torch.int32).contiguous()
        q = make_int8_moe_quant_config(w1_scale=s1, w2_scale=s2, per_act_token_quant=True)
        kernel = make_int8_moe_kernel(backend, q, c, cls)
        r['stage'] = 'small_gpu_execution'
        y = kernel.apply(x, w1, w2, routing, ids, MoEActivation.SILU, E, None, False)
        torch.cuda.synchronize()
        r['kernel_executed'] = True
        r['stage'] = 'numerical_validation'
        ref = reference(x, w1, w2, s1, s2, ids, routing)
        actual = y.float().cpu()
        rel = ((actual-ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12)).item()
        r['small'] = {'experts': E, 'hidden': H, 'intermediate': I, 'tokens': M, 'top_k': 6,
                      'relative_rms_error': rel, 'relative_rms_limit': 0.05,
                      'max_abs_error': (actual-ref).abs().max().item(),
                      'finite': bool(torch.isfinite(actual).all()), 'output_shape': list(y.shape)}
        assert r['small']['finite'] and list(y.shape) == [M, H]
        assert rel < 0.05, r['small']
        r.update(ok=True, stage='complete')
except Exception as exc:
    r.update(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    RESULT.write_text(json.dumps(r, indent=2))
    print('VENDOR_W8A8_RESULT', json.dumps(r), flush=True)
