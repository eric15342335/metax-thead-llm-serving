#!/usr/bin/env python3
"""Read-only MXFP4 preflight for MetaX C550; it does not fetch model weights."""
import importlib.metadata as metadata
import json
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
    OCP_MXQuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEActivationFormat
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    kMxfp4Static, select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.utils.import_utils import has_quark

parallel = FusedMoEParallelConfig(
    tp_size=1, pcp_size=1, dp_size=1, ep_size=1,
    tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1,
    use_ep=False, all2all_backend="naive", enable_eplb=False,
)


def config(experts=256, top_k=4, hidden=4096, intermediate=2048, backend="auto"):
    return FusedMoEConfig(
        num_experts=experts, experts_per_token=top_k,
        hidden_dim=hidden, intermediate_size=intermediate,
        num_local_experts=experts, num_logical_experts=experts,
        activation=MoEActivation.SILU, device=torch.device("cuda:0"),
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=parallel, in_dtype=torch.bfloat16,
        moe_backend=backend,
    )


def select(backend):
    try:
        backend_id, cls = select_deepseek_v4_mxfp4_moe_backend(config(backend=backend))
        return {"backend": backend, "ok": True, "selected": backend_id.value,
                "class": getattr(cls, "__name__", None)}
    except Exception as exc:
        return {"backend": backend, "ok": False,
                "error_type": type(exc).__name__, "error": str(exc)}


def main():
    devices = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        devices.append({"index": i, "name": p.name,
                        "gib": round(p.total_memory / 1024**3, 2),
                        "capability": [p.major, p.minor]})
    from vllm.platforms import current_platform
    result = {
        "torch": torch.__version__,
        "vllm": metadata.version("vllm"),
        "vllm_metax": metadata.version("vllm-metax"),
        "mcoplib": metadata.version("mcoplib"),
        "transformers": metadata.version("transformers"),
        "devices": devices,
        "platform": getattr(current_platform, "device_name", None),
        "supports_fp8": bool(current_platform.supports_fp8()),
        "quark_available": has_quark(),
        "auto": select("auto"),
        "explicit": [select(n) for n in
                     ("marlin", "triton_unfused", "humming", "emulation")],
        "weights_loaded": False,
        "weights_downloaded": False,
    }
    small = config(experts=8, top_k=2, hidden=128, intermediate=128,
                   backend="emulation")
    try:
        from unittest.mock import patch
        with patch(
            "vllm.model_executor.layers.fused_moe.experts."
            "ocp_mx_emulation_moe.has_quark", return_value=True
        ):
            supported = OCP_MXQuantizationEmulationTritonExperts.is_supported_config(
                OCP_MXQuantizationEmulationTritonExperts, small, kMxfp4Static,
                None, FusedMoEActivationFormat.Standard,
            )
        result["emulation_guard_bypass_diagnostic"] = {
            "predicate_forced_only_in_this_process": True,
            "result": [bool(supported[0]), supported[1]],
            "kernel_executed": False,
        }
    except Exception as exc:
        result["emulation_guard_bypass_diagnostic"] = {
            "error": f"{type(exc).__name__}: {exc}", "kernel_executed": False,
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

