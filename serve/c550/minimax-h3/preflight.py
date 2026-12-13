"""Check H3 platform selection and the missing operators on four MetaX ranks."""

import datetime
import importlib
import json
import math
import os


def check_operators() -> None:
    """Compare BF16 SDPA and FP32 Conv3D with small FP32 references."""
    torch = importlib.import_module("torch")
    query, key, value = (
        torch.randn(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    mask = torch.ones(16, 16, device="cuda", dtype=torch.bool).tril()
    for attention_mask in (None, mask):
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask
        )
        scores = query.float() @ key.float().transpose(-2, -1) / math.sqrt(128)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask, float("-inf"))
        reference = scores.softmax(-1) @ value.float()
        torch.testing.assert_close(output.float(), reference, atol=0.04, rtol=0.04)
    inputs = torch.randn(1, 2, 4, 4, 4, dtype=torch.float32)
    weights = torch.randn(2, 2, 3, 3, 3, dtype=torch.float32)
    expected = torch.nn.functional.conv3d(inputs, weights)
    actual = torch.nn.functional.conv3d(inputs.cuda(), weights.cuda()).cpu()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def main() -> None:
    """Run under torchrun; fail on any platform or numerical mismatch."""
    torch = importlib.import_module("torch")
    dist = importlib.import_module("torch.distributed")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(1101)
    if rank == 0:
        platforms = importlib.import_module("vllm_omni.platforms")
        platform = platforms.current_omni_platform
        qualified_name = f"{type(platform).__module__}.{type(platform).__name__}"
        if qualified_name != "vllm_omni_metax.platform.MetaxOmniPlatform":
            raise RuntimeError(f"Unexpected Omni platform: {qualified_name}")
        print(json.dumps({"platform": qualified_name}), flush=True)
    check_operators()
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=180))
    try:
        tensor = torch.tensor([rank + 1.0], device="cuda")
        dist.all_reduce(tensor)
        expected = dist.get_world_size() * (dist.get_world_size() + 1) / 2
        if tensor.item() != expected:
            raise RuntimeError(f"All-reduce rank {rank}: {tensor.item()} != {expected}")
        torch.cuda.synchronize()
        print(json.dumps({"rank": rank, "operators": "PASS", "all_reduce": expected}))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
