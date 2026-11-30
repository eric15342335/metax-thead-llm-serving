"""Small 8-device all-reduce correctness check, not a bandwidth benchmark."""
import datetime
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.set_num_threads(2)
torch.cuda.set_device(rank)
result = {"rank": rank, "backend": "nccl", "tensor_bytes": 1048576}
try:
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
    tensor = torch.full((262144,), float(rank + 1), device=torch.device("cuda", rank))
    dist.all_reduce(tensor)
    torch.cuda.synchronize(rank)
    expected = float(dist.get_world_size() * (dist.get_world_size() + 1) // 2)
    assert bool((tensor == expected).all()), "all-reduce numerical check failed"
    result.update(world_size=dist.get_world_size(), expected=expected, value=float(tensor[0]), passed=True)
    dist.barrier()
except Exception as exc:
    result.update(passed=False, error=repr(exc))
Path(f"collective-rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
