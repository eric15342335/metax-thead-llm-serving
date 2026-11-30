"""Bounded CPU, RAM and PPU exercise; no persistent runtime changes."""

import importlib
import json
import time


def main() -> None:
    """Exercise allocated resources and verify computed results."""
    torch = importlib.import_module("torch")
    torch.set_num_threads(8)
    ram = torch.zeros(1024**3, dtype=torch.int32)
    left = torch.full((2048, 2048), 0.5)
    right = torch.full_like(left, 0.5)
    result = torch.empty_like(left)
    start = time.monotonic()
    iterations = 0
    while time.monotonic() - start < 20:
        torch.mm(left, right, out=result)
        ram.add_(1)
        iterations += 1
    assert bool(torch.all(result == 512)), "CPU matrix result mismatch"
    assert int(ram.sum()) == iterations * 1024**3, "RAM result mismatch"
    print(
        json.dumps({"cpu_ram_pass": True, "ram_GiB": 4, "iterations": iterations}),
        flush=True,
    )
    device_left = torch.full((8192, 8192), 0.5, device="cuda", dtype=torch.float16)
    device_right = torch.full_like(device_left, 0.5)
    device_result = torch.empty_like(device_left)
    torch.cuda.synchronize()
    start = time.monotonic()
    iterations = 0
    while time.monotonic() - start < 20:
        torch.mm(device_left, device_right, out=device_result)
        torch.cuda.synchronize()
        iterations += 1
    assert bool(torch.all(device_result == 2048)), "PPU matrix result mismatch"
    print(json.dumps({"ppu_pass": True, "iterations": iterations}), flush=True)


if __name__ == "__main__":
    main()
