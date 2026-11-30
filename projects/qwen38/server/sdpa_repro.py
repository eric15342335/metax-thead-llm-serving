"""Find which PyTorch SDPA kernel and shape hangs on the PPU.

Each case runs in a child process with a 60 s timeout.
Usage: sdpa_repro.py                          (driver, all cases)
       sdpa_repro.py BACKEND SEQ HEADS DIM    (one case)
"""

from __future__ import annotations

import itertools
import subprocess
import sys
import time


def one_case(backend: str, seq: int, heads: int, dim: int) -> None:
    """Run one BF16 attention call and print its time."""
    # torch exists only in the server runtime, not in the PC check venv.
    # pylint: disable=import-outside-toplevel,import-error
    import torch  # type: ignore[import-not-found,unused-ignore]
    import torch.nn.functional as F  # type: ignore[import-not-found,unused-ignore]
    from torch.nn.attention import (  # type: ignore[import-not-found,unused-ignore]
        SDPBackend,
        sdpa_kernel,
    )

    q, k, v = (
        torch.randn(1, heads, seq, dim, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    choices = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }
    start = time.time()
    if backend == "default":
        out = F.scaled_dot_product_attention(q, k, v)
    else:
        with sdpa_kernel([choices[backend]]):
            out = F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize()
    print(f"ok {time.time() - start:.3f}s sum={out.float().sum().item():.2f}")


def driver() -> None:
    """Run every case in a child and report ok, error or hang."""
    backends = ["default", "flash", "efficient", "math"]
    lengths = [64, 256, 512, 768, 800, 2048, 4096, 16384]
    cases = itertools.chain(
        itertools.product(backends, [784, 1024], [4], [72]),
        itertools.product(["default"], lengths, [4], [72]),
        itertools.product(["default"], [784], [4], [64, 80, 128]),
    )
    for backend, seq, heads, dim in cases:
        command = [sys.executable, "-I", __file__, backend]
        command += [str(seq), str(heads), str(dim)]
        try:
            child = subprocess.run(
                command, capture_output=True, text=True, timeout=60, check=False
            )
            lines = child.stderr.strip().splitlines() or ["no output"]
            result = child.stdout.strip() or "ERR " + lines[-1][:150]
        except subprocess.TimeoutExpired:
            result = "HANG (>60 s)"
        label = f"{backend:9s} seq={seq:5d} heads={heads} dim={dim:3d}"
        print(f"{label}: {result}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        one_case(sys.argv[1], *map(int, sys.argv[2:]))
    else:
        driver()
