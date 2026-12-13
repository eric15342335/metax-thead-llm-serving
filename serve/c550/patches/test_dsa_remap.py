"""Check the index remap that sglang-dcp-norope-kv.diff uses for sparse extend.

The patch stops sparse extend from gathering the prefix a second time. Instead
it reuses the buffer forward_absorb_prepare already all-gathers, which lays the
batch out as every request's prefix first and then every request's extend, and
remaps the RAGGED top-k indices onto that order. RAGGED numbers tokens
request by request, prefix and extend interleaved, so the remap has to move
every index. This asserts it does, against a brute-force layout, on random
batches including empty prefixes.

Needs torch, so run it on the server:
    /opt/conda/bin/python test_dsa_remap.py
"""

from __future__ import annotations

import random

import torch


def remap(topk: torch.Tensor, prefix: list[int], extend: list[int]) -> torch.Tensor:
    """Move RAGGED token indices onto the all-gathered prefix-then-extend buffer."""
    prefix_lens = torch.tensor(prefix)
    extend_lens = torch.tensor(extend)
    zero = prefix_lens.new_zeros(1)
    seq_cu = torch.cat((zero, torch.cumsum(prefix_lens + extend_lens, 0)))
    prefix_cu = torch.cat((zero, torch.cumsum(prefix_lens, 0)))
    extend_cu = torch.cat((zero, torch.cumsum(extend_lens, 0)))
    valid = topk >= 0
    idx = torch.where(valid, topk, 0).to(torch.int64)
    req = torch.searchsorted(seq_cu[1:], idx, right=True)
    req = req.clamp_(max=prefix_lens.numel() - 1)
    local = idx - seq_cu[req]
    in_prefix = prefix_lens[req]
    out = torch.where(
        local < in_prefix,
        prefix_cu[req] + local,
        int(prefix_lens.sum()) + extend_cu[req] + local - in_prefix,
    )
    return torch.where(valid, out, -1).to(topk.dtype)


def layouts(prefix: list[int], extend: list[int]) -> tuple[list[tuple], list[tuple]]:
    """The RAGGED order and the all-gathered order, as token labels."""
    ragged: list[tuple] = []
    gathered: list[tuple] = []
    for request, (in_prefix, in_extend) in enumerate(zip(prefix, extend)):
        ragged += [("p", request, token) for token in range(in_prefix)]
        ragged += [("e", request, token) for token in range(in_extend)]
    for request, in_prefix in enumerate(prefix):
        gathered += [("p", request, token) for token in range(in_prefix)]
    for request, in_extend in enumerate(extend):
        gathered += [("e", request, token) for token in range(in_extend)]
    return ragged, gathered


def main() -> None:
    """Compare the remap against the brute-force layout on random batches."""
    for _ in range(200):
        size = random.randint(1, 5)
        # Half the requests get an empty prefix, the case that off-by-ones survive.
        prefix = [random.choice([0, random.randint(0, 50)]) for _ in range(size)]
        extend = [random.randint(1, 20) for _ in range(size)]
        ragged, gathered = layouts(prefix, extend)
        position = {label: index for index, label in enumerate(gathered)}
        topk = torch.tensor(
            [
                [
                    random.choice([-1, random.randrange(len(ragged))])
                    for _ in range(7)
                ]
                for _ in range(4)
            ],
            dtype=torch.int32,
        )
        want = torch.tensor(
            [
                [-1 if value < 0 else position[ragged[value]] for value in row]
                for row in topk.tolist()
            ],
            dtype=torch.int32,
        )
        got = remap(topk, prefix, extend)
        assert torch.equal(got, want), (prefix, extend, topk, got, want)
    print("remap ok: 200 random batches")


if __name__ == "__main__":
    main()
