"""Check the slot arithmetic that sglang-dcp-norope-kv.diff relies on.

Under decode context parallelism SGLang's allocator hands out virtual slots in
[0, (size + page_size) * dcp_size). A rank owns the slots where
loc % dcp_size == rank, and stores each one at row loc // dcp_size of its own
buffer. The patched writer applies both rules; the unpatched one applies
neither, which is why a long prompt writes past the end of a per-rank buffer.

Run it anywhere:
    python test_dcp_remap.py
"""

from __future__ import annotations

# (per-rank rows, page size, ranks): the measured GLM-5.3-Flash case first.
CASES = ((255040, 64, 8), (1024, 64, 8), (1024, 1, 4), (4096, 512, 2))


def index_k_rows(size: int, page: int, dcp: int) -> int:
    """The side-buffer size the patch uses: the top of the virtual range."""
    return (size + page) * dcp - page


def main() -> None:
    """Assert the owner rule covers every slot and never leaves its buffer."""
    for size, page, dcp in CASES:
        top = (size + page) * dcp
        rows = index_k_rows(size, page, dcp)
        # The side buffer is indexed by raw virtual slot, so it must reach the top.
        assert rows >= top - page, (size, page, dcp, rows, top)
        owners = [0] * dcp
        for loc in range(top):
            rank = loc % dcp
            owners[rank] += 1
            # Each rank keeps size + page rows: size slots plus the reserved page.
            assert loc // dcp < size + page, (loc, rank, size, page, dcp)
        # Every slot has exactly one owner, and the ranks share the range evenly.
        assert sum(owners) == top, owners
        assert max(owners) - min(owners) == 0, owners
        print(f"ok size={size} page={page} dcp={dcp} index_k_rows={rows}")
    # The unpatched writer stores token n at row n, so the first slot past a
    # per-rank buffer is the prompt length where the original hang appeared.
    size, page, dcp = CASES[0]
    print(f"unpatched overflow starts at virtual slot {size} of {(size + page) * dcp}")


if __name__ == "__main__":
    main()
