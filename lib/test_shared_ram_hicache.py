"""Test SharedRAMHiCache's runtime L3 sizing without SGLang or a GPU."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock


def _stub_imports() -> None:
    """Give the plugin the names it imports when torch or SGLang are absent."""
    if importlib.util.find_spec("torch") is None:
        sys.modules["torch"] = types.ModuleType("torch")
    if importlib.util.find_spec("sglang") is not None:
        return
    storage_name = "sglang.srt.mem_cache.hicache_storage"
    storage = types.ModuleType(storage_name)
    for name in (
        "HiCacheStorage",
        "HiCacheStorageConfig",
        "HiCacheStorageExtraInfo",
        "PoolHitPolicy",
        "PoolName",
        "PoolTransfer",
        "PoolTransferResult",
    ):
        setattr(storage, name, type(name, (), {}))
    for package in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        sys.modules[package] = types.ModuleType(package)
    sys.modules[storage_name] = storage


_stub_imports()
import shared_ram_hicache as srh  # noqa: E402  # pylint: disable=wrong-import-position

GIB = 1024**3
AUTO = srh._AutoSizing(  # pylint: disable=protected-access
    headroom_gb=50, growth_gb=20, step_gb=16, min_gb=64, run_id="run-b"
)


def _coordinate(shm_dir: str, free_gib: float) -> dict[str, Any]:
    """Size L3 for TP8 as one rank would, with ``free_gib`` cgroup free RAM."""
    with mock.patch.object(srh, "_cgroup_free_bytes", return_value=int(free_gib * GIB)):
        sizes, _ = srh._coordinate_l3_sizes(  # pylint: disable=protected-access
            shm_dir, AUTO, 8
        )
    return sizes


def _write_previous(shm_dir: str, total_gb: int) -> None:
    """Leave the sizes file of an earlier run in ``shm_dir``."""
    previous = {"run_id": "run-a", "total_gb": total_gb}
    Path(shm_dir).mkdir(parents=True, exist_ok=True)
    Path(shm_dir, "l3-sizes.json").write_text(json.dumps(previous), encoding="utf-8")


class MathTests(unittest.TestCase):
    """Check the split and bound arithmetic."""

    def test_split_matches_dsctl(self) -> None:
        """551 GiB on TP8 gives the earlier fixed 230, 57 and 33."""
        split = srh._split_l3_gib(551, 8)  # pylint: disable=protected-access
        self.assertEqual(split, (230, 57, 33))

    def test_bound_rounds_down_to_step(self) -> None:
        """300 GiB free less 70 GiB is 230, which rounds down to 224."""
        bound = srh._l3_bound_gib(300 * GIB + 5, AUTO)  # pylint: disable=protected-access
        self.assertEqual(bound, 224)

    def test_headroom_guard(self) -> None:
        """A need that fits only by eating the headroom is refused."""
        check = srh._check_capacity  # pylint: disable=protected-access
        check("pool", 10 * GIB, 60 * GIB, "max_memory_gb", 50 * GIB)
        with self.assertRaisesRegex(RuntimeError, "kept back as headroom"):
            check("pool", 11 * GIB, 60 * GIB, "max_memory_gb", 50 * GIB)


class CoordinationTests(unittest.TestCase):
    """Check that ranks agree and that restarts reuse or shrink L3."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.shm_dir = str(Path(self._tmp.name, "shm"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ranks_share_sizes(self) -> None:
        """A second rank reads the first rank's sizes even if free RAM moved."""
        first = _coordinate(self.shm_dir, 700)
        second = _coordinate(self.shm_dir, 400)
        self.assertEqual(first, second)
        self.assertEqual(first["total_gb"], 624)
        self.assertFalse(first["reused"])

    def test_new_run_reuses_fitting_total(self) -> None:
        """A new run keeps the earlier total when it still fits."""
        _write_previous(self.shm_dir, 400)
        sizes = _coordinate(self.shm_dir, 700)
        self.assertEqual(sizes["total_gb"], 400)
        self.assertTrue(sizes["reused"])
        self.assertEqual(sizes["reused_from"], "run-a")

    def test_new_run_shrinks_when_total_no_longer_fits(self) -> None:
        """A new run shrinks L3 to the bound when the earlier total is too big."""
        _write_previous(self.shm_dir, 800)
        sizes = _coordinate(self.shm_dir, 700)
        self.assertEqual(sizes["total_gb"], 624)
        self.assertFalse(sizes["reused"])
        kv_gb, extra_gb, rank_gb = (
            sizes["max_memory_gb"],
            sizes["extra_shared_memory_gb"],
            sizes["rank_local_memory_gb"],
        )
        self.assertEqual(kv_gb + extra_gb + 8 * rank_gb, 624)

    def test_below_min_raises(self) -> None:
        """Too little free RAM for min_gb fails startup."""
        with self.assertRaisesRegex(RuntimeError, "below min_gb"):
            _coordinate(self.shm_dir, 120)

    def test_no_cgroup_limit_raises(self) -> None:
        """Without a cgroup limit the operator must pass fixed sizes."""
        with (
            mock.patch.object(srh, "_cgroup_free_bytes", return_value=None),
            self.assertRaisesRegex(RuntimeError, "L3_GIB"),
        ):
            srh._coordinate_l3_sizes(  # pylint: disable=protected-access
                self.shm_dir, AUTO, 8
            )


if __name__ == "__main__":
    unittest.main()
