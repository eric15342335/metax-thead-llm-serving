"""Test SharedRAMHiCache's fixed L3 budgets without SGLang or a GPU."""

import ctypes
import importlib.util
import sys
import tempfile
import types
import unittest
from contextlib import closing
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
    pool_name = vars(storage)["PoolName"]
    for attr in ("KV", "MAMBA", "SWA", "INDEXER", "DRAFT", "DRAFT_INDEXER"):
        setattr(pool_name, attr, attr.lower())
    for package in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        sys.modules[package] = types.ModuleType(package)
    sys.modules[storage_name] = storage


_stub_imports()
import shared_ram_hicache as srh  # noqa: E402  # pylint: disable=wrong-import-position

GIB = 1024**3

# pylint: disable=protected-access


class FixedSizeTests(unittest.TestCase):
    """Check the TP8 budgets passed by dsctl.sh for the GLM profile."""

    def setUp(self) -> None:
        self.config = types.SimpleNamespace(
            model_name="glm",
            dp_rank=0,
            tp_rank=0,
            tp_size=8,
            extra_config={
                "max_memory_gb": 200,
                "extra_shared_memory_gb": 48,
                "rank_local_memory_gb": 27,
                "headroom_gb": 50,
            },
        )

    def test_fixed_sizes(self) -> None:
        """The three pools total 464 GiB before headroom."""
        options = srh._parse_options(self.config)
        self.assertEqual(options.max_memory_bytes, 200 * GIB)
        self.assertEqual(options.extra_shared_bytes, 48 * GIB)
        self.assertEqual(options.rank_local_bytes, 27 * GIB)
        self.assertEqual(options.headroom_bytes, 50 * GIB)
        del self.config.extra_config["headroom_gb"]
        self.assertEqual(srh._parse_options(self.config).headroom_bytes, 0)

    def test_zero_and_negative_sizes(self) -> None:
        """Zero is allowed except for max_memory_gb; negatives are rejected."""
        with mock.patch.dict(
            self.config.extra_config,
            {"extra_shared_memory_gb": 0, "rank_local_memory_gb": 0, "headroom_gb": 0},
        ):
            options = srh._parse_options(self.config)
            self.assertEqual(options.extra_shared_bytes, 0)
            self.assertEqual(options.rank_local_bytes, 0)
            self.assertEqual(options.headroom_bytes, 0)
        with (
            mock.patch.dict(self.config.extra_config, {"max_memory_gb": 0}),
            self.assertRaisesRegex(ValueError, "max_memory_gb"),
        ):
            srh._parse_options(self.config)
        for key in (
            "max_memory_gb",
            "extra_shared_memory_gb",
            "rank_local_memory_gb",
            "headroom_gb",
        ):
            with (
                self.subTest(key=key),
                mock.patch.dict(self.config.extra_config, {key: -1}),
                self.assertRaisesRegex(ValueError, key),
            ):
                srh._parse_options(self.config)

    def test_size_keys_required(self) -> None:
        """Each pool needs an explicit budget."""
        for key in ("max_memory_gb", "extra_shared_memory_gb", "rank_local_memory_gb"):
            with self.subTest(key=key), mock.patch.dict(self.config.extra_config):
                del self.config.extra_config[key]
                with self.assertRaisesRegex(KeyError, key):
                    srh._parse_options(self.config)

    def test_headroom_guard(self) -> None:
        """A need that fits only by eating the headroom is refused."""
        check = srh._check_capacity
        check("pool", 10 * GIB, 60 * GIB, "max_memory_gb", 50 * GIB)
        with self.assertRaisesRegex(RuntimeError, "kept back as headroom"):
            check("pool", 11 * GIB, 60 * GIB, "max_memory_gb", 50 * GIB)

    def test_reserve_host_ram(self) -> None:
        """Count shared RAM once and local RAM per rank, keeping 50 GiB free."""
        with (
            closing(srh.SharedRAMHiCache(self.config)) as cache,
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(
                srh, "_cgroup_free_bytes", return_value=514 * GIB - 1
            ) as free,
            mock.patch.object(srh, "_mem_available_bytes", return_value=800 * GIB),
        ):
            cache._reserve_host_ram("kv", 200 * GIB, 0)
            cache._reserve_host_ram("indexer", 48 * GIB, 0)
            with self.assertRaisesRegex(
                RuntimeError, "464.0 GiB.*50.0 GiB.*lower rank_local_memory_gb"
            ):
                cache._reserve_host_ram("mamba", 0, 27 * GIB)
            free.return_value = 514 * GIB
            cache._reserve_host_ram("mamba", 0, 27 * GIB)

    def test_host_fallback(self) -> None:
        """Without a cgroup limit the same headroom applies to MemAvailable."""
        with (
            closing(srh.SharedRAMHiCache(self.config)) as cache,
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(srh, "_cgroup_free_bytes", return_value=None),
            mock.patch.object(srh, "_mem_available_bytes", return_value=249 * GIB),
            self.assertRaisesRegex(RuntimeError, "lower max_memory_gb"),
        ):
            cache._reserve_host_ram("kv", 200 * GIB, 0)


class ArenaTests(unittest.TestCase):
    """Check reuse of the shared arena files."""

    def test_reopen(self) -> None:
        """Pages survive a reopen at the same size and expire on resize."""
        page = ctypes.create_string_buffer(b"data")
        dest = ctypes.create_string_buffer(4)
        with tempfile.TemporaryDirectory() as path:
            with closing(srh._SharedMmapArena(path, "kv", 16, 4)) as arena:
                self.assertTrue(arena.write_from("key", ctypes.addressof(page), 4))
            with closing(srh._SharedMmapArena(path, "kv", 16, 4)) as arena:
                self.assertTrue(arena.read_into("key", ctypes.addressof(dest), 4))
                self.assertEqual(dest.raw, b"data")
            with closing(srh._SharedMmapArena(path, "kv", 32, 4)) as arena:
                self.assertFalse(arena.contains("key"))


class SplitBudgetTests(unittest.TestCase):
    """Check proportional shared-budget splitting by L2 byte footprint."""

    def _make_config(
        self, max_gb: int = 243, extra_gb: int = 59, shm_dir: str = ""
    ) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            model_name="dsv41",
            dp_rank=0,
            tp_rank=0,
            tp_size=8,
            is_mla_model=True,
            extra_config={
                "max_memory_gb": max_gb,
                "extra_shared_memory_gb": extra_gb,
                "rank_local_memory_gb": 0,
                "headroom_gb": 50,
                "shm_dir": shm_dir,
            },
        )

    def test_split_weighted_by_host_footprint(self) -> None:
        """DSv4.1-like pools give SWA ~15% and full-KV/indexers ~85%."""
        stub = mock.MagicMock()
        pools = {
            "swa": (6_340_608, 564),
            "c1": (131_072, 49_754),
            "c2": (131_072, 49_754),
            "idx1": (70_144, 49_754),
            "idx2": (70_144, 49_754),
        }
        with closing(srh.SharedRAMHiCache(self._make_config())) as cache:
            for name, (page_bytes, host_pages) in pools.items():
                cache._pools[name] = srh._PoolState(
                    name=name,
                    pool=stub,
                    page_size=256,
                    page_bytes=page_bytes,
                    host_pages=host_pages,
                )
            cache._split_shared_budgets()
            total = 302 * GIB
            self.assertEqual(sum(cache._pool_budgets.values()), total)
            swa_share = cache._pool_budgets["swa"] / total
            rest_share = (
                sum(v for k, v in cache._pool_budgets.items() if k != "swa") / total
            )
            self.assertAlmostEqual(swa_share, 0.1515, delta=0.005)
            self.assertAlmostEqual(rest_share, 0.8485, delta=0.005)

    def test_split_fallback_without_host_pages(self) -> None:
        """Missing host_pages (0) falls back to weighting by page_bytes."""
        stub = mock.MagicMock()
        with closing(srh.SharedRAMHiCache(self._make_config(100, 0))) as cache:
            cache._pools["a"] = srh._PoolState("a", stub, 1, 3_000, 0)
            cache._pools["b"] = srh._PoolState("b", stub, 1, 1_000, 0)
            cache._split_shared_budgets()
            total = 100 * GIB
            self.assertEqual(sum(cache._pool_budgets.values()), total)
            self.assertAlmostEqual(cache._pool_budgets["a"] / total, 0.75, delta=0.001)
            self.assertAlmostEqual(cache._pool_budgets["b"] / total, 0.25, delta=0.001)

    def test_infer_host_pages(self) -> None:
        """Infer host pages from page_num, num_pages, size, or kv_buffer."""
        self.assertEqual(
            srh._infer_host_pages(
                types.SimpleNamespace(page_num=564), 256, "page_first"
            ),
            564,
        )
        self.assertEqual(
            srh._infer_host_pages(
                types.SimpleNamespace(num_pages=49_754), 256, "page_first"
            ),
            49_754,
        )
        self.assertEqual(
            srh._infer_host_pages(
                types.SimpleNamespace(size=564 * 256), 256, "page_first"
            ),
            564,
        )
        buf = types.SimpleNamespace(shape=(128, 4, 16))
        self.assertEqual(
            srh._infer_host_pages(
                types.SimpleNamespace(kv_buffer=buf), 256, "page_first_direct"
            ),
            128,
        )
        self.assertEqual(
            srh._infer_host_pages(types.SimpleNamespace(), 256, "page_first"), 0
        )

    def test_on_host_pools_registered_zero_rank_local(self) -> None:
        """Zero rank_local_memory_gb initializes shared arenas with no local pools."""
        stub = mock.MagicMock()
        with (
            tempfile.TemporaryDirectory() as path,
            closing(srh.SharedRAMHiCache(self._make_config(1, 0, path))) as cache,
        ):
            cache._has_logical_kv = True
            cache._options = srh._BackendOptions(
                max_memory_bytes=4096,
                extra_shared_bytes=0,
                rank_local_bytes=0,
                num_workers=1,
                shm_dir=path,
                allow_any_layout=False,
                key_prefix="dsv41:dp0",
            )
            cache._pools["swa"] = srh._PoolState("swa", stub, 1, 64, 1)
            cache._pools["c1"] = srh._PoolState("c1", stub, 1, 64, 3)
            cache.on_host_pools_registered()
            self.assertEqual(set(cache._shared_arenas), {"swa", "c1"})
            self.assertEqual(cache._local_pools, {})
            self.assertGreater(
                cache._shared_arenas["c1"].num_buckets,
                cache._shared_arenas["swa"].num_buckets,
            )


if __name__ == "__main__":
    unittest.main()
