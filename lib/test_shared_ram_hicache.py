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
    vars(storage)["PoolName"].KV = "kv"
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


if __name__ == "__main__":
    unittest.main()
