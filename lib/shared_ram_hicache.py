"""Shared + pageable CPU RAM HiCache L3 storage backend for SGLang 0.5.21+.

Supports both SGLang's ``v1`` single-pool contract (``batch_exists``,
``batch_get_v1``, ``batch_set_v1``) and ``v2`` multi-pool hybrid contract
(``register_mem_host_pool_v2``, ``batch_exists_v2``, ``batch_get_v2``,
``batch_set_v2``).

Shared pools (KV and shared auxiliary pools such as DSA indexer or MLA Mamba)
use sparse ``mmap`` arenas under ``shm_dir`` (e.g. ``/dev/shm/hicache-l3-shm``)
with 4-way set-associative lock-free seqlock headers and GIL-free parallel
``libc.memcpy`` over a ``ThreadPoolExecutor``, allowing TP0 to write once and
TP0..TPN-1 to read concurrently with zero per-page file syscalls.
"""

# pylint: disable=too-many-lines

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import logging
import mmap
import os
import struct
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias, TypeVar, cast, runtime_checkable

import torch
from sglang.srt.mem_cache.hicache_storage import (  # type: ignore[import-not-found]  # pylint: disable=import-error
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)

if sys.platform != "win32":
    import fcntl  # pylint: disable=import-error
else:  # pragma: no cover - Windows type-checking stub
    fcntl = cast(Any, None)  # pylint: disable=invalid-name

logger = logging.getLogger(__name__)

MemcpyFn: TypeAlias = Callable[[int, int, int], int | None]
_TaskT = TypeVar("_TaskT")
_GIB_BYTES: int = 1024**3
_SUPPORTED_LAYOUTS: frozenset[str] = frozenset({"page_first", "page_first_direct"})
_BUCKET_WAYS: int = 4
_META_MAGIC: int = 0x5352484D  # "SRHM"
_HEADER_STRUCT = struct.Struct("<QQQQ")  # magic, num_buckets, page_bytes, reserved
_SLOT_STRUCT = struct.Struct("<QQQQ")  # gen, hi, lo, size (32 bytes)


@runtime_checkable
class _HostMemPoolProtocol(Protocol):  # pylint: disable=too-few-public-methods
    """Structural protocol for SGLang ``HostKVCache`` pools."""

    page_size: int

    def get_page_buffer_meta(
        self,
        host_indices: torch.Tensor,
    ) -> tuple[Any, Any] | None:
        """Return ``(ptrs, sizes)`` for the given host token indices."""

    def get_data_page(self, page_offset: int, flat: bool = True) -> torch.Tensor:
        """Return a flat tensor view of the host page at ``page_offset``."""

    def set_from_flat_data_page(
        self, page_offset: int, data_page: torch.Tensor
    ) -> None:
        """Copy ``data_page`` into the host page at ``page_offset``."""

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        """Return a dummy flat tensor matching one host page."""


@dataclass(frozen=True, slots=True)
class _AutoSizing:
    """``l3_auto`` settings: size L3 from cgroup free RAM at the first pool."""

    headroom_gb: int
    growth_gb: int
    step_gb: int
    min_gb: int
    run_id: str


@dataclass(frozen=True, slots=True)
class _BackendOptions:  # pylint: disable=too-many-instance-attributes
    """Validated runtime configuration parsed from ``extra_config``."""

    max_memory_bytes: int
    extra_shared_bytes: int
    rank_local_bytes: int
    num_workers: int
    shm_dir: str
    allow_any_layout: bool
    key_prefix: str
    headroom_bytes: int = 0
    # Set until the first pool sizes L3; the sizes above are 0 until then.
    auto: _AutoSizing | None = None


@dataclass(slots=True)
class _LocalEntry:
    """Cached page buffer and refcount for rank-local pageable RAM."""

    buf: torch.Tensor
    buf_ptr: int
    total_bytes: int
    refcount: int = 0


@dataclass(slots=True)
class _PoolState:
    """Registered host pool metadata."""

    name: str
    pool: _HostMemPoolProtocol
    page_size: int
    page_bytes: int


def _load_memcpy() -> MemcpyFn:
    """Return a GIL-releasing ``memcpy(dst, src, n)`` callable."""
    if sys.platform == "win32":
        return ctypes.memmove
    libc = ctypes.CDLL("libc.so.6", use_errno=False)
    memcpy = libc.memcpy
    memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    memcpy.restype = ctypes.c_void_p
    return cast(MemcpyFn, memcpy)


_MEMCPY: MemcpyFn = _load_memcpy()


def _key_digest(key: str) -> tuple[int, int]:
    """Return a 128-bit ``(hi, lo)`` BLAKE2b digest for ``key``."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    hi, lo = struct.unpack("<QQ", digest)
    return int(hi), int(lo)


def _as_int_list(values: Any) -> list[int]:
    """Convert a tensor, sequence, or scalar into a list of Python ints."""
    if hasattr(values, "tolist"):
        raw = values.tolist()
    elif isinstance(values, Iterable) and not isinstance(values, (str, bytes)):
        raw = list(values)
    else:
        raw = [values]
    if not isinstance(raw, list):
        return [int(raw)]
    return [int(item) for item in raw]


def _validate_segments(segments: Sequence[tuple[int, int]], max_bytes: int) -> int:
    """Return total byte size if ``segments`` are non-empty and within ``max_bytes``,
    else 0."""
    total = sum(sz for _, sz in segments)
    if total <= 0 or total > max_bytes or any(sz <= 0 for _, sz in segments):
        return 0
    return total


def _copy_segments(
    base_ptr: int,
    segments: Sequence[tuple[int, int]],
    *,
    to_base: bool,
) -> None:
    """Copy ``segments`` to or from contiguous memory at ``base_ptr``."""
    offset = 0
    for seg_ptr, sz in segments:
        if to_base:
            _MEMCPY(base_ptr + offset, seg_ptr, sz)
        else:
            _MEMCPY(seg_ptr, base_ptr + offset, sz)
        offset += sz


def _resolve_pool_meta(
    pool: _HostMemPoolProtocol,
    host_indices: torch.Tensor,
    expected_pages: int,
) -> list[list[tuple[int, int]]] | None:
    """Resolve per-page ``[(ptr, size), ...]`` segments for ``host_indices``."""
    if expected_pages <= 0:
        return None
    meta = pool.get_page_buffer_meta(host_indices)
    if meta is None:
        return None
    ptrs = _as_int_list(meta[0])
    sizes = _as_int_list(meta[1])
    if (
        len(ptrs) != len(sizes)
        or len(ptrs) < expected_pages
        or len(ptrs) % expected_pages != 0
    ):
        return None
    segs_per_page = len(ptrs) // expected_pages
    return [
        [
            (
                ptrs[page_idx * segs_per_page + seg_idx],
                sizes[page_idx * segs_per_page + seg_idx],
            )
            for seg_idx in range(segs_per_page)
        ]
        for page_idx in range(expected_pages)
    ]


def _parse_positive_gib(raw: Any, default_gib: float) -> int:
    """Parse a positive GiB configuration value into bytes."""
    val = float(default_gib if raw is None else raw)
    return max(0, int(val * _GIB_BYTES))


def _parse_options(storage_config: HiCacheStorageConfig) -> _BackendOptions:
    """Parse and validate ``SharedRAMHiCache`` options from ``extra_config``."""
    extra = storage_config.extra_config or {}
    if not isinstance(extra, Mapping):
        raise TypeError("extra_config must be a mapping.")
    auto = _parse_auto(extra.get("l3_auto"))
    # With l3_auto the size keys are absent and the first pool sets the sizes.
    fixed = 0.0 if auto else 1.0
    max_memory_bytes = _parse_positive_gib(extra.get("max_memory_gb"), 300.0 * fixed)
    extra_shared_bytes = _parse_positive_gib(
        extra.get("extra_shared_memory_gb"), 60.0 * fixed
    )
    rank_local_bytes = _parse_positive_gib(
        extra.get("rank_local_memory_gb"), 10.0 * fixed
    )
    headroom_gb = auto.headroom_gb if auto else extra.get("headroom_gb")
    num_workers = max(1, int(extra.get("num_workers", 8)))
    shm_dir = str(extra.get("shm_dir", "/dev/shm/hicache-l3-shm"))
    allow_any_layout = bool(extra.get("allow_any_layout", False))
    model_tag = storage_config.model_name or "default"
    key_prefix = str(extra.get("key_prefix", f"{model_tag}:dp{storage_config.dp_rank}"))
    return _BackendOptions(
        max_memory_bytes=max_memory_bytes,
        extra_shared_bytes=extra_shared_bytes,
        rank_local_bytes=rank_local_bytes,
        num_workers=num_workers,
        shm_dir=shm_dir,
        allow_any_layout=allow_any_layout,
        key_prefix=key_prefix,
        headroom_bytes=_parse_positive_gib(headroom_gb, 0.0),
        auto=auto,
    )


def _parse_auto(raw: Any) -> _AutoSizing | None:
    """Parse the optional ``l3_auto`` mapping."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("l3_auto must be a mapping.")
    return _AutoSizing(
        headroom_gb=int(raw["headroom_gb"]),
        growth_gb=int(raw["growth_gb"]),
        step_gb=max(1, int(raw["step_gb"])),
        min_gb=int(raw["min_gb"]),
        run_id=str(raw["run_id"]),
    )


def _split_l3_gib(total_gib: int, tp_size: int) -> tuple[int, int, int]:
    """Split ``total_gib`` 230 : 57 : 33 per rank into (kv, extra, rank) GiB."""
    rank_gib = total_gib * 33 // (287 + 33 * tp_size)
    extra_gib = total_gib * 57 // (287 + 33 * tp_size)
    return total_gib - extra_gib - tp_size * rank_gib, extra_gib, rank_gib


def _l3_bound_gib(free_bytes: int, auto: _AutoSizing) -> int:
    """Return the largest L3 total, in whole steps, that keeps the headroom."""
    spare_gib = (free_bytes - (auto.headroom_gb + auto.growth_gb) * _GIB_BYTES) // (
        _GIB_BYTES
    )
    return spare_gib // auto.step_gb * auto.step_gb


def _arena_backed_bytes(shm_dir: str) -> int:
    """Return RAM already held by arena files in ``shm_dir``."""
    # These bytes are L3 itself: a reused arena keeps them, a resized one frees them.
    total = 0
    for entry in os.scandir(shm_dir):
        if entry.is_file() and entry.name.endswith((".meta", ".data")):
            total += getattr(entry.stat(), "st_blocks", 0) * 512
    return total


def _measure_l3_sizes(
    shm_dir: str, auto: _AutoSizing, tp_size: int, previous: Mapping[str, Any]
) -> dict[str, Any]:
    """Measure free RAM and choose the L3 total, reusing ``previous`` if it fits."""
    free = _cgroup_free_bytes()
    if free is None:
        raise RuntimeError(
            "SharedRAMHiCache: l3_auto needs a cgroup v2 memory.max limit and none "
            "is set; pass fixed sizes instead (L3_GIB in dsctl.sh)."
        )
    l3_files = _arena_backed_bytes(shm_dir)
    bound_gib = _l3_bound_gib(free + l3_files, auto)
    prev_total = previous.get("total_gb")
    reused = isinstance(prev_total, int) and auto.min_gb <= prev_total <= bound_gib
    total_gib = cast(int, prev_total) if reused else bound_gib
    if total_gib < auto.min_gb:
        raise RuntimeError(
            f"SharedRAMHiCache: L3 would get {total_gib} GiB, below min_gb "
            f"{auto.min_gb}: cgroup free {free / _GIB_BYTES:.1f} GiB + L3 files "
            f"{l3_files / _GIB_BYTES:.1f} GiB - headroom {auto.headroom_gb} - "
            f"growth {auto.growth_gb} GiB."
        )
    kv_gib, extra_gib, rank_gib = _split_l3_gib(total_gib, tp_size)
    return {
        "run_id": auto.run_id,
        "total_gb": total_gib,
        "max_memory_gb": kv_gib,
        "extra_shared_memory_gb": extra_gib,
        "rank_local_memory_gb": rank_gib,
        "free_gib": round(free / _GIB_BYTES, 1),
        "l3_files_gib": round(l3_files / _GIB_BYTES, 1),
        "headroom_gb": auto.headroom_gb,
        "growth_gb": auto.growth_gb,
        "step_gb": auto.step_gb,
        "reused": reused,
        "reused_from": previous.get("run_id") if reused else None,
    }


def _coordinate_l3_sizes(
    shm_dir: str, auto: _AutoSizing, tp_size: int
) -> tuple[dict[str, Any], bool]:
    """Return the run's L3 sizes and whether this call measured them."""
    # Every rank must get the same sizes: an arena of another size is wiped.
    os.makedirs(shm_dir, exist_ok=True)
    sizes_path = os.path.join(shm_dir, "l3-sizes.json")
    lock_fd = os.open(os.path.join(shm_dir, "l3-sizes.lock"), os.O_CREAT | os.O_RDWR)
    try:
        if fcntl is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            with open(sizes_path, encoding="utf-8") as sizes_file:
                previous = json.load(sizes_file)
        except (OSError, ValueError):
            previous = {}
        if previous.get("run_id") == auto.run_id:
            return previous, False
        sizes = _measure_l3_sizes(shm_dir, auto, tp_size, previous)
        tmp_path = f"{sizes_path}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as tmp_file:
            json.dump(sizes, tmp_file)
        os.replace(tmp_path, sizes_path)
        return sizes, True
    finally:
        os.close(lock_fd)  # also releases the flock


def _mem_available_bytes() -> int:
    """Return ``MemAvailable`` from ``/proc/meminfo`` in bytes."""
    with open("/proc/meminfo", encoding="ascii") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is missing from /proc/meminfo")


def _cgroup_free_bytes() -> int | None:
    """Return cgroup v2 non-reclaimable free bytes, or ``None`` if unavailable."""
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="ascii") as max_file:
            raw_limit = max_file.read().strip()
        if raw_limit == "max":
            return None
        limit = int(raw_limit)
        used = 0
        with open("/sys/fs/cgroup/memory.stat", encoding="ascii") as stat_file:
            for line in stat_file:
                parts = line.split()
                if len(parts) == 2 and parts[0] in {"anon", "shmem", "slab"}:
                    used += int(parts[1])
    except OSError:
        return None
    return max(0, limit - used)


def _check_capacity(
    what: str, need: int, available: int, config_key: str, headroom: int = 0
) -> None:
    """Raise ``RuntimeError`` if ``need`` bytes do not fit in ``available`` bytes
    less ``headroom``."""
    if need > available - headroom:
        raise RuntimeError(
            f"SharedRAMHiCache: {what} needs {need / _GIB_BYTES:.1f} GiB but only "
            f"{available / _GIB_BYTES:.1f} GiB is available, of which "
            f"{headroom / _GIB_BYTES:.1f} GiB is kept back as headroom; lower "
            f"{config_key} in --hicache-storage-backend-extra-config."
        )


class _SharedMmapArena:  # pylint: disable=too-many-instance-attributes
    """Cross-process 4-way set-associative ``mmap`` cache backed by ``shm_dir``."""

    def __init__(
        self,
        shm_dir: str,
        arena_name: str,
        max_bytes: int,
        page_bytes: int,
        *,
        reserved_bytes: int = 0,
    ) -> None:
        if page_bytes <= 0:
            raise ValueError(f"page_bytes must be positive, got {page_bytes}")
        os.makedirs(shm_dir, exist_ok=True)
        safe_name = "".join(
            ch if ch.isalnum() or ch in "-_." else "_" for ch in arena_name
        )
        total_slots = max(_BUCKET_WAYS, max_bytes // page_bytes)
        num_buckets = max(1, total_slots // _BUCKET_WAYS)
        actual_slots = num_buckets * _BUCKET_WAYS

        self.page_bytes = page_bytes
        self.num_buckets = num_buckets
        self.meta_path = os.path.join(shm_dir, f"{safe_name}.meta")
        self.data_path = os.path.join(shm_dir, f"{safe_name}.data")
        self._local_lock = threading.Lock()
        self._bucket_victim: list[int] = [0] * num_buckets

        meta_size = _HEADER_STRUCT.size + actual_slots * _SLOT_STRUCT.size
        data_size = actual_slots * page_bytes

        self._meta_fd = os.open(self.meta_path, os.O_CREAT | os.O_RDWR, 0o600)
        self._data_fd = os.open(self.data_path, os.O_CREAT | os.O_RDWR, 0o600)
        # ftruncate only makes sparse files, so check that tmpfs can back them all.
        self.unbacked_bytes = meta_size + data_size
        if sys.platform != "win32":
            backed = sum(
                os.fstat(fd).st_blocks * 512 for fd in (self._meta_fd, self._data_fd)
            )
            self.unbacked_bytes = max(0, self.unbacked_bytes - backed)
            vfs = os.statvfs(shm_dir)
            try:
                _check_capacity(
                    f"shared arena {safe_name} on {shm_dir}",
                    self.unbacked_bytes + reserved_bytes,
                    vfs.f_bavail * vfs.f_frsize,
                    "max_memory_gb (kv) or extra_shared_memory_gb (other pools)",
                )
            except RuntimeError:
                os.close(self._meta_fd)
                os.close(self._data_fd)
                raise
        self._init_backing_files(meta_size, data_size, num_buckets, page_bytes)

        self._meta_mm = mmap.mmap(self._meta_fd, meta_size, access=mmap.ACCESS_WRITE)
        self._data_mm = mmap.mmap(self._data_fd, data_size, access=mmap.ACCESS_WRITE)
        self._meta_buf = (ctypes.c_char * meta_size).from_buffer(self._meta_mm)
        self._data_buf = (ctypes.c_char * data_size).from_buffer(self._data_mm)
        self._meta_ptr = ctypes.addressof(self._meta_buf)
        self._data_ptr = ctypes.addressof(self._data_buf)
        self._closed = False

    def _init_backing_files(
        self,
        meta_size: int,
        data_size: int,
        num_buckets: int,
        page_bytes: int,
    ) -> None:
        """Initialize sparse metadata and data files under an exclusive flock."""
        if fcntl is not None:
            fcntl.flock(self._meta_fd, fcntl.LOCK_EX)
        try:
            cur_meta = os.fstat(self._meta_fd).st_size
            cur_data = os.fstat(self._data_fd).st_size
            reinit = cur_meta != meta_size or cur_data != data_size
            if not reinit and cur_meta >= _HEADER_STRUCT.size:
                os.lseek(self._meta_fd, 0, os.SEEK_SET)
                raw_hdr = os.read(self._meta_fd, _HEADER_STRUCT.size)
                magic, hdr_buckets, hdr_page, _ = _HEADER_STRUCT.unpack(raw_hdr)
                reinit = (
                    magic != _META_MAGIC
                    or hdr_buckets != num_buckets
                    or hdr_page != page_bytes
                )
            if reinit:
                os.ftruncate(self._meta_fd, 0)
                os.ftruncate(self._meta_fd, meta_size)
                os.ftruncate(self._data_fd, 0)
                os.ftruncate(self._data_fd, data_size)
                hdr = _HEADER_STRUCT.pack(_META_MAGIC, num_buckets, page_bytes, 0)
                os.lseek(self._meta_fd, 0, os.SEEK_SET)
                os.write(self._meta_fd, hdr)
        finally:
            if fcntl is not None:
                fcntl.flock(self._meta_fd, fcntl.LOCK_UN)

    def _slot_offset(self, slot_idx: int) -> int:
        return _HEADER_STRUCT.size + slot_idx * _SLOT_STRUCT.size

    def _read_slot(self, slot_idx: int) -> tuple[int, int, int, int]:
        off = self._slot_offset(slot_idx)
        return _SLOT_STRUCT.unpack_from(self._meta_mm, off)

    def _write_slot(self, slot_idx: int, gen: int, hi: int, lo: int, size: int) -> None:
        off = self._slot_offset(slot_idx)
        _SLOT_STRUCT.pack_into(self._meta_mm, off, gen, hi, lo, size)

    def contains(self, key: str) -> bool:
        """Return whether ``key`` is currently valid in the shared arena."""
        hi, lo = _key_digest(key)
        bucket = hi % self.num_buckets
        base = bucket * _BUCKET_WAYS
        for way in range(_BUCKET_WAYS):
            gen, s_hi, s_lo, s_size = self._read_slot(base + way)
            if (
                gen != 0
                and (gen & 1) == 0
                and s_hi == hi
                and s_lo == lo
                and 0 < s_size <= self.page_bytes
            ):
                return True
        return False

    def read_into(self, key: str, dst_ptr: int, dst_size: int) -> bool:
        """Copy ``key``'s payload into ``dst_ptr`` with seqlock verification."""
        return self.read_segments(key, [(dst_ptr, dst_size)])

    def read_segments(self, key: str, segments: Sequence[tuple[int, int]]) -> bool:
        """Scatter ``key``'s payload into ``segments`` with seqlock verification."""
        dst_size = _validate_segments(segments, self.page_bytes)
        if dst_size == 0:
            return False
        hi, lo = _key_digest(key)
        base = (hi % self.num_buckets) * _BUCKET_WAYS
        for slot_idx in range(base, base + _BUCKET_WAYS):
            gen1, s_hi, s_lo, s_size = self._read_slot(slot_idx)
            if (
                gen1 == 0
                or (gen1 & 1) != 0
                or s_hi != hi
                or s_lo != lo
                or s_size != dst_size
            ):
                continue
            _copy_segments(
                self._data_ptr + slot_idx * self.page_bytes, segments, to_base=False
            )
            gen2, s_hi2, s_lo2, _ = self._read_slot(slot_idx)
            if gen1 == gen2 and s_hi2 == hi and s_lo2 == lo:
                return True
        return False

    def write_from(self, key: str, src_ptr: int, src_size: int) -> bool:
        """Copy ``src_ptr`` into the shared arena under ``key``."""
        return self.write_segments(key, [(src_ptr, src_size)])

    def write_segments(self, key: str, segments: Sequence[tuple[int, int]]) -> bool:
        """Gather ``segments`` into the shared arena under ``key``."""
        src_size = _validate_segments(segments, self.page_bytes)
        if src_size == 0:
            return False
        hi, lo = _key_digest(key)
        bucket = hi % self.num_buckets
        with self._local_lock:
            slot_idx, prev_gen = self._select_write_slot(
                bucket * _BUCKET_WAYS, bucket, hi, lo
            )
            odd_gen = prev_gen + 1 if (prev_gen & 1) == 0 else prev_gen + 2
            self._write_slot(slot_idx, odd_gen, hi, lo, src_size)
            _copy_segments(
                self._data_ptr + slot_idx * self.page_bytes, segments, to_base=True
            )
            self._write_slot(slot_idx, odd_gen + 1, hi, lo, src_size)
        return True

    def _select_write_slot(
        self, base: int, bucket: int, hi: int, lo: int
    ) -> tuple[int, int]:
        """Pick an existing matching slot, an empty slot, or a round-robin victim."""
        empty_slot: tuple[int, int] | None = None
        for way in range(_BUCKET_WAYS):
            slot_idx = base + way
            gen, s_hi, s_lo, _ = self._read_slot(slot_idx)
            if gen != 0 and s_hi == hi and s_lo == lo:
                return slot_idx, gen
            if gen == 0 and empty_slot is None:
                empty_slot = (slot_idx, 0)
        if empty_slot is not None:
            return empty_slot
        victim_way = self._bucket_victim[bucket]
        self._bucket_victim[bucket] = (victim_way + 1) % _BUCKET_WAYS
        slot_idx = base + victim_way
        gen, _, _, _ = self._read_slot(slot_idx)
        return slot_idx, gen

    def clear(self) -> None:
        """Zero all slot headers and advise the kernel to release data pages."""
        with self._local_lock:
            total_slots = self.num_buckets * _BUCKET_WAYS
            for slot_idx in range(total_slots):
                self._write_slot(slot_idx, 0, 0, 0, 0)
            if hasattr(self._data_mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                self._data_mm.madvise(mmap.MADV_DONTNEED)

    def close(self) -> None:
        """Release memory mappings and file descriptors."""
        if self._closed:
            return
        self._closed = True
        del self._meta_buf
        del self._data_buf
        self._meta_mm.close()
        self._data_mm.close()
        os.close(self._meta_fd)
        os.close(self._data_fd)


class _LocalPageablePool:
    """Process-local pageable CPU tensor LRU store."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _LocalEntry] = OrderedDict()
        self._used_bytes = 0

    def contains(self, key: str) -> bool:
        """Return whether ``key`` is present in the local pool."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            self._entries.move_to_end(key)
            return True

    def read_into(self, key: str, dst_ptr: int, dst_size: int) -> bool:
        """Copy ``key``'s payload into ``dst_ptr``."""
        return self.read_segments(key, [(dst_ptr, dst_size)])

    def read_segments(self, key: str, segments: Sequence[tuple[int, int]]) -> bool:
        """Scatter ``key``'s payload into ``segments``."""
        dst_size = _validate_segments(segments, self.max_bytes)
        if dst_size == 0:
            return False
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.total_bytes != dst_size:
                return False
            self._entries.move_to_end(key)
            entry.refcount += 1
        try:
            _copy_segments(entry.buf_ptr, segments, to_base=False)
            return True
        finally:
            with self._lock:
                entry.refcount -= 1

    def write_from(self, key: str, src_ptr: int, src_size: int) -> bool:
        """Store ``src_ptr`` under ``key`` in the local pool."""
        return self.write_segments(key, [(src_ptr, src_size)])

    def write_segments(self, key: str, segments: Sequence[tuple[int, int]]) -> bool:
        """Gather ``segments`` and store under ``key`` in the local pool."""
        src_size = _validate_segments(segments, self.max_bytes)
        if src_size == 0:
            return False
        buf = torch.empty((src_size,), dtype=torch.uint8, device="cpu")
        buf_ptr = int(buf.data_ptr())
        _copy_segments(buf_ptr, segments, to_base=True)
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._used_bytes -= existing.total_bytes
            self._evict_until_fit(src_size)
            if self._used_bytes + src_size > self.max_bytes:
                return False
            self._entries[key] = _LocalEntry(
                buf=buf, buf_ptr=buf_ptr, total_bytes=src_size
            )
            self._used_bytes += src_size
        return True

    def _evict_until_fit(self, needed: int) -> None:
        while self._used_bytes + needed > self.max_bytes and self._entries:
            victim_key = next(
                (k for k, v in self._entries.items() if v.refcount == 0),
                None,
            )
            if victim_key is None:
                break
            victim = self._entries.pop(victim_key)
            self._used_bytes -= victim.total_bytes

    def clear(self) -> None:
        """Clear all entries in the local pool."""
        with self._lock:
            self._entries.clear()
            self._used_bytes = 0


class SharedRAMHiCache(HiCacheStorage):  # type: ignore[misc]  # pylint: disable=too-many-instance-attributes
    """V2-native shared + pageable RAM HiCache L3 backend for SGLang 0.5.21+."""

    def __init__(
        self,
        storage_config: HiCacheStorageConfig,
        model_config: Any = None,
    ) -> None:
        super().__init__()
        self._config = storage_config
        self._model_config = model_config
        self._options = _parse_options(storage_config)
        self._executor = ThreadPoolExecutor(
            max_workers=self._options.num_workers,
            thread_name_prefix="shared-ram-hicache",
        )
        self._pools: dict[str, _PoolState] = {}
        self._shared_arenas: dict[str, _SharedMmapArena] = {}
        self._local_pools: dict[str, _LocalPageablePool] = {}
        self._arena_lock = threading.Lock()
        self._shared_unbacked_bytes = 0
        self._local_budget_bytes = 0
        self.registered_pools: dict[str, Any] = {}
        self._primary_pool_name = str(PoolName.KV)
        logger.info(
            "Initialized SharedRAMHiCache (%s:tp%d): max_kv_gb=%.1f, "
            "extra_shared_gb=%.1f, rank_local_gb=%.1f, workers=%d, shm_dir=%s",
            self._options.key_prefix,
            storage_config.tp_rank,
            self._options.max_memory_bytes / _GIB_BYTES,
            self._options.extra_shared_bytes / _GIB_BYTES,
            self._options.rank_local_bytes / _GIB_BYTES,
            self._options.num_workers,
            self._options.shm_dir,
        )

    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        """Register the primary v1 host memory pool."""
        super().register_mem_pool_host(mem_pool_host)
        self.register_mem_host_pool_v2(mem_pool_host, PoolName.KV)

    def register_mem_host_pool_v2(self, host_pool: Any, host_pool_name: Any) -> None:
        """Register a named v2 host memory pool (``kv``, ``mamba``, ``indexer``,
        etc.)."""
        super().register_mem_host_pool_v2(host_pool, host_pool_name)
        name = str(host_pool_name)
        layout = getattr(host_pool, "layout", "page_first_direct")
        if not self._options.allow_any_layout and layout not in _SUPPORTED_LAYOUTS:
            raise ValueError(
                f"Unsupported HiCache layout {layout!r} for pool {name!r}."
            )
        page_size = max(1, int(getattr(host_pool, "page_size", 1) or 1))
        page_bytes = self._infer_page_bytes(host_pool, page_size)
        self._pools[name] = _PoolState(
            name=name,
            pool=cast(_HostMemPoolProtocol, host_pool),
            page_size=page_size,
            page_bytes=page_bytes,
        )
        # Create the store now, so a sizing error fails startup, not a request.
        self._get_store(name, page_bytes)

    def _infer_page_bytes(self, host_pool: Any, page_size: int) -> int:
        """Determine total byte size of one page (across all segments) from
        ``host_pool``."""
        meta = host_pool.get_page_buffer_meta(
            torch.arange(page_size, dtype=torch.int64)
        )
        if meta is not None:
            sizes = _as_int_list(meta[1])
            total = sum(sizes)
            if total > 0:
                return total
        if hasattr(host_pool, "get_size_per_token"):
            return int(host_pool.get_size_per_token()) * page_size
        dummy = host_pool.get_dummy_flat_data_page()
        return int(dummy.numel()) * int(dummy.element_size())

    def _is_shared_pool(self, pool_name: str) -> bool:
        """Return whether ``pool_name`` uses cross-rank shared memory."""
        if pool_name in {str(PoolName.MAMBA), str(PoolName.SWA)}:
            return False
        if pool_name == str(PoolName.KV):
            return True
        if self._config.is_mla_model:
            return True
        return pool_name in {
            str(PoolName.INDEXER),
            str(PoolName.DRAFT),
            str(PoolName.DRAFT_INDEXER),
        }

    def _get_store(
        self, pool_name: str, page_bytes: int
    ) -> _SharedMmapArena | _LocalPageablePool:
        """Lazily initialize and return the backing store for ``pool_name``."""
        with self._arena_lock:
            if self._options.auto is not None:
                self._options = self._resolve_auto_sizes(self._options.auto)
            if self._is_shared_pool(pool_name):
                arena = self._shared_arenas.get(pool_name)
                if arena is None:
                    budget = (
                        self._options.max_memory_bytes
                        if pool_name == str(PoolName.KV)
                        else self._options.extra_shared_bytes
                    )
                    arena_name = f"{self._options.key_prefix}_{pool_name}"
                    arena = _SharedMmapArena(
                        self._options.shm_dir,
                        arena_name,
                        max_bytes=budget,
                        page_bytes=page_bytes,
                        reserved_bytes=self._shared_unbacked_bytes,
                    )
                    try:
                        self._reserve_host_ram(pool_name, arena.unbacked_bytes, 0)
                    except RuntimeError:
                        arena.close()
                        raise
                    self._shared_arenas[pool_name] = arena
                return arena
            local_pool = self._local_pools.get(pool_name)
            if local_pool is None:
                self._reserve_host_ram(pool_name, 0, self._options.rank_local_bytes)
                local_pool = _LocalPageablePool(self._options.rank_local_bytes)
                self._local_pools[pool_name] = local_pool
            return local_pool

    def _resolve_auto_sizes(self, auto: _AutoSizing) -> _BackendOptions:
        """Size L3 once per process from the run's shared sizes file."""
        tp_size = max(1, int(getattr(self._config, "tp_size", 1) or 1))
        sizes, measured = _coordinate_l3_sizes(self._options.shm_dir, auto, tp_size)
        logger.info(
            "SharedRAMHiCache(tp%d): L3 sized at %d GiB: max_memory_gb %d, "
            "extra_shared_memory_gb %d, rank_local_memory_gb %d (cgroup free %.1f "
            "GiB + L3 files %.1f GiB - headroom %d - growth %d, step %d%s)%s",
            self._config.tp_rank,
            sizes["total_gb"],
            sizes["max_memory_gb"],
            sizes["extra_shared_memory_gb"],
            sizes["rank_local_memory_gb"],
            sizes["free_gib"],
            sizes["l3_files_gib"],
            sizes["headroom_gb"],
            sizes["growth_gb"],
            sizes["step_gb"],
            f", reused from run {sizes['reused_from']}" if sizes["reused"] else "",
            "" if measured else " [read from l3-sizes.json]",
        )
        return dataclasses.replace(
            self._options,
            max_memory_bytes=sizes["max_memory_gb"] * _GIB_BYTES,
            extra_shared_bytes=sizes["extra_shared_memory_gb"] * _GIB_BYTES,
            rank_local_bytes=sizes["rank_local_memory_gb"] * _GIB_BYTES,
            auto=None,
        )

    def _reserve_host_ram(
        self, pool_name: str, shared_bytes: int, local_bytes: int
    ) -> None:
        """Check that host RAM can back every store created so far, then count it."""
        # Shared files are backed once for all ranks; local pools once per rank.
        tp_size = max(1, int(getattr(self._config, "tp_size", 1) or 1))
        shared_total = self._shared_unbacked_bytes + shared_bytes
        local_total = self._local_budget_bytes + local_bytes
        need = shared_total + tp_size * local_total
        if sys.platform != "win32":
            if local_bytes:
                config_key = "rank_local_memory_gb"
            elif pool_name == str(PoolName.KV):
                config_key = "max_memory_gb"
            else:
                config_key = "extra_shared_memory_gb"
            cgroup_free = _cgroup_free_bytes()
            mem_avail = _mem_available_bytes()
            logger.info(
                "SharedRAMHiCache(tp%d): pool %s host MemAvailable=%.1f GiB"
                " (cgroup free=%s)",
                self._config.tp_rank,
                pool_name,
                mem_avail / _GIB_BYTES,
                f"{cgroup_free / _GIB_BYTES:.1f} GiB"
                if cgroup_free is not None
                else "unavailable",
            )
            _check_capacity(
                f"host RAM for pool {pool_name}",
                need,
                mem_avail if cgroup_free is None else cgroup_free,
                config_key,
                self._options.headroom_bytes,
            )
        self._shared_unbacked_bytes = shared_total
        self._local_budget_bytes = local_total
        logger.info(
            "SharedRAMHiCache(tp%d): pool %s needs %.1f GiB shared + %.1f GiB local; "
            "totals %.1f GiB shared + %d ranks x %.1f GiB local = %.1f GiB",
            self._config.tp_rank,
            pool_name,
            shared_bytes / _GIB_BYTES,
            local_bytes / _GIB_BYTES,
            shared_total / _GIB_BYTES,
            tp_size,
            local_total / _GIB_BYTES,
            need / _GIB_BYTES,
        )

    def _scoped_key(self, key: str, pool_name: str) -> str:
        return f"{pool_name}:{key}"

    def _run_parallel(
        self, tasks: Sequence[_TaskT], fn: Callable[[_TaskT], bool]
    ) -> list[bool]:
        if len(tasks) <= 1 or self._options.num_workers <= 1:
            return [fn(task) for task in tasks]
        futures: list[Future[bool]] = [
            self._executor.submit(fn, task) for task in tasks
        ]
        # Wait for every copy before returning, even if one fails.
        wait(futures)
        return [fut.result() for fut in futures]

    def batch_exists(
        self,
        keys: list[str],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> int:
        """Return longest contiguous prefix count of ``keys`` in the KV pool."""
        del extra_info
        kv_state = self._pools.get(self._primary_pool_name)
        if kv_state is None or not keys:
            return 0
        try:
            store = self._get_store(kv_state.name, kv_state.page_bytes)
            for idx, key in enumerate(keys):
                if not store.contains(self._scoped_key(key, kv_state.name)):
                    return idx
        except Exception:  # pylint: disable=broad-exception-caught
            self._log_failure("exists", kv_state.name, len(keys))
            return 0
        return len(keys)

    def batch_exists_v2(
        self,
        keys: list[str],
        pool_transfers: list[PoolTransfer] | None = None,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> PoolTransferResult:
        """Check longest contiguous prefix across KV and all auxiliary pools."""
        del extra_info
        kv_pages = self.batch_exists(keys)
        hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
        final_pages = kv_pages
        try:
            for transfer in pool_transfers or []:
                if final_pages == 0:
                    break
                name = str(transfer.name)
                state = self._pools.get(name)
                if state is None:
                    final_pages = 0
                    break
                store = self._get_store(name, state.page_bytes)
                boundary = self._match_pool_boundary(
                    keys, kv_pages, transfer, store, name
                )
                if boundary:
                    hit_count[transfer.name] = boundary
                final_pages = min(final_pages, boundary)
        except Exception:  # pylint: disable=broad-exception-caught
            self._log_failure("exists", "auxiliary", len(keys))
            return PoolTransferResult(0, {})
        if kv_pages > 0 and final_pages == 0:
            logger.debug(
                "SharedRAMHiCache.batch_exists_v2(tp%d): "
                "kv_pages=%d, final_pages=0, hit_count=%s",
                self._config.tp_rank,
                kv_pages,
                hit_count,
            )
        return PoolTransferResult(final_pages, hit_count)

    def _match_pool_boundary(
        self,
        keys: list[str],
        kv_pages: int,
        transfer: PoolTransfer,
        store: _SharedMmapArena | _LocalPageablePool,
        pool_name: str,
    ) -> int:
        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            for idx in range(kv_pages):
                if not store.contains(self._scoped_key(keys[idx], pool_name)):
                    return idx
            return kv_pages
        trailing = max(1, len(transfer.keys) if transfer.keys else 1)
        for prefix_len in range(kv_pages, 0, -1):
            start = max(0, prefix_len - trailing)
            if all(
                store.contains(self._scoped_key(keys[i], pool_name))
                for i in range(start, prefix_len)
            ):
                return prefix_len
        return 0

    def _transfer_pool(  # pylint: disable=too-many-return-statements
        self,
        pool_name: str,
        keys: list[str],
        host_indices: torch.Tensor | None,
        is_write: bool,
    ) -> list[bool]:
        if not keys:
            return []
        state = self._pools.get(pool_name)
        if state is None or host_indices is None:
            return [False] * len(keys)
        expected_tokens = len(keys) * state.page_size
        if host_indices.numel() not in (len(keys), expected_tokens):
            return [False] * len(keys)
        try:
            page_segments = _resolve_pool_meta(state.pool, host_indices, len(keys))
            if page_segments is None:
                return [False] * len(keys)
            store = self._get_store(pool_name, state.page_bytes)
            tasks = [
                (self._scoped_key(key, pool_name), segs)
                for key, segs in zip(keys, page_segments, strict=True)
            ]
            if is_write:
                return self._run_parallel(
                    tasks, lambda item: store.write_segments(item[0], item[1])
                )
            return self._run_parallel(
                tasks, lambda item: store.read_segments(item[0], item[1])
            )
        except Exception:  # pylint: disable=broad-exception-caught
            self._log_failure("write" if is_write else "read", pool_name, len(keys))
            return [False] * len(keys)

    def _log_failure(self, operation: str, pool_name: str, num_keys: int) -> None:
        """Log a backend error that is reported to SGLang as misses."""
        # SGLang's storage threads catch only queue.Empty: a raised error would
        # stop this rank's thread and leave the other ranks in a collective.
        logger.exception(
            "SharedRAMHiCache(tp%d): %s of %d %s pages failed; reporting misses",
            self._config.tp_rank,
            operation,
            num_keys,
            pool_name,
        )

    def batch_get_v1(
        self,
        keys: list[str],
        host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[bool]:
        """Read ``keys`` from shared KV RAM into ``host_indices``."""
        del extra_info
        return self._transfer_pool(
            self._primary_pool_name, keys, host_indices, is_write=False
        )

    def batch_set_v1(
        self,
        keys: list[str],
        host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[bool]:
        """Write ``keys`` from ``host_indices`` into shared KV RAM."""
        del extra_info
        return self._transfer_pool(
            self._primary_pool_name, keys, host_indices, is_write=True
        )

    def _batch_io_v2(
        self, transfers: list[PoolTransfer], is_write: bool
    ) -> dict[str, list[bool]]:
        results: dict[str, list[bool]] = {}
        for transfer in transfers:
            pool_name = str(transfer.name)
            keys = transfer.keys or []
            state = self._pools.get(pool_name)
            if state is None:
                results[transfer.name] = [False] * len(keys)
                continue
            expected = len(keys) * state.page_size
            host_indices = transfer.host_indices
            if host_indices is None or host_indices.numel() != expected:
                results[transfer.name] = [False] * len(keys)
                continue
            results[transfer.name] = self._transfer_pool(
                pool_name,
                keys,
                host_indices,
                is_write=is_write,
            )
        return results

    def batch_get_v2(
        self,
        transfers: list[PoolTransfer],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> dict[str, list[bool]]:
        """Read multiple pools concurrently into host memory."""
        del extra_info
        return self._batch_io_v2(transfers, is_write=False)

    def batch_set_v2(
        self,
        transfers: list[PoolTransfer],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> dict[str, list[bool]]:
        """Write multiple pools concurrently from host memory."""
        del extra_info
        return self._batch_io_v2(transfers, is_write=True)

    def get(
        self,
        key: str,
        target_location: Any | None = None,
        target_sizes: Any | None = None,
    ) -> torch.Tensor | None:
        """Read a single KV page into ``target_location``."""
        del target_sizes
        if not isinstance(target_location, torch.Tensor):
            return None
        kv_state = self._pools.get(self._primary_pool_name)
        page_bytes = (
            kv_state.page_bytes
            if kv_state is not None
            else target_location.numel() * target_location.element_size()
        )
        store = self._get_store(self._primary_pool_name, page_bytes)
        dst_size = int(target_location.numel()) * int(target_location.element_size())
        if store.read_into(
            self._scoped_key(key, self._primary_pool_name),
            int(target_location.data_ptr()),
            dst_size,
        ):
            return target_location
        return None

    def set(
        self,
        key: str,
        value: Any = None,
        target_location: Any = None,
        target_sizes: Any = None,
    ) -> bool:
        """Write a single KV tensor page."""
        del target_location, target_sizes
        if not isinstance(value, torch.Tensor):
            return False
        kv_state = self._pools.get(self._primary_pool_name)
        src_size = int(value.numel()) * int(value.element_size())
        page_bytes = kv_state.page_bytes if kv_state is not None else src_size
        store = self._get_store(self._primary_pool_name, page_bytes)
        return store.write_from(
            self._scoped_key(key, self._primary_pool_name),
            int(value.data_ptr()),
            src_size,
        )

    def batch_get(
        self,
        keys: list[str],
        target_locations: Any | None = None,
        target_sizes: Any | None = None,
    ) -> list[torch.Tensor | None] | None:
        """Retrieve values for multiple KV keys."""
        del target_sizes
        locs = (
            target_locations
            if isinstance(target_locations, Sequence)
            else [None] * len(keys)
        )
        return [self.get(k, loc) for k, loc in zip(keys, locs, strict=True)]

    def batch_set(
        self,
        keys: list[str],
        values: Any | None = None,
        target_locations: Any | None = None,
        target_sizes: Any | None = None,
    ) -> bool:
        """Store values for multiple KV keys."""
        del target_locations, target_sizes
        if not isinstance(values, Iterable):
            return False
        return all(self.set(k, v) for k, v in zip(keys, values, strict=True))

    def exists(self, key: str) -> bool:
        """Check whether ``key`` exists in the primary KV pool."""
        kv_state = self._pools.get(self._primary_pool_name)
        if kv_state is None:
            return False
        store = self._get_store(self._primary_pool_name, kv_state.page_bytes)
        return store.contains(self._scoped_key(key, self._primary_pool_name))

    def delete(self, key: str) -> bool:
        """Deletion is handled by eviction; return ``False``."""
        del key
        return False

    def clear(self) -> bool:
        """Clear all shared arenas and local pools."""
        with self._arena_lock:
            for arena in self._shared_arenas.values():
                arena.clear()
            for local_pool in self._local_pools.values():
                local_pool.clear()
        return True

    def close(self) -> None:
        """Shut down worker pool and close all ``mmap`` arenas."""
        self._executor.shutdown(wait=True)
        with self._arena_lock:
            for arena in self._shared_arenas.values():
                arena.close()
            self._shared_arenas.clear()
            for local_pool in self._local_pools.values():
                local_pool.clear()
            self._local_pools.clear()
