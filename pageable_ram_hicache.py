"""Shared-memory multi-pool CPU RAM HiCache L3 backend (v1 + v2) for SGLang 0.5.21+.

Supports both single-pool ``v1`` and hybrid multi-pool ``v2`` contracts
(``register_mem_host_pool_v2``, ``batch_exists_v2``, ``batch_get_v2``,
``batch_set_v2``) over pre-allocated ``/dev/shm`` ``mmap`` arenas:

- Shared MLA pools (``KV``, ``DSA``/``indexer``) are written once by TP0 and
  read zero-copy by TP0..TP(N-1) (8x capacity, zero ``cache_controller.py`` patch).
- Rank-sharded pools (``Mamba``/``SSM``/``conv``/``linear``) use per-rank arenas.
- Each pool arena uses a 4-way set-associative LRU index with per-slot seqlocks
  and GIL-free ``libc.memcpy`` over a ``ThreadPoolExecutor``.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import mmap
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    ClassVar,
    Protocol,
    SupportsInt,
    TypeAlias,
    TypeVar,
    cast,
    runtime_checkable,
)

import torch
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)

logger = logging.getLogger(__name__)

MemcpyFn: TypeAlias = Callable[[int, int, int], int | None]
_TaskT = TypeVar("_TaskT")
_SUPPORTED_LAYOUTS: frozenset[str] = frozenset({"page_first", "page_first_direct"})
_RANK_LOCAL_TOKENS: tuple[str, ...] = ("mamba", "ssm", "conv", "linear")
_GIB_BYTES: int = 1024**3
_MAGIC: int = 0x534852414D484932  # "SHRAMHI2"
_VERSION: int = 2
_WAYS: int = 4
_PAGE_ALIGN: int = 4096
_HEADER_SIZE: int = 64
_SLOT_META_SIZE: int = 48
_MIN_SLOT_BYTES: int = 65536


class _PyBuffer(ctypes.Structure):  # pylint: disable=too-few-public-methods
    """Minimal CPython Py_buffer layout for extracting raw mmap base pointers."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


class _ArenaHeader(
    ctypes.LittleEndianStructure
):  # pylint: disable=too-few-public-methods
    """64-byte shared header at offset 0 of each pool index mmap."""

    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("version", ctypes.c_uint64),
        ("ready", ctypes.c_uint64),
        ("epoch", ctypes.c_uint64),
        ("slot_bytes", ctypes.c_uint64),
        ("num_slots", ctypes.c_uint64),
        ("num_sets", ctypes.c_uint64),
        ("tick", ctypes.c_uint64),
    ]


class _SlotMeta(
    ctypes.LittleEndianStructure
):  # pylint: disable=too-few-public-methods
    """48-byte per-slot seqlock, 128-bit key digest, and LRU metadata entry."""

    _fields_ = [
        ("seq", ctypes.c_uint64),
        ("epoch", ctypes.c_uint64),
        ("key_h1", ctypes.c_uint64),
        ("key_h2", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("last_used", ctypes.c_uint64),
    ]


@runtime_checkable
class _SupportsToList(Protocol):  # pylint: disable=too-few-public-methods
    """Protocol for tensor- or array-like containers providing ``tolist()``."""

    def tolist(self) -> list[Any]:
        """Return elements as a Python list."""


@runtime_checkable
class _HostMemPoolProtocol(Protocol):  # pylint: disable=too-few-public-methods
    """Structural protocol for SGLang ``HostKVCache`` pools supporting v1 pointers."""

    def get_page_buffer_meta(
        self,
        host_indices: torch.Tensor,
    ) -> tuple[Any, Any] | None:
        """Return ``(ptrs, sizes)`` for the given host token indices."""


@dataclass(frozen=True, slots=True)
class _BackendOptions:
    """Validated runtime configuration parsed from ``HiCacheStorageConfig``."""

    default_kv_gb: float
    default_extra_shared_gb: float
    default_rank_local_gb: float
    pool_memory_gb: Mapping[str, float]
    num_workers: int
    allow_any_layout: bool
    shm_dir: Path
    arena_prefix: str
    tp_rank: int
    is_mla_model: bool
    init_timeout_s: float
    min_slot_bytes: int


@dataclass(frozen=True, slots=True)
class _PoolArenaSpec:
    """Resolved path, capacity, and writer role for one pool arena."""

    pool_name: str
    max_bytes: int
    max_slots: int
    idx_bytes: int
    idx_path: Path
    dat_path: Path
    is_writer: bool
    init_timeout_s: float
    min_slot_bytes: int


@dataclass(slots=True)
class _MmapHandles:
    """File descriptors, mmap objects, and raw base pointers for one arena."""

    idx_fd: int = -1
    dat_fd: int = -1
    idx_mm: mmap.mmap | None = None
    dat_mm: mmap.mmap | None = None
    header: _ArenaHeader | None = None
    slots: Any = None
    dat_ptr: int = 0


@dataclass(frozen=True, slots=True)
class _BufferMeta:
    """Resolved L2 host pool scatter/gather pointers for a v1 batch."""

    ptrs: list[int]
    sizes: list[int]
    chunks_per_page: int


@dataclass(frozen=True, slots=True)
class _ReadTask:
    """Single-page L3 -> L2 copy descriptor with seqlock snapshot."""

    page_idx: int
    slot_idx: int
    seq_before: int
    dst_ptrs: tuple[int, ...]
    dst_sizes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _PendingWrite:
    """Deduplicated page write metadata before slot assignment."""

    key_pair: tuple[int, int]
    total_bytes: int
    src_ptrs: tuple[int, ...]
    src_sizes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _WriteTask:
    """Claimed-slot L2 -> L3 copy descriptor."""

    dup_indices: tuple[int, ...]
    slot_idx: int
    src_ptrs: tuple[int, ...]
    src_sizes: tuple[int, ...]


@dataclass(slots=True)
class _RuntimeState:
    """Mutable pool-arena map, worker executor, and lifecycle counters."""

    arenas: dict[str, _PoolArena] = field(default_factory=dict)
    executor: ThreadPoolExecutor | None = None
    closed: bool = False
    in_flight: int = 0


def _load_memcpy() -> MemcpyFn:
    """Resolve libc ``memcpy`` (GIL-free via ``ctypes.CDLL``) with fallback."""
    try:
        libc = ctypes.CDLL(None)
        fn = libc.memcpy
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_void_p
        return cast(MemcpyFn, fn)
    except (OSError, AttributeError):
        logger.warning("Falling back to ctypes.memmove for SharedRAMHiCache")
        return cast(MemcpyFn, ctypes.memmove)


def _mmap_base_ptr(mm_obj: mmap.mmap) -> int:
    """Return raw virtual address of an mmap (read-only or read-write)."""
    get_buf = getattr(ctypes.pythonapi, "PyObject_GetBuffer")
    get_buf.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
    get_buf.restype = ctypes.c_int
    rel_buf = getattr(ctypes.pythonapi, "PyBuffer_Release")
    rel_buf.argtypes = [ctypes.POINTER(_PyBuffer)]
    rel_buf.restype = None

    buf = _PyBuffer()
    if get_buf(mm_obj, ctypes.byref(buf), 0) != 0:
        raise RuntimeError("Failed to obtain buffer pointer for mmap")
    try:
        if buf.buf is None:
            raise RuntimeError("Null buffer pointer returned for mmap")
        return int(buf.buf)
    finally:
        rel_buf(ctypes.byref(buf))


def _as_int_list(values: _SupportsToList | Iterable[SupportsInt]) -> list[int]:
    """Convert a tensor-like object or iterable into a list of Python ints."""
    raw: Iterable[Any] = (
        values.tolist() if isinstance(values, _SupportsToList) else values
    )
    return [int(val) for val in raw]


def _validate_chunks(ptrs: Sequence[int], sizes: Sequence[int]) -> bool:
    """Validate non-negative chunk sizes and non-NULL pointers."""
    for ptr, nbytes in zip(ptrs, sizes, strict=True):
        if nbytes < 0 or (nbytes > 0 and ptr == 0):
            return False
    return True


def _copy_chunks(
    memcpy_fn: MemcpyFn,
    slot_ptr: int,
    host_ptrs: Sequence[int],
    chunk_sizes: Sequence[int],
    *,
    to_host: bool,
) -> None:
    """Copy scatter/gather page chunks between an arena slot and host buffers."""
    offset = 0
    for host_ptr, nbytes in zip(host_ptrs, chunk_sizes, strict=True):
        if nbytes > 0:
            if to_host:
                memcpy_fn(host_ptr, slot_ptr + offset, nbytes)
            else:
                memcpy_fn(slot_ptr + offset, host_ptr, nbytes)
            offset += nbytes


def _hash_key(key: str) -> tuple[int, int]:
    """Hash a cache key into a 128-bit pair ``(h1, h2)`` using BLAKE2b."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    return (
        int.from_bytes(digest[:8], "little"),
        int.from_bytes(digest[8:], "little"),
    )


def _align_up(value: int, align: int) -> int:
    """Round ``value`` up to a power-of-two ``align`` boundary."""
    return (value + align - 1) & ~(align - 1)


def _sanitize_name(raw: str) -> str:
    """Sanitize a string for safe use as a filename prefix in ``/dev/shm``."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "default"


def _is_rank_local_pool(pool_name: str, is_mla_model: bool) -> bool:
    """Return True when ``pool_name`` must be stored per TP rank."""
    if not is_mla_model:
        return True
    lowered = str(pool_name).lower()
    return any(tok in lowered for tok in _RANK_LOCAL_TOKENS)


def _parse_options(storage_config: HiCacheStorageConfig | None) -> _BackendOptions:
    """Extract and validate backend options from ``HiCacheStorageConfig``."""
    extra: Mapping[str, Any] = (
        storage_config.extra_config if storage_config is not None else None
    ) or {}
    default_kv_gb = float(extra.get("max_memory_gb", 300.0))
    default_extra_shared_gb = float(extra.get("extra_shared_memory_gb", 60.0))
    default_rank_local_gb = float(extra.get("rank_local_memory_gb", 10.0))
    raw_pool_gb = extra.get("pool_memory_gb") or {}
    pool_memory_gb = {str(k).lower(): float(v) for k, v in raw_pool_gb.items()}

    num_workers = max(1, int(extra.get("num_workers", 8)))
    allow_any_layout = bool(extra.get("allow_any_layout", False))
    shm_dir = Path(str(extra.get("shm_dir", "/dev/shm/hicache-l3-shm")))
    init_timeout_s = float(extra.get("init_timeout_s", 30.0))
    min_slot_bytes = max(
        _PAGE_ALIGN,
        _align_up(int(extra.get("min_slot_bytes", _MIN_SLOT_BYTES)), _PAGE_ALIGN),
    )

    if storage_config is None:
        tp_rank = int(extra.get("tp_rank", 0))
        is_mla = bool(extra.get("is_mla_model", True))
        default_prefix = "standalone"
    else:
        model_name = getattr(storage_config, "model_name", None) or "default"
        tp_rank = int(getattr(storage_config, "tp_rank", 0))
        pp_rank = int(getattr(storage_config, "pp_rank", 0))
        cp_rank = int(getattr(storage_config, "attn_cp_rank", 0))
        is_mla = bool(getattr(storage_config, "is_mla_model", True))
        default_prefix = f"{_sanitize_name(model_name)}_pp{pp_rank}_cp{cp_rank}"

    arena_prefix = _sanitize_name(str(extra.get("arena_name", default_prefix)))
    return _BackendOptions(
        default_kv_gb=default_kv_gb,
        default_extra_shared_gb=default_extra_shared_gb,
        default_rank_local_gb=default_rank_local_gb,
        pool_memory_gb=pool_memory_gb,
        num_workers=num_workers,
        allow_any_layout=allow_any_layout,
        shm_dir=shm_dir,
        arena_prefix=arena_prefix,
        tp_rank=tp_rank,
        is_mla_model=is_mla,
        init_timeout_s=init_timeout_s,
        min_slot_bytes=min_slot_bytes,
    )


def _build_pool_spec(opts: _BackendOptions, pool_name: str) -> _PoolArenaSpec:
    """Resolve memory cap, file paths, and writer role for ``pool_name``."""
    lowered = str(pool_name).lower()
    rank_local = _is_rank_local_pool(pool_name, opts.is_mla_model)
    if lowered in opts.pool_memory_gb:
        mem_gb = opts.pool_memory_gb[lowered]
    elif pool_name == PoolName.KV or lowered == "kv":
        mem_gb = opts.default_kv_gb
    elif rank_local:
        mem_gb = opts.default_rank_local_gb
    else:
        mem_gb = opts.default_extra_shared_gb

    max_bytes = max(opts.min_slot_bytes * _WAYS, int(mem_gb * _GIB_BYTES))
    max_slots = max(_WAYS, (max_bytes // opts.min_slot_bytes) & ~(_WAYS - 1))
    idx_bytes = _HEADER_SIZE + max_slots * _SLOT_META_SIZE

    safe_pool = _sanitize_name(lowered)
    suffix = f"_tp{opts.tp_rank}" if rank_local else "_shared"
    stem = f"{opts.arena_prefix}_{safe_pool}{suffix}"
    is_writer = rank_local or opts.tp_rank == 0

    return _PoolArenaSpec(
        pool_name=pool_name,
        max_bytes=max_bytes,
        max_slots=max_slots,
        idx_bytes=idx_bytes,
        idx_path=opts.shm_dir / f"{stem}.idx",
        dat_path=opts.shm_dir / f"{stem}.dat",
        is_writer=is_writer,
        init_timeout_s=opts.init_timeout_s,
        min_slot_bytes=opts.min_slot_bytes,
    )


def _select_slot_in_set(
    slots: Any,
    base: int,
    cur_epoch: int,
    key_pair: tuple[int, int],
    claimed: set[int],
) -> tuple[int, int]:
    """Scan a 4-way set and return ``(hit_slot, victim_slot)`` (-1 if none)."""
    h1, h2 = key_pair
    victim_slot = -1
    victim_lru = 1 << 63
    for way in range(_WAYS):
        s_idx = base + way
        slot = slots[s_idx]
        if (
            slot.seq > 0
            and (slot.seq & 1) == 0
            and slot.epoch == cur_epoch
            and slot.key_h1 == h1
            and slot.key_h2 == h2
        ):
            return s_idx, -1
        if s_idx in claimed:
            continue
        if slot.seq == 0 or slot.epoch != cur_epoch:
            victim_slot = s_idx
            victim_lru = -1
        elif victim_lru >= 0 and slot.last_used < victim_lru:
            victim_lru = slot.last_used
            victim_slot = s_idx
    return -1, victim_slot


def _stamp_slot_for_write(
    hdr: _ArenaHeader,
    slot: _SlotMeta,
    key_pair: tuple[int, int],
    total_bytes: int,
) -> None:
    """Mark a victim slot odd (write-in-progress) and populate metadata."""
    slot.seq = (slot.seq + 1) | 1
    slot.epoch = hdr.epoch
    slot.key_h1, slot.key_h2 = key_pair
    slot.total_bytes = total_bytes
    hdr.tick += 1
    slot.last_used = hdr.tick


class _PoolArena:
    """Single-pool 4-way set-associative seqlock mmap arena in ``/dev/shm``."""

    def __init__(self, spec: _PoolArenaSpec, memcpy_fn: MemcpyFn) -> None:
        self.spec = spec
        self._memcpy = memcpy_fn
        self._lock = threading.Lock()
        self._handles = _MmapHandles()
        self._open()

    def _open(self) -> None:
        self.spec.idx_path.parent.mkdir(parents=True, exist_ok=True)
        if self.spec.is_writer:
            self._init_writer()
        else:
            self._init_reader()

    def _init_writer(self) -> None:
        for path in (self.spec.idx_path, self.spec.dat_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        dat_fd = os.open(
            self.spec.dat_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600
        )
        os.ftruncate(dat_fd, self.spec.max_bytes)
        dat_mm = mmap.mmap(dat_fd, self.spec.max_bytes, access=mmap.ACCESS_WRITE)

        idx_fd = os.open(
            self.spec.idx_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600
        )
        os.ftruncate(idx_fd, self.spec.idx_bytes)
        idx_mm = mmap.mmap(idx_fd, self.spec.idx_bytes, access=mmap.ACCESS_WRITE)
        idx_ptr = _mmap_base_ptr(idx_mm)
        hdr = _ArenaHeader.from_address(idx_ptr)

        hdr.version = _VERSION
        hdr.ready = 0
        hdr.epoch = 1
        hdr.slot_bytes = 0
        hdr.num_slots = 0
        hdr.num_sets = 0
        hdr.tick = 0
        hdr.magic = _MAGIC

        self._handles = _MmapHandles(
            idx_fd=idx_fd,
            dat_fd=dat_fd,
            idx_mm=idx_mm,
            dat_mm=dat_mm,
            header=hdr,
            slots=ctypes.cast(idx_ptr + _HEADER_SIZE, ctypes.POINTER(_SlotMeta)),
            dat_ptr=_mmap_base_ptr(dat_mm),
        )

    def _try_attach_reader(self) -> bool:
        if not (self.spec.idx_path.exists() and self.spec.dat_path.exists()):
            return False
        idx_size = self.spec.idx_path.stat().st_size
        dat_size = self.spec.dat_path.stat().st_size
        if idx_size < _HEADER_SIZE or dat_size < self.spec.max_bytes:
            return False

        idx_fd = os.open(self.spec.idx_path, os.O_RDONLY)
        idx_mm = mmap.mmap(idx_fd, idx_size, access=mmap.ACCESS_READ)
        idx_ptr = _mmap_base_ptr(idx_mm)
        hdr = _ArenaHeader.from_address(idx_ptr)
        if hdr.magic != _MAGIC or hdr.version != _VERSION:
            idx_mm.close()
            os.close(idx_fd)
            return False

        dat_fd = os.open(self.spec.dat_path, os.O_RDONLY)
        dat_mm = mmap.mmap(dat_fd, dat_size, access=mmap.ACCESS_READ)
        self._handles = _MmapHandles(
            idx_fd=idx_fd,
            dat_fd=dat_fd,
            idx_mm=idx_mm,
            dat_mm=dat_mm,
            header=hdr,
            slots=ctypes.cast(idx_ptr + _HEADER_SIZE, ctypes.POINTER(_SlotMeta)),
            dat_ptr=_mmap_base_ptr(dat_mm),
        )
        return True

    def _init_reader(self) -> None:
        deadline = time.monotonic() + self.spec.init_timeout_s
        while True:
            try:
                if self._try_attach_reader():
                    return
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"SharedRAMHiCache reader timed out waiting for "
                    f"{self.spec.idx_path}"
                )
            time.sleep(0.05)

    def _ensure_geometry_locked(self, page_bytes: int) -> bool:
        hdr = self._handles.header
        if hdr is None:
            return False
        if hdr.ready == 1:
            return page_bytes <= hdr.slot_bytes
        slot_bytes = max(
            self.spec.min_slot_bytes, _align_up(page_bytes, _PAGE_ALIGN)
        )
        num_slots = (self.spec.max_bytes // slot_bytes) & ~(_WAYS - 1)
        if num_slots < _WAYS or num_slots > self.spec.max_slots:
            logger.error(
                "SharedRAMHiCache[%s]: invalid geometry (page=%d, slot=%d, max=%d)",
                self.spec.pool_name,
                page_bytes,
                slot_bytes,
                self.spec.max_bytes,
            )
            return False
        hdr.slot_bytes = slot_bytes
        hdr.num_slots = num_slots
        hdr.num_sets = num_slots // _WAYS
        hdr.ready = 1
        logger.info(
            "SharedRAMHiCache[%s] ready: slot_bytes=%d, num_slots=%d (%.2f GiB)",
            self.spec.pool_name,
            slot_bytes,
            num_slots,
            (num_slots * slot_bytes) / _GIB_BYTES,
        )
        return True

    def clear(self) -> None:
        """Invalidate all cached entries in O(1) by advancing the epoch."""
        with self._lock:
            if self.spec.is_writer and self._handles.header is not None:
                self._handles.header.epoch += 1

    def close(self) -> None:
        """Unmap shared memory and unlink arena files on the writer rank."""
        handles = self._handles
        self._handles = _MmapHandles()
        for mm_obj in (handles.idx_mm, handles.dat_mm):
            if mm_obj is not None:
                mm_obj.close()
        for fd in (handles.idx_fd, handles.dat_fd):
            if fd >= 0:
                os.close(fd)
        if self.spec.is_writer:
            for path in (self.spec.idx_path, self.spec.dat_path):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    def lookup(
        self,
        key_pair: tuple[int, int],
        expected_bytes: int | None = None,
    ) -> tuple[int, int] | None:
        """Lock-free 4-way lookup returning ``(slot_idx, seq)`` or None."""
        hdr = self._handles.header
        if hdr is None or hdr.ready == 0 or hdr.num_sets == 0:
            return None
        h1, h2 = key_pair
        cur_epoch = hdr.epoch
        base = (h1 % hdr.num_sets) * _WAYS
        slots = self._handles.slots
        for way in range(_WAYS):
            idx = base + way
            slot = slots[idx]
            seq1 = slot.seq
            if seq1 == 0 or (seq1 & 1) == 1:
                continue
            if (
                slot.epoch == cur_epoch
                and slot.key_h1 == h1
                and slot.key_h2 == h2
                and (expected_bytes is None or slot.total_bytes == expected_bytes)
                and slot.seq == seq1
                and hdr.epoch == cur_epoch
            ):
                return idx, seq1
        return None

    def read_tensor(
        self,
        key: str,
        target: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Read a single flat page into ``target`` (or a fresh CPU tensor)."""
        hdr = self._handles.header
        if hdr is None or hdr.ready == 0:
            return None
        found = self.lookup(_hash_key(key))
        if found is None:
            return None
        slot_idx, seq_before = found
        cur_epoch = hdr.epoch
        slot = self._handles.slots[slot_idx]
        nbytes = int(slot.total_bytes)
        slot_ptr = self._handles.dat_ptr + slot_idx * hdr.slot_bytes
        if target is not None:
            if target.numel() * target.element_size() != nbytes:
                return None
            out = target
        else:
            out = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
        self._memcpy(int(out.data_ptr()), slot_ptr, nbytes)
        if slot.seq != seq_before or hdr.epoch != cur_epoch:
            return None
        return out

    def write_tensor(self, key: str, value: torch.Tensor) -> bool:
        """Write a single flat tensor page into this arena."""
        if not self.spec.is_writer:
            return True
        src = value.contiguous()
        nbytes = src.numel() * src.element_size()
        hdr = self._handles.header
        if nbytes <= 0 or hdr is None:
            return False
        key_pair = _hash_key(key)
        with self._lock:
            if not self._ensure_geometry_locked(nbytes):
                return False
            base = (key_pair[0] % hdr.num_sets) * _WAYS
            hit_slot, victim_slot = _select_slot_in_set(
                self._handles.slots, base, hdr.epoch, key_pair, set()
            )
            if hit_slot >= 0:
                hdr.tick += 1
                self._handles.slots[hit_slot].last_used = hdr.tick
                return True
            if victim_slot < 0:
                return False
            _stamp_slot_for_write(
                hdr, self._handles.slots[victim_slot], key_pair, nbytes
            )
            slot_ptr = self._handles.dat_ptr + victim_slot * hdr.slot_bytes
        self._memcpy(slot_ptr, int(src.data_ptr()), nbytes)
        with self._lock:
            self._handles.slots[victim_slot].seq += 1
        return True

    def read_chunks_v1(
        self,
        keys: Sequence[str],
        meta: _BufferMeta,
        run_parallel: Callable[[Callable[[_ReadTask], None], Sequence[_ReadTask]], None],
    ) -> list[bool]:
        """Parallel zero-copy read directly into L2 pinned host pointers."""
        results = [False] * len(keys)
        hdr = self._handles.header
        if hdr is None or hdr.ready == 0:
            return results
        tasks: list[_ReadTask] = []
        stride = meta.chunks_per_page
        for idx, key in enumerate(keys):
            base_off = idx * stride
            dst_ptrs = tuple(meta.ptrs[base_off : base_off + stride])
            dst_sizes = tuple(meta.sizes[base_off : base_off + stride])
            if not _validate_chunks(dst_ptrs, dst_sizes):
                continue
            found = self.lookup(_hash_key(key), expected_bytes=sum(dst_sizes))
            if found is not None:
                tasks.append(_ReadTask(idx, found[0], found[1], dst_ptrs, dst_sizes))
        if not tasks:
            return results

        slot_bytes = hdr.slot_bytes
        cur_epoch = hdr.epoch
        slots = self._handles.slots
        dat_ptr = self._handles.dat_ptr

        def _read_one(task: _ReadTask) -> None:
            slot_ptr = dat_ptr + task.slot_idx * slot_bytes
            _copy_chunks(
                self._memcpy, slot_ptr, task.dst_ptrs, task.dst_sizes, to_host=True
            )
            if (
                slots[task.slot_idx].seq == task.seq_before
                and hdr.epoch == cur_epoch
            ):
                results[task.page_idx] = True

        run_parallel(_read_one, tasks)
        return results

    def write_chunks_v1(
        self,
        keys: Sequence[str],
        meta: _BufferMeta,
        run_parallel: Callable[
            [Callable[[_WriteTask], None], Sequence[_WriteTask]], None
        ],
    ) -> list[bool]:
        """Parallel zero-copy write from L2 pinned host pointers into this arena."""
        results = [False] * len(keys)
        if not self.spec.is_writer:
            return [True] * len(keys)
        hdr = self._handles.header
        if hdr is None:
            return results
        tasks = self._claim_v1_writes(keys, meta, results)
        if not tasks:
            return results

        slot_bytes = hdr.slot_bytes
        dat_ptr = self._handles.dat_ptr
        slots = self._handles.slots

        def _write_one(task: _WriteTask) -> None:
            slot_ptr = dat_ptr + task.slot_idx * slot_bytes
            _copy_chunks(
                self._memcpy, slot_ptr, task.src_ptrs, task.src_sizes, to_host=False
            )

        try:
            run_parallel(_write_one, tasks)
        except BaseException:
            with self._lock:
                for task in tasks:
                    slots[task.slot_idx].seq = 0
            raise

        with self._lock:
            for task in tasks:
                slots[task.slot_idx].seq += 1
                for d_idx in task.dup_indices:
                    results[d_idx] = True
        return results

    def _claim_v1_writes(
        self,
        keys: Sequence[str],
        meta: _BufferMeta,
        results: list[bool],
    ) -> list[_WriteTask]:
        hdr = self._handles.header
        if hdr is None:
            return []
        tasks: list[_WriteTask] = []
        claimed: set[int] = set()
        with self._lock:
            pending, seen = self._collect_v1_pending(keys, meta)
            if hdr.ready == 0:
                return tasks
            cur_epoch = hdr.epoch
            slots = self._handles.slots
            for spec in pending:
                dup_list = seen[spec.key_pair]
                base = (spec.key_pair[0] % hdr.num_sets) * _WAYS
                hit_slot, victim_slot = _select_slot_in_set(
                    slots, base, cur_epoch, spec.key_pair, claimed
                )
                if hit_slot >= 0:
                    hdr.tick += 1
                    slots[hit_slot].last_used = hdr.tick
                    for d_idx in dup_list:
                        results[d_idx] = True
                    continue
                if victim_slot < 0:
                    continue
                claimed.add(victim_slot)
                _stamp_slot_for_write(
                    hdr, slots[victim_slot], spec.key_pair, spec.total_bytes
                )
                tasks.append(
                    _WriteTask(
                        tuple(dup_list), victim_slot, spec.src_ptrs, spec.src_sizes
                    )
                )
        return tasks

    def _collect_v1_pending(
        self,
        keys: Sequence[str],
        meta: _BufferMeta,
    ) -> tuple[list[_PendingWrite], dict[tuple[int, int], list[int]]]:
        pending: list[_PendingWrite] = []
        seen: dict[tuple[int, int], list[int]] = {}
        stride = meta.chunks_per_page
        for idx, key in enumerate(keys):
            key_pair = _hash_key(key)
            if key_pair in seen:
                seen[key_pair].append(idx)
                continue
            base_off = idx * stride
            src_ptrs = tuple(meta.ptrs[base_off : base_off + stride])
            src_sizes = tuple(meta.sizes[base_off : base_off + stride])
            total_bytes = sum(src_sizes)
            if not _validate_chunks(src_ptrs, src_sizes) or total_bytes <= 0:
                continue
            if not self._ensure_geometry_locked(total_bytes):
                continue
            seen[key_pair] = [idx]
            pending.append(_PendingWrite(key_pair, total_bytes, src_ptrs, src_sizes))
        return pending, seen


class SharedRAMHiCache(HiCacheStorage):  # type: ignore[misc]
    """Multi-pool TP0-deduplicated shared-memory CPU RAM L3 backend for SGLang."""

    # TP0 writes shared MLA/DSA pools once; TP0..7 read zero-copy.
    requires_rank_local_backup: ClassVar[bool] = False

    def __init__(
        self,
        storage_config: HiCacheStorageConfig | None = None,
        mem_pool_host: Any = None,
    ) -> None:
        """Initialize the multi-pool shared-memory L3 store."""
        if (
            ctypes.sizeof(_ArenaHeader) != _HEADER_SIZE
            or ctypes.sizeof(_SlotMeta) != _SLOT_META_SIZE
        ):
            raise RuntimeError("Unexpected ctypes struct size for SharedRAMHiCache")

        self.storage_config = storage_config
        self.mem_pool_host: _HostMemPoolProtocol | None = None
        self.registered_pools: dict[str, Any] = {}
        self._opts = _parse_options(storage_config)
        self._memcpy: MemcpyFn = _load_memcpy()
        self._cond = threading.Condition(threading.Lock())
        self._state = _RuntimeState(
            executor=ThreadPoolExecutor(
                max_workers=self._opts.num_workers,
                thread_name_prefix="hicache-shm-io",
            )
        )

        # Pre-open default KV arena so v1-only callers work immediately.
        self._get_or_create_arena(PoolName.KV)

        if isinstance(mem_pool_host, _HostMemPoolProtocol):
            self.register_mem_pool_host(mem_pool_host)

        logger.info(
            "Initialized SharedRAMHiCache (%s, tp_rank=%d): kv=%.1f GiB, workers=%d",
            self._opts.arena_prefix,
            self._opts.tp_rank,
            self._opts.default_kv_gb,
            self._opts.num_workers,
        )

    # Lifecycle & host pool registration (v1 + v2)

    def _get_or_create_arena(self, pool_name: str) -> _PoolArena:
        with self._cond:
            arena = self._state.arenas.get(pool_name)
            if arena is not None:
                return arena
        spec = _build_pool_spec(self._opts, pool_name)
        new_arena = _PoolArena(spec, self._memcpy)
        with self._cond:
            existing = self._state.arenas.get(pool_name)
            if existing is not None:
                new_arena.close()
                return existing
            self._state.arenas[pool_name] = new_arena
            return new_arena

    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        """Register the L2 ``HostKVCache`` pool for v1 pointer resolution."""
        with self._cond:
            self.mem_pool_host = (
                mem_pool_host
                if isinstance(mem_pool_host, _HostMemPoolProtocol)
                else None
            )
            if mem_pool_host is not None:
                self.registered_pools[PoolName.KV] = mem_pool_host

    def register_mem_host_pool_v2(
        self,
        host_pool: Any,
        host_pool_name: str,
    ) -> None:
        """Register a named host pool and open its shared or rank-local arena."""
        with self._cond:
            self.registered_pools[host_pool_name] = host_pool
            if host_pool_name == PoolName.KV and isinstance(
                host_pool, _HostMemPoolProtocol
            ):
                self.mem_pool_host = host_pool
        self._get_or_create_arena(host_pool_name)

    def on_host_pools_registered(self) -> None:
        """Validate host pool layout compatibility after registration."""
        with self._cond:
            pool = self.mem_pool_host
        if pool is None:
            return
        layout = getattr(pool, "layout", None)
        if layout is None or layout in _SUPPORTED_LAYOUTS or self._opts.allow_any_layout:
            return
        raise ValueError(
            f"SharedRAMHiCache requires layout in {sorted(_SUPPORTED_LAYOUTS)}, "
            f"got {layout!r}."
        )

    def clear(self) -> bool:
        """Advance shared epoch across all arenas to invalidate cached entries."""
        with self._cond:
            arenas = list(self._state.arenas.values())
        for arena in arenas:
            arena.clear()
        return True

    def close(self) -> None:
        """Drain in-flight ops, stop workers, and release all shared arenas."""
        with self._cond:
            if self._state.closed:
                return
            self._state.closed = True
            while self._state.in_flight > 0:
                self._cond.wait()
            executor = self._state.executor
            self._state.executor = None
            arenas = list(self._state.arenas.values())
            self._state.arenas.clear()
        if executor is not None:
            executor.shutdown(wait=True)
        for arena in arenas:
            arena.close()
        with self._cond:
            self.mem_pool_host = None
            self.registered_pools.clear()

    # Internal concurrency & pointer helpers

    def _enter_op(self) -> bool:
        with self._cond:
            if self._state.closed:
                return False
            self._state.in_flight += 1
            return True

    def _exit_op(self) -> None:
        with self._cond:
            self._state.in_flight -= 1
            if self._state.in_flight == 0:
                self._cond.notify_all()

    def _run_parallel(
        self,
        worker_fn: Callable[[_TaskT], None],
        tasks: Sequence[_TaskT],
    ) -> None:
        total = len(tasks)
        executor = self._state.executor
        if total == 0:
            return
        if executor is None or self._opts.num_workers <= 1 or total == 1:
            for item in tasks:
                worker_fn(item)
            return
        num_chunks = min(self._opts.num_workers, total)
        chunk_size = (total + num_chunks - 1) // num_chunks

        def _run_chunk(chunk: Sequence[_TaskT]) -> None:
            for item in chunk:
                worker_fn(item)

        futures: list[Future[None]] = [
            executor.submit(_run_chunk, tasks[i : i + chunk_size])
            for i in range(0, total, chunk_size)
        ]
        first_exc: BaseException | None = None
        for fut in futures:
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001  # pylint: disable=broad-exception-caught
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def _resolve_buffer_meta(
        self,
        pool: _HostMemPoolProtocol,
        num_pages: int,
        host_indices: torch.Tensor,
    ) -> _BufferMeta | None:
        meta = pool.get_page_buffer_meta(host_indices)
        if meta is None:
            return None
        ptrs = _as_int_list(meta[0])
        sizes = _as_int_list(meta[1])
        if (
            len(ptrs) != len(sizes)
            or len(ptrs) < num_pages
            or len(ptrs) % num_pages != 0
        ):
            return None
        return _BufferMeta(ptrs, sizes, len(ptrs) // num_pages)

    # Interface v2 (hybrid multi-pool contract for HybridHiCacheController)

    def batch_exists_v2(
        self,
        keys: list[str],
        pool_transfers: list[PoolTransfer] | None = None,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> PoolTransferResult:
        """Compute prefix hits across KV and all extra hybrid pools."""
        del extra_info
        if not keys or not self._enter_op():
            return PoolTransferResult(0, {})
        try:
            kv_arena = self._state.arenas.get(PoolName.KV)
            if kv_arena is None:
                return PoolTransferResult(0, {})
            key_hashes = [_hash_key(key) for key in keys]
            kv_pages = self._count_contiguous_hits(kv_arena, key_hashes)
            hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
            final_pages = kv_pages

            for transfer in pool_transfers or []:
                if final_pages == 0:
                    break
                boundary = self._compute_pool_boundary(
                    transfer, key_hashes, kv_pages
                )
                if boundary:
                    hit_count[transfer.name] = boundary
                final_pages = min(final_pages, boundary)

            return PoolTransferResult(final_pages, hit_count)
        finally:
            self._exit_op()

    def _count_contiguous_hits(
        self,
        arena: _PoolArena,
        key_hashes: Sequence[tuple[int, int]],
    ) -> int:
        hits = 0
        for key_pair in key_hashes:
            if arena.lookup(key_pair) is not None:
                hits += 1
            else:
                break
        return hits

    def _compute_pool_boundary(
        self,
        transfer: PoolTransfer,
        key_hashes: Sequence[tuple[int, int]],
        kv_pages: int,
    ) -> int:
        arena = self._state.arenas.get(transfer.name)
        if arena is None:
            return 0
        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            return self._count_contiguous_hits(arena, key_hashes[:kv_pages])
        trailing = max(1, len(transfer.keys) if transfer.keys else 1)
        for prefix_len in range(kv_pages, 0, -1):
            start = max(0, prefix_len - trailing)
            if all(
                arena.lookup(key_hashes[i]) is not None
                for i in range(start, prefix_len)
            ):
                return prefix_len
        return 0

    def batch_get_v2(
        self,
        transfers: list[PoolTransfer],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> dict[str, list[bool]]:
        """Read multi-pool pages in parallel from shared/rank-local RAM arenas."""
        del extra_info
        return self._batch_io_v2(transfers, is_write=False)

    def batch_set_v2(
        self,
        transfers: list[PoolTransfer],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> dict[str, list[bool]]:
        """Write multi-pool pages in parallel into shared/rank-local RAM arenas."""
        del extra_info
        return self._batch_io_v2(transfers, is_write=True)

    def _batch_io_v2(
        self,
        transfers: list[PoolTransfer],
        *,
        is_write: bool,
    ) -> dict[str, list[bool]]:
        results: dict[str, list[bool]] = {}
        if not self._enter_op():
            return {t.name: [False] * len(t.keys or []) for t in transfers}
        try:
            for transfer in transfers:
                results[transfer.name] = self._run_transfer_v2(
                    transfer, is_write=is_write
                )
            return results
        finally:
            self._exit_op()

    def _run_transfer_v2(
        self,
        transfer: PoolTransfer,
        *,
        is_write: bool,
    ) -> list[bool]:
        keys = transfer.keys or []
        if not keys:
            return []
        host_pool = self.registered_pools.get(transfer.name)
        if host_pool is None:
            return [False] * len(keys)
        arena = self._get_or_create_arena(transfer.name)
        if is_write and not arena.spec.is_writer:
            return [True] * len(keys)

        page_size = getattr(host_pool, "page_size", 1) or 1
        host_indices = transfer.host_indices
        if host_indices is None or host_indices.numel() != len(keys) * page_size:
            logger.error(
                "SharedRAMHiCache[%s]: host_indices mismatch (expected=%d, got=%d)",
                transfer.name,
                len(keys) * page_size,
                host_indices.numel() if host_indices is not None else 0,
            )
            return [False] * len(keys)

        # Fast path: zero-copy L2 pointer scatter/gather when pool supports v1 meta.
        if transfer.name == PoolName.KV and isinstance(host_pool, _HostMemPoolProtocol):
            meta = self._resolve_buffer_meta(host_pool, len(keys), host_indices)
            if meta is not None:
                if is_write:
                    return arena.write_chunks_v1(keys, meta, self._run_parallel)
                return arena.read_chunks_v1(keys, meta, self._run_parallel)

        offsets = [int(host_indices[i * page_size].item()) for i in range(len(keys))]
        out = [False] * len(keys)
        work = list(enumerate(zip(keys, offsets, strict=True)))

        def _io_one(item: tuple[int, tuple[str, int]]) -> None:
            idx, (key, page_offset) = item
            if is_write:
                data_page = host_pool.get_data_page(page_offset, flat=True)
                out[idx] = arena.write_tensor(key, data_page)
            else:
                dummy = host_pool.get_dummy_flat_data_page()
                data_page = arena.read_tensor(key, dummy)
                if data_page is not None:
                    host_pool.set_from_flat_data_page(page_offset, data_page)
                    out[idx] = True

        self._run_parallel(_io_one, work)
        return out

    # Interface v1 (single-pool zero-copy contract)

    def batch_exists(
        self,
        keys: Sequence[str],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> int:
        """Return the number of contiguous prefix hits in the KV arena."""
        del extra_info
        if not keys or not self._enter_op():
            return 0
        try:
            arena = self._state.arenas.get(PoolName.KV)
            if arena is None:
                return 0
            return self._count_contiguous_hits(
                arena, [_hash_key(key) for key in keys]
            )
        finally:
            self._exit_op()

    def batch_get_v1(
        self,
        keys: Sequence[str],
        host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[bool]:
        """Copy cached KV pages from shared RAM directly into L2 host buffers."""
        del extra_info
        num_pages = len(keys)
        if num_pages == 0 or not self._enter_op():
            return [False] * num_pages
        try:
            pool = self.mem_pool_host
            arena = self._state.arenas.get(PoolName.KV)
            if pool is None or arena is None:
                return [False] * num_pages
            meta = self._resolve_buffer_meta(pool, num_pages, host_indices)
            if meta is None:
                return [False] * num_pages
            return arena.read_chunks_v1(keys, meta, self._run_parallel)
        finally:
            self._exit_op()

    def batch_set_v1(
        self,
        keys: Sequence[str],
        host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[bool]:
        """Copy KV pages from L2 host buffers into shared RAM on TP0."""
        del extra_info
        num_pages = len(keys)
        if num_pages == 0:
            return []
        if not self._enter_op():
            return [False] * num_pages
        try:
            pool = self.mem_pool_host
            arena = self._get_or_create_arena(PoolName.KV)
            if pool is None:
                return [False] * num_pages
            meta = self._resolve_buffer_meta(pool, num_pages, host_indices)
            if meta is None:
                return [False] * num_pages
            return arena.write_chunks_v1(keys, meta, self._run_parallel)
        finally:
            self._exit_op()

    # Legacy v0 ABC methods

    def exists(self, key: str) -> bool:
        """Return True if ``key`` is currently stored in the KV arena."""
        if not self._enter_op():
            return False
        try:
            arena = self._state.arenas.get(PoolName.KV)
            return arena is not None and arena.lookup(_hash_key(key)) is not None
        finally:
            self._exit_op()

    def get(
        self,
        key: str,
        target_location: Any = None,
        target_sizes: Any = None,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> torch.Tensor | None:
        """Retrieve a cached KV page into ``target_location`` or a new tensor."""
        del target_sizes, extra_info
        if not self._enter_op():
            return None
        try:
            arena = self._state.arenas.get(PoolName.KV)
            if arena is None:
                return None
            target = target_location if isinstance(target_location, torch.Tensor) else None
            return arena.read_tensor(key, target)
        finally:
            self._exit_op()

    def batch_get(
        self,
        keys: Sequence[str],
        target_locations: Sequence[Any] | None = None,
        target_sizes: Any = None,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[torch.Tensor | None]:
        """Retrieve a batch of cached KV pages via the legacy v0 API."""
        del target_sizes
        locs: Sequence[Any] = (
            target_locations if target_locations is not None else [None] * len(keys)
        )
        return [
            self.get(key, loc, extra_info=extra_info)
            for key, loc in zip(keys, locs, strict=False)
        ]

    def set(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        key: str,
        value: Any = None,
        target_location: Any = None,
        target_sizes: Any = None,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> bool:
        """Store a single KV tensor page via the legacy v0 API."""
        del target_location, target_sizes, extra_info
        if not isinstance(value, torch.Tensor) or not self._enter_op():
            return False
        try:
            return self._get_or_create_arena(PoolName.KV).write_tensor(key, value)
        finally:
            self._exit_op()

    def batch_set(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        keys: Sequence[str],
        values: Sequence[Any] | None = None,
        target_locations: Any = None,
        target_sizes: Any = None,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> bool:
        """Store a batch of KV tensor pages via the legacy v0 API."""
        del target_locations, target_sizes
        if values is None:
            return False
        return all(
            self.set(key, val, extra_info=extra_info)
            for key, val in zip(keys, values, strict=False)
        )