# SharedRAMHiCache: setup and use

[`shared_ram_hicache.py`](../../lib/shared_ram_hicache.py) is an L3 storage backend for SGLang's hierarchical KV cache (HiCache). It stores evicted KV pages in host RAM under `/dev/shm` so repeated prompt prefixes can be loaded back instead of prefilled again. The GLM-5.3-Flash v3 SGLang profile uses it.

An older, never-deployed draft of the same class, `pageable_ram_hicache.py`, hit the same 12 December hang (see [Troubleshooting](#troubleshooting)). It has been removed; commit `fbd19f8` holds the last copy.

## How it fits into SGLang

HiCache has three tiers:

| Tier | Where | Set by |
|---|---|---|
| L1 | GPU memory | `--mem-fraction-static` |
| L2 | Pinned host RAM, private to each TP rank | `--hicache-size` (GB per rank) or `--hicache-ratio` |
| L3 | This backend: `/dev/shm` files shared by all ranks, plus per-rank RAM | `--hicache-storage-backend dynamic` and its extra config |

SGLang handles all scheduling; the backend only answers three kinds of call:

1. On startup, SGLang imports `module_path`, instantiates `class_name(storage_config)` once per TP process, and registers each host memory pool (`register_mem_pool_host` for KV, `register_mem_host_pool_v2` for the DSA indexer and Mamba). The backend creates its store for each pool then.
2. On read (prefetch), SGLang takes the part of a prompt missing from L1 and L2, hashes each 64-token page into a key, and asks every rank via `batch_exists` / `batch_exists_v2` how many leading pages it holds. The ranks agree on the smallest count, `batch_get_v1` (KV) and `batch_get_v2` (other pools) copy those pages into L2, and SGLang moves them to the GPU.
3. On write (backup), a background thread saves pages after prefill with `batch_set_v1` / `batch_set_v2`. Only TP0 writes the shared pools; every rank writes its own Mamba state.

The backend uses two kinds of store:

- Shared arena (`_SharedMmapArena`) for KV and the indexer: one `.data` file and one `.meta` file in `shm_dir`, mapped by all 8 ranks. A key's hash picks a 4-slot bucket, and full buckets overwrite slots in turn. Each slot carries a generation counter that stays odd during a write, so readers detect a mid-read change and treat it as a miss.
- Local pool (`_LocalPageablePool`) for Mamba state: an in-process dictionary per rank with least-recently-used eviction, since Mamba state differs by rank.

## Requirements

- Linux and SGLang 0.5.21 (the MetaX image used by the GLM SGLang profiles).
- `--enable-hierarchical-cache` with a `page_first` or `page_first_direct` host layout (`--hicache-io-backend direct` selects `page_first_direct`).
- Enough `/dev/shm` space and free RAM for the budgets below. The backend checks both at startup and refuses to start if either falls short.

## 1. Put the file on the server

`dsctl.sh` starts SGLang with `python -m sglang.launch_server` from `/root/deepseek-w8a8`, so Python can import any module placed in that directory. `bootstrap.sh` does not copy this file yet; copy it by hand after every change:

```bash
scp shared_ram_hicache.py <server>:/root/deepseek-w8a8/
```

Check that the Python interpreter `dsctl.sh` uses for SGLang can import it:

```bash
cd /root/deepseek-w8a8 && "$PYTHON" -c 'import shared_ram_hicache; print(shared_ram_hicache.__file__)'
```

## 2. Configure SGLang

Flags from [`glm-5.3-flash-w8a8-int8-v3-sglang.env`](../../serve/c550/models/glm-5.3-flash-w8a8-int8-v3-sglang.env):

```bash
--enable-hierarchical-cache
--hicache-storage-backend dynamic
--hicache-storage-backend-extra-config '{"backend_name":"shared_ram_hicache.SharedRAMHiCache","module_path":"shared_ram_hicache","class_name":"SharedRAMHiCache","interface_v1":1,@L3_SIZES@,"num_workers":8,"shm_dir":"/dev/shm/hicache-l3-shm"}'
--hicache-storage-prefetch-policy timeout
```

`dsctl.sh start` replaces `@L3_SIZES@` with the three required size keys and `headroom_gb` (see [Size it](#3-size-it)).

Keys SGLang reads:

| Key | Meaning |
|---|---|
| `backend_name`, `module_path`, `class_name` | Which module and class to load. All three are required for `dynamic`. |
| `interface_v1` | `1` makes SGLang use `batch_get_v1` / `batch_set_v1` for KV (zero-copy into L2). Keep it at 1. |

Keys this backend reads (`_parse_options`):

| Key | Default | Meaning |
|---|---|---|
| `max_memory_gb` | required | This sets the size of the shared KV arena in GiB. |
| `extra_shared_memory_gb` | required | This sets the size of each other shared pool in GiB (the indexer on GLM-5.3). |
| `rank_local_memory_gb` | required | This sets the size of each local pool in GiB per rank (Mamba). |
| `num_workers` | 8 | Copy threads per rank |
| `shm_dir` | `/dev/shm/hicache-l3-shm` | Directory for the arena files |
| `key_prefix` | `<model name>:dp<dp rank>` | Prefix for arena file names; different models never share files |
| `allow_any_layout` | false | Skip the host-layout check (not recommended) |
| `headroom_gb` | 0 | The backend keeps this much RAM free in GiB when checking each pool. |

`--hicache-storage-prefetch-policy` controls what a request does while L3 pages load: `wait_complete` waits for all pages, `timeout` gives up after about 1 s + 0.25 s per 1,024 tokens, and `best_effort` takes whatever has arrived. `timeout` is safer while testing the backend: if a load never finishes, the request still runs.

## 3. Size it

How the backend accounts for memory (shown in GiB; the config keys are in GiB too):

```
/dev/shm   >= max_memory_gb + extra_shared_memory_gb            (shared arenas, stored once)
host RAM   >= that, minus what is already written to /dev/shm,
              + TP size × rank_local_memory_gb                  (Mamba, one copy per rank)
```

Set `L3_GIB` in the model profile under `serve/c550/models/`. The [GLM-5.3-Flash v3 profile](../../serve/c550/models/glm-5.3-flash-w8a8-int8-v3-sglang.env) sets a total of 464 GiB. To override it for one launch, run `L3_GIB=464 ./dsctl.sh start glm-5.3-flash-w8a8-int8-v3-sglang` with the desired total.

`dsctl.sh` splits the total in the ratio 230:57:33 for KV, the indexer and each rank's Mamba pool. It divides the total by `287 + 33 × TP`, multiplies by 57 for the indexer and by 33 for each rank, and rounds each result down to whole GiB. KV gets the remainder. At TP8, 464 GiB gives 200 GiB for KV, 48 GiB for the indexer and 27 GiB per rank.

To remeasure after a model or runtime change, keep the checkpoint staged in RAM and fill L2 and L3. Read `memory.max` and `memory.current` under `/sys/fs/cgroup/` and subtract the latter from the former. Convert the difference to GiB and add the amount above 50 GiB to the current `L3_GIB`, rounding down. If less than 50 GiB is free, reduce the total by the shortfall. Update the profile and check the headroom again with both caches full.

`L3_HEADROOM_GIB` defaults to 50. `dsctl.sh` passes it as `headroom_gb`. As each pool registers, the backend checks the cumulative RAM needed against the cgroup limit less `anon`, `shmem` and `slab` from `memory.stat`, or host `MemAvailable` if the limit is unavailable. It subtracts the headroom from that allowance and refuses startup if the pools exceed it.

Check before starting:

```bash
df -h /dev/shm
free -g
du -sh /dev/shm/*        # old caches, e.g. /dev/shm/hicache-l3 from the file backend, count against both
```

The files are sparse and only use RAM as pages are written. The backend runs its capacity check at startup so the server does not fail later with `SIGBUS` once the cache fills.

## 4. Start and check

```bash
./dsctl.sh start glm-5.3-flash-w8a8-int8-v3-sglang
```

In the server log, each rank should print:

```
Initialized SharedRAMHiCache (<prefix>:tp0): max_kv_gb=200.0, extra_shared_gb=48.0, rank_local_gb=27.0, workers=8, shm_dir=/dev/shm/hicache-l3-shm
SharedRAMHiCache(tp0): pool <pool> needs ... GiB shared + 0.0 GiB local; totals ...
```

Expect one "needs" line per pool. Each shared pool also creates one `.data` file and one `.meta` file, named from `key_prefix` and the pool name:

```bash
ls -lh /dev/shm/hicache-l3-shm/     # apparent size: the full budget
du -sh /dev/shm/hicache-l3-shm/     # real use; grows as the cache fills
```

To verify L3, send the same long prompt a few times so it gets written to L3; the production write policy (`write_through_selective`) only backs up reused pages. Restart the server to clear L1 and L2 while keeping the L3 files, then send the prompt once more. Time to first token should drop, and the Prometheus counters `sglang:storage_prefetch_hit_tokens_total` and `sglang:prefetched_tokens_total` should rise.

The files survive a restart and are reused if their size and header still match, so L3 stays warm. To empty L3, stop the server first, then delete the files in `shm_dir`.

## Troubleshooting

| What you see | Meaning | What to do |
|---|---|---|
| Startup fails with `SharedRAMHiCache: ... needs N GiB but only M GiB is available, of which ...` | The pools exceed the available space in `/dev/shm` or the RAM budget after headroom. | Free space in `/dev/shm` or lower `L3_GIB`. |
| `SharedRAMHiCache(tpN): read of N kv pages failed; reporting misses` with a traceback | A storage call raised an exception; the backend reported a miss and kept the rank running | Read the traceback; serving continues without those L3 hits |
| All schedulers at ~99% CPU, GPUs idle, no responses | The 12 December hang | Capture `py-spy dump --native --pid <PID>` for every scheduler before restarting, then fall back to the `-nol3` profile |
| L3 hit counters stay at 0 | Pages were never written, or were evicted before reuse | Check that `du` on `shm_dir` grows, and check the write policy |

## Known limits

From the 12 December code review (local copy at `.planning/workspace/shared-ram-hicache-investigation.md`, not in git):

- Shared-arena eviction takes slots in turn and ignores recency. KV and indexer pages are evicted separately, so a long prefix can lose a single page and stop matching, and hit rate can drop well before the arena is nominally full.
- `batch_exists_v2` can report a prefix that ends where no Mamba state is stored; SGLang then discards that prefetch.
- Shared writes are serialised by one lock per arena, and every hit page costs one thread-pool task.

## Official SGLang docs

- [HiCache System Design and Optimization](https://docs.sglang.io/docs/advanced_features/hicache_design.md): tiers, prefetch and write policies.
- [HiCache Best Practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices.md): the `dynamic` backend and `interface_v1`.
- [Runtime attach/detach of a storage backend](https://docs.sglang.io/docs/advanced_features/hicache_storage_runtime_attach_detach.md).

These pages describe current SGLang, not 0.5.21 exactly, and do not list the v2 methods (`batch_exists_v2`, `register_mem_host_pool_v2`, ...). For those, read `python/sglang/srt/mem_cache/hicache_storage.py` and `python/sglang/srt/managers/cache_controller.py` at the [v0.5.21 tag](https://github.com/sgl-project/sglang/tree/v0.5.21).
