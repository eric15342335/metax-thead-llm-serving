# GLM-5.3-Flash live endpoint stats (2026-12-02, port 30253)

This folder records a read-only status check of the production GLM-5.3-Flash server, reached through SSH port `30253`, on 2026-12-02 at about 10:06 UTC. GLM-5.3-Flash is a large language model. Here it runs with 8-bit integer weights (`w8a8-int8`) on 8 MetaX C550 GPUs under SGLang, the inference server program. All times are UTC.

The raw responses are in [`raw-30253/`](raw-30253/). [`raw-30253/requests.tsv`](raw-30253/requests.tsv) lists each request with its HTTP status code, response size in bytes and file name. Every figure below names the raw file it came from. Numbers marked "computed" are arithmetic on those figures.

Words used throughout:

- A **token** is a piece of a word. The model reads and writes text as tokens.
- A request's **context** is every token it holds at once: its prompt plus the output generated so far.
- The **KV cache** is the attention data (keys and values) the model keeps for each context token so it does not recompute it. SGLang stores it in a fixed **GPU token pool** with one slot per token.
- A **rank** is one of the 8 GPU worker processes, labelled `tp_rank` 0 to 7 in the metrics.
- A **counter** only grows from server start. A **gauge** shows the value at the moment of reading.

## What was requested and how

Only HTTP GET requests were sent. GET is the HTTP method for reading. The check first fetched `/openapi.json`, the server's machine-readable list of its routes, and picked endpoints from it. That file lists 80 routes, and 38 of them accept GET. `/metrics` and `/openapi.json` are served too but are not in that list.

Requests sent (20), in the order of `requests.tsv`:

| Endpoint | HTTP code | Bytes | File | What came back |
| --- | --- | --- | --- | --- |
| `/openapi.json` | 200 | 181,488 | `openapi.json` | route list (80 routes) |
| `/health` | 200 | 0 | `health.out` | empty body; code 200 means healthy |
| `/ping` | 200 | 0 | `ping.out` | empty body |
| `/` | 200 | 19 | `x_root.out` | `"SGLang is running"` |
| `/get_model_info` | 200 | 1,447 | `get_model_info.out` | model name, path and output parsers |
| `/model_info` | 200 | 1,447 | `model_info.out` | same bytes as `get_model_info.out` |
| `/get_server_info` | 200 | 32,954 | `get_server_info.out` | every server setting, plus memory and startup figures |
| `/server_info` | 200 | 32,954 | `server_info.out` | same bytes as `get_server_info.out` |
| `/get_load` | 200 | 113 | `get_load.out` | current request and token counts |
| `/v1/loads` | 200 | 1,112 | `v1_loads.out` | load, memory and pool figures with a timestamp |
| `/v1/models` | 200 | 193 | `v1_models.out` | one model, `max_model_len` 262,144 |
| `/v1/models/glm-5.3-flash-w8a8-int8-v2` | 200 | 166 | `v1_models_glm-5.3-flash-w8a8-int8-v2.out` | the same model entry |
| `/metrics` | 200 | 299,620 | `metrics.out` | Prometheus text: one line per counter or gauge |
| `/weight_version` | 404 | 168 | `weight_version.out` | route is deprecated; use `/model_info` |
| `/get_weight_version` | 404 | 168 | `x_get_weight_version.out` | same message |
| `/is_scaling_elastic_ep` | 404 | 64 | `x_is_scaling_elastic_ep.out` | elastic expert parallelism (resizing how the model's expert layers are spread over GPUs) is not enabled |
| `/list_external_corpora` | 400 | 97 | `x_list_external_corpora.out` | n-gram speculative decoding (drafting tokens from previously seen text) is not enabled |
| `/hicache/storage-backend` | 400 | 146 | `x_hicache_storage-backend.out` | needs an admin API key (a password for admin routes); the server was started without one |
| `/get_remote_instance_transfer_engine_info` | 400 | 57 | `x_get_remote_instance_transfer_engine_info.out` | `Missing or invalid rank parameter`; not retried |
| `/api/tags` | 200 | 315 | `x_api_tags.out` | a second model list format; one model |

The three pairs marked "same bytes" were compared with `cmp` and are byte-identical. The server's own counters agree with this list: in `metrics.out`, `sglang:http_requests_total` shows exactly 1 call each to `/openapi.json`, `/ping`, `/get_model_info`, `/get_server_info`, `/get_load`, `/v1/loads` and `/v1/models/{model:path}`. These are this check's calls made before `/metrics` was read.

GET routes not called (20). The reasons come from each route's description in `openapi.json`; `requests.tsv` does not record them.

- They change server state: `/flush_cache` ("Flush the radix cache"), `/clear_hicache_storage_backend` (deprecated GET form of a cache-clearing POST), `/start_profile`, `/stop_profile`, `/set_trace_level`, `/freeze_gc`, `/start_expert_distribution_record` (also clears the previous record), `/stop_expert_distribution_record`, `/dump_expert_distribution_record`, `/release_memory_occupation` (releases GPU memory), `/resume_memory_occupation`, `/slow_down` ("Slow down the system deliberately. Only for testing."), `/open_session`, `/close_session`, `/configure_logging`.
- They make the server do work: `/health_generate` sends a request that generates one token, and `/weights_checker` ("Check Weights") makes the server check its loaded weights.
- They need input this check did not have: `/get_weights_by_name` takes a request body naming a weight, and `/v1/responses/{response_id}` needs the ID of an earlier response. `/remote_instance_transfer_engine_info` is the current name of `/get_remote_instance_transfer_engine_info`, which already returned 400 for lack of a `rank` value.

The other 42 routes have no GET method; they take POST or PUT, for example `/v1/chat/completions`, `/generate` and `/update_weights_from_disk`. They send work to the model or change the server, so this GET-only check skipped them.

## Live state at 10:06:03 UTC

The time is the `timestamp` in `v1_loads.out` (`2026-12-02T10:06:03.532802+00:00`).

- The server reported status `ready` (`get_server_info.out`, `status`) and `/health` returned 200.
- 0 requests were running and 0 were waiting (`v1_loads.out` `num_running_reqs` and `num_waiting_reqs`; `get_load.out` `num_reqs` and `num_waiting_reqs`; `metrics.out` `sglang:num_running_reqs` and `sglang:num_queue_reqs`). Token usage and generation throughput were both 0.0 (`v1_loads.out`).
- GPU token pool: 0 slots in use by running requests, 486,144 slots holding cached prompt prefixes, and 3,520 free slots. These add up to the full 489,664 (`metrics.out` `sglang:kv_used_tokens`, `sglang:kv_evictable_tokens`, `sglang:kv_available_tokens`). A **prefix cache** keeps the KV cache of finished requests so a later request that starts with the same text can reuse it. SGLang calls its prefix cache the **radix cache**, after the tree it uses to index prefixes. Computed: 99.28% of the pool held reusable cache.
- RAM tier: 4,247,424 of 4,896,704 token slots were in use, 86.74% (computed) (`metrics.out` `sglang:hicache_host_used_tokens`, `sglang:hicache_host_total_tokens`). **HiCache** is SGLang's second cache level in CPU RAM, called the **RAM tier** or host tier here. When the GPU pool evicts a cached prefix, a copy can stay in RAM and be copied back later.
- Recurrent-state slots: 0 in use, 95 holding cached states, 37 free, 132 in total (`metrics.out` `sglang:mamba_used_tokens`, `sglang:mamba_evictable_tokens`, `sglang:mamba_available_tokens`; `max_mamba_cache_size` 132 in `get_server_info.out`). Some layers of this model keep one fixed-size running state per request instead of per-token KV data, and SGLang stores those states in this separate pool.

## Server settings

From `get_server_info.out` unless another file is named.

| Setting | Value | Meaning |
| --- | --- | --- |
| `version` | `0.5.19+512ddff883.maca3.10.1.13` | SGLang build (also in `v1_loads.out`) |
| `accelerator`, `num_accelerators` | MetaX C550, 8 | from `v1_loads.out` |
| `served_model_name`, `model_type` | `glm-5.3-flash-w8a8-int8-v2`, `glm5_next` | also in `get_model_info.out` |
| `model_path` | `/root/deepseek-w8a8/model-ram-glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache-20261202-054903` | where the server loaded the weights from; the `model-ram` name marks the checkpoint copy staged in RAM under `/root/` |
| `context_length` | 262,144 | most tokens one request may hold, prompt plus output |
| `max_req_input_len` | 262,138 | longest accepted prompt |
| `tp_size` | 8 | tensor parallelism: each layer's weights are split across the 8 GPUs |
| `dcp_size` | 1 | decode context parallelism (DCP) is off; DCP would split each request's KV cache across GPUs |
| `pp_size`, `dp_size`, `ep_size` | 1, 1, 1 | no pipeline, data or expert parallelism |
| `max_running_requests` | 128 set, 26 in effect | `effective_max_running_requests_per_dp` 26 in `internal_states`; `max_running_requests` 26 in `v1_loads.out` |
| `max_total_num_tokens` | 489,664 | GPU token pool size; equals 7,651 pages of 64 tokens (`metrics.out` `sglang:num_pages`, `sglang:page_size`) |
| `kv_cache_dtype` | `bfloat16` | number format of the KV cache |
| `mem_fraction_static` | 0.78 | share of GPU memory SGLang reserves for weights and the KV cache |
| `chunked_prefill_size`, `max_prefill_tokens` | 4,096, 16,384 | **prefill** is the pass that reads the prompt; long prompts are read 4,096 tokens per step |
| `schedule_policy` | `fcfs` | first come, first served |
| `disable_radix_cache` | false | prefix cache on |
| `enable_hierarchical_cache`, `hicache_ratio` | true, 10.0 | RAM tier on, sized at 10 times the GPU pool |
| `hicache_write_policy` | `write_through` | cache entries are copied to RAM as they are written |
| `hicache_storage_backend` | null | no third cache level on disk |
| `speculative_algorithm` | EAGLE, 2 steps, top-k 1, 3 draft tokens | **speculative decoding**: a small draft model proposes the next few tokens and the main model checks them in one pass |
| `cuda_graph_config.decode` | backend `full`, batch sizes 1, 2, 4, 8, 16, 32, 64, 96, 128 | a **CUDA graph** records a GPU step once and replays it, which cuts launch overhead; prefill graphs are `disabled` |
| `reasoning_parser`, `tool_call_parser` | `glm45`, `glm47` | split the model's thinking text and tool calls out of its reply |
| `host`, `port` | `127.0.0.1`, 8000 | listens only inside the server |
| `api_key`, `admin_api_key` | null, null | no key required; admin routes disabled |

Memory per GPU, rank 0, as SGLang reports it in GB (`get_server_info.out` `memory_usage`): weights 38.271, KV cache 5.8, CUDA graphs 2.695 (target verify) + 0.156 (draft decode) + 0.213 (draft extend), free at startup 9.651. `metrics.out` shows weights of 38.270 to 38.271 GB and a KV cache of 5.7997 GB on every rank.

The startup log of this server process explains the cap of 26 running requests: `max_running_requests is capped to 26 by the mamba state cache (max_mamba_cache_size=132, 5 state slots per request)`. That line is in [`../20261202-glm53-hicache-ratio-ladder/raw-30253/sglang-logs/sglang-20261202-063340.log`](../20261202-c550-glm-5.3-flash-hicache-ratio-ladder/raw-30253/sglang-logs/sglang-20261202-063340.log), lines 337 to 348, once per rank. The log is git-ignored and stays on disk.

## Counters since start

The server finished starting at 06:35:43 (`Application startup complete.` at line 543 of the same startup log). From then to 10:06:03.53 is 3 h 30 min 20.5 s, or 12,620.5 s (computed). The counters below assume no restart in between. Supporting this, the startup timings in `metrics.out` (`sglang:startup_time_seconds`: `load_weight` 29.760, `scheduler_e2e` 97.083, `tokenizer_e2e` 110.372 s) match the ones the log printed at 06:35:43 on line 539 (`load_weight=29.76`, `scheduler_e2e=97.08`, `tokenizer_e2e=110.37`).

All figures are from `metrics.out`.

| What | Value | Metric |
| --- | --- | --- |
| Requests finished | 2,934: 714 non-streaming, 2,220 streaming | `sglang:num_requests_total` |
| Chat requests | 2,401 to `/v1/chat/completions` (2,399 returned 200, 2 returned 400) | `sglang:http_requests_total`, `sglang:http_responses_total` |
| Responses-API requests | 535 to `/v1/responses`, all 200 | same |
| Aborted requests | 20 | `sglang:num_aborted_requests_total` |
| Structured-output requests | 41 | `sglang:num_so_requests_total` |
| `/health` checks | 674: 671 returned 200, 2 returned 503, 1 was in progress | `sglang:http_responses_total`, `sglang:http_requests_active` |
| Prompt tokens | 22,202,862: 7,655,267 non-streaming, 14,547,595 streaming | `sglang:prompt_tokens_total` |
| Prompt tokens served from cache | 12,342,656 (55.59%): GPU pool 10,609,792 (47.79%), RAM tier 1,732,864 (7.80%) | `sglang:cached_tokens_total` |
| Prompt tokens computed | 9,860,206 (44.41%) | `sglang:uncached_prompt_tokens_histogram_sum` |
| Generated tokens | 1,928,365: 504,570 non-streaming, 1,423,795 streaming | `sglang:generation_tokens_total` |
| Speculative verify steps | 755,488 | `sglang:spec_verify_calls_total` |
| CUDA graph use | 175,700 decode passes ran as graphs on each rank; 4,503 prefill passes ran without graphs (rank 0) | `sglang:cuda_graph_passes_total` |

A **streaming** request receives its reply piece by piece as it is generated. A **structured-output** request forces the reply into a format such as a JSON schema. The 2,399 successful chat requests plus the 535 responses-API requests make 2,934, which matches the finished-request count. Cached plus computed prompt tokens add up to the 22,202,862 total. The percentages are shares of that total (computed).

Per-request averages (computed, histogram sum divided by count):

- Prompt length 7,567.4 tokens; output length 657.2 tokens.
- **Time to first token** (TTFT, the wait from arrival to the first output token): 6.053 s overall, 2.860 s non-streaming, 7.080 s streaming (`sglang:time_to_first_token_seconds`).
- End-to-end latency: 21.418 s overall, 13.793 s non-streaming, 23.871 s streaming (`sglang:e2e_request_latency_seconds`).
- Inter-token latency, the gap between output tokens: 24.05 ms (`sglang:inter_token_latency_seconds`).
- Speculative decoding accepted 2.547 tokens per verify step on average (`avg_spec_accept_length` 2.5468806 in `get_server_info.out`; `speculative.accept_length` in `v1_loads.out`). Generated tokens divided by verify steps gives 2.552 (computed).

RAM-tier traffic:

- 88,901,632 KV tokens were copied from GPU to RAM (`sglang:hicache_backup_tokens_total{pool="kv"}`), and 1,951,744 were copied back to the GPU (`sglang:load_back_tokens_total{pool="kv"}`).
- Eviction freed 87,555,072 GPU slots (`sglang:evicted_tokens_total`). 0 tokens were dropped without a RAM copy (`sglang:hicache_dropped_tokens_total`, both pools).
- Bytes moved: 1,721,266,110,464 to RAM (1,721.3 GB) and 129,204,256,768 back (129.2 GB) (`sglang:hicache_backup_bytes_total`, `sglang:load_back_bytes_total`). The metric help text says bytes divided by copy time gives the speed while copying. With 282.115 s and 24.939 s of copy time (`sglang:hicache_backup_duration_seconds_sum`, `sglang:load_back_duration_seconds_sum`), that is 6.10 GB/s to RAM and 5.18 GB/s back (computed).

## Max aggregate context in parallel

This is the most context all running requests can hold at the same time.

- The GPU token pool has 489,664 slots (`get_server_info.out` `max_total_num_tokens`; `v1_loads.out` `token_capacity`; `metrics.out` `sglang:max_total_num_tokens`). All running requests share it, so their contexts together cannot exceed 489,664 tokens. Cached prefixes from finished requests (486,144 slots at 10:06) are evicted when running requests need the room, so they do not lower this ceiling.
- At most 26 requests run at once (see Server settings).
- `dcp_size` is 1, so there is no decode context parallelism. Each GPU stores the KV cache of every token, and the 8 GPUs do not multiply the pool. `metrics.out` shows the same 489,664 on each of the 8 ranks.

| Case | Context per request | Context in flight |
| --- | --- | --- |
| 26 requests, even split | 489,664 ÷ 26 = 18,833.2 tokens; in whole 64-token pages, 294 pages = 18,816 tokens each, with 7 pages left over | 489,664 |
| 1 request at the 262,144 limit | that request uses 53.54% of the pool; the other 25 share the remaining 227,520 tokens, 9,100.8 each | 489,664 |
| 26 requests at the 262,144 limit (nominal) | 262,144 | 26 × 262,144 = 6,815,744, which is 13.92 times the pool; the pool covers 7.18% of it |

All numbers in the table are computed from 489,664, 26 and 262,144. Only one request can be at the 262,144 limit at a time, because two would need 524,288 slots.

The RAM tier (4,896,704 token slots) does not add running context. A running request reads its KV cache from GPU memory, so a prefix held in RAM must be copied back into the GPU pool before the request can use it. Those copies are the load-back counts above.

## What the raw files do not show

- The start time 06:35:43 and the reason for the 26-request cap come from the startup log in the ratio-ladder folder. The raw files in this folder do not contain them. That the server did not restart after 06:35:43 is an assumption; the matching startup timings support it.
- `requests.tsv` has no per-request times. Only `v1_loads.out` carries an exact timestamp.
- `v1_loads.out` reports `total_prefill_uncached_tokens` 7,002,303. This does not match the 9,860,206 uncached prompt tokens or the 9,967,744 of `sglang:prefill_effective_tokens_total{mode="input"}` in `metrics.out`, and the raw files do not explain the difference.
- The RAM-tier byte counters carry no rank label, so the raw files do not say whether they count one rank or all 8.
