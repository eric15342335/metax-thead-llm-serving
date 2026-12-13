# DeepSeek 0731 comprehensive benchmark

Date: 13 November 2026, 16:30 to 17:30 (Asia/Shanghai). Instance: SSH port 31468, eight MetaX C550 64 GB GPUs, MetaX vLLM 0.28.0, model `deepseek-v4-flash-0731-w8a8` (W8A8 weights, BF16 KV cache), TP8, context 1,048,576, served from the RAM copy with the tuned profile (`GPU_MEM_UTIL=0.90`, `MAX_NUM_SEQS=384`, `--async-scheduling`, `--max-num-batched-tokens 4096`).

Result: output scales to 3,815 tok/s at 384 clients with no preemptions, while each client slows from 63 to 10 tok/s. A single client decodes at 58 to 66 tok/s at every prompt length up to 1M tokens; what grows is prefill, from 0.4 s at 4K tokens to 625 s at 1M. With two or four long prompts at once, prefill of one request stalls the decode of the others.

## Short prompts, 512-token answers

Every request hit the 512-token cap, so these runs measure decode of reasoning text. Per-client tok/s is total output divided by clients.

<table>
  <thead>
    <tr><th rowspan="2">Clients</th><th colspan="2">Output tok/s</th><th colspan="2">TTFT (s)</th><th rowspan="2">TPOT p50 (ms)</th><th rowspan="2">Latency p50 (s)</th></tr>
    <tr><th>Total</th><th>Per client</th><th>p50</th><th>p95</th></tr>
  </thead>
  <tbody align="right">
    <tr><td>1</td><td>63</td><td>63.0</td><td>0.17</td><td>0.20</td><td>15.5</td><td>8.1</td></tr>
    <tr><td>2</td><td>118</td><td>59.0</td><td>0.25</td><td>0.36</td><td>16.5</td><td>8.7</td></tr>
    <tr><td>4</td><td>216</td><td>54.0</td><td>0.33</td><td>0.36</td><td>17.9</td><td>9.5</td></tr>
    <tr><td>8</td><td>376</td><td>47.0</td><td>0.50</td><td>0.50</td><td>20.4</td><td>10.9</td></tr>
    <tr><td>16</td><td>632</td><td>39.5</td><td>0.29</td><td>0.46</td><td>24.7</td><td>12.9</td></tr>
    <tr><td>32</td><td>998</td><td>31.2</td><td>0.47</td><td>0.60</td><td>31.0</td><td>16.4</td></tr>
    <tr><td>64</td><td>1,586</td><td>24.8</td><td>0.38</td><td>0.41</td><td>39.6</td><td>20.6</td></tr>
    <tr><td>128</td><td>2,350</td><td>18.4</td><td>0.57</td><td>0.69</td><td>53.4</td><td>27.8</td></tr>
    <tr><td>256</td><td>3,306</td><td>12.9</td><td>0.68</td><td>0.94</td><td>76.3</td><td>39.5</td></tr>
    <tr><td>384</td><td>3,815</td><td>9.9</td><td>0.83</td><td>1.10</td><td>99.0</td><td>51.4</td></tr>
  </tbody>
</table>

![Aggregate and per-request output against concurrent clients](concurrency.png)

Throughput is still rising at 384 clients (3,306 to 3,815 tok/s from 256), where the profile's sequence cap stops it. In the tuning run, the old 504-sequence cap at 0.85 memory use caused preemptions above 256 clients. The throughput-tuning run earlier the same day measured 3,753 tok/s at 384 on the same profile, within 2% of this one. TTFT stays at or under 1.1 s at p95 for every level.

## Long prompts, 256-token answers

Prompts are RFC 9293 text with three planted codes, measured with the server's tokenizer. Four requests per case, except one at 1M. Cases where prompt tokens times clients would exceed 1,048,576 were skipped.

| Prompt tokens | Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-request tok/s | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,986 | 1 | 0.41 | 11.55 | 15.1 | 66.1 | 3.2 |
| 3,986 | 2 | 0.60 | 0.79 | 16.5 | 60.5 | 4.8 |
| 3,986 | 4 | 1.01 | 1.51 | 21.6 | 46.3 | 4.5 |
| 16,120 | 1 | 1.73 | 11.88 | 15.3 | 65.6 | 5.6 |
| 16,120 | 2 | 2.54 | 3.36 | 19.1 | 52.3 | 7.5 |
| 16,120 | 4 | 4.27 | 6.48 | 27.1 | 37.0 | 11.1 |
| 64,104 | 1 | 8.33 | 8.33 | 16.1 | 62.3 | 12.4 |
| 64,104 | 2 | 8.45 | 15.34 | 48.3 | 20.7 | 20.4 |
| 64,104 | 4 | 20.80 | 31.74 | 64.4 | 15.5 | 37.2 |
| 131,132 | 1 | 21.54 | 35.68 | 16.4 | 60.8 | 25.7 |
| 131,132 | 2 | 29.77 | 41.92 | 65.7 | 15.2 | 46.5 |
| 131,132 | 4 | 53.62 | 81.90 | 138.0 | 7.2 | 88.0 |
| 262,020 | 1 | 60.31 | 60.34 | 16.4 | 61.0 | 64.5 |
| 262,020 | 2 | 84.46 | 118.37 | 153.8 | 6.5 | 123.6 |
| 262,020 | 4 | 150.02 | 230.81 | 363.7 | 2.7 | 242.8 |
| 998,863 | 1 | 624.85 | 624.85 | 17.3 | 57.9 | 629.3 |

![TTFT and per-request decode against prompt length](context.png)

Prefill speed for one client falls as prompts grow: about 9,700 tokens/s at 4K, 7,700 at 64K, 4,300 at 262K and 1,600 at 1M. The 1M TTFT of 625 s matches the 27 October run on the older profile, so today's tuning changed decode capacity, not prefill.

At two and four clients the TPOT figure includes time each request spends waiting while the scheduler prefills the others in 4,096-token chunks. That is why a 262K prompt at four clients shows 364 ms per token while one client alone decodes at 16 ms. A larger `--max-num-batched-tokens` might trade this differently; it was not tested.

## Reading the numbers

- TTFT is the time to the first generated text, which is usually reasoning, not the answer.
- At 4K and 16K with one client, the first request of the case took about 13.5 s to its first token and the other three took 0.41 s and 1.73 s. That one request sets the p95. The cause, perhaps one-time kernel compilation for a new prefill shape, was not checked.
- Levels below 16 clients ran 16 requests and context cases ran 4, so their p95 values rest on few samples.
- This run does not measure retrieval accuracy. The 256-token cap cut off almost every long-context request during reasoning; only 10 of 61 finished, and most of those guessed. `tables.md` lists them as correct out of finished: 3 of 10, all at 4K.
- Per-request tok/s is 1/TPOT, decode only. It runs up to 1.5 tok/s above total output divided by clients, which also counts prefill time.

## Reproduce

On the server, with `bench_matrix.py`, `serving_sweep.py`, `prepare_context_cases.py` and `rfc9293.txt` in one folder and the server on port 8000:

```bash
python bench_matrix.py --output matrix-20261113-163008 --context-source rfc9293.txt --context-targets 4000,16000,64000,131072,262144
python bench_matrix.py --output matrix-20261113-163008-1m --short-levels "" --context-source rfc9293.txt --context-targets 1000000 --context-levels 1 --context-requests 1
```

The other arguments were defaults (low reasoning effort; 2 waves per short level, at least 16 requests, 400-word prompts, 512-token cap; context levels 1, 2 and 4, 4 requests, 256-token cap). Each folder's `manifest.json` records the full arguments, model, server version and tool hashes.

On the PC:

```powershell
$env:PYTHONPATH = "lib"
$D = "projects/deepseek/results/20261113-0731-comprehensive"
.venv-benchmark-checks/Scripts/python.exe lib/plot_bench.py "$D/matrix-20261113-163008" "$D/matrix-20261113-163008-1m" --output $D --environment "8x MetaX C550 64 GB  ·  TP8  ·  W8A8 weights, BF16 KV cache  ·  max 384 sequences, 4,096 batched tokens per step  ·  GPU memory 0.90, async scheduling"
```

The charts take the model, server version and start time from the manifest; `--environment` adds the hardware and server settings, which the manifest does not record.

| Tool | SHA-256 |
| --- | --- |
| `lib/bench_matrix.py` | `f06ebc1457a6624261d3a954ac4e603adf61042c502867865b0b6833a8db0c6a` |
| `lib/serving_sweep.py` | `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b` |
| `lib/prepare_context_cases.py` | `39946c10f09ef21097932d2f202cbd3feb45a633f6399a72e8de30903309292b` |
| `lib/plot_bench.py` | `566a7b5ce9997d50d6bba7439132d5f93847361abd5b300023588815c40316b8` |

## Files

- `tables.md`: every column plot_bench produces, including request counts, TPOT p95 and preemptions (all 0).
- `concurrency.png`, `context.png`, with SVG copies for editing.
- `matrix-20261113-163008/`, `matrix-20261113-163008-1m/`: manifests and per-case summaries. Per-request records, Prometheus snapshots, telemetry and generated prompts are git-ignored; their SHA-256 lines are in `projects/deepseek/raw-files.sha256` (86 files).
- `matrix-20261113-163008.log`: the server-side run log.
