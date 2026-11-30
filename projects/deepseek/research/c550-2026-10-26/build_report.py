import json
from pathlib import Path

plan=Path(__file__).resolve().parent
root=plan/'research-20261026'
s=json.loads((root/'summary.json').read_text())
r=s['sustained']
assert r['status']=='pass'
assert sum(b['requests'] for b in r['benchmarks'])==154
assert all(b['tokens_verified'] and b['cached_tokens']==[0] for b in r['benchmarks'])
lines=[
'DeepSeek on one MetaX C550 — measured results and upgrade checks',
'',
'26 October 2026. **Reduced random-weight V4 inference works. Full DeepSeek deployment has not been demonstrated. V4.1 does not load in this installed stack.**',
'',
'**Generated tokens**',
'',
'The original input `[0,10,20,30]` generated `[508,30,508,30]`; the warm input `[0,11,21,31]` generated `[2484,31,2484,31]`. These are integer token IDs. No tokenizer was loaded, and the synthetic vocabulary had only4,096 entries; no decoded sentence or language capability was tested.',
'',
'The original first request took75.454s while compilation/warm-up finished. The warm four-token request took58.618ms wall time (54.412ms server-reported). Dividing4 by58.618ms gives68.24 output tokens/s end to end, not decode-only speed. The sustained measurements below are more useful.',
'',
'**Sustained benchmark**',
'',
'Same original two-layer synthetic BF16 config; one GPU, TP1, BF16 KV cache, context1,024, total-token budget32,768, prefill chunk512, page256, maximum4 running requests, eager execution with CUDA graphs disabled. Four-token smoke warm-up plus one128-output-token warm-up per shape were excluded from steady latency statistics. Measurements use loopback HTTP SSE. Prompt token IDs vary; all measured responses report zero cached tokens. There were154 measured requests and19,712 generated output tokens, all with HTTP200 and exactly128 outputs.',
'',
'| Prompt/output tokens | Concurrent requests | Measured requests | Median/p95 TTFT (ms) | Median/p95 total latency (s) | Median per-request decode (tokens/s) | Aggregate output (tokens/s) |',
'|---|---:|---:|---:|---:|---:|---:|',
]
for b in r['benchmarks']:
    lines.append(f"| {b['input_tokens']}/{b['output_tokens']} | {b['concurrency']} | {b['requests']} | {b['ttft_ms']['median']:.2f}/{b['ttft_ms']['p95']:.2f} | {b['latency_s']['median']:.3f}/{b['latency_s']['p95']:.3f} | {b['decode_tokens_s']['median']:.2f} | {b['aggregate_output_tokens_s']:.2f} |")
lines += [
'',
'TTFT is client-observed time until the first streamed token, including scheduling and HTTP overhead. Decode rate is127 divided by the interval between first and last token arrivals, excluding first-token latency. Aggregate rate is total output tokens divided by the sum of batch wall times. At concurrency4, the batch rate is aggregate across all four requests, not the speed of one sequence. These are short batches, not an hours-long throughput or saturation benchmark.',
'',
'Median single-request decode corresponds to about7.1ms per subsequent token. At concurrency4 it is about7.5ms per sequence token; aggregate throughput scales about3.7× over the128-token single-request case. The earlier267.8tokens/s four-request result was a preliminary two-batch measurement with much larger TTFT; the warmed16-batch measurement supersedes it.',
'',
'The server pads short prefill batches to256-token blocks, so the4-token and128-token prompt rows do not measure proportional raw prefill work. TTFT is not a pure prefill-kernel benchmark. The four-token historical smoke and full-size DeepSeek throughput cannot be inferred from these values.',
'',
'**Utilization and resource use during sustained inference**',
'',
'Native mx-smi telemetry was polled approximately once per second. Workload phase sampling includes its shape warm-up. The table gives means, with peaks in parentheses. Device memory is total driver-reported use, including runtime overhead, rather than weights alone.',
'',
'| Prompt/concurrency | Samples | GPU activity % | Board power W | VRAM GiB | HBM throughput GB/s | Temperature °C | CPU cores used |',
'|---|---:|---:|---:|---:|---:|---:|---:|',
]
for b in r['benchmarks']:
    t=r['telemetry'][f"bench_p{b['input_tokens']}_o128_c{b['concurrency']}"]
    def f(key,scale=1,digits=2):
        v=t[key];return f"{v['mean']/scale:.{digits}f} ({v['max']/scale:.{digits}f})"
    lines.append(f"| {b['input_tokens']}/{b['concurrency']} | {t['samples']} | {f('gpu_pct')} | {f('power_W')} | {f('vram_KB',1048576)} | {f('hbm_MBps',1000)} | {f('temp_C')} | {f('cpu_cores_used')} |")
lines += [
'',
'The GPU clock was1,371MHz in the sampled inference phases. The loaded-but-idle server drew about119.2W, used2.77GiB VRAM and showed roughly0.2% activity. The earlier unloaded snapshot was about95.6W,858MiB VRAM,0% activity and450MHz. Board power limit is450W; inference averaged about30% of that limit, which is not a compute-efficiency percentage.',
'',
'GPU activity around8–9% means the sampled small workload did not occupy the device continuously. It does not mean8–9% of peak tensor FLOPs, and is not model FLOP utilization. Low depth, few experts, batch size, CPU scheduling and eager kernel-launch overhead all differ from a full model. The data is consistent with substantial overhead for a tiny workload; no profiler was run to establish the dominant bottleneck. HBM rates are vendor-reported decimal MB/s converted toGB/s; they do not include PCIe transfer bandwidth. No peak-bandwidth efficiency or FLOP efficiency is claimed.',
'',
'CPU usage is sampled process-tree CPU time divided by elapsed wall time: roughly3.75 cores in most phases and4.69 cores for the shortest-prompt phase, against a19-core-equivalent quota. The summed per-process RSS counters were internally inconsistent with the container cap and are deliberately excluded. Raw counters remain in the evidence for transparency.',
]
memory=root/'cgroup-memory-summary.json'
if memory.exists():
    m=json.loads(memory.read_text())
    lines += ['',f"A separate same-config memory check used cgroup accounting at250ms intervals: peak total container memory was{m['max_memory_current_bytes']/2**30:.2f}GiB; peak anonymous memory{m['max_anon_bytes']/2**30:.2f}GiB; peak file/cache memory{m['max_file_bytes']/2**30:.2f}GiB. Component peaks can occur at different times and should not be summed. This check used maximum1 request, three additional128-token generations and its warm-up, rather than repeating the full concurrency4 benchmark. No cgroup OOM event was reported.", '', 'Memory grew during the short loaded phase (about98.7 to108.8GiB), peaked during shutdown, and returned to about0.92GiB after the worker processes exited. The cause was not investigated and steady-state host-memory requirements were not established. This is a whole-container measurement, not the size of model weights, and is a material limitation when considering CPU offload.']
lines += [
'',
'**Candidate execution checks**',
'',
'Small public JSON configs and file manifests were retrieved from ModelScope; weights and tokenizers were not downloaded. Published V4 dimensions were retained for attention width/head count/indexer top-k, but depth was reduced to2, routed experts to8/top2, vocabulary to4,096 and context to1,024, using compression[0,4]. Published FP8/FP4 quantization was removed for the BF16 architecture checks. Vendor W8A8 compression metadata was preserved, and both logs explicitly report quant=compressed-tensors. V4.1 configs were rejected unchanged before model allocation.',
'',
'| Candidate | Result in this environment | Meaning |',
'|---|---|---|',
]
for c in s['candidates']:
    name=c['repo'].split('/')[-1]
    if c['status']=='pass':
        meaning='Reduced quantized kernel path; no checkpoint loading or quantization-quality validation' if c['repo'].startswith('metax-tech/') else 'Reduced BF16 text path; no original FP4/FP8 weights, MTP or DSpark validation'
        if 'Vision' in name:meaning='Text path only; server reports has_image_understanding=false; vision NOT validated'
        result='PASS: four output IDs'
    else:
        result='FAIL'
        meaning='Unrecognized deepseek_v41 config; no V4.1 implementation available in the installed stack' if 'V4.1' in name else 'Sparse indexer topk_1024.cuh:331: CUDA invalid argument during shared-memory kernel setup'
    lines.append(f"| {c['repo']} | {result} | {meaning} |")
lines += [
'| FlagRelease/DeepSeek-V4-Flash-metax-FlagOS | BLOCKED package/runtime preflight |16-way pre-sharded format; no config.json; dedicated FlagOS runtime absent; full inference not attempted |',
'| FlagRelease/DeepSeek-V4-Pro-metax-FlagOS | BLOCKED package/runtime preflight |64-way pre-sharded format; no config.json; dedicated FlagOS runtime absent; full inference not attempted |',
'',
'The Pro failures are actual tested failures, not evidence that every possible MetaX runtime cannot run Pro. Their cause was not resolved. No indexer dimensions were changed to force a misleading pass. Shutdown logs may contain KeyboardInterrupt/process-group warnings from stopping the smoke server; pass/fail above is determined by the generation response before shutdown.',
'',
'**Published weight sizes and this instance**',
'',
'Public repository file manifests were summed without fetching the tensors. These are stored safetensors bytes, not exact resident-memory requirements. Total GPU capacity is64GiB; container RAM cap is174GiB, so nominal combined capacity is238GiB before runtime/OS/activations.',
'',
'| Package | Weight files | Stored GB (decimal) | Stored GiB |',
'|---|---:|---:|---:|',
]
sizes=json.loads((root/'package-sizes.json').read_text())
flags=json.loads((root/'flagos-preflight.json').read_text())
for x in sizes+flags:
    name=x.get('repo',x.get('package'))
    count=x.get('listed_weight_files',x.get('weight_files'))
    size=x['listed_weight_bytes']
    lines.append(f'| {name} | {count} | {size/1e9:.2f} | {size/2**30:.2f} |')
lines += [
'',
'None fits entirely on this GPU. Mixed FP4/FP8 Flash stored weights could potentially fit across GPU plus RAM, but a working MetaX CPU-offload implementation and its performance have not been demonstrated. W8A8, Pro, V4.1 and the FlagOS packages exceed even nominal combined RAM+VRAM here. Active-parameter counts do not remove the need to store all expert weights, unless an explicitly implemented offload/streaming system is used.',
'',
'The full architecture, current official support sources, upgrade interpretation and remaining coverage limits follow.',
'',
(plan/'research-notes.md').read_text(),
'',
'**Evidence and reproducibility**',
'',
'The local evidence directory is `.planning/2026-10-26-dsv4-performance/research-20261026/`: summary.json, sustained-results.json, sustained-telemetry.jsonl, candidate-results.json, per-candidate configs/launch commands/logs, package manifests, environment versions/source hashes, and the exact run scripts. Original four-token response JSONs are in the parent plan directory. Remote counterparts remain under `/root/dsv4-dummy-smoke/`. All servers were stopped; no cache or personal file was deleted. No package installation or runtime-source modification was performed.',
]
(plan.parents[1]/'dsv4-c550-report-2026-10-26.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(plan.parents[1]/'dsv4-c550-report-2026-10-26.md')
