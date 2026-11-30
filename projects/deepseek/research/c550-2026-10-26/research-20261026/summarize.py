import json
import math
from pathlib import Path
import re
import statistics as st
import sys

root=Path(sys.argv[1])
def distribution(values):
    values=sorted(v for v in values if v is not None)
    if not values:return None
    def quantile(q):
        idx=(len(values)-1)*q;lo=int(idx);hi=math.ceil(idx)
        return values[lo]+(values[hi]-values[lo])*(idx-lo)
    return {'n':len(values),'min':values[0],'mean':st.mean(values),'median':st.median(values),'p95':quantile(.95),'max':values[-1]}

summary={}
for label in ['baseline','sustained']:
    f=root/(label+'-results.json')
    if not f.exists():continue
    r=json.loads(f.read_text());rows=[]
    for b in r.get('benchmarks',[]):
        responses=[x for batch in b['batches'] for x in batch['responses']]
        row={'input_tokens':b['input'],'output_tokens':b['output'],'concurrency':b['concurrency'],'requests':len(responses),'ttft_ms':distribution(x['ttft_s']*1000 for x in responses),'decode_tokens_s':distribution(x['decode_tokens_per_s'] for x in responses),'latency_s':distribution(x['elapsed_s'] for x in responses),'aggregate_output_tokens_s':sum(x['output_tokens'] for x in responses)/sum(x['wall_s'] for x in b['batches']),'cached_tokens':sorted(set(x['result']['meta_info'].get('cached_tokens',0) for x in responses)),'tokens_verified':all(len(x['result']['output_ids'])==b['output'] for x in responses)}
        rows.append(row)
    summary[label]={'status':r.get('status'),'benchmarks':rows}
    telemetry=root/(label+'-telemetry.jsonl')
    if label=='baseline' and not telemetry.exists():telemetry=root/'telemetry.jsonl'
    if telemetry.exists():
        groups={}
        for line in telemetry.read_text().splitlines():
            sample=json.loads(line);groups.setdefault(sample['phase'],[]).append(sample)
        patterns={'gpu_pct':r'GPU\s*:\s*([\d.]+) %','power_W':r'Total\s*:\s*([\d.]+) W','vram_KB':r'\bvram used\s*:\s*([\d.]+) KB','hbm_MBps':r'throughput\s*:\s*([\d.]+) MBytes/s','temp_C':r'hotspot\(sensor1\)\s*:\s*([\d.]+) C','core_clock_MHz':r'XCORE\s*:\s*([\d.]+) MHz'}
        results={}
        for phase,samples in groups.items():
            row={'samples':len(samples),'sample_span_s':samples[-1]['time']-samples[0]['time']}
            for metric,pattern in patterns.items():
                vals=[]
                for sample in samples:
                    match=re.search(pattern,sample.get('mx_smi',''))
                    if match:vals.append(float(match.group(1)))
                row[metric]=distribution(vals)
            row['cpu_cores_used']=distribution(s.get('cpu_cores_used') for s in samples)
            row['process_tree_rss_bytes']=distribution(s.get('process_tree_rss_bytes') for s in samples)
            results[phase]=row
        summary[label]['telemetry']=results

f=root/'candidate-results.json'
if f.exists():
    candidates=[]
    for r in json.loads(f.read_text()):
        name=r.get('label',r['repo'].split('/')[-1]);log=root/(name+'-launch.log');text=log.read_text(errors='replace') if log.exists() else ''
        error_lines=[line for line in text.splitlines() if any(s in line for s in ['Error:','ValueError:','KeyError:','RuntimeError:','AssertionError:'])]
        candidates.append({'repo':r['repo'],'status':r['status'],'error':r.get('error'),'last_error_lines':error_lines[-3:],'smoke_elapsed_s':r.get('smoke',{}).get('elapsed_s'),'output_ids':r.get('smoke',{}).get('result',{}).get('output_ids'),'model_info':r.get('model_info')})
    summary['candidates']=candidates
(root/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
