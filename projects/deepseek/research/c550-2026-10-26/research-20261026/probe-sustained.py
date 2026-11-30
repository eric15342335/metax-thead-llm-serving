"""Offline random-weight inference checks. Fetch only public JSON metadata."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.request
import psutil

ROOT = Path('/root/dsv4-dummy-smoke/research-20261026')
ROOT.mkdir(parents=True, exist_ok=True)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
BASE = 'http://127.0.0.1:30000'
phase = 'startup'
stop = threading.Event()

def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))

def fetch(repo):
    url = f'https://modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath=config.json'
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)

def monitor(proc, path):
    previous = None
    with open(path, 'w', buffering=1) as f:
        while not stop.is_set():
            record = {'time':time.time(), 'phase':phase}
            try:
                result = subprocess.run(['mx-smi','--show-usage','--show-board-power','--show-memory','--show-hbm-bandwidth','--show-temperature','--show-clock'], capture_output=True, text=True, timeout=8)
                record['mx_smi'] = result.stdout
                processes = [psutil.Process(proc.pid)]
                processes += processes[0].children(recursive=True)
                cpu = rss = 0
                for p in processes:
                    try:
                        t = p.cpu_times(); cpu += t.user + t.system
                        rss += p.memory_info().rss
                    except psutil.Error:
                        pass
                now = time.monotonic()
                record['process_tree_rss_bytes'] = rss
                record['process_tree_cpu_s'] = cpu
                if previous:
                    record['cpu_cores_used'] = max(0, (cpu-previous[1])/(now-previous[0]))
                previous = (now,cpu)
            except Exception as e:
                record['error'] = str(e)
            f.write(json.dumps(record)+'\n')
            stop.wait(1)

def request(nin, nout, seed=0, timeout=900):
    payload = {'input_ids':[0]+[10+(seed*137+i*17)%3900 for i in range(nin-1)], 'sampling_params':{'temperature':0,'max_new_tokens':nout,'ignore_eos':True}, 'stream':True}
    req = urllib.request.Request(BASE+'/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    started = time.monotonic(); events=[]; final=None
    with urllib.request.urlopen(req,timeout=timeout) as r:
        status = r.status
        for raw in r:
            line=raw.decode().strip()
            if not line.startswith('data:'): continue
            data=line[5:].strip()
            if data=='[DONE]': break
            final=json.loads(data)
            ids=final.get('output_ids',[])
            events.append({'at_s':time.monotonic()-started,'count':len(ids)})
    elapsed=time.monotonic()-started
    if final is None: raise RuntimeError('No SSE result')
    if 'error' in final: raise RuntimeError(str(final))
    ids=final.get('output_ids',[])
    assert len(ids)==nout, (len(ids),nout,final)
    first=next(e['at_s'] for e in events if e['count']>0)
    last=max(e['at_s'] for e in events)
    result={'status':status,'input_tokens':nin,'output_tokens':len(ids),'elapsed_s':elapsed,'ttft_s':first,'decode_tokens_per_s':(len(ids)-1)/(last-first) if last>first else None,'output_tokens_per_s_e2e':len(ids)/elapsed,'events':events,'result':final}
    return result

def launch(directory, label, benchmark=False):
    global phase
    phase=label+':startup'
    args=['python','-B','-m','sglang.launch_server','--model-path',str(directory),'--load-format','dummy','--skip-tokenizer-init','--dtype','bfloat16','--kv-cache-dtype','bf16','--context-length','1024','--max-total-tokens','32768','--chunked-prefill-size','512','--max-running-requests','4' if benchmark else '1','--mem-fraction-static','0.5','--disable-cuda-graph','--watchdog-timeout','900','--host','127.0.0.1','--port','30000']
    save(ROOT/(label+'-command.json'),args)
    log_path=ROOT/(label+'-launch.log')
    with open(log_path,'w') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd='/root')
        thread=None
        if benchmark:
            stop.clear(); thread=threading.Thread(target=monitor,args=(proc,ROOT/(label+'-telemetry.jsonl')),daemon=True);thread.start()
        result={'label':label,'config_dir':str(directory),'started_at':time.time()}
        try:
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                if proc.poll() is not None: raise RuntimeError('Server exited '+str(proc.returncode))
                if 'Traceback (most recent call last)' in log_path.read_text(errors='replace'):
                    raise RuntimeError('Startup traceback: '+log_path.read_text(errors='replace')[-1800:])
                try:
                    with urllib.request.urlopen(BASE+'/model_info',timeout=2) as r:
                        result['model_info']=json.load(r)
                    break
                except Exception: time.sleep(1)
            else: raise TimeoutError('Server metadata endpoint not ready in 600s')
            phase=label+':warmup'
            result['smoke']=request(4,4)
            print(label,'SMOKE_PASS',result['smoke']['elapsed_s'],flush=True)
            if benchmark:
                phase='idle'; time.sleep(5)
                result['benchmarks']=[]
                for nin,nout,conc,reps in [(4,128,1,3),(128,128,1,3),(512,128,1,3),(128,128,4,2)]:
                    if label=='sustained':reps=30 if conc==1 else 16
                    phase=f'bench_p{nin}_o{nout}_c{conc}'
                    # Shape warm-up is recorded separately from steady measurements.
                    warm=request(nin,nout,seed=90)
                    entry={'input':nin,'output':nout,'concurrency':conc,'shape_warmup':warm,'batches':[]}
                    for rep in range(reps):
                        t=time.monotonic()
                        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                            responses=list(ex.map(lambda k:request(nin,nout,seed=rep*conc+k+100),range(conc)))
                        entry['batches'].append({'wall_s':time.monotonic()-t,'responses':responses})
                    result['benchmarks'].append(entry)
                    save(ROOT/(label+'-results.json'),result)
                    print('BENCH_PASS',nin,nout,conc,flush=True)
                phase='idle_after';time.sleep(5)
            result['status']='pass'
        except Exception as e:
            result['status']='failed';result['error']=repr(e)
            print(label,'FAIL',repr(e),flush=True)
        finally:
            phase=label+':shutdown'
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
                try:proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
            stop.set()
            if thread:thread.join(timeout=10)
            result['ended_at']=time.time()
            result['exit_code']=proc.returncode
            save(ROOT/(label+'-results.json'),result)
    return result

def reduced(config):
    c=json.loads(json.dumps(config))
    # These are architecture smoke tests, not checkpoint or quantization validation.
    c.pop('quantization_config',None);c.pop('expert_dtype',None)
    c.update(num_hidden_layers=2,n_routed_experts=8,num_experts_per_tok=2,n_group=1,topk_group=1,n_hash_layers=0,num_hash_layers=0,num_nextn_predict_layers=0,vocab_size=4096,max_position_embeddings=1024,compress_ratios=[0,4],torch_dtype='bfloat16')
    c['rope_scaling']={'factor':1.0,'beta_fast':32,'beta_slow':1,'original_max_position_embeddings':1024}
    return c

if __name__=='__main__':
    mode=__import__('sys').argv[1]
    if mode=='baseline':
        launch(Path('/root/dsv4-dummy-smoke'),'baseline',True)
    elif mode=='sustained':
        launch(Path('/root/dsv4-dummy-smoke'),'sustained',True)
    elif mode=='candidates':
        repos=['deepseek-ai/DeepSeek-V4-Flash','deepseek-ai/DeepSeek-V4-Flash-0731','deepseek-ai/DeepSeek-V4-Pro','deepseek-ai/DeepSeek-V4-Pro-0813','deepseek-ai/DeepSeek-V4-Flash-Vision-Exp','deepseek-ai/DeepSeek-V4.1-Flash','deepseek-ai/DeepSeek-V4.1-Flash-1017','metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8','metax-tech/DeepSeek-V4-Flash-0731-W8A8']
        results=[]
        for repo in repos:
            label=repo.split('/')[-1];directory=ROOT/label;directory.mkdir(exist_ok=True)
            try:
                config=fetch(repo);save(directory/'official-config.json',config)
                c=reduced(config) if config.get('model_type')=='deepseek_v4' else config
                if repo.startswith('metax-tech/'):
                    # Preserve the vendor quantization method in its own smoke test.
                    c['quantization_config']=config.get('quantization_config')
                    if 'expert_dtype' in config:c['expert_dtype']=config['expert_dtype']
                # V4.1/Vision configs are checked unchanged: unsupported architectures
                # must fail honestly rather than being relabeled as old V4.
                save(directory/'config.json',c)
                save(directory/'generation_config.json',{'bos_token_id':0,'eos_token_id':1})
                result=launch(directory,label)
                result['repo']=repo
                result['full_config']=config
            except Exception as e:
                result={'repo':repo,'status':'metadata_failed','error':repr(e)}
                print(label,'METADATA_FAIL',repr(e),flush=True)
            results.append(result);save(ROOT/'candidate-results.json',results)
