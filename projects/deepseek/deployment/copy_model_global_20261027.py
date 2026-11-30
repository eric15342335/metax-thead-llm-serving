import hashlib,json,time,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path('/root/deepseek-w8a8')
SRC=ROOT/'model'
DST=Path('$MODEL_STORE/deepseek-v4-flash-preview-w8a8')
FILES=json.loads((ROOT/'manifest.json').read_text())['files']
LOCK=threading.Lock()
START=time.time()
STATE={'phase':'copying','destination':str(DST),'copied_bytes':0,'verified_files':[],'total_files':len(FILES),'total_bytes':sum(f['size'] for f in FILES)}
def save():
    STATE['elapsed_seconds']=time.time()-START
    (ROOT/'global-copy-status.json').write_text(json.dumps(STATE,indent=2))
def copy_one(f):
    name=f['name']
    rel=Path(name)
    assert not rel.is_absolute() and '..' not in rel.parts
    source=SRC/rel
    target=DST/rel
    assert source.is_file() and not source.is_symlink()
    assert source.stat().st_size==f['size'],name
    target.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256()
    with source.open('rb') as r,target.open('xb') as w:
        while True:
            block=r.read(8*1024*1024)
            if not block: break
            w.write(block)
            h.update(block)
            with LOCK:
                STATE['copied_bytes']+=len(block)
                save()
        w.flush()
    assert h.hexdigest()==f['sha256'],'source hash '+name
    h=hashlib.sha256()
    with target.open('rb') as r:
        while True:
            block=r.read(8*1024*1024)
            if not block: break
            h.update(block)
    assert target.stat().st_size==f['size'] and h.hexdigest()==f['sha256'],'destination hash '+name
    with LOCK:
        STATE['verified_files'].append(name)
        save()
        print('VERIFIED',name,flush=True)
try:
    assert not DST.exists(),'Destination already exists; refusing overwrite'
    DST.mkdir(parents=True,exist_ok=False)
    save()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(copy_one,FILES))
    STATE['phase']='verified'
    save()
    print('ALL VERIFIED',flush=True)
except Exception as e:
    with LOCK:
        STATE['phase']='failed'
        STATE['error']=repr(e)
        save()
    raise
