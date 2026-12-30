"""Resumable range downloader for the large public model binaries. No original media access."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib,requests,sys,time,json,os,shutil
from .fetch import downloads,digest

spec={
 'hmr': ('models/multihmr2.pt',1613132154),
 'sam': ('models/sam2/model.safetensors',897897416),
 'vit': ('models/vitpose/model.safetensors',3597730876)
}
def splitget(name,jobs=4):
    file,n=spec[name]
    root=Path('models/chunks')/name
    root.mkdir(parents=True,exist_ok=True)
    path=Path(file)
    path.parent.mkdir(parents=True,exist_ok=True)
    url=downloads[file]
    lock=Path('model-lock.json')
    sha=json.loads(lock.read_text())[file]['sha256'] if lock.is_file() else None
    if path.is_file() and path.stat().st_size==n:
        if sha and digest(path)!=sha:raise ValueError(file+' SHA-256 mismatch')
        print('complete',name)
        return
    block=24*1024*1024
    old=Path(file+'.part')
    def piece(i):return root/f'{i:04d}.bin'
    if old.exists():
        with old.open('rb') as f:
            size=f.seek(0,2)
            f.seek(0)
            for i in range(size//block):
                if piece(i).is_file() and piece(i).stat().st_size==block:f.seek(block,1)
                else:piece(i).write_bytes(f.read(block))
    def grab(i):
        a=i*block
        b=min(n,a+block)
        target=piece(i)
        for trial in range(18):
            try:
                done=target.stat().st_size if target.exists() else 0
                if done==b-a:return target
                if done>b-a:done=0
                headers={'Range':f'bytes={a+done}-{b-1}','Accept-Encoding':'identity'}
                with requests.get(url,stream=True,headers=headers,timeout=(20,80)) as r:
                    rng=r.headers.get('Content-Range','')
                    if r.status_code!=206 or rng!=f'bytes {a+done}-{b-1}/{n}':raise IOError((r.status_code,rng))
                    with target.open('ab' if done else 'wb') as f:
                        for data in r.iter_content(512*1024):f.write(data)
                if target.stat().st_size!=b-a:raise ValueError('incomplete range')
                return target
            except Exception as e:
                print('retry',name,i,type(e).__name__,str(e)[:110],flush=True)
                time.sleep(min(trial*2+1,15))
        raise RuntimeError('Error in '+file+' block '+str(i))
    count=(n+block-1)//block
    with ThreadPoolExecutor(jobs) as pool:
        futs=[pool.submit(grab,i) for i in range(count)]
        for j,f in enumerate(as_completed(futs),1):
            print(name,f.result().name,f'{j}/{count}',flush=True)
    temp=path.with_name(path.name+'.building')
    with temp.open('wb') as f:
        for i in range(count):
            with piece(i).open('rb') as p:shutil.copyfileobj(p,f)
    actual=digest(temp)
    if temp.stat().st_size!=n or (sha and actual!=sha):raise IOError((file,'checksum',actual))
    print(name,n,actual,flush=True)
    temp.replace(path)
if __name__=='__main__':
    splitget(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 4)
