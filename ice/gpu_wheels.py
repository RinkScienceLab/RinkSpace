"""Resumable official Windows Python 3.11 CUDA wheels, hash checked before local pip install."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.parse as url
import hashlib,requests,time,re,sys

root=Path('models/wheels')
root.mkdir(parents=True,exist_ok=True)

def fetch(name):
    if name=='onnxruntime-gpu':
        info=requests.get('https://pypi.org/pypi/onnxruntime-gpu/1.23.2/json',timeout=30).json()
        w=next(v for v in info['urls'] if v['filename'].endswith('cp311-cp311-win_amd64.whl'))
        target,sha=w['url'],w['digests']['sha256']
    else:
        index=f'https://download.pytorch.org/whl/cu128/{name}/'
        page=requests.get(index,timeout=40).text
        ver={'torch':'2.9.1','torchvision':'0.24.1'}[name]
        links=re.findall(r'href="([^"]+)"',page)
        l=next(l for l in links if url.unquote(l).split('#')[0].endswith(f'/{name}-{ver}+cu128-cp311-cp311-win_amd64.whl'))
        target=url.urljoin(index,l.split('#')[0])
        sha=l.split('#sha256=')[1].split('&')[0]
    assert len(sha)==64
    path=root/url.unquote(url.urlparse(target).path.split('/')[-1])
    print(name,path,target,sha,flush=True)
    if not path.is_file():
        for k in range(6):
            try:
                with requests.get(target,headers={'Range':'bytes=0-0','Accept-Encoding':'identity'},stream=True,timeout=40) as r:
                    assert r.status_code==206,(r.status_code,r.headers.get('Content-Length'))
                    n=int(r.headers['Content-Range'].split('/')[-1])
                break
            except Exception:
                if k==5:raise
                time.sleep(3)
        block=24*1024*1024
        def grab(i):
            a=i*block
            b=min((i+1)*block,n)
            chunk=root/(name+f'.{i:04d}.part')
            for trial in range(16):
                try:
                    done=chunk.stat().st_size if chunk.exists() else 0
                    if done==b-a:return chunk
                    if done>b-a: done=0
                    header={'Range':f'bytes={a+done}-{b-1}','Accept-Encoding':'identity'}
                    with requests.get(target,headers=header,stream=True,timeout=(15,65)) as r:
                        if r.status_code!=206 or r.headers.get('Content-Range','')!=f'bytes {a+done}-{b-1}/{n}':
                            raise ValueError((r.status_code,r.headers.get('Content-Range')))
                        with chunk.open('ab' if done else 'wb') as out:
                            for buf in r.iter_content(512*1024):out.write(buf)
                    if chunk.stat().st_size!=b-a:raise ValueError('truncated')
                    print(name,i,round(100*b/n,1),flush=True)
                    return chunk
                except Exception as e:
                    print('retry',name,i,str(e)[:90],flush=True)
                    time.sleep(min(15,trial+1))
            raise RuntimeError('Cannot download block '+str(i))
        with ThreadPoolExecutor(4) as pool:
            chunks=list(pool.map(grab,range((n+block-1)//block)))
        with path.open('wb') as out:
            for c in chunks:out.write(c.read_bytes())
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    print('Verified',path,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:fetch(name)
