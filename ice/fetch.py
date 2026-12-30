"""Download only generic inference models / rendering dependencies. No video access."""
import argparse, concurrent.futures, hashlib, json, time, zipfile
from pathlib import Path
import requests

downloads = {
    'models/rtmw3d.onnx': 'https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx',
    'models/yolox.onnx': 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx',
    'models/multihmr2.pt': 'https://download.europe.naverlabs.com/ComputerVision/MultiHMR/multihmr2.pt',
    'models/multi-hmr2-pinned.zip': 'https://codeload.github.com/naver/multi-hmr2/zip/f066532d096034700e5ba8b7b1ca655729d3ea6e',
    'models/dinov3-pinned.zip': 'https://codeload.github.com/facebookresearch/dinov3/zip/6876159a11b4df116f30f667f8c9888617df0751',
    'replay/three.min.js': 'https://cdn.jsdelivr.net/npm/three@0.160.1/build/three.min.js',
    'replay/three-LICENSE.txt': 'https://cdn.jsdelivr.net/npm/three@0.160.1/LICENSE',
    **{'models/vitpose/'+file:'https://huggingface.co/usyd-community/vitpose-plus-huge/resolve/main/'+file for file in ['config.json','preprocessor_config.json','model.safetensors']},
    **{'models/sam2/'+file:'https://huggingface.co/facebook/sam2.1-hiera-large/resolve/665f8e2ad61cf5f53d65644ff27c8ee525124610/'+file for file in ['config.json','preprocessor_config.json','model.safetensors']}
}
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def download(item):
    filename, url = item
    p = Path(filename)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.part')
    for trial in range(16):
        try:
            if not p.exists():
                headers={'Accept-Encoding':'identity'}
                n=tmp.stat().st_size if tmp.exists() else 0
                if n>0: headers["Range"]="bytes=%s-"%n
                with requests.get(url,stream=True,timeout=(20,90),headers=headers) as r:
                    if r.status_code not in (200,206): raise ValueError(str(r.status_code)+' '+r.reason)
                    size = int(r.headers.get('content-length',0)) if not r.headers.get('content-encoding') else 0
                    print(filename,r.status_code,size,flush=True)
                    if r.status_code==200: n=0
                    with tmp.open('ab' if n else 'wb') as f:
                        for chunk in r.iter_content(1024*1024): f.write(chunk)
                    if size and tmp.stat().st_size!=size+n: raise ValueError('Incomplete')
                if p.suffix in ('.onnx','.pt','.safetensors') and tmp.stat().st_size<1000000: raise ValueError('too short')
                tmp.replace(p)
            sha=digest(p)
            if Path('model-lock.json').exists():
                entry=json.loads(Path('model-lock.json').read_text()).get(filename)
                if entry and sha!=entry['sha256']: raise RuntimeError('Hash mismatch for '+filename)
            if p.name in ('multi-hmr2-pinned.zip','dinov3-pinned.zip'):
                with zipfile.ZipFile(p) as z:
                    if z.comment.decode()!=url.split('/')[-1]: raise RuntimeError('Unexpected commit')
                    for file in z.namelist():
                        parts=Path(file).parts
                        if len(parts)>1 and parts[1] in ('src','dinov3','hubconf.py','LICENSE.md','LICENSE','LICENSE.txt','NOTICE.txt','pyproject.toml','README.md') and '..' not in parts and not file.endswith('/'):
                            base=p.parent/(p.stem.removesuffix('-pinned')+'-main')
                            dest=base.joinpath(*parts[1:])
                            if not dest.resolve().is_relative_to(base.resolve()):raise ValueError(file)
                            dest.parent.mkdir(exist_ok=True,parents=True)
                            dest.write_bytes(z.read(file))
            print('ok',filename,p.stat().st_size,sha,flush=True)
            return filename,dict(url=url,sha256=sha,bytes=p.stat().st_size)
        except Exception as e:
            print(filename,type(e).__name__,str(e)[:120],flush=True)
            if isinstance(e,RuntimeError):raise
            time.sleep(min(2**trial,14))
    return filename,None

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('match',nargs='*')
    kw=parser.parse_args()
    items=[(k,v) for k,v in downloads.items() if not kw.match or any(match in k for match in kw.match)]
    with concurrent.futures.ThreadPoolExecutor(6) as pool: out=dict(pool.map(download,items))
    Path('models/downloads'+('-subset' if kw.match else '')+'.json').write_text(json.dumps(out,indent=2))
    if not all(out.values()): raise SystemExit(1)
