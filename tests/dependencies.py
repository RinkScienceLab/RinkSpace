"""Smoke-test a fresh inference environment after model setup, without reading a movie.
Optional --fresh uses an isolated cache for the body model in work/ and removes
that temporary cache on exit. Python connection attempts during the test fail.
"""
import argparse,os,sys,gc,json,tempfile,time
from pathlib import Path
from run import ROOT,check_models

def check(cache):
    def offline(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):
            raise RuntimeError('The local model smoke test must not request network access: '+event)
    sys.addaudithook(offline)
    os.environ.update(HF_HUB_OFFLINE='1',ICE_ASSET_HOME=str(ROOT),CPU='1',OMP_NUM_THREADS='6')
    if cache:
        for k,v in {'ANNY_CACHE_DIR':'anny','WARP_CACHE_PATH':'warp','HF_HOME':'hf','TORCH_HOME':'torch'}.items():
            os.environ[k]=str(Path(cache,v).resolve())
    check_models()
    import numpy as np
    import torch
    from ice.detect import session
    from ice import blade
    from ice.hmr import net
    out=dict(python=sys.version.split(' ')[0],torch=str(torch.__version__),empty_cache=bool(cache),models={})
    start=time.perf_counter()
    for n in ('yolox','rtmw3d'):
        ort=session(str(ROOT/('models/'+n+'.onnx')))
        out['models'][n]=[v.name for v in ort.get_outputs()]
        del ort
    def inspect(n,m):
        count=sum(p.numel()for p in m.parameters())
        assert count and not m.training
        out['models'][n]=count
        print(n,count,'parameters',flush=True)
    for key in (124,329,647):
        inspect('blade_'+str(key),blade.load_net(ROOT/f'weights/blade_full_{key}.pt'))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.bfloat16 if device=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    out['torch_device']=device
    model,reg=net(device)
    inspect('multi-hmr2',model)
    out['body_labels']=len(reg.labels)
    del model,reg
    gc.collect()
    from transformers import Sam2Model,VitPoseForPoseEstimation
    for n,cls in [('sam2',Sam2Model),('vitpose',VitPoseForPoseEstimation)]:
        inspect(n,cls.from_pretrained(str(ROOT/'models'/n),local_files_only=True,dtype=dtype).eval().to(device))
        gc.collect()
    out['seconds']=time.perf_counter()-start
    out['scope']='Generic model setup and deserialization only. No competition images, project labels, or other existing results opened.'
    out['passed']=True
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--fresh',action='store_true')
    args=ap.parse_args()
    work=ROOT/'work';work.mkdir(exist_ok=True)
    if args.fresh:
        with tempfile.TemporaryDirectory(dir=work,prefix='test_models_')as tmp:out=check(tmp)
    else:out=check(None)
    (work/'dependencies.json').write_text(json.dumps(out,indent=2),'utf8')
    print('PASS',out)
