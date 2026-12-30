"""Local inference adapter, no media leaves the machine. Requires Multi-HMR 2 and DINOv3 sources.
Only local hash-locked checkpoints are used. The predicted absolute camera is NOT used to locate the athlete.
"""
import os,sys,time,argparse
from pathlib import Path
from .paths import asset
os.environ.setdefault('WARP_CACHE_PATH',str(asset('models/warp').resolve()))
os.environ.setdefault('ANNY_CACHE_DIR',str(asset('models/anny').resolve()))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TORCH_HOME',str(asset('models/torch').resolve()))
import torch
from unittest.mock import patch
from .rtm import crop,FLIP
from .timeline import load
from .util import *
SAMPLE=[32,98,140,200,263,342,459,581,750,819,862,905,917,981,1245,1390,1424,1484,1551,1650,1721,1761,1980,2297,2397,2470,2640,2700,2820,2911,2940,3190,3374,3700,4157,4500,4730,4830,4925,4966,5040,5142]

def batch(iterable,size):
    group=[]
    for x in iterable:
        group.append(x)
        if len(group)==size:
            yield group
            group=[]
    if group:yield group

def image_tensor(data,device):
    x=torch.from_numpy(np.ascontiguousarray(np.stack(data)[:,:,:,::-1])).to(device=device,dtype=torch.float32).permute(0,3,1,2)
    return (x-x.new_tensor([123.675,116.28,103.53])[None,:,None,None])/x.new_tensor([58.395,57.12,57.375])[None,:,None,None]

def net(device,check=True):
    sys.path.insert(0,str(asset('models/multi-hmr2-main/src').resolve()))
    sys.path.insert(0,str(asset('models/dinov3-main').resolve()))
    # Keep the absolute Warp cache directory out of portable program logs.
    import logging
    import warp
    if hasattr(warp.config,'log_level'):
        warp.config.log_level=max(warp.config.log_level,logging.WARNING)
    import anny
    from multihmr2.models.detr_root_relative.multi_hmr import DETRConfig,DETR_Root_Relative
    def local(repo,name,pretrained):
        if repo!='facebookresearch/dinov3' or pretrained or name!='dinov3_vitl16':raise ValueError('offline backbone only')
        from dinov3.hub.backbones import dinov3_vitl16
        return dinov3_vitl16(pretrained=False)
    with patch.object(torch.hub,'load',local):
        model=DETR_Root_Relative(DETRConfig())
    if check:
        from .fetch import digest
        lock=asset('model-lock.json')
        file=asset('models/multihmr2.pt')
        if lock.is_file() and digest(file)!=json.loads(lock.read_text())['models/multihmr2.pt']['sha256']:raise RuntimeError('Checkpoint checksum mismatch')
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint=torch.load(str(file),weights_only=True,map_location="cpu",mmap=True)
        weights=checkpoint["model_state_dict"]
        missing,unexpected=model.load_state_dict(weights,strict=False)
        print('incompatibilities',len(missing),len(unexpected),missing[:5],unexpected[:5])
        learned=set(dict(model.named_parameters()))
        if learned.intersection(missing): raise ValueError('Missing model parameters')
        del weights,checkpoint
    model.eval().to(device)
    key=anny.KeypointsRegressor.coco(model.full_body_decoder.body_model).to(device)
    return model,key

def prep_pose(model,reg):
    names=list(model.full_body_decoder.body_model.bone_labels)
    order=np.array(list(range(17))+[17,19,21,18,20,22])
    labels=[reg.labels[i] for i in order]
    # Rotated views on a second host must reproduce the same label digest.
    data=json.dumps(dict(body=names,coco=labels),ensure_ascii=False,indent=2)
    Path('work/hmr_labels.json').write_bytes(data.encode('utf-8'))
    swap=[names.index(s[:-2]+('.L' if s.endswith('.R') else '.R')) if s.endswith(('.L','.R')) else i for i,s in enumerate(names)]
    return names,order,np.array(swap)

def to_numpy(x):
    return x.detach().float().cpu().numpy()

def evaluate(model,reg,ids,boxes,tag,bs,device,angle=0.,pad=1.34,flip=False,wh=(768,768)):
    names,order,swap=prep_pose(model,reg)
    n=len(ids)
    out={s:np.zeros((n,*k),dtype='f') for s,k in dict(conf=(),focal=(),rot=(len(names),3,3),joints=(len(names),3),uv=(len(names),2),coco=(23,3),points=(23,2),shape=(11,)).items()}
    q=0
    t=time.perf_counter()
    def input_(i):
        a=angle if np.isscalar(angle) else angle[i]
        patch,M=crop(get(i),boxes[i],wh=wh,pad=pad,flip=flip,angle=a)
        return i,patch,M
    with torch.inference_mode():
        for items in batch(read_many(ids,input_,threads=3),bs):
            x=image_tensor([i[1] for i in items],device)
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                estimates=model(x,conf_thresh=.055,lowres=False)
            for (i,_,M),e in zip(items,estimates):
                p=e.persons
                if len(e):
                    xy=to_numpy(p.j2d)
                    uv=xy@M[:,:2].T+M[:,2]
                    score=to_numpy(p.conf).reshape(-1)
                    base=np.nanmedian(uv[:,[2,4,22,24,49,76,100]],1)
                    offset=np.linalg.norm((base-boxes[i,:2])/np.maximum(boxes[i,2:4],100),axis=-1)
                    j=np.argmax(score*np.exp(-2*offset**2))
                    co=to_numpy(reg({'vertices':p.v3d[j:j+1].float()})[0])[order]
                    K=to_numpy(e.K)
                    co2=co@K.T
                    co2=(co2[:,:2]/co2[:,2:])@M[:,:2].T+M[:,2]
                    R=to_numpy(p.bone_poses[j,:,:3,:3])
                    xyz=to_numpy(p.j3d[j])
                    # Rotate the camera-space vectors so they agree with the *uncropped* frame.
                    A=np.eye(3)
                    A[:2,:2]=M[:,:2]/np.linalg.norm(M[:,0])
                    if flip:
                        uv,xyz,R=uv[:,swap],xyz[swap],R[swap]
                        co,co2=co[FLIP[:23]],co2[FLIP[:23]]
                        R=R@np.diag([-1.,1.,1.])
                    out['conf'][q]=score[j]
                    out['shape'][q]=to_numpy(p.shape[j]).reshape(-1)[:11]
                    out['focal'][q]=K[0,0]*np.linalg.norm(M[:,0])
                    out['rot'][q]=A@R
                    out['joints'][q]=xyz@A.T
                    out['uv'][q]=uv[j]
                    out['coco'][q]=co@A.T
                    out['points'][q]=co2
                q+=1
            if q%120<len(items) or q<=bs or q==n:
                print(tag,q,n,ids[q-1],round(time.perf_counter()-t,2),np.round(np.percentile(out['conf'][:q],[0,5,50,95]),3),flush=True)
            if q%900<len(items) and q>bs:
                np.savez(f'work/{tag}_partial.npz',ids=ids[:q],**{k:v[:q] for k,v in out.items()})
    save_complete(tag,ids,out)
    return out

def save_complete(tag,ids,out):
    final=Path(f'work/{tag}.npz')
    np.savez(final,ids=ids,**out)
    with np.load(final,allow_pickle=False) as check:
        if len(check['ids'])!=len(ids) or any(check[k].shape!=v.shape for k,v in out.items()):
            raise RuntimeError(f'Incomplete archive {final}')
    Path(f'work/{tag}_partial.npz').unlink(missing_ok=True)
def run(mode,bs=6):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    print('device',device)
    api=net(device)
    ids=load().frames
    b=np.load('work/boxes.npy')
    if mode=='sample':
        ids=np.array([i for i in SAMPLE if i<len(b)])
        data=evaluate(*api,ids,b,'hmr_sample',bs,device)
        print(np.c_[ids,data['conf'],data['focal'],data['joints'][:,0,2]].round(3))
    elif mode=='base':evaluate(*api,ids,b,'hmr',bs,device)
    elif mode=='flip':evaluate(*api,ids,b,'hmr_flip',bs,device,flip=True,pad=1.19)
    elif mode=='rot':evaluate(*api,ids,b,'hmr_rot',bs,device,angle=18,pad=1.47)
    else:raise ValueError(mode)
if __name__=='__main__':run(*sys.argv[1:2],bs=int(sys.argv[2]) if len(sys.argv)>2 else 6)
