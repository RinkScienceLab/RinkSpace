"""Robust consensus over test-time augmentations. Keeps confidence and disagreement distinct."""
import numpy as np
from pathlib import Path
from .timeline import load,odd_window,samples
from .cameras import read,tilt_scale
from .util import read_many,write_json
from scipy.ndimage import median_filter,binary_opening,maximum_filter1d

def fuse(px,sigma):
    """(T, K, A, xys). Multiple modes (e.g. limb swaps) are not simply averaged."""
    uv=px[...,:2]
    score=px[...,2].clip(.005,1)
    w=score**2
    duv=uv[:,:,:,None]-uv[:,:,None]
    dist2=(duv**2).sum(-1)
    size=np.asarray(sigma).reshape((-1,1,1))
    agree=1/(1+dist2/(size**2)[...,None])
    good=(agree*w[:,:,None]).sum(-1)+.03*score
    top=good.argmax(-1)
    p=np.take_along_axis(uv,top[...,None,None],axis=2)[:,:,0,:]
    for it in range(3):
        r2=((uv-p[:,:,None])**2).sum(-1)
        weights=w/(1+r2/size**2)**1.5
        p=(uv*weights[...,None]).sum(2)/np.maximum(1.e-9,weights.sum(2))[...,None]
    disp=np.sqrt((r2*score).sum(-1)/np.maximum(1.e-12,score.sum(2)))
    conf=np.sqrt((w/(1+r2/size**2)).mean(-1))
    return p,conf,disp

def read_tta(prefix,T,keys=None):
    settings=['','_flip','_rot','_rot2'] if keys is None else keys
    est=[]
    for end in settings:
        file=Path('work/'+prefix+end+'.npz')
        if not file.is_file():continue
        f=np.load(file)
        assert np.array_equal(T.frames,f['ids']),file
        p=f['pose']
        est.append(p[:,:,[0,1,3]] if prefix=='rtm' else p)
    return np.stack(est,2) if est else None
def combine(include_vit=True,require=False):
    T=load()
    b=np.load('work/boxes.npy')[T.frames,:4]
    r=read_tta('rtm',T)
    v=read_tta('vit',T) if include_vit else None
    if require and (r.shape[2]!=4 or v is None or v.shape[2]!=4):raise ValueError('Incomplete pose inference')
    scale=np.maximum(b[:,2],b[:,3])
    p,s,d=fuse(r,np.maximum(3,scale*.038))
    if v is not None:
        v[...,2]=np.clip(v[...,2]*1.03,0,1)
        allp=np.concatenate([r[:,:17],v],axis=2)
        p[:,:17],s[:,:17],d[:,:17]=fuse(allp,np.maximum(3,scale*.041))
    return p,s,d,b
def rough_feet(p,b,C,*,compact=False):
    # 2D proxy only, never fit flight by intersecting an airborne toe ray with the ice.
    feet=p[:,[17,18,19,20,21,22]].reshape(len(p),2,3,2)
    mid=feet.mean(2)
    ankle=p[:,[15,16]]
    scale0=np.maximum(b[:,2],b[:,3])/1.56
    pix=mid.copy()
    pix[:,:,1]=feet[...,1].max(2)+scale0[:,None]*.046
    pix[:,:,1]=np.maximum(pix[:,:,1],ankle[...,1]+scale0[:,None]*.087)
    a=np.arange(len(p))
    pixel=pix[a,pix[...,1].argmax(1)]
    xyz,f=tilt_scale(C.cam,C.center,pixel,C=C)
    boxscale=np.maximum(b[:,2],b[:,3])/1.61
    rate=load().rate
    plausible=(f>boxscale*.64)&(f<boxscale*1.95)
    if compact:
        # In a deep sit spin or kneeling pose both box dimensions can
        # fall below 0.8 m. Trust the ice ray when the hip also lies low,
        # the pixel is inside the image and the foot is inside the rink.
        # Preserve the original proposal scale for frozen blade crops.
        height=(pixel[:,1]-p[:,11:13,1].mean(1))/np.maximum(1.,f)
        inside=(np.abs(xyz[:,:2])<np.asarray(C.dim[:2])*.5).all(1)
        low=(C.valid & inside & (height>0) & (height<.71)
             & (pixel[:,1]<1080) & (f>=boxscale*1.95) & (f<boxscale*2.85))
        sustained=binary_opening(low,np.ones(samples(rate,.06),bool))
        # The outstretched leg can point at the camera twice a revolution.
        # Allow briefer recurrences within the same low pose and shot.
        for shot in np.unique(C.shot[sustained]):
            ix=C.shot==shot
            window=odd_window(rate,.36)
            plausible[ix] |= low[ix] & maximum_filter1d(sustained[ix],window)
    res=np.where(plausible,f,boxscale)
    res=median_filter(res,odd_window(rate,.08))
    return pixel,xyz,res
def main():
    p,s,d,b=combine()
    C=read()
    pix,xyz,sc=rough_feet(p,b,C,compact=True)
    np.savez('work/measure.npz',pts=p,score=s,spread=d,boxes=b,pixel=pix,scale=sc,proxy=xyz)
    print('score',np.percentile(s[:,:23],[10,50,90]),'spread',np.percentile(d[:,:23],[10,50,90]))
    for tag in np.unique(C.label):
        at=(C.label==tag)&C.valid
        if at.sum()<10:continue
        print(tag,'n',at.sum(),'px/m',np.percentile(sc[at],[1,50,99]).round(2),'box m',np.percentile((b[:,3]/sc)[at],[5,50,95]).round(2))
    for f in np.where(C.shot[:-1]!=C.shot[1:])[0]:
        w=np.arange(max(f-1,0),min(f+3,len(sc)))
        print(np.c_[C.ids[w],xyz[w,:2],sc[w],b[w,3]/sc[w]].round(2).tolist())
if __name__=='__main__':main()
