"""Consolidate independent image evidence. Do not manufacture measurements on missing feet.
Each white connected component may match at most one ankle; assignments are rerun
against the fitted body to recover short occlusions.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter,maximum_filter1d
from .body import read_body,assign2d,assign_blades
from .posture import suppress_skates,rail_order,suppress_reversed_rails
from .skeleton import *
from .orbit import local_solve,coframe,reproject
from .events import read_motion
from .timeline import load
from .ptz import basis,project,ray
from .cameras import read
def boot_match(B,M,C,P,k,proj_boot=None):
    data=np.load('work/bootviews.npz')
    u=data['boots']
    pixels=u[:,:,:2]
    n,h=pixels.shape[:2]
    conf=u[...,-1].copy()
    if proj_boot is None:
        refer=uvpack(P).mean(2)*.43+P[:,15:17]*.57
        refer[...,1]+=.016*k[:,None]
    else:refer=proj_boot
    d=norm(refer[:,:,None]-pixels[:,None])/k[:,None,None]
    score=(d/.093)**1.25-1.45*np.sqrt(conf[:,None])
    spin=(M.spin>0)&(M.support>=0)
    if proj_boot is None and np.any(spin):
        # Most viewing angles preserve vertical order. A raised boot is much
        # higher in the picture while the skating leg stays close to the axis.
        g=np.load('work/track.npz')['pixels']
        g[:,1]-=.092*k
        hdist=norm(pixels-g[:,None])/k[:,None]
        j=np.where(spin)[0]
        left=M.support[j]
        score[j,left]=.23*score[j,left]+.77*((hdist[j]/.115)**1.36-1.3*np.sqrt(conf[j]))
        # Allow a badly foreshortened free leg to be reassigned from boot evidence.
        tall=spin&(hdist.max(1)>.49)
        high=((g[:,1,None]-pixels[:,:,1])/k[:,None]>.42)&(conf>.12)
        j,idx=np.where(high&tall[:,None])
        score[j,1-M.support[j],idx]=np.minimum(score[j,1-M.support[j],idx],.93-1.35*np.sqrt(conf[j,idx]))
    score+=np.where(conf[:,None]<.035,100.,0.)
    # Actual assignments or a shared null state; never take the same visible region twice.
    fail=1.65 if proj_boot is not None else 2.55
    tmp=np.concatenate([score,np.full((n,2,1),fail)],-1)
    cost=tmp[:,0,:,None]+tmp[:,1,None]
    cost+=np.diag(np.r_[np.full(h,100.),0])[None]
    slot=np.stack(np.unravel_index(cost.reshape(n,-1).argmin(1),(h+1,h+1)),1)
    ok=(slot<h)&(C.valid|C.local_body)[:,None]
    ij=np.arange(n)[:,None],np.minimum(slot,h-1)
    w=conf[ij]*ok
    boot=pixels[ij]
    return boot,w,data['uv'][ij],data['conf'][ij]*ok,u[ij]
def fuse_blade(p,s,q,u,k):
    # Average coordinates only if two detections agree in both order and location.
    # Do not double count two crops of the same boot.
    e=norm(p-q).mean(2)/k[:,None]
    share=np.where(s>=u,u**2/(u*u+s*s+.00001),1.-s**2/(u*u+s*s+.00001))
    a=np.where(e>.048,(u>s).astype('d'),share)
    r=p+(q-p)*a[...,None,None]
    w=np.maximum(u,s)
    w*=np.where((e>.075)&(np.minimum(u,s)>.3),.52,1.)
    return r,w


def unique_rails(b, q, ankle, k):
    """Two independently cropped images can still describe the same skate."""
    same = norm(b[:, 0]-b[:, 1]).mean(1) < .035*k
    # Compare like with like, retaining depth ambiguity when the two ankles
    # coincide. Never let two copies force both boots to face the same way.
    delta = b.mean(2)-ankle
    delta[..., 1] -= .115*k[:, None]
    score = q/(.026+norm(delta)/k[:, None])
    i = np.flatnonzero(same)
    q[i, score[i].argmin(1)] *= .025
def evidence(B,M,C,T,ref=None,proj_boot=None,proj_blade=None,extra=True):
    track=np.load('work/track.npz')
    orb=np.load('work/orbit.npz')
    k=track['scale']*B.scale
    sw=M.spin>0
    if ref is None:
        ref=B.prior_pixels.copy()
        ref[sw]=orb['points'][sw]
    p,s,spread,flip=assign2d(T,C,ref,k,extra)
    b,q,swap=assign_blades(p,s,ref,k,proj=proj_blade)
    boot,bq,b2,q2,details=boot_match(B,M,C,ref,k,proj_boot)
    # Reject a blade proposal attached to another, much lower foot in an inverted pose.
    mismatch=norm(b.mean(2)-boot)/k[:,None]
    q[(bq>.18)&(mismatch>.245)]*=.05
    q2*=np.clip(1.-np.maximum(0.,norm(b2.mean(2)-boot)/k[:,None]-.18)*7,.03,1)
    b,q=fuse_blade(b,q,b2,q2,k)
    unique_rails(b,q,p[:,15:17],k)
    suppress_skates(C.ids,M.info,p,k,b.mean(2),q)
    suppress_reversed_rails(rail_order(C.ids,C.shot,C.valid,M.info),b,q,k)
    suppress_skates(C.ids,M.info,p,k,boot,bq)
    if proj_blade is not None:
        match=norm(b-proj_blade).mean(2)/k[:,None]
        alt=norm(b[:,:,::-1]-proj_blade).mean(2)/k[:,None]
        # Orientation ambiguities are downweighted, never silently reversed.
        q[alt+.046<match]*=.26
    hair=np.load('work/appearance.npz')['hair']
    hb=center(ref,3)
    hq=hair[:,2]*np.minimum(1.,(.174*k/np.maximum(.5,norm(hair[:,:2]-hb)))**3)
    return dict(uv=p,weight=s,spread=spread,blade=b,bladeq=q,boot=boot,bootq=bq,hair=hair[:,:2],hairq=hq,detail=details)

def boot_lift(B,M,C,T,E):
    orb=np.load('work/orbit.npz')
    fwd,up=boot_axes(B.xyz)
    g=orb['ground']
    prior=orb['local'][:,15:17]+turn((fwd*.022-up*.033)*B.scale,-M.theta)
    prev=np.broadcast_to(.5,E['bootq'].shape)
    estimate=local_solve(C,M,g,E['boot'],np.clip(E['bootq']*1.7,0,1),prior,prev,float(T.rate)*.211,scale=B.scale,reg=.010)
    q=gaussian_filter1d(np.clip(E['bootq']*1.65,0,1),axis=0,sigma=float(T.rate)*.157)
    return estimate,q
def save():
    from .binding import load_project_binding,stamp_npz_provenance
    binding=load_project_binding('.',require=False,entry_point='ice.observations.save')
    B,M,C,T=read_body(),read_motion(),read(),load()
    E=evidence(B,M,C,T)
    E['spin_boot'],E['spin_bootq']=boot_lift(B,M,C,T,E)
    prov=stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name='ice.observations')
    np.savez('work/observations.npz',ids=C.ids,**E,**prov)
    print('skate measurements',np.sum(B.blade_conf>.45,axis=0),np.sum(E['bladeq']>.45,axis=0))
    for q in ['hairq','bootq','bladeq']:
        print(q,np.percentile(E[q],[10,25,50,75]).round(2))
if __name__=='__main__':save()
