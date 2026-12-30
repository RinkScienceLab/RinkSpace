"""Short-window lifting in the athlete's rotating coordinate system.
A nearly fixed spinning pose offers several projections. This is a temporal prior,
not simultaneous multi-camera evidence. Motion is allowed between these views.
"""
from pathlib import Path
import numpy as np,cv2,sys
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from .util import write_json,unit,read_many,get
from .skeleton import *
from .events import read_motion
from .ptz import basis,undist,project,ray,plane
from .cameras import read
from .timeline import load
from .body import read_body
from .track import first

def local_system(C,M,ground,pixels):
    """A x + b = 0, linearized in the local 3D point, numerator of projection error."""
    coords=C.undistort_normalized(pixels,safe=True)
    R=C.rotation_matrices(safe=True)[:,None]
    eq=R[:,:,:2]-coords[...,None]*R[:,:,2:3]
    offset=np.einsum('tkcd,td->tkc',eq,ground-C.optical_centers(safe=True))
    return eq@rotz(-M.theta)[:,None],offset
def localto(C,M,ground,x):
    return turn(x,M.theta)+ground[:,None]
def coframe(M,ground,x):
    return turn(x-ground[:,None],-M.theta)
def reproject(C,M,ground,x):
    return C.project(localto(C,M,ground,x))

def held_template(A,b,confidence,prior,scale):
    """Robust initial triangulation in a rotating frame during a reviewed hold.

    Estimate each joint separately from its projection equations over the
    hold. The smallest eigenvalue measures whether the viewing directions
    actually constrain depth. A single direction cannot override the seed.
    """
    base=np.median(prior,axis=0)
    x=base
    reg=.0015
    for radius in (1.,.25,.12,.075,.05,.035):
        error=norm((A@x[None,...,None])[...,0]+b)
        weight=confidence**2/(1+(error/(radius*scale))**2)
        wt=A.transpose(0,1,3,2)*weight[...,None,None]
        H=(wt@A).mean(0)
        rhs=-(wt@b[...,None])[...,0].mean(0)
        x=np.linalg.solve(H+reg*np.eye(3),(rhs+reg*base)[...,None])[...,0]
    strength=np.linalg.eigvalsh(H)[:,0]
    return x,.88*np.clip((strength-.005)/.025,0.,1.)

def seed_held(C,M,ground,E,G,scale):
    """Blend only the starting pose. Keep the free motion and image losses."""
    if not M.info.get('held_spin'):
        return
    A,b=local_system(C,M,ground,E['uv'])
    for lo,hi in M.info['held_spin']:
        ids=np.flatnonzero((C.ids>=lo)&(C.ids<=hi)&C.valid)
        # Within one shot capture steps and view steps agree. A cut could
        # introduce a gap, a repeated instant or both.
        if len(ids)<3 or np.any(np.diff(ids)!=1) or np.ptp(C.shot[ids]):
            continue
        x,w=held_template(A[ids],b[ids],E['weight'][ids],G[ids],scale)
        G[ids]+=w[None,:,None]*(x[None]-G[ids])

def gfilter(x,sig):
    return gaussian_filter1d(x,sig,axis=0,mode='nearest',truncate=2.7)
def local_solve(C,M,ground,uv,quality,prior,prior_w,sigma,scale=1.,reg=.24):
    A,b=local_system(C,M,ground,uv)
    AT=A.transpose(0,1,3,2)
    H=AT@A
    g=-(AT@b[...,None])[...,0]
    ix=quality[...,None]
    f=lambda x:gfilter(x,sigma)
    # Saturate each single view's influence when the estimated depth is unreliable.
    pr=f(prior*prior_w[...,None])/(f(prior_w[...,None])+.00001)
    q=quality**2
    x=pr.copy()
    for j,eps in enumerate([2.,.24,.125,.074,.055]):
        e=norm((A@x[...,None])[...,0]+b)
        w=q/(1+(e/(eps*scale))**2)
        # Small prior protects the almost-parallel case. Mean support is unconstrained.
        diag=reg*f(prior_w).clip(.12,1.)*(.33+.67*min(1.,j/2.))
        h=f(H*w[...,None,None])+np.eye(3)*diag[...,None,None]
        rhs=f(g*w[...,None])+pr*diag[...,None]
        x=np.linalg.solve(h,rhs[...,None])[...,0]
    return x
def get_axis(C,M,B,T):
    if not Path('work/track.npz').exists():first(C,T,M,B)
    track=np.load('work/track.npz')
    root=track['xyz']
    base=root.copy();base[:,2]=0.
    # The ground projection of the visible skating boot is more reliable than
    # a lever arm estimated from an occluded hip, especially in a top view.
    if Path('work/bootviews.npz').exists():
        A=np.load('work/bootviews.npz')['boots']
        candidates=C.plane(A[...,:2],z=.089*B.scale)
        dist=norm(candidates-base[:,None])
        dist=np.where(np.isfinite(dist),dist,1.e6)
        slot=np.argmin(dist+.68*(1-A[...,-1]),1)
        j=np.arange(len(root))
        err=np.nan_to_num(candidates[j,slot]-base,nan=0.0)
        use=(M.spin>0)&(M.support>=0)&C.valid
        w=A[j,slot,-1]*use/(1+(dist[j,slot]/.31)**2)
        d=gfilter((err*w[:,None]),float(T.rate)*.22)/(.035+gfilter(w[:,None],float(T.rate)*.22))
        high=np.clip((-C.rotation_matrices(safe=True)[:,2,2]-.31)/.24,0,1)
        base+=d*(high*.85+.15)[:,None]
    prior=coframe(M,base,root[:,None]+B.xyz-mass(B.xyz)[:,None])
    return base,prior
def solve(C,M,B,T,save=True):
    ground,prior=get_axis(C,M,B,T)
    s=B.score.astype('d').copy()
    p=B.points.astype('d').copy()
    k=np.load('work/track.npz')['scale']
    size=float(B.scale)
    i=np.arange(len(k))
    # Tie the lower skate to the visible floor. Reduces errors when a raised knee
    # is temporarily labelled as the weight-bearing foot.
    dat=np.load('work/track.npz')
    a=M.support
    side=(M.spin>0)&(a>=0)
    m=i[side];leg=a[side]
    foot=dat['pixels'][side]
    low=np.abs(C.rotation_matrices(safe=True)[:,2,2])<.4
    target=foot.copy()
    target[:,1]-=np.where(low[m],.117,.080)*k[m]*size
    ix=(m,15+leg)
    suspect=norm(p[ix]-target)>k[m]*.155*size
    weak=np.where(suspect,.98,.08)
    p[ix]=p[ix]+weak[:,None]*(target-p[ix])
    s[ix]=np.where(suspect,.66,np.maximum(.6,s[ix]))
    # Estimate each local pose from several adjacent frames with a precessing view.
    Y=prior.copy()
    trust=B.prior_conf.copy()
    for state,dev,reg in [
        (M.spin>0,.155,.035),
        ((M.flight>0)&(abs(M.omega)>1.36),.070,.043),
        ((M.spin==0)&(M.flight==0)&(abs(M.omega)>.9),.089,.11)]:
        if not np.any(state):continue
        x=local_solve(C,M,ground,p,s,prior,trust,dev*float(T.rate),scale=size,reg=reg)
        Y[state]=x[state]
    xyz=localto(C,M,ground,Y)
    if save:np.savez('work/orbit.npz',ids=C.ids,xyz=xyz,local=Y,prior=prior,ground=ground,points=reproject(C,M,ground,Y))
    return Y,ground
def display_values():
    C,M,T,B=read(),read_motion(),load(),read_body()
    Y,g=solve(C,M,B,T)
    def report(a,b):
        r=(C.ids>=a)&(C.ids<=b)
        z=Y[r]
        m=np.median(z,0)
        j=[5,6,9,10,11,12,13,14,15,16]
        print(a,b,'hip',center(m,11).round(2).tolist(),'head',center(m,3).round(2).tolist(),'facing',unit(m[0]-center(m,3)).round(2).tolist())
        print('l/r shoulder,wrists,knees,ankles',m[[5,6,9,10,13,14,15,16]].round(2).tolist())
        print('median deviation',np.median(norm(z[:,j]-m[j]),0).round(2).tolist())
    for a,b in [(1452,1521),(1611,1655),(1666,1729),(2880,2910),(4870,4909),(4971,5020)]:report(a,b)
if __name__=='__main__':
    if 'show' in sys.argv:display_values()
    else:solve(read(),read_motion(),read_body(),load())
