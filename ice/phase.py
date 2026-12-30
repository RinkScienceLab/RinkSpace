"""Estimate a rotation clock independent of framewise left/right identification.
A local circular spectrum pools relative horizontal joint vectors at multiple lags.
It also works for a horizontal trunk (camel) or an arched layback.
"""
import sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d,median_filter,binary_closing
from scipy.signal import hilbert
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from .cameras import *
from .timeline import load, samples
from .clocking import Clock
from .util import *
TAU=2*np.pi

def body_sources(C,tags=('hmr','hmr_flip','hmr_rot')):
    X=[]
    R=C.rotation_matrices(safe=True) if hasattr(C,'rotation_matrices') else basis(C.cam)
    if hasattr(C,'local_angles'):
        R[~C.valid]=local_basis(C)[~C.valid]
    for tag in tags:
        path=Path('work/'+tag+'.npz')
        if not path.is_file():continue
        h=np.load(path)
        assert (h['ids']==C.ids).all()
        # Root-relative vectors, converted from the image crop's optical axes to the rink.
        x=h['coco'].astype('d')
        x=(x-x[:,11:13].mean(1,keepdims=True))@R
        x[h['conf']<.10]=0
        X.append(x)
    return np.stack(X,1)
def signals(X):
    L=X[...,0]+1j*X[...,1]
    sh=L[...,5:7].mean(-1)
    head=L[...,[0,3,4]].mean(-1)
    # Independent signs for the anatomical axes plus tracked limbs.
    values=np.stack([L[...,11]-L[...,12],L[...,5]-L[...,6],sh,head,head-sh,
                     L[...,9]-sh,L[...,10]-sh,L[...,13],L[...,14],L[...,15],L[...,16],
                     L[...,0]-L[...,3:5].mean(-1)],-1)
    scale=np.array([.17,.27,.38,.55,.20,.58,.58,.35,.35,.68,.68,.108])
    importance=np.array([1.7,1.25,1.5,1.6,.55,.32,.32,.45,.45,.77,.77,.48])
    a=values/scale
    y=a/np.sqrt(.29+abs(a)**2)*importance
    return y
def components(x,rate=25.,step=.05,max_lag=None):
    y=signals(x)
    folded=(y[...,0:2]**2)*.32
    y=y.mean(1)
    folded=folded.mean(1)
    lags=np.arange(1,(samples(rate,.44) if max_lag is None else max_lag)+1)
    freqs=np.arange(-6,6+.01,step)
    def lagcorr(a):
        r=np.zeros((len(a),len(lags)),complex)
        sumsq=np.sum(abs(a)**2,axis=-1)
        for j,k in enumerate(lags):
            v=np.sum(a[k:]*np.conj(a[:-k]),-1)/np.sqrt((sumsq[k:]+.45)*(sumsq[:-k]+.45))
            off=(k+1)//2
            r[off:off+len(v),j]=v
        return r
    s=lagcorr(y)
    s2=lagcorr(folded)
    def spec(sig,sc):
        q=np.exp(-1j*(sc*TAU/rate)*lags[:,None]*freqs)
        return (sig@q).real/len(lags)
    energy=gaussian_filter1d(spec(s,1)+spec(s2,2)*.31,rate*.16,axis=0)
    sel=energy.argmax(1)
    return freqs[sel],energy.max(1),freqs,energy,y
def smooth_increment(z,rate=25.,penalty=.0009):
    # track locally consistent frequencies, allow brief drops in support for a foot change
    vel,conf,freq,power,y=components(z,rate)
    use=np.arange(0,len(freq),2)
    v=freq[use]
    # Penalize angular acceleration per second. A discrete confidence
    # break costs a fixed duration of evidence, independent of sampling.
    scale=rate/25.
    trans=np.minimum(.62*((v[:,None]-v[None,:])*scale)**2,3.45*scale)
    q=power[:,use].copy()
    back=np.empty(q.shape,dtype='i')
    for i in range(1,len(vel)):
        score=q[i-1,:,None]-trans
        back[i]=score.argmax(0)
        q[i]+=score.max(0)
    seq=np.empty(len(vel),'i')
    seq[-1]=q[-1].argmax()
    for i in range(len(seq)-2,-1,-1):seq[i]=back[i+1,seq[i+1]]
    return v[seq],conf,y

def periodic_phase(y,v,rate=25.,slow=False):
    # Recover phase by integrating wrapped relative rotations across a short graph.
    n=len(y)
    rows=[]
    cols=[]
    val=[]
    w=[]
    target=[]
    start=0
    scale=rate/25.
    lags=sorted({1,*(samples(rate,t) for t in (.04,.08,.12,.16,.24,.36,.48,.64,.84))})
    for k in lags:
        if k>=n:continue
        a=y[k:]*np.conj(y[:-k])
        f=np.angle(a.sum(-1))/TAU
        mag=np.abs(a.sum(-1))/(.1+np.sum(np.abs(a),axis=-1))
        ix=np.arange(n-k)
        rows.append(np.repeat(ix+start,2))
        cols.append(np.stack([ix,ix+k],1).ravel())
        val.append(np.tile([-1.,1.],len(ix)))
        w.append(mag**2/np.sqrt(max(1.,k/scale)))
        target.append(f)
        start+=len(ix)
    M=sp.csr_matrix((np.concatenate(val),(np.concatenate(rows),np.concatenate(cols))),shape=(start,n))
    w=np.concatenate(w)
    f=np.concatenate(target)
    D=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],(n-1,n)).tocsr()
    H=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],(n-2,n)).tocsr()
    v0=(v[1:]+v[:-1])*.5/rate
    phi=np.r_[0,v0].cumsum()
    beta=(1.75 if not slow else .6)*scale**2
    damp=(450 if not slow else 65)*scale**4
    for j in range(7):
        idx=np.rint(M@phi-f)
        e=M@phi-f-idx
        ww=w/(1+(e/(.14 if j<2 else .062))**2)
        G=sp.diags(ww)
        L=M.T@G@M+D.T@D*beta+H.T@H*damp+sp.eye(n)*.00001
        rhs=M.T@(ww*(idx+f))+D.T@(beta*v0)+phi*.00001
        phi=spsolve(L.tocsc(),rhs)
    return phi-phi[0]

def ranges(mask):
    x=np.diff(np.r_[False,mask,False].astype('i'))
    return list(zip(np.where(x==1)[0],np.where(x==-1)[0]))
def visual_phase(C,v,conf,y,rate,clock):
    """A second clock from the 2-D oscillation of head and chest.
    These markers are invariant to swapping the two limbs. Use only inside sustained turns,
    where a pass through the projected axis really is a quarter-turn.
    """
    q=np.load('work/measure.npz')
    p,s,scale=q['pts'],q['score'],q['scale']
    h=(p[:,[0,3,4],0].mean(1)-p[:,11:13,0].mean(1))/scale
    sh=(p[:,5:7,0].mean(1)-p[:,11:13,0].mean(1))/scale
    # Use one camera for each capture instant in this 1D clock. Both images
    # still contribute to the 3D fit at a multiview overlap.
    h,sh=clock.pack(h),clock.pack(sh)
    v=v.copy()
    a=np.zeros_like(h,dtype='complex128')
    b=np.zeros_like(a)
    for x,signal in [(h,a),(sh,b)]:
        clean=gaussian_filter1d(np.clip(x,-.8,.8),rate*.024)
        signal[:]=hilbert(clean-gaussian_filter1d(clean,rate*.2))
    psi=gaussian_filter1d(np.unwrap(np.angle(a))/TAU,rate*.062)
    tempo=np.gradient(psi)*rate
    mask=np.zeros_like(h)
    for direction in [1,-1]:
        use=binary_closing((v*direction>1.11)&clock.pack(C.valid),structure=np.ones(round(rate*1.94),'?'))
        for l,r in ranges(use):
            if r-l<2*rate:continue
            if np.mean(v[l:r]*direction>1.0)<.49:continue
            j=np.arange(l,r)
            reliability=np.clip((abs(a[j])-.14)/.20,0,1)*np.clip((tempo[j]-.6)*1.3,0,1)
            reliability*=np.clip(np.minimum(j-l,r-j)/(.24*rate),0,1)
            if direction==-1:
                a[j]=a[j].conj()
                b[j]=b[j].conj()
            mask[j]=reliability
            k=reliability*np.clip((.91-conf[j])/.52,.0,1)
            v[j]=v[j]*(1-k)+tempo[j]*k*direction
    cam0=C.safe_cam()[:,0] if hasattr(C,'safe_cam') else np.nan_to_num(C.cam[:,0],nan=0.0)
    view=np.exp(-1j*clock.pack(cam0))
    y=np.c_[y,a*view*mask*6.8,b*view*mask*6.]
    return v,y,a*view,mask
def estimate(verbose=True):
    T=load()
    C=read()
    rate=float(T.rate)
    clock=Clock(C,T)
    z=clock.pack(body_sources(C),mean=True)
    v,conf,y=smooth_increment(z,rate)
    v,y,head,mask=visual_phase(C,v,conf,y,rate,clock)
    phi=periodic_phase(y,v,rate)
    omega=np.gradient(phi)*rate
    phi,omega,v,conf,head,mask=map(clock.expand,(phi,omega,v,conf,head,mask))
    if verbose:
        print('intervals')
        for a,b in ranges(binary_closing((abs(v)>1.1)&C.valid,structure=np.ones(round(rate*.50),'?'))):
            if b-a>.4*rate:print(int(C.ids[a]),int(C.ids[b-1]),round(T.t[a],3),round(phi[b-1]-phi[a],3),np.percentile(omega[a:b],[5,50,95]).round(2),round(float(conf[a:b].mean()),2))
        seconds=int(np.ceil(len(v)/rate))
        for a in range(0,seconds,40):
            print(a,[(int(j),round(float(v[int(j*rate)]),2),round(float(omega[int(j*rate)]),2))for j in range(a,min(seconds,a+40))if max(abs(v[int(j*rate)]),abs(omega[int(j*rate)]))>.9])
    np.savez('work/phase.npz',ids=T.frames,v=v,confidence=conf,phase=phi,omega=omega,head=head,visual=mask)
    return phi,omega
if __name__=='__main__':estimate()
