"""Find flight candidates from calibrated, zoom-independent image evidence.
The screen graphics are never input to the detector. Distinguish toe-pick contact,
short choreographic hops, flying spin entries, and multirevolution jumps.
"""
import numpy as np,sys
from pathlib import Path
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.signal import find_peaks
from .cameras import *
from .timeline import load,samples
from .phase import TAU,body_sources
from .util import write_json

def bottom(q,C,blade=True):
    uv=q['pixel'].copy()
    b=q['boxes']
    s=q['scale']
    edge=b[:,1]+.5*b[:,3]
    v=(edge-uv[:,1])/s
    # Boxes contain a detector margin, so they give an auxiliary upper bound, not truth.
    weak=(np.abs(v)>.16)
    uv[:,1]+=(np.where(weak,.85,.24)*v)*s
    if blade and Path('work/blade.npz').exists():
        d=np.load('work/blade.npz')
        a=d['uv']
        u=d['confidence']
        flat=a.mean(2)
        delta=a[:,:,1]-a[:,:,0]
        # closer end in the broadcast, barring an almost overhead shot
        coefficient=np.clip(abs(delta[...,1])/(s[:,None]*.095),.0,1)*.5
        end=flat+np.sign(delta[...,1:])*coefficient[...,None]*delta
        end[...,1]+=.004*s[:,None]
        maxpix=end[:,:,1]+np.minimum(0,u-.38)*s[:,None]*.085
        j=np.argmax(maxpix,axis=1)
        m=np.arange(len(s))
        a=end[m,j]
        w=np.clip((u[m,j]-.16)/.55,0,.95)
        w*=np.minimum(1.,(.145*s/np.maximum(1,np.abs(uv[:,1]-a[:,1])))**2)
        uv+=w[:,None]*(a-uv)
    return uv
def upward_ray(uv,C,j=None):
    if hasattr(C,'ray_directions'):
        d=C.ray_directions(uv,j=j,unit=True,safe=True)
        return -d[...,2]/np.maximum(np.hypot(d[...,0],d[...,1]),1.e-6)
    return np.tan(angles(uv,C.cam)[:,1])
def elevation(tan,h,segment,rate):
    # Symmetric quadratic prediction using only observations outside the hypothesized jump.
    dt=np.arange(-round(rate*.68),round(rate*.68)+1)
    inds=(np.arange(len(tan))[:,None]+dt).clip(0,len(tan)-1)
    u=dt/rate
    D=np.stack([np.ones_like(u),u,u**2],-1)
    active=(abs(u)>=.30)&(segment[inds]==segment[:,None])
    need=samples(rate,.12,3)
    ok=(np.sum(active&(u<0),1)>=need)&(np.sum(active&(u>0),1)>=need)
    w=active*np.exp(-abs(u)/.42)
    y=tan[inds]
    for j in range(3):
        A=(D.T*w[:,None])@D+np.diag([.000001,.00005,.003])*(rate/25.)
        b=(w*y)@D
        theta=np.linalg.solve(A,b[:,:,None])[...,0]
        r=(y-theta@D.T)/(tan.clip(.01)/h)[:,None]
        w=active*np.exp(-abs(u)/.42)/np.sqrt(1+(r/.033)**2)
    rho=h/theta[:,0].clip(.009)
    return np.where(ok,((theta[:,0]-tan)*rho).clip(-1,1),0)
def local_heights(uv,C,i,rate,window=.38,margin=.68):
    # Temporal baseline on this camera only. A linear range is a good prior during flight.
    dt=np.arange(-round(rate*margin),round(rate*margin)+1)
    indices=dt+i
    indices=indices[(indices>=0)&(indices<len(uv))]
    use=C.shot[indices]==C.shot[i]
    j=indices[use]
    t=(j-i)/rate
    beta=upward_ray(uv[j],C,j=j)
    H=C.optical_centers(j,safe=True)[:,2] if hasattr(C,'optical_centers') else C.center[j,2]
    D=np.stack([np.ones_like(t),t,t*t],1)
    at=abs(t)>=window
    need=samples(rate,.08,2)
    if (at&(t<0)).sum()<need or (at&(t>0)).sum()<need:return None
    w=at.astype('d')
    for _ in range(5):
        A=D.T*w
        x=np.linalg.solve(A@D+np.diag([0.,.00008,.026])*(rate/25.),A@beta)
        ref=D@x
        z=(ref-beta)*H/np.maximum(.011,ref)
        w=at/np.sqrt(1+(z/.025)**2)*np.exp(-abs(t)/.38)
    return j,t,ref,z
def angular_trace(C):
    # Raw instantaneous shoulder+pelvis yaw as an independent high-speed jump cue.
    X=body_sources(C)
    L=(X[:,:,11]-X[:,:,12])*1.3+(X[:,:,5]-X[:,:,6])
    az=(L[...,0]+1j*L[...,1])/(.05+np.linalg.norm(L[...,:2],axis=-1))
    f=az.mean(1)
    yaw=np.unwrap(np.angle(f))/TAU
    return yaw,abs(f)
def detect(verbose=False):
    T,C=load(),read()
    fps=float(T.rate)
    q=np.load('work/measure.npz')
    uv=bottom(q,C)
    r=upward_ray(uv,C)
    H_all=C.optical_centers(safe=True)[:,2] if hasattr(C,'optical_centers') else C.center[:,2]
    h=elevation(r,H_all,C.shot,fps)
    val=gaussian_filter1d(h,fps*.032)
    score=(C.valid&~C.dissolve)
    # A moving camera looking down amplifies horizontal steps; require later corroboration there.
    peaks,_=find_peaks(val*score,height=.115,prominence=.155,distance=max(4,int(fps*.48)))
    yaw,consensus=angular_trace(C)
    out=[]
    for i in peaks:
        d=local_heights(uv,C,i,fps)
        if d is None:continue
        j,t,ref,z=d
        sm=gaussian_filter1d(z,fps*.0252)
        zero=np.argmin(abs(t))
        radius=samples(fps,.04)
        k=zero+np.argmax(sm[zero-radius:zero+radius+1])-radius
        a,b=k,k
        thr=.047
        while a>0 and sm[a-1]>thr:a-=1
        while b<len(t)-1 and sm[b+1]>thr:b+=1
        if a==0 or b==len(t)-1:continue
        dtime=(b-a+1)/fps
        turns=yaw[j[b+1]]-yaw[j[a-1]]
        spin=abs(turns)/max(.08,dtime)
        marker=upward_ray(q['pts'][:,11:13].mean(1),C)[j]
        pelvis=(ref-marker)*C.center[j,2]/np.maximum(.01,ref)
        base=np.polyfit(t[abs(t)>.37],pelvis[abs(t)>.37],1)
        rise=pelvis-np.polyval(base,t)
        span=samples(fps,.12)
        rise_peak=rise[max(a,k-span):min(b+1,k+span+1)].max()
        if sm[k]<.12:continue
        width=int(b-a+1)
        main=(spin>2.3 and abs(turns)>1.3 and sm[k]>.19 and .28<dtime<.84)
        hop=(.14<dtime<.46 and rise_peak>.09 and sm[k]>.20 and r[i]<.63)
        aerial='rotational' if main else ('hop' if hop else 'weak')
        if verbose:
            print(int(C.ids[i]),C.label[i],round(sm[k],3),width,round(float(turns),2), round(float(rise_peak),2),aerial,
                  'range',int(C.ids[j[a-1]]),int(C.ids[j[b+1]]))
        if 'details' in sys.argv and sm[k]>.25:
            print('peak',C.ids[i],'z',np.round(z[zero-10:zero+11],2).tolist(),'rise',np.round(rise[zero-10:zero+11],2).tolist())
        out.append(dict(candidate=int(C.ids[i]),first_clear=int(C.ids[j[a]]),last_clear=int(C.ids[j[b]]),
                        takeoff_near=int(C.ids[j[a-1]]),landing_near=int(C.ids[j[b+1]]),type=aerial,
                        angular_change=float(turns),rise=float(rise_peak),height_signal=float(sm[k]),samples=width))
    write_json('work/flight_candidates.json',out)
    np.savez('work/flight_signal.npz',ids=C.ids,uv=uv,yaw=yaw,agree=consensus,h=h,signal=val)
    return out
if __name__=='__main__':detect(True)
