"""Continuous trajectory on the rink. Keep the image azimuth and range information
separate: the latter becomes very weak at a grazing camera angle. This is the
initialization, followed by a joint perspective/kinematic fit and filtered metrics.
"""
import numpy as np
from pathlib import Path
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d,median_filter,maximum_filter1d
from .skeleton import *
from .ptz import ray,angles,basis,plane,project,undist
from .events import read_motion
from .timeline import load,odd_window
from .clocking import Clock
from .cameras import read
from .body import read_body
from .util import write_json

def difference(n,order=1):
    coeff=np.diff(np.eye(order+1),n=order,axis=0)[0]
    return sp.diags(coeff,np.arange(order+1),shape=(n-order,n),format='csr')
def blockrows(d):
    n,k,c=d.shape
    return sp.csr_matrix((d.ravel(),np.broadcast_to((np.arange(n)[:,None,None]*c+np.arange(c)),d.shape).ravel(),np.arange(n*k+1)*c),shape=(n*k,n*c))
def irls_motion(J,y,w,stencils,cutoff=2.5,start=None,rounds=8):
    """J (t, constraints, variables) rows act only on one sample.
    stencils: (order, inverse sigma, target). Vectors are stacked sample-major.
    """
    n,k,c=J.shape
    mat=blockrows(J)
    reg=sp.eye(n*c,format='csc')*1.e-8
    b=np.zeros(n*c)
    for order,precision,goal in stencils:
        P=np.broadcast_to(np.asarray(precision,dtype='d'),(n-order,c)).ravel()
        delta=sp.kron(difference(n,order),sp.eye(c),format='csr')
        reg+=delta.T@sp.diags(P**2)@delta
        if goal is not None:b+=delta.T@(np.asarray(goal).ravel()*P**2)
    w=np.nan_to_num(w.ravel())
    y=np.nan_to_num(y.ravel())
    cutoff=np.broadcast_to(np.asarray(cutoff),(n,k)).ravel()
    a=None if start is None else start.ravel().copy()
    for i in range(rounds):
        f=max(1.,4-i)
        ww=w**2 if a is None else w*w/np.sqrt(1.+(w*(mat@a-y)/(cutoff*f))**2)
        H=reg+mat.T@sp.diags(ww)@mat
        a=spsolve(H.tocsc(),b+mat.T@(ww*y))
    return a.reshape(n,c)
def prior_distance(B,C,M,base):
    """Robust depth from image scale. Unreliable in foreshortening, used softly."""
    xyz=B.xyz[:,:17]@C.rotation_matrices(safe=True).transpose(0,2,1)
    uv=C.undistort_normalized(B.points[:,:17],safe=True)
    # Regress a single perspective scale in each sample, robust to distal outliers.
    x=xyz[:,:,:2].copy()
    w=B.score[:,:17]**2
    anchor=mass(uv)
    # (x_i-x_center) - r_i z_i = D (r_i - r_center)  up to a shared intercept
    u=uv-anchor[:,None]
    x-=uv*xyz[:,:,2:]
    x=x-mass(x)[:,None]
    dist=np.ones(len(w))
    for j in range(4):
        dist=(w*dot(x,u)).sum(1)/np.maximum((w*dot(u,u)).sum(1),1.e-9)
        r=norm(x-u*dist[:,None,None])
        w=B.score[:,:17]**2/np.sqrt(1+(r/.064)**2)
    return dist.clip(2.,68.)
def support_obs(C,B,M):
    """Candidate image ground pixel and local foot lever arm. This stage must
    not assume that an elevated airborne skate is on the ice."""
    base=np.load('work/flight_signal.npz')['uv'].astype('d')
    pix=base.copy()
    k=B.k
    b=B.blade
    conf=B.blade_conf
    n=len(k)
    dt=b[:,:,1]-b[:,:,0]
    u=b.mean(2)+dt*np.sign(dt[...,1:])*np.minimum(.47,np.abs(dt[...,1:])/(k[:,None,None]*.22))
    u[...,1]+=.0052*k[:,None]
    x=B.xyz
    mid=mass(x)
    F,U=boot_axes(x)
    lever=x[:,15:17]-mid[:,None]+B.scale*(.025*F-.112*U)
    H=lever[...,2].copy()
    rough=B.points[:,15:17,1]+k[:,None]*.12
    yp=np.where(conf>.31,u[...,1],rough)
    loss=(base[:,1,None]-yp)/k[:,None]
    front=np.argmax(yp+.14*k[:,None]*(conf-.3)-.32*k[:,None]*(H-H.min(1,keepdims=True)),axis=1)
    known=M.support>=0
    front[known]=M.support[known]
    a=np.arange(n)
    good=conf[a,front]*np.minimum(1.,.118/(.0001+np.abs(loss[a,front])))
    mix=(good*1.14).clip(0,.95)
    pix+=mix[:,None]*(u[a,front]-pix)
    # A silhouette bottom can detect a raised skate being mistaken for a support.
    if Path('work/contours.npz').is_file():
        co=np.load('work/contours.npz')
        bt=co['bottom'].copy()
        bt[:,1]+=.0028*k
        gap=(bt[:,1]-pix[:,1])/k
        valid=(co['trust']>.79)&(abs(gap)<.29)
        soft=np.where((gap<-.018),.32,.63)*np.clip(1.-good,.16,.96)
        pix+=np.where(valid,soft,0.)[:,None]*(bt-pix)
    arm=lever[a,front]
    if M.info.get('hand_support'):
        from .posture import hand_support
        palms=hand_support(C.ids,M.info)
        j=np.flatnonzero(palms.any(1))
        weights=palms[j]/palms[j].sum(1,keepdims=True)
        arm[j]=(x[j,9:11]*weights[...,None]).sum(1)-mid[j]
        pix[j]=(B.points[j,9:11]*weights[...,None]).sum(1)
        pix[j,1]+=.075*B.scale*k[j]
        good[j]=.4*B.score[j,9:11].mean(1)
    if M.info.get('seated'):
        from .posture import seated
        j=seated(C.ids,M.info)
        arm[j]=x[j,11:13].mean(1)-mid[j]
        pix[j]=B.points[j,11:13].mean(1)
        pix[j,1]+=.105*B.scale*k[j]
        good[j]=.48*B.score[j,11:13].mean(1)
    return pix,arm,good,front

def first(C,T,M,B,save=True):
    rate=float(T.rate)
    n=len(T.t)
    vid=C.valid
    u=mass(B.points)
    high=(M.spin>0)
    near=maximum_filter1d(high.astype('d'),odd_window(rate,.12))
    fly=M.flight>0
    px,lever,quality,leg=support_obs(C,B,M)
    r=C.ray_directions(u,unit=False,safe=True)
    r0=C.ray_directions(px,unit=False,safe=True)
    D=prior_distance(B,C,M,r)
    heading=unit(r[:,:2])
    lateral=np.stack([-heading[:,1],heading[:,0]],1)
    slope=-r0[:,2]/np.maximum(norm(r0[:,:2]),1.e-6)
    forward=unit(r0[:,:2])
    c=C.optical_centers(safe=True)
    low=(c[:,2]<1.45)
    down=(np.abs(slope)>.38)
    model=(C.label=='wide')|down
    J=np.stack([lateral,slope[:,None]*forward,heading],axis=1)
    # bearing of tracked centre, ground height at observed foot pixel, rough range.
    y=np.stack([dot(lateral,c[:,:2]),c[:,2]+slope*dot(forward,c[:,:2]-lever[:,:2]),dot(heading,c[:,:2])+D*norm(r[:,:2])],1)
    s=B.score[:,5:17].mean(1)
    noise=1.+1.4*(.8-s).clip(0,.7)+140./np.maximum(190.,B.k)*.25
    sigma_lat=(.012+.025*high+.013*fly)*noise
    sigma_depth=((.013+.036*(1.-quality)**2+.011*high)*noise+.014*model+.005*low)
    sigma_size=(.06+.115*high+.065*fly+.04*model)*D*noise
    w=vid[:,None]/np.stack([sigma_lat,sigma_depth,sigma_size],1)
    if getattr(C.model,'kind','')=='chongqing_sp26':
        # Weak ground_info landing points stay >0 while damped so a single far-low weak pixel never dictates global depth.
        gi=C.ground_risk(px)
        w[:,1]*=np.where(vid,gi['depth_trust'],0.)
    w[fly,1]=0
    if M.info.get('legs_occluded'):
        from .posture import masks
        hidden=masks(C.ids,M.info)
        # A crop at the near boards provides neither boot rays nor body scale.
        w[hidden,1:]=0
        w[hidden,0]*=.34
    w[C.dissolve]*=.36
    w[~np.isfinite(y)]=0
    level=.0072/(rate/25)**2
    toler=level*(1-.67*near)
    toler[fly]=level*.10
    coasting=np.full(n-1,.56)
    coasting[~vid[:-1]]=.003
    coasting[high[:-1]]=.109
    coasting*=25./rate
    jerk=level*.85*25./rate
    st=[(1,1/coasting[:,None],None),(2,1/toler[1:-1,None],None),
        (3,1/jerk,None)]
    clock=Clock(C,T)
    if clock.active:
        # Stack the two ray systems on overlapping instants. Missing instants
        # receive only the temporal prior. Preserve the source sampling for all
        # camera and anthropometric terms below.
        m=len(clock.grid)
        u=clock.take
        Jc=np.zeros((m,3*int(clock.count.max()),2))
        yc=np.zeros(Jc.shape[:2]);wc=np.zeros_like(yc)
        off=np.zeros(n,int)
        for j in clock.double:off[u==j]=np.arange(clock.count[j])
        for j in range(3):
            index=(u,off*3+j)
            Jc[index]=J[:,j];yc[index]=y[:,j];wc[index]=w[:,j]
        st=[(1,1/clock.pack(np.r_[coasting,coasting[-1]])[:-1,None],None),
            (2,1/clock.pack(toler)[1:-1,None],None),(3,1/jerk,None)]
        track=clock.expand(irls_motion(Jc,yc,wc,st,rounds=10))
    else:track=irls_motion(J,y,w,st,rounds=10)
    ice_xy=C.ice_xy(px)
    proxy=np.column_stack([ice_xy,np.zeros(len(ice_xy))])
    # Non-observed spans are filled only to make the display continuous.
    good=np.flatnonzero(vid)
    for k in range(2):track[~vid,k]=np.interp(T.t[~vid],T.t[vid],track[vid,k])
    vel=clock.expand(np.gradient(clock.pack(track),axis=0))*rate
    dep=dot(track-c[:,:2],heading)/np.maximum(norm(r[:,:2]),1.e-6)
    z=c[:,2]+r[:,2]*dep
    k=C.focal_px(safe=True)/np.maximum(dep,.5)
    z[~vid]=.82*B.scale
    k[~vid]=B.k[~vid]
    xyz=np.c_[track,z]
    errors=np.einsum('tkd,td->tk',J,track)-y
    if save:np.savez('work/track.npz',xyz=xyz,pixels=px,feet=proxy,foot=leg,lever=lever,scale=k,err=errors,range=dep,size=D,quality=quality,vel=vel)
    return xyz,k,errors

def report():
    C,T,M,B=read(),load(),read_motion(),read_body()
    first(C,T,M,B)
    d=np.load('work/track.npz')
    x,err=d['xyz'],d['err']
    v=norm(d['vel'])
    def pct(q):return np.percentile(q,[2,50,98],axis=0).round(3).tolist()
    for i in np.unique(C.shot):
        a=(C.shot==i)&C.valid
        if not a.any():continue
        use=a&(M.flight==0)
        print(C.label[a][0],C.ids[a][0],int(a.sum()),'v',pct(v[a]),'dist',round(v[a].sum()/float(T.rate),1),'z',pct(x[a,2]),'e',pct(err[use]))
    cut=np.where(np.diff(C.shot))[0]
    for f in cut:
        p=np.array([f,f+1])
        print(C.ids[p].tolist(),x[p].round(2).tolist(),'v',v[p].round(2).tolist(),'miss',err[p,:2].round(3).tolist())
    print('min max',x.min(0),x.max(0),'peak',v.max(),int(C.ids[v.argmax()]))
if __name__=='__main__':report()
