"""Structureless bundle adjustment for a broadcast pan/tilt/zoom camera.

The world axes are right (long axis), away from the main camera, up.
Camera axes are right, down, forward. Angles in radians, focal in log pixels.
All matched static features in a fixed-center shot see the same world ray,
whether on the boards, the ice or above them. No fitting to skater joints here.
"""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from .bg import groups,config,read_boxes
from .util import *
from .timeline import load
import sys,time
CENTER=np.array([960.,540.])
def basis(cam):
    p,t,r,l=np.moveaxis(cam[...,:4],-1,0)
    sp,cp,st,ct,sr,cr=np.sin(p),np.cos(p),np.sin(t),np.cos(t),np.sin(r),np.cos(r)
    right=np.stack([cp,-sp,np.zeros_like(p)],axis=-1)
    down=np.stack([-sp*st,-cp*st,-ct],axis=-1)
    front=np.stack([sp*ct,cp*ct,-st],axis=-1)
    return np.stack([right*cr[...,None]+down*sr[...,None],down*cr[...,None]-right*sr[...,None],front],axis=-2)

def project(xyz,cam,center):
    R=basis(cam)
    v=np.einsum('...ij,...j->...i',R,xyz-center)
    uv=v[...,:2]*(np.exp(cam[...,3,None])/v[...,2:])
    if cam.shape[-1]>=5:
        k=cam[...,4:5]*np.sum(uv**2,axis=-1,keepdims=True)*1e-6
        uv=uv*(2/(1+np.sqrt((1-4*k).clip(.01))))
    return CENTER+uv
def undist(xy,cam):
    u=xy-CENTER
    if cam.shape[-1]>4:u=u/(1+cam[...,4:5]*np.sum(u**2,axis=-1,keepdims=True)*1e-6)
    return u
def ray(xy,cam):
    uv=undist(xy,cam)/np.exp(cam[...,3:4])
    return np.einsum('...ij,...i->...j',basis(cam),np.concatenate([uv,np.ones_like(uv[...,0:1])],axis=-1))
def plane(xy,cam,center,z=0):
    v=ray(xy,cam)
    return center+v*((z-center[...,2])/v[...,2])[...,None]
def angles(pix,cams,grad=False):
    p,t,r,l=cams[:,:4].T
    u,v=undist(pix,cams).T/np.exp(l)
    ct,st=np.cos(t),np.sin(t)
    x,y=np.cos(r)*u-np.sin(r)*v,np.sin(r)*u+np.cos(r)*v
    a,b=ct-st*y,st+ct*y
    h2=x*x+a*a
    h=np.sqrt(h2)
    out=np.c_[p+np.arctan2(x,a),np.arctan2(b,h)]
    if not grad:return out
    ax,ay=a/h2,x*st/h2
    m=h*(1+x*x+y*y)
    bx,by=-b*x/m,(ct*x*x+a)/m
    D=np.stack([np.column_stack([np.ones_like(x),x*b/h2,x*ay-y*ax,-x*ax-y*ay]),
                         np.column_stack([np.zeros_like(x),a/h,x*by-y*bx,-x*bx-y*by])],axis=1)
    if cams.shape[1]>4:
        r2=((pix-CENTER)**2).sum(1)*1e-6
        D=np.concatenate([D,D[:,:,3:4]*(r2/(1+cams[:,4]*r2))[:,None,None]],axis=2)
    return out,D
def integrate(key,init):
    data=np.load('work/lk_'+key+'.npz')
    pairs,M=data['pairs'],data['M']
    ids=np.unique(pairs)
    cam=np.zeros((ids.max()+1,4))
    for i,c in init.items():cam[i]=[*np.deg2rad(c[:3]),np.log(c[3])]
    for (i,j),A in zip(pairs,M):
        p,t,r,l=cam[i]
        delta=(CENTER-(A[:2,:2]@CENTER+A[:2,2]))/np.exp(l)
        zoom=np.linalg.norm(A[0,:2])
        if zoom<.83 or zoom>1.2: zoom=1.
        cam[j]=p+delta[0]/np.cos(t),t+delta[1],r,l+np.log(zoom)
    return ids,cam[ids]

def make_diff(ids,k,rate=25.,steps=None):
    stencil=np.diff(np.eye(k+1),n=k,axis=0)[0]
    ix=np.nonzero(ids[k:]-ids[:-k]<=k+1)[0]
    # Concatenated shots use disjoint id ranges. Each retained stencil
    # lies in one shot, including when the shared centre spans frame rates.
    rates=np.broadcast_to(np.asarray(rate,dtype=float),ids.shape)
    scale=(rates[ix]/25.)**k
    data=scale[:,None]*stencil
    if steps is not None:
        # Preserve constant pan velocity across an isolated skipped exposure.
        dt=np.asarray(steps,dtype=float)
        if dt.shape!=(len(ids)-1,) or not np.isfinite(dt).all() or np.any(dt<0):
            raise ValueError('Invalid PTZ sample spacings')
        if np.any(dt==0):
            # Different display samples can share a single PTZ exposure.
            # Differentiate on unique times, retaining the gaps between shots.
            first=np.flatnonzero(np.r_[True,dt>0])
            unique=ids[first]-first+np.arange(len(first))
            select=sp.eye(len(ids),format='csr')[first]
            return make_diff(unique,k,rates[first],dt[dt>0])@select
        if k==1:
            data/=dt[ix,None]
        elif k==2:
            a,b=dt[ix],dt[ix+1]
            data=np.c_[1/a,-1/a-1/b,1/b]*(2.*scale/(a+b))[:,None]
        else:
            raise ValueError('Expected first or second difference')
    return sp.csr_matrix((data.ravel(),(np.repeat(np.arange(len(ix)),k+1),
                         (ix[:,None]+np.arange(k+1)).ravel())),shape=(len(ix),len(ids)))
def adjust(ids,init,obs,weights=None,anchors=None,roll=0.,stage=0,sigmas=(5,3,1.6,1.0,.65,.5,.45,.4,.4,.4),extra=None,shared=None,rate=25.,steps=None):
    """Sparse IRLS. The Cauchy weights apply jointly to x/y in pixel units.

    Optionally optimize a short mutable vector of shared camera parameters.
    In that case extra() supplies its Jacobian in the final columns.
    """
    n,d=init.shape
    i,j=np.searchsorted(ids,obs[:,:2].astype(int)).T
    assert (ids[i]==obs[:,0]).all() and (ids[j]==obs[:,1]).all()
    u,v=obs[:,2:4],obs[:,4:6]
    if weights is None: weights=np.ones(len(obs))
    reg1=sp.kron(make_diff(ids,1,rate,steps),sp.diags([0,0,1/.00009,0,1/.00032][:d]))
    reg2=sp.kron(make_diff(ids,2,rate,steps),sp.diags([1/.001,1/.0008,1/.00006,1/.0006,1/.00014][:d]))
    # Straight horizon prior for tripod mounted cameras. A small roll is permitted.
    reg0=sp.diags(np.tile([0,0,1/.005,0,1/.025][:d],n))
    P=(reg0.T@reg0+reg1.T@reg1+reg2.T@reg2).tocsc()
    goal=np.zeros_like(init)
    goal[:,2]=roll
    if d==5:goal[:,4]=init[:,4]
    bias=reg0.T@(reg0@goal.ravel())
    if anchors:
        dw=np.zeros_like(init)
        q=np.zeros_like(init)
        for frame,(target,scale) in anchors.items():
            a=np.searchsorted(ids,frame)
            q[a,:len(target)]=target
            dw[a,:len(scale)]=1/np.square(scale)
        P=P+sp.diags(dw.ravel())
        bias+=dw.ravel()*q.ravel()
    a=init.copy()
    lift=None
    if steps is not None and np.any(np.asarray(steps)==0):
        # Tie all camera parameters exactly instead of dividing by a tiny dt.
        first=np.flatnonzero(np.r_[True,np.asarray(steps)>0])
        index=np.cumsum(np.r_[0,np.asarray(steps)>0])
        a=a[first][index]
        lift=sp.kron(sp.eye(len(first),format='csr')[index],sp.eye(d),format='csr')
        if shared is not None:
            lift=sp.block_diag((lift,sp.eye(len(shared))),format='csr')
    indices=np.concatenate([d*i[:,None]+np.arange(d),d*j[:,None]+np.arange(d)],axis=1)
    indices=np.repeat(indices,2,axis=0).astype('i').ravel()
    ip=np.arange(2*len(i)+1,dtype='i')*2*d
    for it,sigma in enumerate(sigmas):
        x,D=angles(u,a[i],True)
        y,E=angles(v,a[j],True)
        scale=np.exp((a[i,3]+a[j,3])/2)
        sf=np.c_[scale*np.cos((x[:,1]+y[:,1])/2),scale]
        e=(x-y)*sf
        dist=np.linalg.norm(e,axis=1)
        wt=weights/np.sqrt(1+(dist/sigma)**2)
        s=sf*wt[:,None]
        # d log(f) of the geometric mean normalization avoids a bias to infinite focal.
        D[:,:,3]+=.5*(x-y)
        E[:,:,3]-=.5*(x-y)
        data=np.concatenate([D,-E],axis=2)*s[:,:,None]
        J=sp.csr_matrix((data.ravel(),indices,ip),shape=(2*len(i),d*n))
        A=J.T@J+P
        g=J.T@(e*wt[:,None]).ravel()+P@a.ravel()-bias
        if extra is not None:
            Q,H=extra(a,sigma)
            if shared is not None:
                A=sp.block_diag((A,sp.csr_matrix((len(shared),len(shared)))),format='csr')
                g=np.r_[g,np.zeros(len(shared))]
            A=A+Q.T@Q
            g=g+Q.T@H
        # mild damping, reduced as relative geometry converges
        damp=np.tile([2.,2.,2.,1.,1.][:d],n)*max(1,10/(it+1))
        if shared is not None:
            damp=np.r_[damp,np.ones(len(shared))]
        A=A+sp.diags(damp)
        if lift is None:
            step=spsolve(A.tocsc(),g)
        else:
            step=lift@spsolve((lift.T@A@lift).tocsc(),lift.T@g)
        scale=max(np.abs(step[:n*d]).max()/.20,1)
        if shared is not None:
            scale=max(scale,np.abs(step[n*d:]).max()/.65)
            shared-=step[n*d:]/scale
        a-=step[:n*d].reshape(n,d)/scale
        if it%3==0 or it==len(sigmas)-1:
            print('iter',it,'err px',np.percentile(dist,[25,50,80,95,99]).round(3),'deg, px',np.round(np.r_[np.rad2deg(a[0,:3]),np.exp(a[0,3])],3),'step',round(np.abs(step).max(),6),flush=True)
    return a
def describe(ids,cams,step=30):
    sel=(ids%step==0)|np.r_[True,np.diff(ids)>2]|np.r_[np.diff(ids)>2,True]
    print(np.c_[ids[sel],np.rad2deg(cams[sel,:3]),np.exp(cams[sel,3]),cams[sel,4:]].round(3))
def test():
    key='trial'
    ids,cam=integrate(key,{96:[11,9,0,9000]})
    ob=np.load('work/lk_'+key+'.npz')['ob']
    anchor={190:([0,.19,0,np.log(6800)],[.001,.12,.003,.6])}
    a=adjust(ids,cam,ob,anchors=anchor,rate=load().rate)
    describe(ids,a)
    np.savez('work/ptz_'+key+'.npz',ids=ids,cam=a)
if __name__=='__main__':test()
