"""Calibrate the baseline, focal scale and world coordinates with shared panels.

All anchor pixel annotations are stored in program.json, never athlete positions.
The default 60 by 30 surface is a hypothesis, not a surveyed baseline.
"""
from .rink import *
from scipy import sparse as sp
import os
from threadpoolctl import threadpool_limits
def panel_samples(key,ids):
    points=config()['panel_points']
    samples=np.array([(j,i,x,y) for j,p in enumerate(points) for i,x,y in p.get(key,[])],float)
    m=samples[:,0].astype(int)
    ix=np.searchsorted(ids,load().frames[load().idx[samples[:,1].astype(int)]])
    return m,ix,samples[:,2:4]
def panel_angles(key,ids,cam):
    m,ix,p=panel_samples(key,ids)
    rays=angles(p,cam[ix])
    return np.array([np.median(rays[m==j],axis=0) for j in np.unique(m)])

def coordinates(X,Y,dim):
    r=dim[2]
    d0,d1=dim[0]*.5-r,dim[1]*.5-r
    x,y=abs(X),Y
    q=np.where(x<d0,x,d0+r*np.arctan2(x-d0,y-d1))
    q=np.where(y<d1,d0+r*np.pi/2+d1-y,q)
    q=np.where(y<-d1,d0+r*np.pi/2+2*d1+r*np.arctan2(-y-d1,x-d0),q)
    return np.sign(X)*q
def segments(key):
    return [(g[0],g[-1]) for g in groups()[key]]
def correct(a,delta):
    out=corrected(a,delta)
    out[:,2]+=delta[3]
    return out

def fit_gauge(tag='closed',step=116,fit_radius=True,fit_width=False):
    """Profile a camera model against edge observations, bootstrap the shared reference."""
    layout=config()
    dim=layout['dimensions']
    main=unpack('main',tag)
    low=unpack('low',tag)
    z0=[2.08,-17.30,3.23,.009,.013,0.,0., -29.14,-14.44,.76,-.20,.032,-.165,0., dim[2],dim[1],.183,4.9,.4]
    if tag!='closed':
        c=np.load(f'work/{tag}_main.npz')['center']
        d=np.load(f'work/{tag}_low.npz')['center']
        z0=[*c,0,0,0,0,*d,0,0,0,0,dim[2],dim[1],.183,4.9,.4]
    p0=np.array(z0)
    pscale=np.array([2,2,.6,.1,.02,.045,.002,2,1.5,.20,.15,.016,.07,.002,1.2 if fit_radius else 1e-7,1.4 if fit_width else 1e-7,.035,.22,.5])
    if tag!='closed':
        pscale[[0,1,2,5,7,8,9,12]]=[.4,.45,.09,.009,.5,.45,.08,.019]
    def surface(key,base,every):
        ids,cam=base
        ix,d=edge_input(key,ids,every)
        # exclude reserved columns for validation, and all likely front overlays
        keep=((d[:,1]%140)!=16)&((d[:,1]>540)|(d[:,2]>275))&(d[:,2]>12)
        ix,d=ix[keep],d[keep]
        m,k,p=panel_samples(key,ids)
        av=np.eye(m.max()+1)[m].T
        av/=av.sum(axis=1,keepdims=True)
        def f(x,dim,h):
            c=x[:3]
            a=correct(cam,x[3:])
            uv=angles(d[:,1:3],a[ix])
            F=np.exp(a[ix,3])
            tilt=edge_tilt(uv[:,0],c,dim)
            top=edge_tilt(uv[:,0],c,dim,h)
            err=F*(uv[:,1]-tilt)
            err_top=F*(angles(d[:,[1,3]],a[ix])[:,1]-top)
            panel=av@angles(p,a[k])
            # an LED face has a few centimetres of offset from the plate
            wp,dst=wall_xy(panel[:,0],c,dim)
            return err,err_top,panel,wp,c[2]-dst*np.tan(panel[:,1])
        return f
    g1=surface('main',main,step)
    g2=surface('low',low,max(6,step//4))
    def raw(x):
        dc=[dim[0],x[15],x[14]]
        e,t,u,v,h=g1(x[:7],dc,x[16])
        a,b,c,d,l=g2(x[7:14],dc,x[16])
        gap=np.arctan2(v[:,0]-x[7],v[:,1]-x[8])-c[:,0]
        arclength=coordinates(*v.T,dc)
        # approximate regular panel pitch (estimated as a nuisance variable)
        widths=arclength[2:11]-np.array([-4,-3,-2,-1,0,1,3,4,5])*x[17]-x[18]
        return e,t,a,b,gap,widths,h,l
    def pseudo(v,s=2.5):
        return v/np.sqrt(.5+.5*np.sqrt(1+(v/s)**2))
    def fun(x):
        e,t,a,b,gap,widths,h,l=raw(x)
        return np.r_[pseudo(e,1.8),pseudo(t*.32,.4),pseudo(a,1.6),pseudo(b*.37,.5),
                      pseudo(gap/.0015)*6,pseudo(widths/.13)*3,pseudo(np.r_[h,l]-x[16],.014)*140,(x-p0)/pscale*5]
    lo=p0-np.minimum(4*pscale,[5,4,1.4,.3,.07,.25,.01,4,4,.47,.4,.05,.29,.01,2.5,4,.08,.7,1.5])
    hi=2*p0-lo
    p=p0.copy()
    with threadpool_limits(2):
        r=least_squares(fun,p,bounds=(lo,hi),x_scale='jac',loss='linear',max_nfev=80,ftol=1e-8)
    print('gauge',r.nfev,r.cost,r.x.round(6),flush=True)
    x=r.x
    e,t,a,b,gap,widths,h,l=raw(x)
    print('boundary errors px',np.percentile(abs(e),[25,50,75,95]),np.percentile(abs(a),[25,50,75,95]))
    print('cross matches mrad',(1000*gap).round(2),'pitch deviations',widths.round(3))
    print('height',h.round(3),l.round(3))
    for key,off,(ids,cam) in [('main',0,main),('low',7,low)]:
        c=x[off:off+3]
        a=correct(cam,x[off+3:off+7])
        np.savez(f'work/aligned_{key}.npz',ids=ids,cam=a,center=c,dim=np.array([dim[0],x[15],x[14]]),kickplate=x[16])
    return x
def scalar_rows(J,ix,n):
    return sp.csr_matrix((J.ravel(),(ix[:,None]*J.shape[1]+np.arange(J.shape[1])).ravel(),np.arange(len(ix)+1)*J.shape[1]),shape=(len(ix),n*J.shape[1]))

def board_loss(key,ids,init,center,dim):
    ix,d=edge_input(key,ids)
    ok=((d[:,1]%140)!=16)&((d[:,1]>540)|(d[:,2]>275))&(d[:,2]>12)
    ix,d=ix[ok][::5],d[ok][::5]
    base=angles(d[:,1:3],init[ix])
    ok=np.abs(base[:,1]-edge_tilt(base[:,0],center,dim))*np.exp(init[ix,3])<18
    ix,d=ix[ok],d[ok]
    n=len(ids)
    m,k,p=panel_samples(key,ids)
    target=panel_angles(key,ids,init)
    def extra(a,sigma):
        z,J=angles(d[:,1:3],a[ix],True)
        F=np.exp(a[ix,3])
        t=edge_tilt(z[:,0],center,dim)
        dt=(edge_tilt(z[:,0]+1e-5,center,dim)-t)*1e5
        e=(z[:,1]-t)*F
        S=(.94 if key=='main' else 1.05)
        w=S/np.sqrt(1+(e/max(1.6,sigma))**2)
        D=(J[:,1]-J[:,0]*dt[:,None])*(w*F)[:,None]
        D[:,3]+=e*w
        q0=scalar_rows(D,ix,n)
        z,M=angles(p,a[k],True)
        # Keep the initial horizontal gauge (the image column of the same panel seam).
        q1=scalar_rows(M[:,0]*1300,k,n)
        g=(z[:,0]-target[m,0])*1300
        # Stabilize focal calibration in the low-angle view, weak at the narrowest zooms.
        precision=np.tile([20.,40.,35.,20.,70.],n)
        q2=sp.diags(precision)
        return sp.vstack([q0,q1,q2],format='csr'),np.r_[w*e,g,(a-init).ravel()*precision]
    return extra

def refine(key,source='aligned',output='cal',sub=1):
    ids,a=unpack(key,source)
    d=np.load(f'work/{source}_{key}.npz')
    c=d['center']
    dim=d['dim']
    ob,w=observations(key,sub)
    extra=board_loss(key,ids,a,c,dim)
    a=adjust(ids,a,ob,w,anchors={},rate=load().rate,sigmas=[3,2.5,2,1.7,1.45,1.25,1.1,.97,.92,.90,.90],extra=extra)
    np.savez('work/'+output+'_'+key+'.npz',ids=ids,cam=a,center=c,dim=dim,kickplate=d['kickplate'])
    ix,edge=edge_input(key,ids)
    mask=(edge[:,1]%140==16)&((edge[:,1]>540)|(edge[:,2]>275))&(edge[:,2]>12)
    u=angles(edge[:,1:3],a[ix])
    e=np.abs(u[:,1]-edge_tilt(u[:,0],c,dim))*np.exp(a[ix,3])
    print('reserved columns',key,mask.sum(),np.percentile(e[mask],[25,50,75,90,95,99]))
    print('adjustments',np.percentile(abs(a-d['cam']),[10,50,90],axis=0))
    return a
if __name__=='__main__':
    fit_gauge(fit_radius=True,fit_width='width' in sys.argv)
    if 'refine' in sys.argv:
        for k in ('low','main'):refine(k)
