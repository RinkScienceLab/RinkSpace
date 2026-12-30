"""Geometric constraints from rounded rink and kick plate. Dimensions are priors."""
import numpy as np
from .camera_solve import *
from scipy.optimize import least_squares

def wall_xy(theta,center,dim):
    # first visible distant intersection. also supports camera just outside near side
    a,b,r=dim[0]/2,dim[1]/2,dim[2]
    x,y=center[:2]
    u,v=np.sin(theta),np.cos(theta)
    dx=(np.where(u>=0,a,-a)-x)/np.where(abs(u)>1e-9,u,1e-9)
    dy=(np.where(v>=0,b,-b)-y)/np.where(abs(v)>1.e-9,v,1e-9)
    d=np.minimum(dx,dy)
    sx=np.where(x+u*d>=0,1,-1)
    sy=np.where(y+v*d>=0,1,-1)
    dx0,dy0=x-(a-r)*sx,y-(b-r)*sy
    z=-(dx0*u+dy0*v)
    disc=r*r-(dx0*v-dy0*u)**2
    t=z+np.sqrt(np.maximum(disc,1.e-8))
    oncorner=(np.abs(x+u*d)>a-r)&(np.abs(y+v*d)>b-r)
    distance=np.where(oncorner,t,d)
    return np.stack([x+u*distance,y+v*distance],axis=-1),distance
def edge_tilt(theta,center,dim,z=0):
    return np.arctan2(center[2]-z,wall_xy(theta,center,dim)[1])
def corrected(a,delta):
    """Change gauge around the camera's vertical. Optionally re-scale a first estimate."""
    a=a.copy()
    a[:,0]=a[:,0]*np.exp(-delta[2])+delta[0]
    a[:,1]=a[:,1]*np.exp(-delta[2])+delta[1]
    a[:,3]+=delta[2]
    return a
def edge_input(key,ids,step=1):
    d=np.load('work/edge.npy')
    d=d[np.isin(d[:,0],ids)]
    d=d[::step]
    return np.searchsorted(ids,d[:,0]),d
def seed(key='main'):
    par=config()['ptz'][key]
    ids,a=unpack(key)
    ix,d=edge_input(key,ids,24)
    sections=groups()[key]
    s=np.searchsorted([g[0] for g in sections],d[:,0],side='right')-1
    dim=config()['dimensions']
    center=np.array(par['origin'])
    off=np.array(par['offsets'],float)*np.array([np.pi/180,np.pi/180,1])
    x0=np.r_[center,off.ravel()]
    wt=np.r_[par.get('prior',[.7,4.,1.]),np.tile([.20,.03,.085],len(off))]
    e=angles(d[:,1:3],a[ix])
    def resid(x,scale=.002):
        p=x[3:].reshape(-1,3)[s]
        f=np.exp(-p[:,2:])
        az=e*f+p[:,:2]
        dr=(az[:,1]-edge_tilt(az[:,0],x[:3],dim))/scale
        return np.r_[dr,(x-x0)/wt*5]
    x=x0.copy()
    for sigma in (.005,.002,.001):
        x=least_squares(lambda z:resid(z,sigma),x,loss='soft_l1',f_scale=1.5,x_scale='jac').x
    print(key,'camera',x[:3],'delta',x[3:].reshape(-1,3)*[180/np.pi,180/np.pi,1])
    print('edge angular error mrad',np.percentile(abs(resid(x,.001)[:len(ix)]),[25,50,75,90,95]))
    for k,g in enumerate(sections):
        sub=np.isin(ids,g)
        a[sub]=corrected(a[sub],x[3:].reshape(-1,3)[k])
    np.savez('work/seed_'+key+'.npz',ids=ids,cam=a,center=x[:3])
def find_loops(key):
    ids,a=unpack(key,'seed')
    run_pairs(key,list(long_pairs(key,ids,a,ntop=8)),'long')
def closed(key,sub=2):
    ids,a=unpack(key,'seed')
    ob,w=observations(key,sub)
    i,j=np.searchsorted(ids,ob[:,:2]).T
    U,V=angles(ob[:,2:4],a[i]),angles(ob[:,4:6],a[j])
    seg=np.r_[0,np.cumsum(np.diff(ids)>2)]
    for k in range(1,seg.max()+1):
        mask=(seg[i]==0)&(seg[j]==k)
        if mask.sum()>25:
            a[seg==k,:2]+=np.median((U-V)[mask],axis=0)
    par=config()['ptz'][key]
    anchors={int(ids[0]):(a[0,:4].copy(),[.0001,.025,.01,.06])}
    a=adjust(ids,a,ob,w,anchors=anchors,rate=load().rate,sigmas=[28,22,17,12,9,6,4,3,2.5,2,1.5,1.25,1.1,1.,1.,1.])
    describe(ids,a,300 if key=='main' else 90)
    np.savez('work/closed_'+key+'.npz',ids=ids,cam=a,center=np.load('work/seed_'+key+'.npz')['center'])
if __name__=='__main__':
    for key in sys.argv[1:]:seed(key)
