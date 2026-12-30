"""Camera-motion observations from static image patches in the original movie.
Coordinates in this module always refer to the 1920x1080 analysis plane."""
from .features import mask_points
from .timeline import load
from .util import *
import time,sys
from functools import lru_cache
from itertools import combinations

def config():
    d=json.loads(Path('program.json').read_text('utf-8'))
    if 'sha256' in d and probe()['sha256']!=d['sha256']:
        raise ValueError('The camera profile does not belong to this video')
    return d
def groups():
    T=load()
    out={}
    for shot in config()['views']:
        a,b=shot['range']
        if shot['type']=='closeup':continue
        out.setdefault(shot['id'],[]).append(T.frames[(T.frames>=a)&(T.frames<b)])
    return out
def read_boxes():
    if Path('work/boxes.npy').is_file():return np.load('work/boxes.npy')
    d=np.load('work/partial.npz')
    ret=np.zeros((probe()['frames'],5))
    ret[d['ids']]=d['boxes'][:,0]
    return ret

@lru_cache(24)
def gray(i):
    g=get(i,True,2)
    return g
def gmask(i,boxes):
    m=np.full((540,960),255,np.uint8)
    m[:140,:270]=0
    m[455:,830:]=0
    bx,by,bw,bh,_=boxes[i]/2
    x=int(max(0,bx-bw*.58-12))
    y=int(max(0,by-bh*.57-12))
    m[y:int(by+bh*.57+12),x:int(bx+bw*.58+12)]=0
    return m
def rough(im1,im2,mask):
    # Template motion is robust to motion blur and fast horizontal pans.
    a=cv2.resize(im1,(480,270),interpolation=cv2.INTER_AREA)
    b=cv2.resize(im2,(480,270),interpolation=cv2.INTER_AREA)
    p=[]
    for y in (36,106,174,233):
        for x in (66,170,309,414):
            if mask[2*y,2*x]==0:continue
            reg=a[y-29:y+29,x-39:x+39]
            if reg.std()<3:continue
            x1,x2=max(x-144,0),min(x+144,480)
            y1,y2=max(y-75,0),min(y+75,270)
            res=cv2.matchTemplate(b[y1:y2,x1:x2],reg,cv2.TM_CCOEFF_NORMED)
            _,c,_,(u,v)=cv2.minMaxLoc(res)
            if c>.55:p.append([x,y,u+x1+39,v+y1+29,c])
    M=np.eye(2,3)
    if len(p):
        p=np.array(p)
        if len(p)>=3:
            A,I=cv2.estimateAffinePartial2D(p[:,:2].copy(),p[:,2:4].copy(),ransacReprojThreshold=4.5)
            if A is not None and np.linalg.norm(A[:,:2]-np.eye(2))<.23 and I.sum()>=max(3,len(p)*.38):
                A[:,2]*=2
                return A
        M[:,2]=2*np.median(p[:,2:4]-p[:,:2],axis=0)
    return M
def track_pair(args):
    i,j,boxes,prior=args
    a,b=gray(i),gray(j)
    m=gmask(i,boxes)
    if prior is None:M=rough(a,b,m)
    else:
        M=prior[:2].copy()
        M[:,2]*=.5
    # Select well spread points on the ice and in the stands.
    cc=[]
    for y0,y1 in [(0,170),(170,335),(335,540)]:
        z=cv2.goodFeaturesToTrack(a[y0:y1],110,.0005,12,mask=m[y0:y1],blockSize=5)
        if z is not None:cc.append(z.reshape(-1,2)+[0,y0])
    if not cc: return np.empty((0,6)),np.eye(3)
    x=np.concatenate(cc).astype('f')
    pred=(x@M[:,:2].T+M[:,2]).astype('f')
    kw=dict(winSize=(23,23),maxLevel=2 if prior is None else 3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=2.e-5)
    y,s,err=cv2.calcOpticalFlowPyrLK(a,b,x,pred.copy(),**kw)
    z,t,e2=cv2.calcOpticalFlowPyrLK(b,a,y,x.copy(),**kw)
    cycle=np.linalg.norm(x-z,axis=1)
    deviation=np.linalg.norm(pred-y,axis=1)
    good=(cycle<1.3)&(deviation<50)&(s[:,0]==1)&(t[:,0]==1)&(err[:,0]<38)&mask_points(j,2*y,boxes)
    x,y=x[good],y[good]
    rank=(cycle[good]+.025*err[good,0])
    S=np.eye(3)
    S[:2]=M
    if len(x)>=4:
        A,I=cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=4 if prior is None else 10,maxIters=300)
        if A is not None and I.sum()>=4:
            S[:2]=A
            er=np.linalg.norm(x@A[:,:2].T+A[:,2]-y,axis=1)
            ix=er < (7. if prior is None else 26.)
            x,y,rank=x[ix],y[ix],rank[ix]
    S[:2,2]*=2
    if len(x)==0:return np.empty((0,6)),S
    # best point per grid cell, then retain a 2nd if sparse
    cell=(x[:,0]//83)+(x[:,1]//74)*12
    order=np.argsort(rank)
    k=np.unique(cell[order],return_index=True)[1]
    idx=order[np.sort(k)[:55]]
    if len(idx)<22:idx=np.unique(np.r_[idx,order[:35]])
    return np.c_[np.ones(len(idx))*i,np.ones(len(idx))*j,x[idx]*2+.5,y[idx]*2+.5],S

def temporal(key,ranges,boxes):
    start=time.perf_counter()
    f=Path('work/lk_'+key+'.npz')
    if f.is_file():return
    order=[(i,j,boxes,None) for g in ranges for i,j in zip(g[:-1],g[1:])]
    obs=[]
    transforms={}
    for n,(a,sim) in enumerate(read_many(order,track_pair,6)):
        obs.append(a)
        transforms[tuple(order[n][:2])]=sim
        if n%150==149: print(key,n,len(a),np.round(sim[:2,2],1),round(time.perf_counter()-start,2),flush=True)
    init=np.stack(list(transforms.values()))
    keypairs=np.array(list(transforms))
    lengths=np.array(list(map(len,obs)))
    print(key,np.percentile(lengths,[0,1,10,50,90]),keypairs[lengths<8,0][:90])
    np.savez(f,ob=np.vstack(obs).astype('f'),pairs=keypairs,M=init,n=lengths)

def do_lk():
    boxes=read_boxes()
    for key,ranges in groups().items():temporal(key,ranges,boxes)

if __name__=='__main__':do_lk()
