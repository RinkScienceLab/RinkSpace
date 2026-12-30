"""Loop closure of PTZ shots with geometrically verified RootSIFT correspondences."""
from .ptz import *
from .features import mask_points
from .bg import track_pair
from functools import lru_cache

@lru_cache(900)
def read_sift(i):
    d=np.load(f'work/sift/{i}.npz')
    k,desc=d['k'],d['d']
    mask=mask_points(i,k[:,:2],bboxes())
    k,desc=k[mask],desc[mask]
    # Strong large-scale keypoints, plus texture on the ice.
    sort=np.argsort(-k[:,3]*np.clip(k[:,2],1,10)**.42)
    y=np.unique(k[sort,0].round(0)+4000*k[sort,1].round(0),return_index=True)[1]
    sel=sort[np.sort(y)[:900]]
    desc=desc[sel].astype('f')
    desc=np.sqrt(desc/np.maximum(desc.sum(axis=1,keepdims=True),1.e-7))
    desc=(desc*380+.5).clip(0,255).astype('u1')
    return k[sel],desc
@lru_cache(1)
def bboxes():return read_boxes()

def match(pair,reader=read_sift):
    i,j,limit=pair
    k,d=reader(i)
    l,e=reader(j)
    if min(len(k),len(l))<10:return np.empty((0,6))
    m=cv2.BFMatcher(cv2.NORM_L2)
    nn=m.knnMatch(d[:limit],e[:limit],k=2)
    filt=[(a.queryIdx,a.trainIdx,a.distance/b.distance) for a,b in nn if a.distance<.805*b.distance and a.distance<245]
    if len(filt)<8:return np.empty((0,6))
    ai,bi,q=np.array(filt).T
    x,y=k[ai.astype(int),:2].copy(),l[bi.astype(int),:2].copy()
    A,s=cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=18,maxIters=300)
    if A is None or s.sum()<7 or not .35<np.linalg.norm(A[0,:2])<2.88 or np.abs(A[0,1])>.18*np.abs(A[0,0]):return np.empty((0,6))
    pre=np.linalg.norm(x@A[:,:2].T+A[:,2]-y,axis=1)<38
    if pre.sum()<7:return np.empty((0,6))
    x,y,q=x[pre],y[pre],q[pre]
    H,t=cv2.findHomography(x,y,cv2.RANSAC,5.5,maxIters=400)
    if H is None:return np.empty((0,6))
    ok=t.ravel()==1
    x,y,q=x[ok],y[ok],q[ok]
    if len(x)<7 or np.percentile(q,33)>.729:return np.empty((0,6))
    if np.linalg.norm(x.std(axis=0))<80:return np.empty((0,6))
    order=np.argsort(q)
    cell=(x[:,0]//160)+12*(x[:,1]//135)
    ix=np.unique(cell[order],return_index=True)[1]
    idx=order[np.sort(ix)[:36]]
    if len(idx)<15:idx=order[:15]
    return np.c_[np.tile([i,j],(len(idx),1)),x[idx],y[idx]]
def local_pairs(key,ids):
    keys=np.intersect1d(np.load('work/keys.npy'),ids)
    pieces=np.split(keys,np.flatnonzero(np.diff(keys)>10)+1)
    for k in pieces:
        for step in (1,2,4,7,11):
            for i,j in zip(k[:-step],k[step:]):
                yield i,j,650
def long_pairs(key,ids,cam,ntop=6):
    keys=np.intersect1d(np.load('work/keys.npy'),ids)
    a=cam[np.searchsorted(ids,keys)]
    pairs=set()
    for n,i in enumerate(keys):
        dist=np.abs(a-a[n])
        score=(dist[:,0]*.60+dist[:,1]*.91)*np.exp(np.minimum(a[:,3],a[n,3]))/960+dist[:,3]*.37
        score[np.abs(keys-i)<80]=100
        count=0
        for j in np.argsort(score):
            if score[j]>1.05:continue
            pairs.add((min(i,keys[j]),max(i,keys[j]),670))
            score[np.abs(keys-keys[j])<29]=100
            count+=1
            if count>=ntop:break
    return sorted(pairs)
def run_pairs(key,pairs,tag='near'):
    obs=[]
    start=time.perf_counter()
    pairs=list(pairs)
    for j,r in enumerate(read_many(pairs,match,6)):
        if len(r)>0:obs.append(r)
        if j%300==0:print(key,j,len(pairs),len(obs),round(time.perf_counter()-start,1),flush=True)
    out=np.concatenate(obs).astype('f') if obs else np.empty((0,6),'f')
    np.save(f'work/{tag}_{key}.npy',out)
    print(key,tag,len(obs),len(pairs),len(out),flush=True)
    return out
def multitrack(key):
    boxes=bboxes()
    data=np.load('work/lk_'+key+'.npz')
    pairs,M=data['pairs'],data['M']
    ids=np.unique(pairs)
    transforms={i:(j,m) for (i,j),m in zip(pairs,M)}
    req=[]
    for k in (4,10,20):
        for i in ids[::max(k//2,2)]:
            G=np.eye(3)
            j=i
            for _ in range(k):
                if j not in transforms:break
                j,m=transforms[j]
                G=m@G
            else:
                if np.linalg.norm(G[:2,:2]@CENTER+G[:2,2]-CENTER)<1320:
                    req.append((i,j,boxes,G))
    obs=[p for p,_ in read_many(req,track_pair,6)]
    np.save(f'work/multi_{key}.npy',np.vstack(obs).astype('f'))
    print('KLT multi',key,len(req),sum(map(len,obs)),flush=True)
def run(key):
    ids=np.unique(np.load('work/lk_'+key+'.npz')['pairs'])
    if not Path(f'work/multi_{key}.npy').is_file():multitrack(key)
    if not Path(f'work/near_{key}.npy').is_file():run_pairs(key,local_pairs(key,ids))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)
