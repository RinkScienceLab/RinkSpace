"""Background features. Occluding skater and broadcast graphics are masked separately."""
from .util import *
from .timeline import load
from functools import lru_cache
from itertools import combinations
import time

def mask_points(i,xy,boxes=None):
    x,y=xy.T
    bad=((x<540)&(y<280))|((x>1660)&(y>910))
    bad|=(x<12)|(x>1908)|(y<10)|(y>1070)
    if boxes is not None:
        bx,by,bw,bh,_=boxes[i]
        bad|=(abs(x-bx)<bw*.56+20)&(abs(y-by)<bh*.56+22)
    return ~bad
def sift_one(i):
    gray=get(i,True)
    gray=cv2.resize(gray,(1440,810),interpolation=cv2.INTER_AREA)
    sift=cv2.SIFT_create(2400,3,.009,14,1.50)
    k,d=sift.detectAndCompute(gray,None)
    if d is None:
        return np.zeros((0,4),'f'),np.zeros((0,128),'uint8')
    y=np.array([[(v.pt[0]+.5)*4/3-.5,(v.pt[1]+.5)*4/3-.5,v.size,v.response] for v in k],'f')
    ok=mask_points(i,y[:,:2])
    return y[ok],d[ok].astype('u1')
def precompute():
    T=load()
    ids=np.unique(np.r_[T.frames[::5],[(T.frames[T.idx[a]]) for a,b in shots()],[(T.frames[T.idx[b-1]]) for a,b in shots()]])
    dest=Path('work/sift')
    dest.mkdir(parents=True,exist_ok=True)
    np.save('work/keys.npy',ids)
    ids=[i for i in ids if not (dest/f'{i}.npz').is_file()]
    start=time.perf_counter()
    for j,(i,(xy,desc)) in enumerate(zip(ids,read_many(ids,sift_one,4))):
        np.savez(dest/f'{i}.npz',k=xy,d=desc)
        if j%60==0:print(j,i,len(xy),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__': precompute()
