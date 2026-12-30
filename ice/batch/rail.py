"""Pair the kickplate with a narrow blue rail to constrain PTZ focal scale.

The edges are independent of the camera solution. Reject isolated coloured
letters by the apparent thickness/height ratio and spatial continuity. Neither
the skater nor the score graphic can be used as a venue control.
"""
import cv2
import numpy as np
from ice.bg import read_boxes
from ice.features import mask_points
from ice.util import get, read_many
from ice.timeline import load


def measure(task):
    frame,edge,boxes = task
    if not len(edge):
        return np.empty((0,5))
    x,y = edge[:,1:3].T
    blue,green,red = cv2.blur(get(frame),(7,1))[:,x.astype(int)].astype('f').transpose(2,0,1)
    stripe = (blue-red>25)&(blue-green>15)&(green<138)
    stripe[:278,x<560] = False
    j,a = np.nonzero(np.diff(np.pad(stripe.T,((0,0),(1,1))).astype('i1'),axis=1)==1)
    j,b = np.nonzero(np.diff(np.pad(stripe.T,((0,0),(1,1))).astype('i1'),axis=1)==-1)
    height = y[j]-a
    valid = (a>2)&(height>35)&(height<580)&(b-a>=3)
    valid &= (b-a>.027*height)&(b-a<.089*height)
    j,a,b,height = [v[valid] for v in (j,a,b,height)]
    # Prefer the most plausible band in a column. Sample its midline because
    # the outside edges lose contrast against the wall and glass.
    score = abs((b-a)/height-.054)+.00027*abs(green[(a+b)//2,j]-55)
    order = np.argsort(score)
    _,k = np.unique(j[order],return_index=True)
    ix = order[k]
    top = np.full(len(x),np.nan)
    top[j[ix]] = (a[ix]+b[ix]-1)*.5
    ok = mask_points(frame,np.column_stack((x,y)),boxes)
    ok &= mask_points(frame,np.column_stack((x,top)),boxes)
    close = np.zeros(len(x),int)
    for d in (-3,-2,-1,1,2,3):
        close += ((abs(top-np.roll(top,d))<3+abs(d)*6)&
                  (abs(x-np.roll(x,d))<=abs(d)*40)&np.roll(ok,d))
    return np.c_[edge,top][ok&(close>=2)]


def extract():
    t = load()
    edge = np.load('work/edge.npy')
    boxes = read_boxes()
    frames = t.frames[::max(1,round(float(t.rate)*.10))]
    at = np.searchsorted(edge[:,0],np.c_[frames,frames+1])
    jobs = ((f,edge[a:b],boxes) for f,(a,b) in zip(frames,at))
    pairs = np.vstack(list(read_many(jobs,measure,5)))
    np.save('work/rail.npy',pairs)
    print(len(pairs),'paired columns on',len(np.unique(pairs[:,0])),'frames')


if __name__=='__main__':
    extract()
