"""Register static keypoints against other broadcasts with the same tripod.

Each descriptor lives on a calibrated world ray. Search for a set of features
that support a common pan, tilt, roll and focal length before propagating any
candidate. Results are proposals, not anchors until checked in a sequence.
"""
import time
import cv2
import numpy as np
from pathlib import Path
from ice.ptz import CENTER, angles, undist
from ice.bg import config, read_boxes, groups
from ice.util import read_many
from . import load, venue_dir
from .venue import features


def lens(prior, logf):
    f,k = np.asarray(prior['lens_samples']).T
    return np.interp(np.exp(logf),f,k)


def estimate(xy, ray, info, limit=220):
    if len(xy)<8:
        return None
    # First-order front-facing angular chart, followed by the full lens model.
    z = undist(xy,np.array([0,0,0,0,np.median(info['k'])]))
    A,m = cv2.estimateAffinePartial2D(z,ray*5000,ransacReprojThreshold=17.,maxIters=1300,confidence=.999)
    if A is None or m.sum()<7:
        return None
    f = 5000/np.linalg.norm(A[0,:2])
    if not 1250<f<26000 or abs(A[0,1])>A[0,0]*.09:
        return None
    a = np.r_[A[:,2]/5000,np.radians(info['roll_deg'][1]),np.log(f),lens(info,np.log(f))]
    for sigma in (21,12,8,5,3.5,2.75,2.25):
        p,j = angles(xy,np.broadcast_to(a,(len(xy),5)),True)
        s = np.exp(a[3])*np.array([np.cos(a[1]),1.])
        err = (p-ray)*s
        mag = np.linalg.norm(err,axis=1)
        good = mag<max(9,2.5*sigma)
        if good.sum()<6:
            return None
        w = (1+(mag[good]/sigma)**2)**(-.72)
        J = (j[good,:,:4]*(s*w[:,None])[:,:,None]).reshape(-1,4)
        rhs = (err[good]*w[:,None]).ravel()
        reg = np.diag([0,0,600**2,0])
        offset = a.copy()
        offset[2] -= np.radians(info['roll_deg'][1])
        delta = np.linalg.solve(J.T@J+reg,J.T@rhs+reg@offset[:4])
        a[:4] -= delta
        if not np.log(1250)<a[3]<np.log(26000):
            return None
        a[4] = lens(info,a[3])
    selection = np.where(mag<7.)[0]
    if len(selection)<6 or abs(a[2])>.019:
        return None
    spread = np.linalg.norm(xy[selection].std(0))
    quality = np.sum(1/(1+(mag[selection]/3.2)**2))*min(1,spread/300)
    if quality<3.5:
        return None
    return a,quality,spread,selection[:limit]


def lookup(dst,key,sources,prior,atlas,per_frame=520):
    keys = np.load('work/keys.npy')
    blocks = groups()
    use = np.concatenate([g for k in sources for g in blocks[k]])
    ids = np.intersect1d(keys,use)
    boxes = read_boxes()
    def get(i):
        return features(Path('work/sift')/f'{i}.npz',i,boxes,per_frame)
    info,des,index = atlas
    out,obs,unfiltered = [],[],[]
    stamp = time.perf_counter()
    for j,(i,(k,d)) in enumerate(zip(ids,read_many(ids,get))):
        if len(k)<9:
            continue
        matches,dist = index.knnSearch(d.astype('f'),3,params={'checks':64})
        # Keep the runner-up for repeated screen graphics, but cap ambiguity.
        q,b = np.where((dist < 204**2) & (dist<1.34*dist[:,:1]+2))
        e = matches[q,b]
        xy = k[q,:2].astype('d')
        ray = info[e,1:3].astype('d')
        unfiltered.append(np.column_stack((np.full(len(q),i),xy,ray,dist[q,b]**.5,info[e,0],info[e,6])))
        proposal = estimate(xy,ray,prior)
        if proposal is not None:
            a,score,spread,s = proposal
            out.append(np.r_[i,a,score,spread,len(s)])
            obs.append(np.column_stack((np.full(len(s),i),xy[s],ray[s],dist[q[s],b[s]]**.5,info[e[s],0])))
        if j%150==0:
            print(key,j,len(ids),len(out),round(time.perf_counter()-stamp,2),flush=True)
    out = np.array(out,dtype='d').reshape(-1,9)
    obs = np.vstack(obs) if obs else np.zeros((0,7))
    tentative = np.vstack(unfiltered) if unfiltered else np.zeros((0,8))
    np.savez_compressed(dst,poses=out,observations=obs.astype('f'),tentative=tentative.astype('f'))
    for label in sources:
        for g in blocks[label]:
            a = out[np.isin(out[:,0],g)]
            print(key,label,int(g[0]),int(g[-1]),'retrieved',len(a),'of',len(np.intersect1d(g,ids)),
                  'strong',np.sum(a[:,6]>12),'best',round(a[:,6].max(initial=0),1),flush=True)


def make_index(home, prior):
    a = np.load(home/prior['atlas'])
    d = a['descriptors'].astype('f')
    index = cv2.flann_Index(d,dict(algorithm=1,trees=5))
    return a['features'], d, index


def run(keys=('main','low')):
    home = venue_dir(load('ice-project.json')['venue_id'])
    data = load(home/'venue.json')
    blocks = groups()
    for key in keys:
        sources = [k for k in blocks if (k=='main')==(key=='main') and k not in ('sky','wide','overhead')]
        if not sources:
            continue
        prior = data['cameras'][key]
        cv2.setRNGSeed(731)
        lookup(f'work/atlas_{key}.npz',key,sources,prior,make_index(home,prior))


if __name__=='__main__':
    run()
