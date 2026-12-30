"""Multi-clip bundle adjustment for a newly identified PTZ station.

Pool the background observations of all of its visits. Solve one XYZ centre
and one continuously varying lens for each visit. Repeated graphics are gated
by the current bearings before being used for inter-program loop closure.
"""
import os
import numpy as np
from scipy import sparse
from ice.ptz import angles,adjust
from ice.loops import match
from ice.util import read_many
from ice.bg import config
from ice.timeline import load as timeline
from ice.rink import edge_tilt
from ice.cameras import summarize
from . import load,save,venue_dir
from .venue import features
from .side import collect,reference
from .tripod import (lens_prior,add_board,add_rays,reproj,flow_errors,board_residual)


def jacobian(fun,c):
    origin = fun(c)
    return np.column_stack([(fun(c+dc)-origin).ravel()*100000 for dc in np.eye(3)*1.e-5])


def bundle(cam,ids,ob,wt,co,info,b,edge,j,pix,pt,second,rate):
    dim = np.array(info['dimensions_m'])
    start = co.copy()
    low = info['cameras']['low']
    smooth = lens_prior(low)
    def extra(a,s):
        blocks = []
        def term(qh,g=None):
            q,h = qh
            if g is None:
                g = sparse.csr_matrix((len(h),3))
            blocks.append((sparse.hstack((q,sparse.csr_matrix(g)),format='csr'),h))
        term(smooth(a,s))
        # Blue edge columns used only for fitting. The mask is fixed within
        # each IRLS iteration. All camera centres are in the same rink frame.
        for z,w in [(0.,.72), (info['kickplate_m'],.19)]:
            e = edge if z==0 else edge[:,[0,1,3]]
            az,J = angles(e[:,1:3],a[b],True)
            F = np.exp(a[b,3])
            def target(c):
                return edge_tilt(az[:,0],c,dim,z)
            r = (az[:,1]-target(co))*F
            robust = w/np.sqrt(1+(r/max(1.5,s))**2)
            if z==0:
                qh = add_board(a,b,e,co,dim,s,w)
            else:
                from ice.calibrate import scalar_rows
                slope = (edge_tilt(az[:,0]+1.e-5,co,dim,z)-target(co))*1.e5
                D = (J[:,1]-J[:,0]*slope[:,None])*(robust*F)[:,None]
                D[:,3] += r*robust
                qh = scalar_rows(D,b,len(a)),r*robust
            term(qh,-jacobian(target,co)*(F*robust)[:,None])
        goal = reference(pt,co)
        current = angles(pix,a[j])
        scale = np.exp(a[j,3,None])*np.c_[np.cos(current[:,1]),np.ones(len(j))]
        strength = 1.8 if second else 2.5
        width = max(6.5,s)
        weight = strength/np.sqrt(1+np.sum(((current-goal)*scale)**2,axis=1)/width**2)
        term(add_rays(a,j,pix,goal,strength,width),
             -jacobian(lambda c:reference(pt,c),co)*(weight[:,None]*scale).reshape(-1,1))
        prior = np.array([1.6,1.3,.20])
        term((sparse.csr_matrix((3,a.size)),(co-start)/prior),np.diag(1/prior))
        print('optical center',co.round(5),flush=True)
        return sparse.vstack([q for q,_ in blocks]),np.concatenate([h for _,h in blocks])
    if second:
        sigmas = [3.,2.,1.5,1.2,1.,.85,.75,.7,.65,.6,.6]
    else:
        sigmas = [16.,11.,7.,5.,3.,2.5,2.,1.7,1.5,1.3,1.1,.95,.85,.8,.8]
    return adjust(ids,cam,ob,wt,extra=extra,shared=co,sigmas=sigmas,rate=rate)


def closure(parts,cam,ids):
    sift = {}
    shots = {}
    for number,(folder,offset,g,_,_,_,_,_,_,_,_) in enumerate(parts):
        w = folder/'work'
        boxes = np.load(w/'boxes.npy')
        for frame in np.intersect1d(g,np.load(w/'keys.npy')):
            k = np.searchsorted(g,frame)+offset
            sift[k] = features(w/'sift'/f'{frame}.npz',frame,boxes,680)
            shots[k] = number
    keys = np.array(sorted(sift))
    shot = np.array([shots[x] for x in keys])
    poses = cam[keys]
    tasks = set()
    for k,i in enumerate(keys):
        f = np.minimum(np.exp(cam[i,3]),np.exp(poses[:,3]))
        d = np.linalg.norm(cam[i,:2]-poses[:,:2],axis=1)*f/900.+np.abs(poses[:,3]-cam[i,3])*.47
        d[(shot==shots[i])&(np.abs(keys-i)<75)] = 1.e5
        for s in np.unique(shot):
            sel = np.flatnonzero((shot==s)&(d<1.10))
            for j in sel[np.argsort(d[sel])[:2]]:
                tasks.add((min(i,keys[j]),max(i,keys[j]),625))
    def attempt(task):
        obs = match(task,sift.__getitem__)
        if not len(obs):
            return obs
        a,b = obs[:,:2].astype(int).T
        err = np.linalg.norm(angles(obs[:,2:4],cam[a])-angles(obs[:,4:],cam[b]),axis=1)
        error = err*np.exp((cam[a,3]+cam[b,3])/2)
        if np.median(error)>36:
            return np.empty((0,6))
        obs[:,:2] = ids[obs[:,:2].astype(int)]
        return obs
    out = np.vstack(list(read_many(sorted(tasks),attempt,6))) if tasks else np.empty((0,6))
    print('verified loop correspondences',len(out),flush=True)
    return out


def enroll(paths,key='right'):
    here = os.getcwd()
    paths = [p.resolve() for p in paths]
    home = venue_dir(load(paths[0]/'ice-project.json')['venue_id'])
    info = load(home/'venue.json')
    co = np.array(info['cameras'][key]['center_m'])
    parts = []
    packed = []
    rates = []
    offset = 0
    try:
        for folder in paths:
            if load(folder/'ice-project.json')['venue_id']!=info['venue_id']:
                raise ValueError('Wrong venue for shared camera')
            os.chdir(folder)
            d = config()
            for v in d['views']:
                if v['id']!=key:
                    continue
                g,_,obs,wt,bi,edge,keep,j,pt,pix,labels = collect(d,v,info)
                rates.append(np.full(len(g),float(timeline().rate)))
                fixed = np.load(f'work/fixed_{g[0]}.npz')
                cam = fixed['cam']
                ids = np.arange(len(g))+offset+10*len(parts)
                view = obs.copy()
                view[:,:2] = ids[np.searchsorted(g,obs[:,:2])]
                packed.append((cam,ids,view,wt,bi[keep][::5]+offset,edge[keep][::5],j+offset,pix,pt))
                parts.append((folder,offset,g,obs,wt,bi,edge,keep,j,pt,pix))
                offset += len(g)
        rate = np.concatenate(rates)
        cam,ids,ob,wt,b,edge,j,pix,pt = [np.concatenate(pack) for pack in zip(*packed)]
        cam = bundle(cam,ids,ob[::2],wt[::2],co,info,b,edge,j,pix,pt,False,rate)
        loops = closure(parts,cam,ids)
        cam = bundle(cam,ids,np.vstack((ob,loops)),np.r_[wt,np.full(len(loops),.72)],co,
                     info,b,edge,j,pix,pt,True,rate)
        if not np.all(np.isfinite(cam)) or not (.2 < co[2] < 2.) or abs(cam[:,4]).max()>=.15:
            raise ValueError('Check station geometry and controls')
        dim = np.array(info['dimensions_m'])
        for folder,offset,g,obs,w,bi,ed,keep,idx,points,pixels in parts:
            a = cam[offset:offset+len(g)]
            path = folder/f'work/fixed_{g[0]}'
            stats = load(path.with_suffix('.json'))
            e = abs(board_residual(a,bi[~keep],ed[~keep],co,dim))
            c = reproj(a,idx,pixels,reference(points,co))
            stats.update(flow_px=summarize(flow_errors(g,a,obs)),board_px=summarize(e),
                         control_px=summarize(c),focal_px=np.exp(np.percentile(a[:,3],[0,50,100])).tolist())
            for row,err in zip(stats['controls'],c):
                row['error_px'] = float(err)
            print(g[0],stats['flow_px'],stats['board_px'],stats['control_px'])
            np.savez(path.with_suffix('.npz'),ids=g,cam=a,center=co,dim=dim,
                     probe_ids=g[bi[~keep]],probe_px=e,probe_uv=ed[~keep,1:3])
            save(path.with_suffix('.json'),stats)
        info['cameras'][key].update(center_m=co.tolist(),closure_matches=len(loops),
            focal_px=np.exp(np.percentile(cam[:,3],[0,50,100])).tolist(),
            k=np.percentile(cam[:,4],[0,50,100]).tolist(),
            roll_deg=np.degrees(np.percentile(cam[:,2],[0,50,100])).tolist())
        save(home/'venue.json',info)
    finally:
        os.chdir(here)
