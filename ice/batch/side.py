"""Survey an additional fixed low camera from panel seams shared across clips."""
from pathlib import Path
import os
import numpy as np
from scipy.optimize import least_squares
from scipy import sparse
from threadpoolctl import threadpool_limits
from ice.bg import config
from ice.timeline import load as timeline
from ice.rink import edge_tilt
from ice.ptz import adjust, angles, project
from ice.cameras import summarize
from . import load,save,venue_dir
from .tripod import (board_terms,board_residual,add_board,add_rays,initial,flow_errors,
                     reproj,lens_prior,view_inputs)


def reference(pt,center):
    xyz = pt-center
    return np.column_stack((np.arctan2(xyz[:,0],xyz[:,1]),np.arctan2(-xyz[:,2],np.linalg.norm(xyz[:,:2],axis=1))))


def collect(d,v,info):
    from ice.timeline import load as time
    t = time()
    ids,mats,ob,w = view_inputs(v)
    bi,edge = board_terms(ids,None,None)
    keep = edge[:,1]%140!=16
    train = edge[keep]
    pts,frames,uv,labels = [],[],[],[]
    for f,marks in d['panel_x_px'].items():
        frame = t.frames[t.idx[int(f)]]
        if frame<ids[0] or frame>ids[-1]:
            continue
        line = train[train[:,0]==frame]
        if len(line)<6:
            continue
        for k,x in marks.items():
            # Interpolate only along a visible kickplate. A seam itself is
            # horizontal information; the blue edge supplies its vertical datum.
            subset = line[np.argsort(abs(line[:,1]-x))[:14]]
            dx = subset[:,1]-x
            y = np.median(subset[:,2])
            use = abs(subset[:,2]-y)<14
            if use.sum()<4:
                continue
            y = np.polyfit(dx[use],subset[use,2],1)[1]
            frames.append(frame)
            pts.append([*info['landmarks_m']['board_'+k][:2],0.])
            uv.append([x,y])
            labels.append(k)
    j = np.searchsorted(ids,frames)
    pt,pix = np.array(pts),np.array(uv)
    return ids,mats,ob,w,bi,edge,keep,j,pt,pix,labels


def seed_all(d,v,info,center,renew=False):
    ids,mats,ob,w,bi,edge,keep,j,pt,pix,labels = collect(d,v,info)
    name = Path(f'work/side_{ids[0]}.npz')
    if name.exists() and not renew:
        a = np.load(name)['cam']
    else:
        which = (ids[j]==v['reference_frame'])
        ref = reference(pt[which],center)
        face = pix[which]
        if len(face)<2:
            raise ValueError(f'Insufficient panel bearings in {ids[0]}')
        k = .029
        def fun(z):
            return np.r_[(project(pt[which],np.r_[z,k],center)-face).ravel(),z[2]*3000]
        f = np.clip(np.ptp(face[:,0])/np.ptp(ref[:,0]),1700,18000)
        pan = np.median(ref[:,0]-np.arctan((face[:,0]-960)/f))
        z = [pan,-.008,0.,np.log(f)]
        target = least_squares(fun,z,x_scale='jac',loss='soft_l1',f_scale=8.,
            bounds=([pan-.20,-.15,-.02,np.log(1200)],[pan+.20,.15,.02,np.log(25000)])).x
        print('seed frame',v['reference_frame'],np.degrees(target[:3]),np.exp(target[3]))
        a = initial(ids,mats,ob,w,[],info['cameras']['low'],(v['reference_frame'],np.r_[target,k]))
        if np.min(a[:,3])<np.log(850) or np.max(a[:,3])>np.log(35000):
            raise ValueError('Unstable initial zoom')
        np.savez(name,ids=ids,cam=a)
    return (ids,a,bi[keep][::17],edge[keep][::17],j,pt,pix)


def gauge(a,z):
    q = a.copy()
    pivot = a[len(a)//2,0]
    q[:,0] = (a[:,0]-pivot)*np.exp(-z[2])+pivot+z[0]
    q[:,1] = a[:,1]*np.exp(-z[2])+z[1]
    q[:,2] += z[3]
    q[:,3] += z[2]
    return q


def survey(chunks,info,center,freeze=False):
    dim = np.array(info['dimensions_m'])
    p = np.r_[center,np.zeros(4*len(chunks))]
    def residual(x,show=False):
        co = x[:3]
        out = []
        for (ids,a,i,edge,j,pt,pix),z in zip(chunks,x[3:].reshape(-1,4)):
            q = gauge(a,z)
            e = board_residual(q,i,edge,co,dim)
            top = board_residual(q,i,edge[:,[0,1,3]],co,dim,z=info['kickplate_m'])
            target = reference(pt,co)
            diff = (angles(pix,q[j])-target)*np.exp(q[j,3,None])
            out.extend([e[::3]*.65,top[::4]*.19,diff[:,0]*.65,diff[:,1]*.4,z/[.1,.012,.08,.002]])
            if show:
                print(ids[0],z.round(4),'median edge',round(np.median(abs(e)),3),
                      'seam x',diff[:,0].round(1), 'tilt', np.degrees(np.percentile(q[:,1],[10,90])).round(2),
                      'f',np.exp(q[[0,-1],3]).round(),flush=True)
        out.append((co-center)/np.array([1.5,1.,.14]))
        return np.concatenate(out)
    with threadpool_limits(2):
        for s in [12.,5.,2.5,1.75]:
            if freeze:
                p[3:] = least_squares(lambda z:residual(np.r_[center,z]),p[3:],loss='soft_l1',f_scale=s,x_scale='jac').x
            else:
                p = least_squares(residual,p,loss='soft_l1',f_scale=s,x_scale='jac',max_nfev=70,
                                  bounds=(np.r_[center-[6.,5.,.34],np.tile([-.7,-.08,-.4,-.02],len(chunks))],
                                          np.r_[center+[6.,5.,.34],np.tile([.7,.08,.4,.02],len(chunks))])).x
            print('center',p[:3].round(6),s,flush=True)
    residual(p,True)
    return p[:3],p[3:].reshape(-1,4)


def refine(d,v,info,co,z):
    ids,mats,ob,w,bi,edge,keep,j,pt,pix,labels = collect(d,v,info)
    dim = np.array(info['dimensions_m'])
    a = gauge(np.load(f'work/side_{ids[0]}.npz')['cam'],z)
    prior = info['cameras']['low']
    smooth = lens_prior(prior)
    target = reference(pt,co)
    ix = bi[keep][::4]
    bd = edge[keep][::4]
    def extra(cam,s):
        terms = [smooth(cam,s),add_board(cam,ix,bd,co,dim,s,.83),
                 add_rays(cam,j,pix,target,4.,max(12.,s))]
        return sparse.vstack([q for q,_ in terms]),np.concatenate([e for _,e in terms])
    q = adjust(ids,a,ob,w,extra=extra,roll=0.,rate=timeline().rate,sigmas=[12.,8.,5.,3.,2.5,2.,1.6,1.3,1.,.85,.75,.7,.68,.65,.63])
    flow = flow_errors(ids,q,ob)
    board = abs(board_residual(q,bi[~keep],edge[~keep],co,dim))
    err = reproj(q,j,pix,target)
    stats = dict(id=v['id'],first=int(ids[0]),last=int(ids[-1]),mode='ptz',samples=len(ids),
                 flow_px=summarize(flow),board_px=summarize(board),control_px=summarize(err),
                 focal_px=np.exp(np.percentile(q[:,3],[0,50,100])).tolist(),
                 controls=[dict(frame=int(ids[u]),id=label,error_px=float(e)) for u,label,e in zip(j,labels,err)])
    np.savez(f'work/fixed_{ids[0]}.npz',ids=ids,initial=a,cam=q,center=co,dim=dim,
             probe_ids=ids[bi[~keep]],probe_px=board,probe_uv=edge[~keep,1:3])
    save(f'work/fixed_{ids[0]}.json',stats)
    print('side',ids[0],stats['board_px'],stats['control_px'],flush=True)


def fit_projects(paths,update=False,renew=False):
    here = Path.cwd()
    paths = [Path(f).resolve() for f in paths]
    home = venue_dir(load(paths[0]/'ice-project.json')['venue_id'])
    info = load(home/'venue.json')
    center = np.array(info['cameras']['low']['center_m'])*[-1,1,1]
    if not update:
        center = np.array(info['cameras']['right']['center_m'])
    chunks,sources = [],[]
    try:
        for p in paths:
            if load(p/'ice-project.json')['venue_id']!=info['venue_id']:
                raise ValueError('Cannot combine different venues')
            os.chdir(p)
            d = config()
            for v in d['views']:
                if v['id']!='right':
                    continue
                chunks.append(seed_all(d,v,info,center,renew))
                sources.append((p,d,v))
        if not chunks:
            return
        co,offsets = survey(chunks,info,center,freeze=not update)
        cams = []
        for (p,d,v),z in zip(sources,offsets):
            os.chdir(p)
            refine(d,v,info,co,z)
            cams.append(np.load(f"work/fixed_{v['range'][0]}.npz")['cam'])
        if update:
            all_cam = np.concatenate(cams)
            info['cameras']['right'] = dict(type='ptz',center_m=co.tolist(),
                samples=len(all_cam),focal_px=np.exp(np.percentile(all_cam[:,3],[0,50,100])).tolist(),
                k=np.percentile(all_cam[:,4],[0,50,100]).tolist(),
                roll_deg=np.degrees(np.percentile(all_cam[:,2],[0,50,100])).tolist(),
                lens_prior='low',evidence='Joint fit to shared board seams, ice boundaries and relative flow',
                enrollment=[dict(clip_sha256=d['sha256'],start=v['range'][0]) for _,d,v in sources])
            save(home/'venue.json',info)
    finally:
        os.chdir(here)
