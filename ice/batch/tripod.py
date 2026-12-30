"""Joint pose transfer from a ray atlas, optical flow and the blue kickplate.

A logo at one end of the rink can be an almost perfect match for another
instance at the other end. Estimate relative motion over the entire shot with
no atlas apart from one seed, then reject inconsistent absolute hypotheses.
Reserve every seventh board column and every fifth anchor packet for audit.
"""
from pathlib import Path
import numpy as np
from scipy import sparse
from ice.anchors import integrate_one
from ice.ptz import angles,adjust
from ice.rink import edge_tilt,edge_input
from ice.calibrate import scalar_rows
from ice.cameras import summarize
from ice.camera_solve import observations
from ice.bg import groups,config
from ice.timeline import load as timeline
from . import load,venue_dir,save
from .retrieve import lens


def view_inputs(v):
    lo,hi = v['range']
    t = timeline()
    ids = t.frames[(t.frames>=lo)&(t.frames<hi)]
    key = next(key for key,blocks in load('work/background.json')['groups'].items()
               if [int(ids[0]),int(ids[-1])] in blocks)
    lk = np.load(f'work/lk_{key}.npz')
    select = np.isin(lk['pairs'][:,0],ids)
    assert np.array_equal(lk['pairs'][select,1],ids[1:])
    pairs,wt = observations(key,1,('lk','multi','near'),sample=ids)
    return ids,lk['M'][select],pairs,wt


def propagate(n, mats, j, camera):
    out = np.zeros((n,5))
    out[j] = camera
    for k in range(j+1,n):
        out[k] = integrate_one(out[k-1],mats[k-1])
    for k in range(j-1,-1,-1):
        out[k] = integrate_one(out[k+1],np.linalg.inv(mats[k]))
    return out


def lens_prior(prior):
    def extra(cam,sigma):
        coeff = cam[:,4]-lens(prior,cam[:,3])
        w = min(80.,130./max(.7,sigma))
        Q = sparse.csr_matrix((np.full(len(cam),w),(np.arange(len(cam)),np.arange(len(cam))*5+4)),
                              shape=(len(cam),cam.size))
        return Q,coeff*w
    return extra


def flow_errors(ids,cam,ob):
    i,j = np.searchsorted(ids,ob[:,:2]).T
    x,y = angles(ob[:,2:4],cam[i]),angles(ob[:,4:],cam[j])
    e = x-y
    e[:,0] *= np.cos(x[:,1])
    return np.linalg.norm(e,axis=1)*np.exp(.5*(cam[i,3]+cam[j,3]))


def reproj(cam,ix,uv,rays):
    x = angles(uv,cam[ix])
    d = x-rays
    d[:,0] *= np.cos(x[:,1])
    return np.linalg.norm(d,axis=1)*np.exp(cam[ix,3])


def board_residual(cam,ix,edge,center,dim,z=0):
    rays = angles(edge[:,1:3],cam[ix])
    return (rays[:,1]-edge_tilt(rays[:,0],center,dim,z))*np.exp(cam[ix,3])


def board_terms(ids,center,dim):
    ix,edge = edge_input(None,ids)
    ok = ((edge[:,1]>540)|(edge[:,2]>275))&(edge[:,2]>12)
    return ix[ok],edge[ok]


def add_board(cam,ix,edge,center,dim,sigma,strength=.9,height=0.):
    a,J = angles(edge[:,1:3],cam[ix],True)
    F = np.exp(cam[ix,3])
    t = edge_tilt(a[:,0],center,dim,height)
    dt = (edge_tilt(a[:,0]+1.e-5,center,dim,height)-t)*1.e5
    e = (a[:,1]-t)*F
    w = strength/np.sqrt(1+(e/max(1.55,sigma))**2)
    D = (J[:,1]-J[:,0]*dt[:,None])*(w*F)[:,None]
    D[:,3] += e*w
    return scalar_rows(D,ix,len(cam)),e*w


def add_rays(cam,ix,uv,rays,strength,sigma):
    x,J = angles(uv,cam[ix],True)
    scale = np.exp(cam[ix,3,None])*np.c_[np.cos(x[:,1]),np.ones(len(ix))]
    e = (x-rays)*scale
    w = strength/np.sqrt(1+np.sum(e**2,axis=1)/max(1.55,sigma)**2)
    D = J*(w[:,None]*scale)[:,:,None]
    D[:,:,3] += e*w[:,None]
    return scalar_rows(D.reshape(-1,5),np.repeat(ix,2),len(cam)),(e*w[:,None]).ravel()


def initial(ids,mats,ob,wt,props,prior,seed=None):
    if seed is None:
        if not len(props):
            raise ValueError('No reliable atlas match. Supply a measured seed.')
        p = props[props[:,6].argmax()]
        frame,camera = int(p[0]),p[1:6].copy()
    else:
        frame,camera = seed
    print('seed',frame,camera.round(5),flush=True)
    j = np.searchsorted(ids,frame)
    start = propagate(len(ids),mats,j,camera)
    start[:,4] = lens(prior,start[:,3])
    # A single gauge constraint. Relative angles are free everywhere else.
    anchors = {int(ids[j]):(camera,[.00013,.0002,.003,.0025,.006])}
    sel = np.arange(0,len(ob),2)
    return adjust(ids,start,ob[sel],wt[sel],anchors=anchors,roll=np.radians(prior['roll_deg'][1]),
                  sigmas=[14.,8.,5.,3.,2.,1.35,1.,.85,.75,.7],extra=lens_prior(prior),rate=timeline().rate)


def registration(v,home,data):
    ids,mats,ob,weights = view_inputs(v)
    rate = float(timeline().rate)
    key = v['id']
    prior = data['cameras'][key]
    center = np.array(prior['center_m'])
    dim = np.array(data['dimensions_m'])
    ref = np.load(f'work/atlas_{key}.npz')
    poses = ref['poses']
    poses = poses[np.isin(poses[:,0],ids)]
    possible = ref['tentative'].astype('d')
    possible = possible[np.isin(possible[:,0],ids)]
    sub = np.searchsorted(ids,poses[:,0])
    hold = (sub//5)%5==2
    seed = None
    if 'seed' in v:
        p = v['seed']
        seed = (p['frame'],np.r_[np.radians(p['angles_deg']),np.log(p['focal_px']),p['k']])
    a = initial(ids,mats,ob,weights,poses[~hold],prior,seed)
    bi,bd = board_terms(ids,center,dim)
    check = (bd[:,1]%140)==16
    train = np.where(~check)[0][::4]
    ti,td = bi[train],bd[train]
    # Assess the gauge; only very close, physically consistent hypotheses get
    # used as starting information. The final objective uses actual image rays.
    ix = np.searchsorted(ids,possible[:,0])
    uv,rays = possible[:,1:3],possible[:,3:5]
    reserved = (ix//5)%5==2
    smooth = lens_prior(prior)
    before = a.copy()
    score = []
    for r,(cut,sigmas,stride) in enumerate((
            (95.,[28.,17.,11.,7.,4.,2.8,2.,1.5],2),
            (64.,[22.,14.,10.,7.,4.,2.8,2.,1.5],2),
            (16.,[5.,3.,2.,1.55,1.2,.95,.82,.73,.67,.64],1))):
        err = reproj(a,ix,uv,rays)
        coherent = np.abs(poses[:,1]-a[sub,0]) < .14
        err0 = np.linalg.norm((poses[:,1:3]-a[sub,:2])*np.exp(a[sub,3,None]),axis=1)
        if r==1:
            # A long excursion at wide zoom can leave a slowly varying pan
            # bias. A fit to a straight horizontal kickplate cannot remove it.
            strong = coherent & (poses[:,6]>40) & ~hold & (err0<110)
            if (strong & (err0>16)).sum()<5:
                continue
            from scipy.ndimage import gaussian_filter1d
            dz = poses[strong,1:3]-a[sub[strong],:2]
            mid = np.arange(len(a))
            for k in range(2):
                a[:,k] += gaussian_filter1d(np.interp(mid,sub[strong],dz[:,k]),.60*rate)
            err = reproj(a,ix,uv,rays)
        print('atlas',len(poses),coherent.sum(),np.percentile(err0,[20,50,80,95]).round(2),
              'raw floor edge',summarize(abs(board_residual(a,bi[check],bd[check],center,dim))),flush=True)
        good = np.where((err<cut)&~reserved)[0]
        # One correspondence per local cell, selected by descriptor distance
        # and current geometric agreement. Suppress multiple copies of a glyph.
        rank = good[np.argsort(err[good]/cut+.45*possible[good,5]/200.)]
        cells = np.floor(uv[rank]/[65,65]).astype('i')
        _,first = np.unique(ix[rank]*2000+cells[:,0]+cells[:,1]*40,return_index=True)
        chosen = rank[first]
        if len(chosen)<16:
            raise ValueError(f'Insufficient static matches in view {ids[0]}')
        sel = np.arange(0,len(ob),stride)
        score.append({'rays':int(len(chosen)),'frames':int(len(np.unique(ix[chosen])))})
        def extra(cam,sigma):
            q = [smooth(cam,sigma),
                 add_board(cam,ti,td,center,dim,sigma,.63 if r==0 else .96),
                 add_rays(cam,ix[chosen],uv[chosen],rays[chosen],.66 if r==0 else .54,sigma)]
            return sparse.vstack([x for x,_ in q]),np.concatenate([e for _,e in q])
        a = adjust(ids,a,ob[sel],weights[sel],extra=extra,roll=np.radians(prior['roll_deg'][1]),sigmas=sigmas,rate=rate)
    raw = ref['observations'].astype('d')
    raw = raw[np.isin(raw[:,0],ids)]
    j = np.searchsorted(ids,raw[:,0])
    test = (j//5)%5==2
    coherent = (np.abs(poses[:,1]-a[sub,0])<.08)&(abs(poses[:,4]-a[sub,3])<.12)
    ok = test & np.isin(raw[:,0],poses[coherent,0])
    err_check = reproj(a,j[ok],raw[ok,1:3],raw[ok,3:5])
    board = abs(board_residual(a,bi[check],bd[check],center,dim))
    flow = flow_errors(ids,a,ob)
    stats = dict(id=key,first=int(ids[0]),last=int(ids[-1]),mode='ptz',samples=len(ids),
                 matches=score,atlas_candidates=len(poses),accepted_candidates=int(coherent.sum()),
                 rejected_frames=poses[~coherent,0].astype(int).tolist(),
                 flow_px=summarize(flow),board_px=summarize(board),
                 heldout_consistent_atlas_px=summarize(err_check),
                 heldout_total_matches=int(test.sum()),focal_px=np.exp(np.percentile(a[:,3],[0,50,100])).tolist())
    if not np.isfinite(a).all() or np.any(np.abs(a[:,4])>.14) or np.min(a[:,3])<np.log(900):
        raise ValueError('Nonphysical camera')
    np.savez(f'work/fixed_{ids[0]}.npz',ids=ids,initial=before,cam=a,center=center,dim=dim,
             probe_ids=ids[bi[check]],probe_px=board,probe_uv=bd[check,1:3])
    save(f'work/fixed_{ids[0]}.json',stats)
    print('solved',key,ids[0],stats['flow_px'],stats['board_px'],stats['heldout_consistent_atlas_px'],flush=True)


def run(only=None):
    home = venue_dir(load('ice-project.json')['venue_id'])
    data = load(home/'venue.json')
    for v in config()['views']:
        if v['id'] not in ('main','low') or (only and str(v['range'][0]) not in only):
            continue
        registration(v,home,data)


if __name__ == '__main__':
    import sys
    run(sys.argv[1:])
