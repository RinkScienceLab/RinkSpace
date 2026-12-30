"""Full-rate PTZ registration against a venue's joint survey.

The portable control file is bound to the video digest. Per shot it stores
sampled lens poses, image correspondences to static rays in other shots,
and a disjoint set of painted ice observations for diagnosis. Optical flow,
the ice/board boundary and the upper rail are measured again from this clip.
"""
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from ice.anchors import interpolate
from ice.bg import config, read_boxes
from ice.cameras import summarize
from ice.ptz import adjust, plane, project
from ice.timeline import load as timeline, acquisition_steps
from . import load, save, sha, venue_dir
from .tripod import (add_board, add_rays, board_residual, flow_errors,
                     propagate, reproj, view_inputs)


def ice_error(cam,ix,rows,center):
    """Distance in pixels to the projected locus, including the lens model.

    At grazing incidence a pixel-per-metre approximation in the radial
    direction can greatly overestimate the image-normal error.
    """
    uv,origin,radius = rows[:,1:3],rows[:,3:5],rows[:,5]
    view = cam[ix]
    point = plane(uv,view,center)[:,:2]
    radial = point-origin
    ring = radius>0
    def locus(t):
        x = origin[:,0]+radius*np.cos(t)
        y = np.where(ring,origin[:,1]+radius*np.sin(t),t)
        return project(np.c_[x,y,np.zeros_like(y)],view,center)
    t = np.where(ring,np.arctan2(radial[:,1],radial[:,0]),point[:,1])
    best = np.linalg.norm(locus(t)-uv,axis=1)
    for _ in range(7):
        p = locus(t)
        tangent = (locus(t+1.e-5)-p)*1.e5
        change = np.sum(tangent*(p-uv),axis=1)/np.maximum(np.sum(tangent**2,axis=1),1.e-9)
        t -= change.clip(-.35,.35)
        best = np.minimum(best,np.linalg.norm(locus(t)-uv,axis=1))
    return best


def register_view(view,venue_data,controls,rate,edges,rails,boxes):
    key = view['id']
    ids,mats,ob,weights = view_inputs(view)
    center = np.asarray(venue_data['cameras'][key]['center_m'])
    dim = venue_data['dimensions_m']
    prefix = str(ids[0])+'_'
    knots = controls[prefix+'knots']
    if (view['type']!='ptz' or str(controls[prefix+'id'])!=key or
            knots[0,0]!=ids[0] or knots[-1,0]!=ids[-1] or
            not np.isin(knots[:,0],ids).all() or not np.all(np.diff(knots[:,0])>0)):
        raise ValueError('Shot boundaries or camera differ from the venue survey')
    at = np.searchsorted(ids,knots[:,0])
    steps = acquisition_steps(view,ids,rate)
    base = propagate(len(ids),mats,0,knots[0,1:])
    base += interpolate(at,knots[:,1:]-base[at],len(ids),steps)
    targets = {int(f):(pose,[3./np.exp(pose[3]),4./np.exp(pose[3]),.002,.009,.006])
               for f,pose in zip(knots[:,0],knots[:,1:])}
    edge = edges[np.isin(edges[:,0],ids)]
    x,y = edge[:,1:3].T
    bx,by,bw,bh = boxes[edge[:,0].astype(int),:4].T
    occluded = ((abs(x-bx)<.53*bw+14)&(abs(y-by)<.54*bh+18))
    edge = edge[~(occluded|((x<562)&(y<280))|((x>1620)&(y>907)))]
    hold = edge[:,1]%140==16
    check = edge[hold]
    bottom = edge[~hold][::4]
    top = rails[np.isin(rails[:,0],ids)&(rails[:,1]%140!=16)][:,[0,1,4]]
    def index(rows):
        return np.searchsorted(ids,rows[:,0])
    bi,ti = index(bottom),index(top)
    rays = controls[prefix+'rays']
    test = rays[rays[:,5]==1]
    use = rays[rays[:,5]==0]
    ri = index(use)
    def extra(cam,sigma):
        terms = [add_board(cam,bi,bottom,center,dim,sigma,.84),
                 add_board(cam,ti,top,center,dim,sigma,.58,venue_data['wall_top_m']),
                 add_rays(cam,ri,use[:,1:3],use[:,3:5],.66,max(2.,sigma))]
        return sparse.vstack([q for q,_ in terms]),np.concatenate([r for _,r in terms])
    cam = adjust(ids,base,ob,weights,anchors=targets,extra=extra,rate=rate,steps=steps,
                 roll=np.median(knots[:,3]),sigmas=[8.,4.,2.4,1.7,1.25,1.,.86,.76,.7,.67,.65])
    if (not np.isfinite(cam).all() or np.any(np.abs(cam[:,4])>=.15)
            or np.min(cam[:,3])<np.log(200.) or np.max(cam[:,3])>np.log(90000.)):
        raise ValueError('Invalid PTZ solution')
    probe = abs(board_residual(cam,index(check),check,center,dim))
    ray_px = reproj(cam,index(test),test[:,1:3],test[:,3:5])
    marks = controls[prefix+'ice']
    ice_px = ice_error(cam,index(marks),marks,center)
    stats = dict(id=key,first=int(ids[0]),last=int(ids[-1]),mode='ptz',samples=len(ids),
                 survey_poses=len(knots),survey_rays=len(use),board_px=summarize(probe),
                 heldout_rays_px=summarize(ray_px),heldout_ice_normal_px=summarize(ice_px),
                 flow_px=summarize(flow_errors(ids,cam,ob)),
                 focal_px=np.exp(np.percentile(cam[:,3],[0,50,100])).tolist())
    name = f'work/fixed_{ids[0]}'
    np.savez(name+'.npz',ids=ids,cam=cam,center=center,dim=dim,initial=base,
             probe_ids=check[:,0].astype(int),probe_uv=check[:,1:3],probe_px=probe,
             ray_px=ray_px,ice_px=ice_px)
    save(name+'.json',stats)
    print('registered',key,int(ids[0]),stats,flush=True)


def run(only=()):
    home = venue_dir(load('ice-project.json')['venue_id'])
    data = load(home/'venue.json')
    d = config()
    row = data['controls'][d['sha256']]
    path = home/row['file']
    if sha(path)!=row['sha256'] or sha('input.mp4')!=d['sha256']:
        raise ValueError('Control or input digest mismatch')
    rate = float(timeline().rate)
    if rate!=data['sample_hz'] or not np.allclose(data['dimensions_m'],d['dimensions']):
        raise ValueError('Incompatible sample clock or rink')
    edge,rail = np.load('work/edge.npy'),np.load('work/rail.npy')
    boxes = read_boxes()
    with threadpool_limits(1), np.load(path) as controls:
        for v in d['views']:
            if v['type']=='closeup' or (only and str(v['range'][0]) not in only):
                continue
            register_view(v,data,controls,rate,edge,rail,boxes)


if __name__ == '__main__':
    import sys
    run(sys.argv[1:])
