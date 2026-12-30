"""Moving-camera bundle tied to the shared, metric ice mosaics.

Control tags and approximate lens, pan, tilt, roll and centre belong to each
program. Hold out a fixed subset of ice features across every observation.
"""
import sys
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy import sparse
from scipy.sparse.linalg import spsolve
from ice.moving import cam, ctr, proj, world, display, sparse_term
from ice.ptz import angles, basis, make_diff
from ice.rink import wall_xy, edge_tilt
from ice.floor import resample, correlation, photo
from ice.bg import read_boxes
from ice.features import mask_points
from ice.cameras import summarize
from ice.util import read_many, get
from . import load, save, venue_dir
from .tripod import view_inputs, board_terms


def keyframes(v, meta, ids, verbose=True):
    dim = np.array(meta['dimensions_m'])
    wide = v['id'] == 'wide'
    frames, initial, spec = [], [], []
    for frame, item in v['floor_controls'].items():
        i = int(frame)
        if i not in ids:
            raise ValueError(f'No effective sample {i}')
        obs = item['points']
        pts = np.array([meta['landmarks_m'][k] for k in obs])
        xy = np.array(list(obs.values()))
        spec.extend([[i,*p,*q] for p,q in zip(pts,xy)])
        a,b,r,f,k,x,y,z = item['prior']
        init = np.r_[np.deg2rad([a,b,r]),np.log(f),k,x,y,z]
        std = ([.33,.14,.008,.29,.017,4,.40,.20] if wide
               else [.38,.23,.023,.25,.018,4,3,.50])
        _,edge = board_terms(np.array([i]),init[5:],dim)
        edge = edge[(edge[:,1]%140!=16)&(edge[:,2]<550),1:3][::4]
        def err(q):
            az = angles(edge,np.tile(cam(q),(len(edge),1)))
            tilt = edge_tilt(az[:,0],ctr(q),dim)
            return np.r_[(proj(pts,q)-xy).ravel(),(az[:,1]-tilt)*np.exp(q[3]),(q-init)/std*10]
        q = init.copy()
        bounds = np.array([.60,.42,.073,.55,.058,9.,8.,1.4])
        for delta in (50,13):
            q = least_squares(err,q,loss='soft_l1',x_scale='jac',f_scale=delta,
                              bounds=(init-bounds,init+bounds)).x
        diff = proj(pts,q)-xy
        if verbose:
            print(i,display(q[None])[0].round(3),'err',np.percentile(np.linalg.norm(diff,axis=-1),[50,90]).round(2),
                  {k[6:]:d.round(0).astype(int).tolist() for k,d in zip(obs,diff) if np.linalg.norm(d)>19})
        frames.append(i)
        initial.append(q)
    a = np.searchsorted(ids,frames)
    return PchipInterpolator(a,np.asarray(initial))(np.arange(len(ids)).clip(a[0],a[-1])),np.array(spec)


def run(view, meta, only_keys=False):
    ids, mats, obs, weights = view_inputs(view)
    initial, spec = keyframes(view, meta, ids)
    if only_keys:
        return
    return calibrate(view,meta,ids,mats,obs,weights,initial,spec)


def charts(meta):
    home = venue_dir(meta['venue_id'])
    for grid,(label,a) in enumerate(sorted(meta['orthomosaics'].items())):
        image = cv2.imread(str(home/a['image']))
        R = a['px_per_m']
        img = photo(image,.024*R)
        h,w = img.shape
        oy,ox = np.mgrid[0:h,0:w]
        x,y = a['top_left_m']
        plane = np.stack([x+ox/R,y-oy/R,np.zeros_like(oy)],axis=2).astype('f')
        if 'registration' in a:
            from .rebase import chart_xy
            plane[...,:2] = chart_xy(plane[...,:2],a)
            plane[...,2] = a['z_m']
        mask = (img>46)&(img<200)&(oy>80)&(oy<h-80)&(ox>80)&(ox<w-80)
        if label == 'center':
            mask &= ((oy>810) | ((ox>265)&(ox<1070)&(oy>88))) & (ox<1160)
        else:
            mask &= (oy>202)&(oy<590)
        points = cv2.goodFeaturesToTrack(img,420,.009,32,mask=mask.astype('u1'),blockSize=21)
        if points is None:
            continue
        yield grid,img,plane,points[:,0].astype(int),R


def localize(ids, pose, templates, stride=4, radius=22):
    boxes = read_boxes()
    def match(i):
        q, frame = pose[i],ids[i]
        rows = []
        im = get(frame)
        for grid,img,plane,pts,R in templates:
            p = plane[pts[:,1],pts[:,0]].astype('d')
            pix = proj(p,q)
            ok = mask_points(frame,pix,boxes)&(((p-ctr(q))@basis(cam(q))[2])>1.)
            if not ok.any():
                continue
            uv = resample(plane,cam(q),ctr(q))
            affine = cv2.remap(im,uv,None,cv2.INTER_LINEAR)
            other = photo(affine,.020*R)
            hh = 31 if radius<25 else 37
            for j in np.where(ok)[0]:
                x,y = pts[j]
                xy = uv[y-hh:y+hh+1:2*hh,x-hh:x+hh+1:2*hh].reshape(-1,2)
                if not np.all(mask_points(frame,xy,boxes)):
                    continue
                corr = correlation(other,img,x,y,hh,radius)
                if corr is None:
                    continue
                dx,dy,score,s1,s2 = corr
                if score<.804 or min(s1,s2)<6.5:
                    continue
                # Read the subpixel match from the registered chart. The
                # local scale can vary over a perspective-corrected mosaic.
                if plane[0,0,2]:
                    centre = (float(x+dx),float(y+dy))
                    mark = cv2.getRectSubPix(plane,(1,1),centre)[0,0]
                    hit = proj(mark,q)
                else:
                    hit = proj(p[j]+[dx/R,-dy/R,0.],q)
                rows.append([frame,*p[j],*hit,score,dx/R,-dy/R,j+grid*1000,*pix[j]])
        return np.array(rows).reshape(-1,12)
    ix = np.unique(np.r_[np.arange(0,len(ids),stride),len(ids)-1])
    return np.vstack(list(read_many(ix,match,4)))


def transfer(ids, x, obs, weights, dim):
    i,j = np.searchsorted(ids,obs[:,:2]).T
    az = angles(obs[:,2:4],cam(x[i]))
    d = wall_xy(az[:,0],ctr(x[i]).T,dim)[1]
    height = x[i,7]-d*np.tan(az[:,1])
    wall = (height>0)&(height<1.25)&(x[i,1]<.78)
    use = (height<-.40)|wall|(x[i,1]>.88)
    wall = wall[use]
    i,j,obs,weights = i[use],j[use],obs[use],weights[use]
    u,v = obs[:,2:4],obs[:,4:6]
    def residual(a,b):
        w = world(u,a)
        if wall.any():
            ang = angles(u[wall],cam(a[wall]))
            xy,dist = wall_xy(ang[:,0],ctr(a[wall]).T,dim)
            w[wall,:2] = xy
            w[wall,2] = a[wall,7]-dist*np.tan(ang[:,1])
        return proj(w,b)-v
    return residual, [i,j], weights


def optimize(view, ids, x, spec, dim, observations, weights, stage, matches=None):
    first = stage==0
    n, cols = x.shape
    initial = x.copy()
    index = np.searchsorted(ids,spec[:,0])
    def markers(q):
        return proj(spec[:,1:4],q)-spec[:,4:6]
    ip,edge = board_terms(ids,None,dim)
    def contour(q):
        az = angles(edge[:,1:3],cam(q))
        return (az[:,1]-edge_tilt(az[:,0],ctr(q).T,dim))*np.exp(q[:,3])
    use = (edge[:,1]%140!=16)&(abs(contour(x[ip]))<(112 if first else 18))
    ip,edge = ip[use],edge[use]
    flow, pair, wt = transfer(ids,x,observations,weights,dim)
    if not first:
        fit = matches[matches[:,9].astype(int)%4!=1]
        ix = np.searchsorted(ids,fit[:,0])
        qq = np.clip((fit[:,6]-.77)/.22,.08,1)
        def texture(q):
            return proj(fit[:,1:4],q)-fit[:,4:6]
    # Broadcast cable cams can both translate and zoom. Penalise accelerations
    # but allow lateral and fore-aft motion independently of the view label.
    scales = view.get('motion_prior',{})
    d1 = scales.get('velocity',[.08,.08,.0011,.013,.00038,.28,.24,.035])
    d2 = scales.get('acceleration',[.0014,.0013,.00034,.00065,.00009,.006,.006,.005])
    prior = [.20,.10,.018,.115,.017,2.,2.,.60] if first else [.18,.09,.015,.115,.014,1.8,1.8,.66]
    q0 = sparse.diags(np.tile(1/np.array(prior),n))
    q1 = sparse.kron(make_diff(ids,1),sparse.diags(1/np.array(d1)))
    q2 = sparse.kron(make_diff(ids,2),sparse.diags(1/np.array(d2)))
    P = (q1.T@q1+q2.T@q2+q0.T@q0).tocsc()
    bias = q0.T@(q0@initial.ravel())
    levels = [[44,34,26,18,13,9,6,4,3,2,1.6,1.4,1.25,1.25],
              [9,7,5,3.5,2.5,1.8,1.4,1.25,1.25],[3.3,2.3,1.8,1.4,1.25,1.18,1.18]][stage]
    for it,h in enumerate(levels):
        terms = [sparse_term(markers,[index],x,[.40,.22,.15][stage],max(11,h),cols)]
        if not first and len(fit):
            terms.append(sparse_term(texture,[ix],x,.39*qq**1.2,max(2.8,h*2),cols))
        if len(ip):
            terms.append(sparse_term(contour,[ip],x,.83,max(h*.62,1.65),cols))
        terms.append(sparse_term(flow,pair,x,wt,max(1.35,h),cols))
        G, f = P.copy(),P@x.ravel()-bias
        for J,r,_ in terms:
            G = G+J.T@J
            f += J.T@r
        step = spsolve(G.tocsc(),f).reshape(x.shape)
        x -= step/max(1,abs(step[:,5:]).max()/1.8)
        if it in (0,len(levels)-1):
            print('stage',stage,it,[t[-1].tolist() for t in terms],round(abs(step).max(),5),flush=True)
    print(display(x[::30]).round(3))
    return x


def calibrate(view,meta,ids,mats,obs,weights,initial,spec):
    templates = list(charts(meta))
    dim = np.asarray(meta['dimensions_m'])
    x = initial.copy()
    filename = f'work/moving_{ids[0]}'
    matches = None
    for stage in range(3):
        if stage:
            matches = localize(ids,x,templates,4 if stage==1 else 2,39 if stage==1 else 22)
            print('matches',len(matches),flush=True)
        x = optimize(view,ids,x,spec,dim,obs,weights,stage,matches)
        np.save(filename+f'_stage{stage}.npy',x)
    if not np.isfinite(x).all() or (x[:,7]<2).any() or (abs(x[:,4])>.14).any():
        raise ValueError('Nonphysical aerial bundle')
    np.save(filename+'_matches.npy',matches)
    flow,pair,_ = transfer(ids,x,obs,weights,dim)
    err = np.linalg.norm(flow(x[pair[0]],x[pair[1]]),axis=1)
    ix = np.searchsorted(ids,matches[:,0])
    ice = np.linalg.norm(proj(matches[:,1:4],x[ix])-matches[:,4:6],axis=1)
    test = matches[:,9].astype(int)%4==1
    ip, edge = board_terms(ids,None,dim)
    ip, edge = ip[edge[:,1]%140==16], edge[edge[:,1]%140==16]
    az = angles(edge[:,1:3],cam(x[ip]))
    board = np.abs(az[:,1]-edge_tilt(az[:,0],ctr(x[ip]).T,dim))*np.exp(x[ip,3])
    marks = np.linalg.norm(proj(spec[:,1:4],x[np.searchsorted(ids,spec[:,0])])-spec[:,4:],axis=1)
    stats = dict(id=view['id'],mode='floor',first=int(ids[0]),last=int(ids[-1]),samples=len(ids),
                 flow_px=summarize(err),manual_px=summarize(marks),floor_px=summarize(ice[~test]),
                 heldout_floor_px=summarize(ice[test]),board_px=summarize(board) if len(board) else None,
                 heldout_features=len(np.unique(matches[test,9])),floor_frames=len(np.unique(ix)),
                 max_floor_gap_frames=int(np.diff(np.unique(np.r_[ids[0],matches[:,0],ids[-1]])).max()),
                 focal_px=np.exp(np.percentile(x[:,3],[0,50,100])).tolist(),
                 ctr_m=np.percentile(x[:,5:],[0,50,100],axis=0).tolist())
    save(filename+'.json',stats)
    print('moving',ids[0],stats,flush=True)
    np.savez(filename+'.npz',ids=ids,cam=cam(x),center=ctr(x),dim=dim,
             probe_ids=matches[test,0],probe_px=ice[test],probe_uv=matches[test,4:6])
    return stats


def main(only=None):
    meta = load(venue_dir(load('ice-project.json')['venue_id'])/'venue.json')
    for v in load('program.json')['views']:
        if v['type']=='floor' and (not only or str(v['range'][0]) in only):
            run(v,meta)


if __name__=='__main__':
    cv2.setNumThreads(1)
    np.set_printoptions(suppress=True,linewidth=130)
    main(sys.argv[1:])
