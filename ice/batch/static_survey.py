"""Joint static-only adjustment of an existing venue and its PTZ ray atlas.

A separate wide-angle survey supplies aspect, radius, lip and paint depth
in units of a nominal long side. Equal log-length priors fix the remaining
similarity. No athlete measurements, pose caches or body models enter here.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from ice.ptz import angles
from ice.rink import wall_xy, edge_tilt
from . import load, sha

FIXED = ('main','low','right')
ORIGIN = dict(main=0.,low=.75,right=-.75)


def blue_transition(columns):
    """Subpixel peak in blue minus red, independent of the HSV run threshold.

    The centre of each 55-row strip is the old detected foot at index 30.
    Reject weak gradients and peaks at either end of the search interval.
    This alternate reading is used only as an audit of the rim height.
    """
    from scipy.ndimage import gaussian_filter1d
    signal = columns[...,0].astype(float)-columns[...,2]
    deriv = -gaussian_filter1d(signal,1.25,axis=1,order=1)
    i = 26+np.argmax(deriv[:,26:40],axis=1)
    a,b,c = deriv[np.arange(len(i))[:,None],i[:,None]+[-1,0,1]].T
    offset = i+.5*(c-a)/np.maximum(1.e-4,2*b-a-c)-30.
    return np.c_[offset.clip(-4.,9.),(i>26)&(i<39)&(b>6.)]


def rim_samples(step=7, *, heldout=False):
    """Read both limits in the original registration, keeping test columns separate."""
    from ice.util import get
    folder = Path('.')
    levels = np.arange(.84,1.51,.002)
    c = np.load(folder/'work/cameras.npz')
    edge = np.load(folder/'work/edge.npy')
    rows = {}
    for key in FIXED:
        ids = c['ids']
        x,y = edge[:,1:3].T
        available = ids[c['label']==key][(step//2 if heldout else 0)::step]
        d = edge[((x%140==16)==heldout)&(y>70)&((x>534)|(y>280))&
                 np.isin(edge[:,0],available)]
        if not len(d):
            continue
        j = np.searchsorted(ids,d[:,0])
        cam,ctr,dim = c['cam'][j],c['center'][j],c['dim']
        def height(y):
            az,el = angles(np.c_[d[:,1],y],cam).T
            distance = wall_xy(az,ctr.T,dim)[1]
            return ctr[:,2]-distance*np.tan(el),az,distance
        bottom,az,dist = height(d[:,2])
        kick = height(d[:,3])[0]
        base = d[:,2]-1.18*np.exp(cam[:,3])/dist
        z = height(base)[0]
        grad = (height(base-3)[0]-z)/3
        y = base[:,None]+(z[:,None]-levels)/grad[:,None]
        mid = np.median(y,1)
        use = ((abs(bottom)<.025)&(abs(kick-.19)<.10)&(mid>8)&(mid<1073)
               &((d[:,1]>534)|(mid>270)))
        y,e,idx = y[use],d[use],j[use]
        if not len(e):
            continue
        keys = np.unique(idx,return_index=True)[1]
        vals = np.zeros_like(y)
        if heldout:
            strips = np.zeros((len(e),55,3),dtype='u1')
        for a,b in zip(keys,np.r_[keys[1:],len(idx)]):
            im = get(int(e[a,0]))
            if heldout:
                xx = e[a:b,1:2].astype(int)
                yy = e[a:b,2:3].astype(int)+np.arange(-30,25)
                strips[a:b] = np.rint(sum(im[yy,xx+i].astype('f') for i in range(-2,3))/5)
            col = im[:,e[a:b,1].astype(int)].transpose(1,0,2).astype('f')
            dy = np.sqrt(np.mean((col[:,3:]-col[:,:-3])**2,2))
            yn = y[a:b]
            yy = (yn-1.5).clip(0,1075)
            u = yy.astype(int)
            t = yy-u
            sh = np.arange(len(col))[:,None]
            vals[a:b] = (dy[sh,u]*(1-t)+dy[sh,u+1]*t)*((yn>5)&(yn<1074))
        rows[key] = np.c_[e,idx,az[use],bottom[use],kick[use],base[use],z[use],grad[use]]
        rows[key+'_grad'] = np.round(vals).clip(0,255).astype('u1')
        if heldout:
            rows[key+'_blue'] = blue_transition(strips)
    return dict(height=levels,**rows)


def rim_columns(sample, key, *, chroma=False):
    """Select test-column edges in pixels without seeing the revised cameras."""
    from scipy.ndimage import gaussian_filter1d
    d, h = sample[key], sample['height']
    if np.any(d[:,1]%140 != 16):
        raise ValueError('Training column in wall-height check')
    g = sample[key+'_grad'].astype(float)
    profile = gaussian_filter1d(np.minimum(g,110).mean(0),2.)
    band = (h>=1.095)&(h<=1.265)
    peak = h[band][profile[band].argmax()]
    best = (g*np.exp(-.5*((h-peak)/.018)**2)).argmax(1)
    good = (g[np.arange(len(d)),best]>27)&(abs(h[best]-peak)<.05)
    # Undo the linearized search grid. Both solutions see identical pixels.
    y = d[:,8]+(d[:,9]-h[best])/d[:,10]
    pixels = np.c_[d[:,:3],y][good]
    if chroma:
        return pixels,sample[key+'_blue'][good]
    return pixels


def rim_height(pixels, cam, center, dimensions, lip):
    """Height of the front lip above the base at a common image column."""
    def level(y, offset):
        az, el = angles(np.c_[pixels[:,1],y],cam).T
        dim = np.asarray(dimensions)+offset*np.array([2.,2.,1.])
        dist = wall_xy(az,center.T,dim)[1]
        return az,center[:,2]-dist*np.tan(el)
    az, bottom = level(pixels[:,2],0.)
    return az,level(pixels[:,3],lip)[1]-bottom


def rim_holdout(folders, geometry):
    """Freeze unrelated pixel pairs and their original exposures before adjustment."""
    from contextlib import chdir
    from ice.util import close_video
    result = dict(clips=[sha(p/'input.mp4') for p in folders],
                  dimensions=geometry['dimensions_m'])
    for i, p in enumerate(folders):
        with chdir(p):
            try:
                sample = rim_samples(heldout=True)
            finally:
                close_video()
        with np.load(p/'work/cameras.npz', allow_pickle=False) as c:
            if not np.allclose(c['dim'], result['dimensions']):
                raise ValueError('Incompatible camera scale')
            for key in FIXED:
                if key not in sample:
                    continue
                px,blue = rim_columns(sample, key, chroma=True)
                if len(px):
                    j = np.searchsorted(c['ids'], px[:,0])
                    result[f'{i}_{key}'] = np.c_[px,c['cam'][j],c['center'][j]]
                    result[f'{i}_{key}_blue'] = blue
    return result


def rim_check(folders, home, venue):
    """Read back frozen base/top pixel pairs on unseen columns and exposures."""
    path = home/'rim_holdout.npz'
    sources = {load(p/'meta.json')['clip_sha256']:p for p in folders}
    detail = {k:[] for k in FIXED}
    gradient = {k:[] for k in FIXED}
    survey = venue['static_adjustment']
    lip = survey['reference']['lip_offset']
    with np.load(path, allow_pickle=False) as d:
        if set(d['clips']) != set(sources) or str(d['venue_sha256']) != sha(home/'venue.json'):
            raise ValueError('Wrong venue or clips in independent rim audit')
        for i, clip in enumerate(d['clips']):
            with np.load(sources[clip]/'work/cameras.npz', allow_pickle=False) as c:
                for key in FIXED:
                    label = f'{i}_{key}'
                    if label not in d:
                        continue
                    rays = d[label]
                    pixels = rays[:,:4]
                    ids = c['ids']
                    selected = ids[c['label']==key][3::7]
                    if (not np.isin(pixels[:,0],selected).all() or np.any(pixels[:,1]%140!=16)
                            or not np.isfinite(rays).all()):
                        raise ValueError('Invalid independent rim pixel pairs')
                    j = np.searchsorted(ids,pixels[:,0])
                    measured = c['valid'][j] & ~c['dissolve'][j]
                    az, h0 = rim_height(pixels,rays[:,4:9],rays[:,9:12],d['dimensions'],lip)
                    _, h1 = rim_height(pixels,c['cam'][j],c['center'][j],c['dim'],lip*survey['scale'])
                    bins = np.round(np.degrees(az))
                    if measured.any():
                        detail[key].append(np.c_[bins,h0,h1][measured])
                    if label+'_blue' in d:
                        blue = d[label+'_blue']
                        if (blue.shape != (len(pixels),2) or not np.isfinite(blue).all()
                                or np.any(abs(blue[:,0])>9) or not np.isin(blue[:,1],[0,1]).all()):
                            raise ValueError('Invalid colour-gradient measurements')
                        keep = blue[:,1].astype(bool) & measured
                        if not keep.any():
                            continue
                        alt = pixels[keep].copy()
                        alt[:,2] += blue[keep,0]
                        _, old = rim_height(alt,rays[keep,4:9],rays[keep,9:12],d['dimensions'],lip)
                        _, new = rim_height(alt,c['cam'][j[keep]],c['center'][j[keep]],c['dim'],lip*survey['scale'])
                        gradient[key].append(np.c_[bins[keep],old,new,blue[keep,0]])
    result = {}
    for key, rows in detail.items():
        if not rows:
            continue
        data = np.vstack(rows)
        # Each degree has one vote, irrespective of shot duration or zoom.
        group = data[:,0]
        heights = [np.median(data[group==az,1:],axis=0) for az in np.unique(group)
                   if np.count_nonzero(group==az)>=6]
        if heights:
            result[key] = dict(columns=len(data), bins=len(heights),
                               median_m=np.median(heights,axis=0).tolist())
            if gradient[key]:
                a = np.vstack(gradient[key])
                g = [np.median(a[a[:,0]==az,1:],axis=0) for az in np.unique(a[:,0])
                     if np.count_nonzero(a[:,0]==az)>=6]
                if g:
                    values = np.median(g,axis=0)
                    result[key]['colour_edge'] = dict(columns=len(a),bins=len(g),
                        median_m=values[:2].tolist(),offset_px=float(values[2]))
    return result


def reduce_rims(files):
    """One robust ray pair per degree, suppress repeats and graphics."""
    from scipy.ndimage import gaussian_filter1d
    bins = {k:[] for k in FIXED}
    for sample in files:
        h = sample['height']
        for k in FIXED:
            if k not in sample:
                continue
            d = sample[k]
            if np.any(d[:,1]%140==16):
                raise ValueError('Reserved board column in survey')
            yaw = np.rint(np.degrees(d[:,5]))
            g = sample[k+'_grad'].clip(0,110)
            for degree in np.unique(yaw):
                ix = np.flatnonzero(yaw==degree)
                if len(ix)<12:
                    continue
                profile = gaussian_filter1d(g[ix].mean(0),2.)
                band = abs(h-1.18)<.085
                peak = h[band][profile[band].argmax()]
                best = (g[ix]*np.exp(-.5*((h-peak)/.018)**2)).argmax(1)
                keep = (g[ix,best]>27)&(abs(h[best]-1.18)<.065)
                j = ix[keep]
                if len(j)>=8:
                    bins[k].append([degree,len(j),np.median(d[j,5]),np.median(d[j,6]),
                                    np.median(h[best[keep]]),np.median(d[j,7])])
    def merge(rows):
        x = np.asarray(rows)
        return np.array([np.median(x[x[:,0]==k,2:],axis=0) for k in np.unique(x[:,0])])
    return {k:merge(rows) for k,rows in bins.items()}


def gauge(key, rays, x):
    """Local conformal map from the previous atlas, with smooth vertical bias."""
    p,t = rays.T
    a = p-ORIGIN[key]
    shift,m,b,c,u,v,w = x[3:]
    g = 1.+m+2*b*a+3*c*a*a
    az = p+shift+a*(m+a*(b+c*a))
    el = t*g + u*np.cos(p)+v*np.sin(p)+w
    return np.c_[az,el],g


def camera(key, cam, x):
    out = cam.copy()
    out[:,:2],g = gauge(key,cam[:,:2],x)
    out[:,3] -= np.log(g)
    da = gauge(key,cam[:,:2]+[1.e-6,0.],x)[0][:,1]-out[:,1]
    out[:,2] += da*1.e6/g
    return out


def static_reference(path, broadcast):
    with np.load(path,allow_pickle=False) as file:
        if str(file['source_sha256'])!=broadcast:
            raise ValueError('Rink bundle from a different broadcast')
        s = file['shape']*60./float(file['length'])
        return dict(sha256=sha(path),source_sha256=broadcast,
                    relative_shape=s[[0,1,2,9]].tolist(),lip_offset=float(s[3]),views=len(file['views']),
                    rim_points=len(file['rim_px']),ice_ties=len(file['symmetric_px']))


def print_ties(path, folders, reference):
    """Pair surveyed ice marks with the corresponding exposures in each clip."""
    ties = []
    with np.load(path,allow_pickle=False) as data:
        if str(data['source_sha256'])!=reference['source_sha256']:
            raise ValueError('Inconsistent static reference')
        for folder in folders:
            meta = load(folder/'meta.json')
            if meta['source_broadcast']['sha256']!=reference['source_sha256']:
                raise ValueError('Clips must come from the surveyed broadcast')
            start,end = meta['source_frame_interval']
            with np.load(folder/'work/cameras.npz') as cam:
                ids,labels,ptz = cam['ids'],cam['label'],cam['cam']
            for j,f in enumerate(data['frame']):
                if not start<=f<end:
                    continue
                i = np.argmin(abs(ids-(f-start)))
                if labels[i]!='main' or abs(ids[i]-(f-start))>1:
                    continue
                uv,xy = data[f'uv_{j}'],-data[f'xy_{j}']
                rays = angles(uv,np.tile(ptz[i],(len(uv),1)))
                ties.append(np.c_[np.full(len(uv),f),rays,xy])
    return np.vstack(ties)


def triangulate(a,b,c1,c2):
    """Intersect in plan, returning the two independent vertical coordinates."""
    u = np.c_[np.sin(a[:,0]),np.cos(a[:,0])]
    v = np.c_[np.sin(b[:,0]),np.cos(b[:,0])]
    def det(s,t):
        return s[:,0]*t[:,1]-s[:,1]*t[:,0]
    offset = (c2[:2]-c1[:2])[None]
    k = det(u,v)
    t1,t2 = det(offset,v)/(k+1.e-8),det(offset,u)/(k+1.e-8)
    return t1,t2,c1[2]-np.tan(a[:,1])*t1,c2[2]-np.tan(b[:,1])*t2,k


def ray_pairs(info, matches, test=False):
    """Thin repeated SIFT matches to independent angular cells."""
    pairs = {}
    for key,m in matches.items():
        a,b = m[:,:2],m[:,2:4]
        c1,c2 = [np.array(info['cameras'][k]['center_m']) for k in ('main',key)]
        t1,t2,h1,h2,k = triangulate(a,b,c1,c2)
        keep = ((abs(k)>.40)&(t1>12)&(t2>12)&(m[:,4]>.62)&(abs(h1-h2)<.10))
        cells = np.round(a*150.).astype(int)
        reserved = (cells[:,0]+3*cells[:,1])%5==1
        rank = np.flatnonzero(keep&(reserved==test))
        rank = rank[np.argsort(-m[rank,4])]
        _,j = np.unique(cells[rank],axis=0,return_index=True)
        pairs[key] = m[rank[j],:4]
    return pairs


def height_errors(before, after, matches):
    """Height disagreement in metres on held-out, static ray pairs.

    The signed error is main minus the other camera. The two rays use
    their common plan intersection and independent elevations. Camera
    centres in the published solution already include the scale factor.
    """
    coeff = after['static_adjustment']['coefficients']
    def summary(info, key, a, b):
        ca, cb = [np.asarray(info['cameras'][k]['center_m']) for k in ('main', key)]
        _, _, za, zb, _ = triangulate(a, b, ca, cb)
        diff = za-zb
        return dict(signed_m=float(np.median(diff)), median_m=float(np.median(abs(diff))),
                    p90_m=float(np.percentile(abs(diff), 90)))
    result = {}
    for key, pair in ray_pairs(before, matches, test=True).items():
        a, b = pair[:, :2], pair[:, 2:]
        old = summary(before, key, a, b)
        a = gauge('main', a, np.asarray(coeff['main']))[0]
        b = gauge(key, b, np.asarray(coeff[key]))[0]
        result[key] = dict(n=len(pair), before=old, after=summary(after, key, a, b))
    return result


def panel_ties(rows, exposures, *, test=False):
    """One static board correspondence per half metre and vertical band.

    XYZ in long-side units (length 60), original PTZ ray, distance along
    the wall, patch height, two measured displacements, reference PTS.
    Test cells have both a different metre of wall and a different set
    of reference exposures. Discard mixed cells and single-image ties.
    """
    if (rows.ndim != 2 or rows.shape[1] != 10 or not np.isfinite(rows).all()
            or np.any(np.diff(exposures) <= 0) or not np.isin(rows[:,9],exposures).all()):
        raise ValueError('Invalid static panel controls')
    reserved = np.searchsorted(exposures,rows[:,9])%5 == 1
    band = np.floor(rows[:,5]).astype(int)%5 == 1
    group = rows[(reserved==test)&(band==test)]
    cells = np.c_[np.floor(group[:,5]*2),np.rint((group[:,6]-.5)/.18)]
    _,index = np.unique(cells,axis=0,return_inverse=True)
    result = []
    for i in np.unique(index):
        samples = group[index==i]
        shifts = samples[:,7:9]
        keep = np.linalg.norm(shifts-np.median(shifts,axis=0),axis=1) < .037
        if len(np.unique(samples[keep,9])) >= 2:
            result.append(samples[keep,:5].mean(0))
    if not result:
        raise ValueError('Insufficient independent panel controls')
    return np.asarray(result)


def surface_controls(data):
    """Read frozen LED texture and grazing-view ice correspondences."""
    if 'panel_pts' not in data:
        return None
    controls = {}
    for key in FIXED:
        panel = data['panel_'+key]
        controls[key] = dict(train=panel_ties(panel,data['panel_pts']),
                             test=panel_ties(panel,data['panel_pts'],test=True))
        if key != 'main':
            paint = data['grazing_'+key]
            if (paint.ndim != 2 or paint.shape[1] != 6 or not len(paint)
                    or not np.isfinite(paint).all() or not np.all((paint[:,5]>0)&(paint[:,5]<=1))):
                raise ValueError('Invalid grazing-view landmarks')
            controls[key]['paint'] = paint
    return controls


def transverse(key, points, x):
    """Signed transverse distance and vertical error at the landmark range."""
    offset = points[:,:3]-x[:3]
    distance = np.linalg.norm(offset[:,:2],axis=1)
    az,el = gauge(key,points[:,3:5],x)[0].T
    return np.c_[offset[:,0]*np.cos(az)-offset[:,1]*np.sin(az),
                 -offset[:,2]-distance*np.tan(el)]


def panel_errors(info, controls):
    result = {}
    survey = info['static_adjustment']
    for key,group in controls.items():
        x = np.asarray(survey['coefficients'][key])
        delta = transverse(key,group['test'],x)*survey['scale']
        result[key] = dict(train=len(group['train']),test=len(delta),
                           marks=len(group.get('paint',[])),
                           median_m=np.median(abs(delta),axis=0).tolist(),
                           p90_m=np.percentile(abs(delta),90,axis=0).tolist())
    return result


def adjusted(info, rims, reference, ties, matches, controls=None):
    """Solve for common dimensions, wall height and three shared PTZ centres."""
    from copy import deepcopy
    pairs = ray_pairs(info,matches)
    old = np.array(info['dimensions_m'])
    shape = np.array(reference['relative_shape'])
    ctr = {k:np.array(info['cameras'][k]['center_m']) for k in FIXED}
    seams = {k:pt for k,pt in info['landmarks_m'].items() if k.startswith('board_')}
    panels = np.array(list(seams.values()))
    def sight(p, c):
        xy = p[:,:2]-c[:2]
        return np.c_[np.arctan2(*xy.T),np.arctan2(c[2]-p[:,2],np.linalg.norm(xy,axis=1))]
    # Equal influence per exposure, irrespective of the number of valid marks.
    _,idx,sizes = np.unique(ties[:,0],return_inverse=True,return_counts=True)
    tie_scale = 1./np.sqrt(sizes[idx])
    old_rays = {k:sight(panels,ctr[k]) for k in FIXED}
    rays = {}
    for key in FIXED:
        az,bottom,top,kick = rims[key].T
        dist = wall_xy(az,ctr[key],old)[1]
        rays[key] = [np.c_[az,np.arctan2(ctr[key][2]-z,dist)] for z in (bottom,top,kick)]
    start = np.r_[shape[:3],info['kickplate_m'],
                  np.concatenate([np.r_[ctr[k],np.zeros(7)] for k in FIXED])]
    std = np.r_[.036,.044,.0025,.015,
                np.tile([.58,.56,.10,.022,.022,.007,.004,.0025,.0025,.003],3)]
    def residual(p):
        width,radius,rim,kick = p[:4]
        dim = np.r_[60.,width,radius]
        values = [(p-start)/std]
        centers = p[4:].reshape(3,10)
        for key,x in zip(FIXED,centers):
            base,top,plate = [gauge(key,r,x)[0] for r in rays[key]]
            dist = wall_xy(base[:,0],x[:3],dim)[1]
            delta = base[:,1]-edge_tilt(base[:,0],x[:3],dim)
            # The front lip protrudes inwards relative to the kick plate.
            lip = reference['lip_offset']
            top_dist = wall_xy(top[:,0],x[:3],dim+lip*np.array([2.,2.,1.]))[1]
            height = dist*np.tan(base[:,1])-top_dist*np.tan(top[:,1])
            strip = dist*(np.tan(base[:,1])-np.tan(plate[:,1]))
            main = key=='main'
            if controls:
                # Adjacent letters and repeated views share several error
                # sources. Limit their weight relative to the ice and rim.
                marks = controls[key]['train']
                delta_wall = transverse(key,marks,x)/[.023,.028]
                values.append(np.sqrt(36./len(marks))*delta_wall.ravel())
                if not main:
                    paint = controls[key]['paint']
                    confidence = np.minimum(1.,paint[:,5:6]/.47)
                    values.append((transverse(key,paint,x)*confidence/[.054,.009]).ravel())
            # Consecutive azimuth bins often see the same LED strip under
            # the same lens model. Avoid treating them as independent views.
            weight = np.sqrt(min(1.,12./len(base)))
            values.extend([weight*delta/(.00023 if main else .00024),
                           weight*(height-rim)/(.012 if main else .019),weight*(strip-kick)/.027])
            # The near-horizontal PTZ ray gauge is very weak in height.
            # Propagate its original centre-to-wall ratio as a soft prior.
            ratio = rim/info['wall_top_m']
            values.append(np.array([(x[2]-ctr[key][2]*ratio)/(.032 if main else .022)]))
            # Corresponding seam azimuths from the original panel survey.
            # No assumption of equal physical pitch between the advertisements.
            az = gauge(key,old_rays[key],x)[0][:,0]
            if main:
                xy = wall_xy(az,x[:3],dim)[0]
                common = np.c_[xy,np.full(len(xy),kick)]
                values.append((xy[:,0]-panels[:,0])/.28)
                a = gauge(key,ties[:,1:3],x)[0]
                length = (x[2]-shape[3])/np.tan(a[:,1])
                point = x[:2]+length[:,None]*np.c_[np.sin(a[:,0]),np.cos(a[:,0])]
                error = (point-ties[:,3:5])*tie_scale[:,None]
                values.append((error/[.055,.049]).ravel())
            else:
                target = sight(common,x[:3])[:,0]
                valid = (abs(old_rays[key][:,0]-ORIGIN[key])<.85)
                values.append(np.angle(np.exp(1j*(az-target)))[valid]/.0025)
                pair = pairs[key]
                a = gauge('main',pair[:,:2],centers[0])[0]
                b = gauge(key,pair[:,2:],x)[0]
                _,_,h1,h2,_ = triangulate(a,b,centers[0],x)
                delta = (h1-h2)/.022
                cells = 80. if controls else 36.
                values.append(np.sqrt(cells/len(pair))*delta/np.sqrt(1.+(delta/2.)**2))
        return np.concatenate(values)
    with threadpool_limits(2):
        fit = least_squares(residual,start,x_scale=std,bounds=(start-4*std,start+4*std),
                            loss='soft_l1',f_scale=1.7,max_nfev=120)
    if not fit.success:
        raise ValueError('Static calibration did not converge')
    width,radius,top,kick = fit.x[:4]
    # Minimises squared log deviations from nominal length and width.
    factor = np.sqrt(old[0]*old[1]/(60.*width))
    dim = np.array([60.,width,radius])*factor
    out = deepcopy(info)
    coeff = dict(zip(FIXED,fit.x[4:].reshape(3,10)))
    out.update(dimensions_m=dim.tolist(),wall_top_m=top*factor,kickplate_m=kick*factor,
               print_z_m=shape[3]*factor)
    out['static_adjustment'] = dict(reference=reference,scale=float(factor),fit_width=True,
          print_correspondences=len(ties),print_exposures=len(sizes),
          method='Independent static rim and ice ties, shared PTZ angular adjustment. Equal log priors on nominal sides.',
          excluded='Board columns x mod 140 == 16 and ice feature IDs mod 4 == 1.',
          coefficients={key:x.tolist() for key,x in coeff.items()},cost=float(fit.cost))
    for key,x in coeff.items():
        out['cameras'][key]['center_m'] = (x[:3]*factor).tolist()
    az = gauge('main',old_rays['main'],coeff['main'])[0][:,0]
    xy = wall_xy(az,np.array(out['cameras']['main']['center_m']),dim)[0]
    for key,v in zip(seams,xy):
        out['landmarks_m'][key] = [*v.tolist(),out['kickplate_m']]
    if controls:
        out['static_adjustment']['heldout_panels'] = panel_errors(out,controls)
    validation = out['static_adjustment']['heldout_static_pairs'] = {}
    for key,pair in ray_pairs(info,matches,test=True).items():
        a,b = pair[:,:2],pair[:,2:]
        prior = triangulate(a,b,ctr['main'],ctr[key])
        a,b = gauge('main',a,coeff['main'])[0],gauge(key,b,coeff[key])[0]
        after = triangulate(a,b,coeff['main'],coeff[key])
        validation[key] = dict(n=len(pair),train=len(pairs[key]),
            median_before_m=float(np.median(abs(prior[2]-prior[3]))),
            median_after_m=float(np.median(abs(after[2]-after[3]))*factor))
    return out
