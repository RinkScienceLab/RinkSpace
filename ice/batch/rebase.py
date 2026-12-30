"""Re-register frozen background measurements after a venue adjustment."""
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from ice.ptz import angles,make_diff,project
from ice.moving import sparse_term
from ice.rink import edge_tilt
from ice.cameras import summarize
from .static_survey import camera,gauge,surface_controls
from .tripod import add_board,board_residual


def chart_terms(x):
    x,y = x[...,0],x[...,1]
    return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],axis=-1)


def chart_xy(xy,grid):
    if 'registration' not in grid:
        return xy
    fit = grid['registration']
    out = xy+chart_terms(xy-fit['origin'])@np.array(fit['offset'])
    if 'local_ties' in fit and xy.size:
        from scipy.spatial import cKDTree
        local = np.array(fit['local_ties'])
        distance,idx = cKDTree(local[:,:2]).query(xy.reshape(-1,2),k=4)
        weights = np.exp(-.5*(distance/.115)**2)
        delta = (local[idx,2:4]*weights[...,None]).sum(1)
        out += (delta/np.maximum(1.,weights.sum(1))[:,None]).reshape(xy.shape)
    return out


def print_transform(before,after,ties,charts,patches):
    c = np.array(before['cameras']['main']['center_m'])
    a,b = ties[:,1:3].T
    xy = c[:2]+(c[2]/np.tan(b))[:,None]*np.c_[np.sin(a),np.cos(a)]
    target = ties[:,3:5]*after['static_adjustment']['scale']
    def error(params):
        return (xy*params[0]+params[1:]-target).ravel()
    s,x,y = least_squares(error,[1.,0.,0.],loss='soft_l1',f_scale=.035).x
    delta = np.array([x,y,after['print_z_m']])
    for name,grid in after['orthomosaics'].items():
        data = charts[name]
        origin = data[:,:2].mean(0)
        A = chart_terms(data[:,:2]-origin)
        b = data[:,2:4]*after['static_adjustment']['scale']-data[:,:2]
        def loss(x):
            drift = x.reshape(6,2)
            return np.r_[((A@drift-b)*data[:,4:5]).ravel(),drift[3:].ravel()*4.]
        fit = least_squares(loss,np.zeros(12),loss='soft_l1',f_scale=.015)
        grid['registration'] = dict(origin=origin.tolist(),offset=fit.x.reshape(6,2).tolist(),marks=len(data))
        # Independent patch registration on the static overhead map.
        # No moving-camera pixels or feature split enter this correction.
        patches_here = patches[name]
        high = patches_here[patches_here[:,4]>.70].copy()
        high[:,2:4] *= np.clip((high[:,4:5]-.70)/.24,0.,1.)
        grid['registration']['local_ties'] = high[:,:4].round(7).tolist()
        grid['z_m'] = delta[2]
    for name,xyz in after['landmarks_m'].items():
        if name.startswith('paint_'):
            after['landmarks_m'][name] = paint_marks(np.array([xyz]),after)[0].tolist()
    after['static_adjustment']['mosaic_similarity'] = [float(s),*delta.tolist()]


def paint_marks(xyz,info):
    out = np.array(xyz,dtype='d')
    for label,grid in info['orthomosaics'].items():
        x = xyz[:,0]
        mask = {'left':x<-9.,'right':x>9.,'center':abs(x)<=9.}[label]
        out[mask,:2] = chart_xy(out[mask,:2],grid)
    out[:,2] = info['print_z_m']
    return out


def paint(x,info):
    s,*offset = info['static_adjustment']['mosaic_similarity']
    return np.asarray(x)*s+offset


def penalty(ids,scale,d1,d2):
    n = len(ids)
    def term(order,std):
        D = sparse.eye(n) if order==0 else make_diff(ids,order)
        return sparse.kron(D,sparse.diags(1./np.asarray(std)))
    mats = [term(i,s) for i,s in enumerate((scale,d1,d2))]
    return sum(m.T@m for m in mats).tocsc()


def board_training(ids,edges):
    x,y = edges[:,1:3].T
    use = np.isin(edges[:,0],ids)&((x>540)|(y>275))&(y>12)&(x%140!=16)
    return np.searchsorted(ids,edges[use,0]),edges[use]


def fixed(bundle,key,info,edges):
    ids = bundle['ids']
    x = np.array(info['static_adjustment']['coefficients'][key])
    base = camera(key,bundle['cam'],x)
    ctr = np.array(info['cameras'][key]['center_m'])
    dim = np.array(info['dimensions_m'])
    # Only small corrections to the flow solution. The measured edge
    # normal is strong. Tangential pan and distortion remain regularised.
    i,d = board_training(ids,edges)
    q = base.copy()
    L = penalty(ids,[.001,.002,.002,.004,.001],
                    [.00004,.00012,.00055,.0005,.00025],
                    [.00002,.00006,.00029,.00028,.00015])
    for sigma in (6.,3.,1.8,1.2,1.,1.):
        J,r = add_board(q,i,d,ctr,dim,sigma,1.)
        bias = L@(q-base).ravel()
        q -= spsolve((L+J.T@J).tocsc(),J.T@r+bias).reshape(q.shape)
    # Read withheld measurements for the first time after convergence.
    test = np.searchsorted(ids,bundle['probe_ids'])
    uv = np.c_[bundle['probe_ids'],bundle['probe_uv']]
    check = abs(board_residual(q,test,uv,ctr,dim))
    output = dict(bundle,cam=q,center=ctr,dim=dim,probe_px=check)
    if 'initial' in output:
        output['initial'] = camera(key,output['initial'],x)
    return output


def moving(bundle,info,edges,matches):
    ids = bundle['ids']
    dim = np.array(info['dimensions_m'])
    base = np.c_[bundle['cam'],paint(bundle['center'],info)]
    edges_i,edge = board_training(ids,edges)
    rows = matches.copy()
    rows[:,1:4] = paint_marks(rows[:,1:4],info)
    held = rows[:,9].astype(int)%4==1
    train = rows[~held]
    ix = np.searchsorted(ids,train[:,0])
    xy = train[:,4:6]
    # Kickplate edge locations have sub-pixel precision. Texture patches
    # include lower contrast and grazing views, so use a wider noise scale.
    weight = np.sqrt(np.clip((train[:,6]-.77)/.22,.16,1.))
    q = base.copy()
    def texture(p):
        return project(train[:,1:4],p[:,:5],p[:,5:])-xy
    def contour(p):
        a = angles(edge[:,1:3],p[:,:5])
        return (a[:,1]-edge_tilt(a[:,0],p[:,5:].T,dim))*np.exp(p[:,3])
    L = penalty(ids,[.040,.035,.006,.047,.007,.62,.62,.23],
                    [.0016,.0012,.0002,.0014,.00012,.022,.022,.006],
                    [.00031,.00025,.00008,.00032,.00006,.004,.004,.002])
    for sigma in (9.,5.,3.,2.,1.5,1.25,1.25):
        terms = [sparse_term(texture,[ix],q,weight,max(4.,sigma),8)]
        if len(edges_i):
            terms.append(sparse_term(contour,[edges_i],q,1.,sigma,8))
        A,rhs = L,L@(q-base).ravel()
        for J,r,_ in terms:
            A = A+J.T@J
            rhs += J.T@r
        q -= spsolve(A.tocsc(),rhs).reshape(q.shape)
    test = np.searchsorted(ids,rows[held,0])
    check = np.linalg.norm(project(rows[held,1:4],q[test,:5],q[test,5:])-rows[held,4:6],axis=1)
    if not np.array_equal(rows[held,0],bundle['probe_ids']) or not np.allclose(rows[held,4:6],bundle['probe_uv']):
        raise ValueError('Floor probes changed')
    output = dict(bundle,cam=q[:,:5],center=q[:,5:],dim=dim,probe_px=check)
    return output,rows


def update_atlas(file,key,info,venue=False):
    coeff = np.array(info['static_adjustment']['coefficients'][key])
    with np.load(file,allow_pickle=False) as data:
        updated = dict(data)
    if venue:
        a = updated['features']
        rays,g = gauge(key,a[:,1:3].astype('d'),coeff)
        a[:,1:3] = rays
        a[:,6] -= np.log(g)
    else:
        a = updated['poses']
        a[:,1:6] = camera(key,a[:,1:6],coeff)
        for field in ('observations','tentative'):
            a = updated[field]
            a[:,3:5] = gauge(key,a[:,3:5].astype('d'),coeff)[0]
    np.savez_compressed(file,**updated)


def diagnose(view,profile,data,stats,info,rows=None):
    """Repeat the original holdout definitions at full resolution."""
    from .tripod import view_inputs,board_terms,flow_errors,reproj
    from .side import collect,reference
    from .aerial import transfer
    from ice.moving import proj
    key = view['id']
    ids,_,obs,weights = view_inputs(view)
    if not np.array_equal(ids,data['ids']):
        raise ValueError('Camera clock mismatch')
    q,c,dim = data['cam'],data['center'],data['dim']
    stats['focal_px'] = np.exp(np.percentile(q[:,3],[0,50,100])).tolist()
    if rows is not None:
        pose = np.c_[q,c]
        flow,(i,j),_ = transfer(ids,pose,obs,weights,dim)
        stats['flow_px'] = summarize(np.linalg.norm(flow(pose[i],pose[j]),axis=1))
        stats['ctr_m'] = np.percentile(c,[0,50,100],axis=0).tolist()
        i,edge = board_terms(ids,None,dim)
        use = edge[:,1]%140==16
        i = i[use]
        board = abs(board_residual(q,i,edge[use],c[i].T,dim))
        stats['board_px'] = summarize(board) if len(board) else None
        fit = rows[rows[:,9].astype(int)%4!=1]
        e = proj(fit[:,1:4],pose[np.searchsorted(ids,fit[:,0])])-fit[:,4:6]
        stats['floor_px'] = summarize(np.linalg.norm(e,axis=1))
        stats['heldout_floor_px'] = summarize(data['probe_px'])
        controls = []
        for f,item in view['floor_controls'].items():
            item['prior'][5:] = paint(item['prior'][5:],info).tolist()
            for name,uv in item['points'].items():
                point = info['landmarks_m'][name]
                controls.append(np.linalg.norm(proj(point,pose[np.searchsorted(ids,int(f))])-uv))
        stats['manual_px'] = summarize(controls)
    else:
        stats['flow_px'] = summarize(flow_errors(ids,q,obs))
        stats['board_px'] = summarize(data['probe_px'])
        if key=='right':
            j,pt,pix,labels = collect(profile,view,info)[-4:]
            err = reproj(q,j,pix,reference(pt,c))
            stats['control_px'] = summarize(err)
            stats['controls'] = [dict(frame=int(ids[u]),id=k,error_px=float(e))
                                 for u,k,e in zip(j,labels,err)]
        else:
            with np.load(f'work/atlas_{key}.npz') as atlas:
                raw = atlas['observations'].astype('d')
            raw = raw[np.isin(raw[:,0],ids)]
            j = np.searchsorted(ids,raw[:,0])
            ok = ((j//5)%5==2)&~np.isin(raw[:,0],stats['rejected_frames'])
            err = reproj(q,j[ok],raw[ok,1:3],raw[ok,3:5])
            stats['heldout_consistent_atlas_px'] = summarize(err)
    stats['static_adjustment'] = True


def update_shots(info):
    from pathlib import Path
    from . import load,save
    from .static_survey import FIXED
    profile = load('program.json')
    if profile['venue_id']!=info['venue_id'] or np.allclose(profile['dimensions'],info['dimensions_m']):
        raise ValueError('Expected a prior registration in the selected venue')
    edges = np.load('work/edge.npy')
    for k in ('main','low'):
        path = Path(f'work/atlas_{k}.npz')
        if path.exists():
            update_atlas(path,k,info)
    cams = []
    for view in profile['views']:
        if view['type']=='closeup':
            continue
        key = view['id']
        name = 'fixed' if key in FIXED else 'moving'
        prefix = 'work/'+name+'_'+str(view['range'][0])
        stats = load(prefix+'.json')
        with np.load(prefix+'.npz') as file:
            src = dict(file)
        if not np.allclose(src['dim'],profile['dimensions']):
            raise ValueError('Mixed source calibrations')
        rows = None
        if name=='fixed':
            data = fixed(src,key,info,edges)
        else:
            data,rows = moving(src,info,edges,np.load(prefix+'_matches.npy'))
            np.save(prefix+'_matches.npy',rows)
        diagnose(view,profile,data,stats,info,rows)
        np.savez(prefix+'.npz',**data)
        save(prefix+'.json',stats)
        cams.append((key,data))
    profile['dimensions'] = info['dimensions_m']
    save('program.json',profile)
    return cams


def register_series(folders,certificate):
    """Apply a static survey once to all inputs in their previous camera gauge."""
    from pathlib import Path
    from contextlib import chdir
    from . import load,save,sha,venue_dir
    from .pipeline import run_stage
    from .static_survey import adjusted,FIXED
    from collections import defaultdict
    import json
    paths = [Path(p).resolve() for p in folders]
    home = venue_dir(load(paths[0]/'ice-project.json')['venue_id'])
    old = load(home/'venue.json')
    with np.load(certificate,allow_pickle=False) as data:
        if (str(data['venue_sha256'])!=sha(home/'venue.json')
                or sorted(data['clips'])!=sorted(sha(p/'input.mp4') for p in paths)):
            raise ValueError('Mismatched or already updated venue')
        rims = {k:data['rim_'+k] for k in FIXED}
        matches = {k:data['match_'+k] for k in FIXED[1:]}
        grids = list(old['orthomosaics'])
        charts = {k:data['chart_'+k] for k in grids}
        patches = {k:data['local_'+k] for k in grids}
        info = adjusted(old,rims,json.loads(str(data['reference'])),data['ties'],matches,
                        surface_controls(data))
        print_transform(old,info,data['ties'],charts,patches)
    info['static_adjustment']['measurements_sha256'] = sha(certificate)
    cams = defaultdict(list)
    for folder in paths:
        with chdir(folder):
            for key,d in update_shots(info):
                cams[key].append(d)
            print('Re-registered',folder.name,flush=True)
    for key,items in cams.items():
        summary = info['cameras'][key]
        a = np.vstack([d['cam'] for d in items])
        c = np.vstack([np.broadcast_to(d['center'],(len(d['ids']),3)) for d in items])
        f = np.exp(a[:,3])
        summary.update(samples=len(a),center_m=np.median(c,axis=0).tolist(),
                       focal_px=np.percentile(f,[0,50,100]).tolist(),
                       roll_deg=np.degrees(np.percentile(a[:,2],[0,50,100])).tolist(),
                       angles_deg=np.degrees(np.percentile(a[:,:2],[0,50,100],axis=0)).tolist(),
                       k=np.percentile(a[:,4],[0,50,100]).tolist())
        if key not in FIXED:
            summary['center_extents_m'] = np.percentile(c,[0,100],axis=0).tolist()
        if 'atlas' in summary:
            summary['lens_samples'] = [[float(np.median(f[i])),float(np.median(a[i,4]))]
                                       for i in np.array_split(np.argsort(f),18)]
            update_atlas(home/summary['atlas'],key,info,venue=True)
        for row in summary.get('references',[]):
            if key in FIXED:
                p = np.r_[np.deg2rad(row['angles_deg']),np.log(row['focal_px']),row['k']]
                q = camera(key,p[None],np.array(info['static_adjustment']['coefficients'][key]))[0]
                row.update(angles_deg=np.degrees(q[:3]).tolist(),focal_px=float(np.exp(q[3])),
                           center_m=summary['center_m'])
            else:
                row['center_m'] = paint(row['center_m'],info).tolist()
    save(home/'venue.json',info)
    for p in paths:
        run_stage(p,'camera',force=True)
    return info


def freeze_probes(folders, home):
    """Preserve the prior cameras and original test pixels for a paired replay."""
    from . import load, sha
    from .probes import capture, score
    records, holdouts = {}, {}
    for p in folders:
        clip = load(p/'work/camera_test.json')['sha256']
        if clip in holdouts:
            raise ValueError('Repeated camera holdout')
        sample = capture(p)
        holdouts[clip] = score(sample)[0]
        records.update({clip+'_'+k: v for k, v in sample.items()})
    path = home/'registration_holdout.npz'
    np.savez_compressed(path, **records)
    return dict(holdouts=holdouts, registration_holdout_sha256=sha(path))


def survey_inputs(before, folders):
    """Freeze the static controls, cameras, held-out pixels and error tables."""
    from . import load, sha
    from .static_survey import FIXED
    old = load(before)
    geometry = {k:old[k] for k in ('dimensions_m','wall_top_m','kickplate_m')}
    geometry['cameras'] = {k:{'center_m':old['cameras'][k]['center_m']} for k in FIXED}
    geometry['landmarks_m'] = {k:p for k,p in old['landmarks_m'].items() if k.startswith('board_')}
    return dict(venue_sha256=sha(before), geometry=geometry, **freeze_probes(folders, before.parent))


def audit(folders, home):
    """Replay the static solve from its frozen controls, without altering any shot."""
    from . import load, sha
    from .static_survey import adjusted, FIXED, height_errors
    import json
    v = load(home/'venue.json')
    record = v['static_adjustment']
    original = load(home/'static_inputs.json')
    cert = home/'static_adjustment.npz'
    clips = sorted(sha(p/'input.mp4') for p in folders)
    if sha(cert) != record['measurements_sha256'] or sorted(original['holdouts']) != clips:
        raise ValueError('Static survey or source inventory changed')
    with np.load(cert, allow_pickle=False) as data:
        ref = json.loads(str(data['reference']))
        if (str(data['venue_sha256']) != original['venue_sha256']
                or sorted(data['clips']) != clips or ref != record['reference']):
            raise ValueError('Wrong starting geometry')
        pairs = {k:data['match_'+k] for k in FIXED[1:]}
        result = adjusted(original['geometry'], {k:data['rim_'+k] for k in FIXED}, ref,
                          data['ties'], pairs, surface_controls(data))
    def same(left, right):
        if not np.allclose(left, right, rtol=1.e-7, atol=1.e-7):
            raise ValueError('Static solution disagrees with published venue')
    for field in ('dimensions_m','wall_top_m','kickplate_m','print_z_m'):
        same(result[field], v[field])
    for key in FIXED:
        same(result['cameras'][key]['center_m'], v['cameras'][key]['center_m'])
        same(result['static_adjustment']['coefficients'][key], record['coefficients'][key])
    for key,row in result['static_adjustment'].get('heldout_panels',{}).items():
        for name,value in row.items():
            same(value,record['heldout_panels'][key][name])
        print(key,row['test'],'panel controls, transverse/vertical median and P90 mm',
              *[np.round(np.asarray(row[k])*1000.,2).tolist() for k in ('median_m','p90_m')])
    checks = height_errors(original['geometry'], v, pairs)
    for key, table in result['static_adjustment']['heldout_static_pairs'].items():
        if table['median_after_m'] > table['median_before_m']:
            raise ValueError('Static ray agreement deteriorated for '+key)
        for name, value in table.items():
            same(value, record['heldout_static_pairs'][key][name])
        stats = checks[key]
        same(stats['n'], table['n'])
        for when in ('before', 'after'):
            same(stats[when]['median_m'], table['median_'+when+'_m'])
        print('main -', key, stats['n'], 'static ties, signed/absolute median/P90 mm',
              *[[round(stats[when][k]*1000, 3) for k in ('signed_m','median_m','p90_m')]
                for when in ('before', 'after')])
    from .probes import capture, compare, observed_report
    archive = home/'registration_holdout.npz'
    if sha(archive) != original['registration_holdout_sha256']:
        raise ValueError('Original registration probes changed')
    for p in folders:
        clip = sha(p/'input.mp4')
        current = load(p/'work/camera_test.json')
        if current['sha256'] != clip:
            raise ValueError('Static holdouts belong to a different clip')
        sample = capture(p, current)
        with np.load(archive, allow_pickle=False) as frozen:
            previous = {key: frozen[clip+'_'+key] for key in sample}
        same(previous['dim'], original['geometry']['dimensions_m'])
        same(sample['dim'], v['dimensions_m'])
        old_scores, new_scores = compare(previous, sample)
        if (old_scores != original['holdouts'][clip] or observed_report(p, current) != current
                or any(current[key] != value for key, value in new_scores.items())):
            raise ValueError('Stale measured camera holdout in '+p.name)
        for k, before in old_scores.items():
            after = current[k]
            if not before and not after:
                continue
            if (not before or not after or before['n'] != after['n']
                    or any(not 0 <= after[q] <= before[q]+1.e-7 for q in ('median','p90'))):
                raise ValueError('Changed or degraded '+k+' in '+p.name)
            print(p.name, k, after['n'], 'median/P90 px',
                  [round(before[q], 4) for q in ('median','p90')], '->',
                  [round(after[q], 4) for q in ('median','p90')])
    if 'rim_holdout_sha256' in original:
        from .static_survey import rim_check
        if sha(home/'rim_holdout.npz') != original['rim_holdout_sha256']:
            raise ValueError('Changed independent rim pixel pairs')
        for key, row in rim_check(folders, home, v).items():
            print(key, row['columns'], 'rim column pairs,',row['bins'],'azimuth bins, height (m)',
                  [round(x,5) for x in row['median_m']])
            if 'colour_edge' in row:
                edge = row['colour_edge']
                print(key,edge['columns'],'colour-gradient pairs, height (m)',
                      [round(x,5) for x in edge['median_m']])
    print('PASS static survey',len(folders),'clips',v['dimensions_m'],'rim',v['wall_top_m'])
    return result


if __name__ == '__main__':
    import argparse
    from . import series, load, save, venue_dir, sha
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--event', required=True)
    cli.add_argument('--segment', required=True)
    cli.add_argument('--apply', action='store_true', help='re-register an original, pre-adjustment series once')
    args = cli.parse_args()
    paths = sorted(p.parent for p in series(args.event,args.segment).glob('*/ice-project.json'))
    venues = {load(p/'ice-project.json')['venue_id'] for p in paths}
    if len(venues) != 1:
        raise ValueError('Select a single registered venue')
    root = venue_dir(venues.pop())
    if args.apply:
        if 'static_adjustment' in load(root/'venue.json'):
            raise ValueError('Venue already adjusted')
        source = survey_inputs(root/'venue.json', paths)
        from .static_survey import rim_holdout
        controls = rim_holdout(paths, source['geometry'])
        register_series(paths,root/'static_adjustment.npz')
        np.savez_compressed(root/'rim_holdout.npz', venue_sha256=sha(root/'venue.json'), **controls)
        source['rim_holdout_sha256'] = sha(root/'rim_holdout.npz')
        save(root/'static_inputs.json',source)
    audit(paths,root)
