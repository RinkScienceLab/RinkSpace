"""Estimate local on-ice turns from *image* detections, before roll comparison.

Run on any exported program results directory:
    python examples/blade_arcs.py --results <program>/results --out my_arcs
No cached 3D solver or model dependencies. NumPy only. See docs/METHODS.md.
"""
from pathlib import Path
import argparse, csv, json
import numpy as np

HALF_SECONDS = (.16, .24, .32)
CC = np.array([960.,540.])
MISSING = np.nan
def magnitude(x):return np.sqrt(np.sum(x*x,axis=-1))
def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
def unit(x):return x/np.maximum(magnitude(x)[...,None],1e-8)
def plus(v):return np.stack((-v[...,1],v[...,0]),axis=-1)
def mul(A,v):return np.einsum('...ij,...j->...i',A,v)
def undist(x,k):
    d=x-CC
    return d/(1.+k[...,None]*(d*d).sum(-1,keepdims=True)*1e-6)
def project(x,z,C,R,F,k):
    xyz=np.concatenate([x,np.broadcast_to(z,x.shape[:-1])[...,None]],axis=-1)
    v=mul(R,xyz-C)
    d=v[...,:2]*F[...,None]/np.maximum(v[...,2:3],.05)
    return CC+2*d/(1+np.sqrt(np.maximum(.01,1.-4.e-6*k[...,None]*(d*d).sum(axis=-1,keepdims=True))))
def plane(x,z,C,R,F,k):
    u=undist(x,k)/F[...,None]
    ray=mul(np.swapaxes(R,-1,-2),np.concatenate([u,np.ones_like(u[...,:1])],axis=-1))
    return C[...,:2]+ray[...,:2]*((z-C[...,2])/np.minimum(ray[...,2],-1.e-7))[...,None]

def raw_assign(a,g):
    """Use the nominated 2D foot tracks for identity only. No 3D position,
    fitted forward direction, roll or kinematics enter the regression.
    The reference foot association has itself been refined using the fit.
    """
    assert np.array_equal(a['view_to_source'],g['ids'])
    target=a['blade_observation'].mean(-2)
    raw=g['uv'].astype(float)
    span=np.maximum(g['extent'].astype(float),1.)
    middle=raw.mean(-2)
    D=magnitude(target[:,:,None,:]-middle[:,None,:,:])/span[:,None,None]
    index=np.arange(len(D))[:,None]
    side=np.arange(2)[None,:]
    swap=D[:,0,1]+D[:,1,0]<D[:,0,0]+D[:,1,1]
    proposal=side^swap[:,None]
    uv=raw[index,proposal]
    q=g['confidence'][index,proposal].astype(float)
    own=D[index,side,proposal]
    gap=D[index,1-side,proposal]-own
    spread=magnitude(middle[:,0]-middle[:,1])/span
    ok=(q>=.25)&(own<.12)&(gap>.08)&(spread[:,None]>.10)&a['camera_ok'][:,None]
    ok&=np.isfinite(uv).all(axis=(-1,-2))&(uv[...,0].min(-1)>=0)&(uv[...,0].max(-1)<1920)
    ok&=(uv[...,1].min(-1)>=0)&(uv[...,1].max(-1)<1080)
    return dict(uv=uv,q=q,ok=ok,proposal=proposal,extent=span)

def gather(a,obs,h):
    """Consecutive exposures with one camera, one foot and unbroken contact.
    No endpoint extrapolation across a cut or a missing exposure.
    """
    u=a['view_to_capture']
    eligible=(a['primary_source'][u]==a['view_to_source'])&a['camera_ok']&a['capture_ok'][u]
    eligible&=(a['camera_count'][u]==1)&np.isin(a['phase'][u],[1,5])&((a['view_flags']&2)==0)
    ok=eligible[:,None]&a['contact'][u]
    v,s=np.where(ok)
    valid=(v>=h)&(v<len(u)-h)
    v,s=v[valid],s[valid]
    r=np.arange(-h,h+1)
    j=v[:,None]+r
    ii=s[:,None]
    valid=(ok[j,ii]&(a['shot'][v,None]==a['shot'][j])&(u[j]==u[v,None]+r)).all(-1)
    mask=obs['ok'][j,ii]
    valid&=(mask.sum(1)>=np.ceil(.60*len(r)))&(mask[:,:h].sum(1)>=2)&(mask[:,h+1:].sum(1)>=2)
    valid&=mask[:,:3].any(1)&mask[:,-3:].any(1)
    j,s,v=j[valid],s[valid],v[valid]
    ii=s[:,None]
    t=a['time'][u[j]]-a['time'][u[v,None]]
    return dict(j=j,v=v,s=s,h=h,t=t,uv=obs['uv'][j,ii],q=obs['q'][j,ii],
         mask=mask[valid],extent=obs['extent'][j],C=a['camera_centre'][j],R=a['camera_R'][j],
         F=a['camera_focal'][j],k=a['camera_distortion'][j])

def fit(b,z,drop=None,iterations=7):
    """Vectorized robust local trajectory fit. Each row of b has its own
    camera at each time. Reweight exact collinearity equations by inverse
    depth for pixel residuals. Independent x/y residuals get a common weight.
    """
    T=b['t'][:,-1]
    tau=b['t']/T[:,None]
    basis=np.stack([np.ones_like(tau),tau,tau*tau],-1)
    C,R,F,k=(b[name]for name in ('C','R','F','k'))
    valid=b['mask'].copy()
    if drop is not None:valid[:,drop]=False
    z=np.broadcast_to(z,tau.shape)
    obs=np.where(valid[...,None],b['uv'].mean(2),CC)
    m=undist(obs,k)
    A=R[...,:2,:]*F[...,None,None]-m[...,None]*R[...,2:3,:]
    rhs=mul(A,C)-A[...,2]*z[...,None]
    shape=tau.shape
    design=(A[..., :,None,:2]*basis[...,None,:,None]).reshape(*shape,2,6)
    depths=np.maximum(.1,(z-C[...,2])/np.minimum(-1.e-6,
        R[...,2,2]+(R[...,:2,2]*m).sum(-1)/F))
    scale=2.+.012*b['extent']
    q=np.where(valid,b['q']**2,0.)
    robust=np.ones_like(q)
    def calc(sol):
        vec=sol.reshape(-1,3,2)
        points=basis@vec
        v=vec[:,1]/T[:,None]
        a=2.*vec[:,2]/T[:,None]**2
        return points,v,a
    for it in range(iterations):
        w=q*robust/(depths*scale)**2
        M=(design*w[...,None,None]).reshape(len(tau),-1,6).transpose(0,2,1)
        H=M@design.reshape(len(tau),-1,6)
        r=M@rhs.reshape(len(tau),-1,1)
        sol=np.linalg.solve(H+np.eye(6)*1.e-10,r)[...,0]
        x,v,acc=calc(sol)
        depths=np.maximum(.10,(R[...,2,:2]*(x-C[...,:2])).sum(-1)+R[...,2,2]*(z-C[...,2]))
        res=magnitude(project(x,z,C,R,F,k)-obs)
        robust=1./np.sqrt(1.+(res/scale)**2)
    return x,v,acc,res,depths

def kinematic(b,x,v,acc,z):
    """The direction sign uses tail-to-pick order in the image. The
    curvature itself uses only image midpoints and camera calibration.
    """
    C,R,F,k=(b[name] for name in ('C','R','F','k'))
    h=b['h']
    speed=magnitude(v)
    across=np.sum(acc*plus(unit(v)),axis=1)
    kappa=across/np.maximum(speed,.001)**2
    bend=.5*across*b['t'][:,-1]**2
    # Compare projected direction of motion with the observed blade direction.
    w=v[:,None]+acc[:,None]*b['t'][...,None]
    delta=unit(w)*.12
    forward=project(x+delta,z,C,R,F,k)-project(x-delta,z,C,R,F,k)
    steel=np.where(b['mask'][...,None],b['uv'][:,:,1]-b['uv'][:,:,0],0.)
    cosine=(unit(forward)*unit(steel)).sum(-1)
    weight=np.where(b['mask'],b['q']**2,0.)*np.minimum(1.,magnitude(steel)/24.)*np.minimum(1.,magnitude(forward)/24.)
    sign=(cosine*weight).sum(-1)/np.maximum(weight.sum(-1),1.e-9)
    # Distortion-free pixel separation to the chord in the *central* camera.
    # All 3 world positions are projected through that same camera.
    points=x[:,[0,h,-1]]
    q=mul(R[:,h:h+1],np.concatenate((points,np.broadcast_to(z,x.shape[:-1])[:,[0,h,-1],None]),axis=-1)-C[:,h:h+1])
    px=F[:,h,None,None]*q[...,:2]/np.maximum(q[...,2:3],.05)
    gap=np.abs(cross(unit(px[:,2]-px[:,0]),px[:,2]-px[:,1]))
    return dict(speed=speed,bend=bend,kappa=kappa,orientation=sign,signal=gap,slowest=magnitude(w).min(1))

def solve(b,height,full):
    z=height
    x,v,acc,res,depths=fit(b,z)
    metrics=kinematic(b,x,v,acc,z)
    q=b['mask']
    h=b['h']
    C,R,F,k=(b[name] for name in ('C','R','F','k'))
    reference=magnitude(b['uv'][:,:,1]-b['uv'][:,:,0])
    span=np.nanmedian(np.where(q,reference,np.nan),axis=-1)
    median=np.nanmedian(np.where(q,res,np.nan),axis=-1)
    steady=(np.min(depths,axis=-1)>.50)&(metrics['speed']>=1.)&(metrics['slowest']>=.6)
    steady&=(np.abs(metrics['orientation'])>=.65)&(span>=12.)
    steady&=(median<=(2.+.05*b['extent'][:,h]))&(np.abs(metrics['bend'])>=.02)
    steady&=(metrics['signal']>=np.maximum(2.,median))
    direction=np.sign(metrics['orientation']).astype(int)
    # Left of travel for a forward left blade is outside. Going backwards
    # reverses that mapping, as does changing to the other foot.
    towards=np.sign(metrics['bend']).astype(int)*direction*(1-2*b['s'])
    stats=dict(**metrics,steady=steady,points=x,velocity=v,acc=acc,span=span,median=median,
               direction=direction,towards=towards)
    if not full:return stats
    def comparison(other_z,drop):
        p,w,d,e,_=fit(b,other_z,drop=drop)
        test=kinematic({**b,'mask':q&(np.arange(q.shape[1])!=(-1 if drop is None else drop))},p,w,d,other_z)
        return test,project(p[:,h],np.broadcast_to(other_z,q.shape)[:,h],C[:,h],R[:,h],F[:,h],k[:,h])
    # Complete leave-one-exposure-out diagnostic, including the centre.
    bends=[];orientations=[]
    for i in range(q.shape[1]):
        alt,pix=comparison(z,i)
        bends.append(alt['bend'])
        orientations.append(alt['orientation'])
        if i==h:
            held_error=magnitude(pix-b['uv'][:,h].mean(1))
            stats.update(holdout=np.where(q[:,h],held_error,np.nan),held_projection=pix)
    bx=np.stack(bends,1)
    oy=np.stack(orientations,1)
    ok=np.all((bx*metrics['bend'][:,None]>0)&(oy*direction[:,None]>0),axis=1)
    tau2=(b['t']/b['t'][:,-1:])**2
    centre_lift,_=comparison(z+.012*(1-tau2),None)
    ends_lift,_=comparison(z+.012*tau2,None)
    heights_ok=np.ones(len(v),bool)
    for variant in [centre_lift,ends_lift]:
        heights_ok&=(variant['bend']*metrics['bend']>0)&(variant['orientation']*direction>0)
    # A *systematic* detection error can curve a straight path. Move both
    # endpoints by the same amount along the image normal to the chord,
    # with opposite displacements at window centre and ends, then refit.
    # The two arms probe each of two distinct perturbation magnitudes.
    tangent=unit(v)[:,None]*.12
    normal=plus(unit(project(x+tangent,z,C,R,F,k)-project(x-tangent,z,C,R,F,k)))
    hump=(2.*tau2-1.)[...,None,None]*normal[:,:,None,:]
    for amplitude in (3,6):
        stable=np.ones(len(v),bool)
        for direction_name,delta_sign in [('minus',-1.),('plus',1.)]:
            shifted={**b,'uv':b['uv']+amplitude*delta_sign*hump}
            alt,w,d,_,_=fit(shifted,z)
            result=kinematic(shifted,alt,w,d,z)
            stable&=(result['bend']*metrics['bend']>0)&(result['orientation']*direction>0)
            stats['pixel_'+str(amplitude)+'_'+direction_name]=result['bend']
        stats['pixel_'+str(amplitude)+'_ok']=stable
    stats.update(omission_ok=ok,min_bend=bx.min(1),max_bend=bx.max(1),
                 heights_ok=heights_ok,centre_high=centre_lift['bend'],ends_high=ends_lift['bend'])
    return stats

def variants(a,obs,scale):
    rate=1./np.median(np.diff(a['time']))
    steps=np.maximum(3,np.rint(rate*np.array(HALF_SECONDS)).astype(int))
    height=.0055*scale
    groups=[]
    for i,h in enumerate(steps):
        b=gather(a,obs,int(h))
        p=solve(b,height,i==1)if len(b['v']) else None
        groups.append((b,p))
    b,m=groups[1]
    if m is None:return groups
    shape=(len(a['time']),2)
    match=[]
    for other,y in [groups[0],groups[2]]:
        mapping=np.full(shape,-1,int)
        mapping[a['view_to_capture'][other['v']],other['s']]=np.arange(len(other['v']))
        idx=mapping[a['view_to_capture'][b['v']],b['s']]
        same=idx>=0
        if y is not None:
            same&=np.sign(y['bend'][idx])==np.sign(m['bend'])
            same&=(y['direction'][idx]==m['direction'])&(np.abs(y['orientation'][idx])>=.65)
        match.append(idx)
        if 'window_ok' not in m:m['window_ok']=same
        else:m['window_ok']&=same
    m['short'],m['long']=match
    m['screened']=m['steady']&m['window_ok']&m['heights_ok']&m['omission_ok']
    return groups

def package_inputs(folder=Path('results'),cache=Path('work/blade.npz')):
    """Freeze only the pre-fit endpoint detections and optional held-out marks."""
    summary=json.loads((folder/'summary.json').read_text('utf8'))
    origin=summary['source']['sha256']
    with np.load(cache,allow_pickle=False) as z:
        data={k:z[k] for k in ('ids','uv','confidence','extent')}
    test=[]
    labels=Path('annotations/blades.json')
    profile=Path('program.json')
    if labels.is_file() and profile.is_file() and json.loads(profile.read_text('utf8'))['sha256']==origin:
        for row in json.loads(labels.read_text('utf8')).values():
            if row['subset']=='test' and row['weight']>0:
                test.append([row['frame'],row['proposal'],*row['heel'],*row['pick']])
    np.savez_compressed(folder/'blade_proposals.npz',source_sha256=origin,
                        test=np.asarray(test,dtype=float).reshape(-1,6),**data)

def percentiles(values):
    x=np.asarray(values,dtype=float)
    x=x[np.isfinite(x)]
    if len(x)==0:return dict(n=0,median=None,p90=None)
    return dict(n=int(len(x)),median=float(np.median(x)),p90=float(np.percentile(x,90)))

def contacts(a,g,obs,groups,height):
    b,m=groups[1]
    h=b['h']
    n=len(b['v'])
    table=np.full(a['contact'].shape,-1,dtype=int)
    table[a['view_to_capture'][b['v']],b['s']]=np.arange(n)
    test={(int(f),int(p)):np.array([[x,y],[u,v]])for f,p,x,y,u,v in g['test']}
    rows=[]
    extra_names=('used_points','window_begin_f','window_end_f','centre_x_m','centre_y_m',
        'vx_mps','vy_mps','ax_mps2','ay_mps2','curve_scale_mps','signed_curvature_per_m',
        'radius_m','bend_left_m','travel_cosine','travel','bend_side','midpoint_median_error_px',
        'apparent_bend_px','span_median_px','short_bend_m','long_bend_m','short_travel_cosine',
        'long_travel_cosine','omission_min_bend_m','omission_max_bend_m','high_mid_bend_m','high_ends_bend_m',
        'minus3_bend_m','plus3_bend_m','minus6_bend_m','plus6_bend_m','central_test_x_px','central_test_y_px',
        'central_test_error_px','manual_test_error_px','manual_joint_error_px','steady','window_ok','omission_ok',
        'heights_ok','pixel3_ok','pixel6_ok')
    def attr(i,key):
        j=0 if i==0 else 2
        name='short' if i==0 else 'long'
        return groups[j][1][key][m[name][ix]] if m[name][ix]>=0 else None
    side_names=['','outside','inside','near_flat','toe','unclear','lifted','heel']
    for u,s in zip(*np.where(a['contact']&(a['camera_count']>0)[:,None]&a['capture_ok'][:,None])):
        f=int(a['primary_source'][u])
        v=int(a['source_to_view'][f])
        assert a['view_to_capture'][v]==u and a['view_to_source'][v]==f
        ix=table[u,s]
        er=int(a['edge'][u,s])
        empty=dict.fromkeys(extra_names)
        row=dict(u=u,motion_s=a['time'][u],j=v,frame=f,pts_s=a['pts'][f],side='LR'[s],
              camera=a['camera_name'][v],support=a['support'][u],phase=a['phase'][u],
              edge=side_names[er],roll_deg=a['roll'][u,s],pitch_deg=a['pitch'][u,s],
              row_sensitivity_m=a['row_sensitivity'][v],raw_index=obs['proposal'][v,s],
              raw_score=obs['q'][v,s],centre_accepted=obs['ok'][v,s],fit=ix>=0,screened=False,
              comparison='unavailable',**empty)
        rows.append(row)
        if ix<0:continue
        i=ix
        assert v==b['v'][i] and s==b['s'][i]
        label={1:'outside',-1:'inside',0:'unclear'}[m['towards'][i]]
        screened=m['screened'][i]
        outcome='sensitive' if not screened else ('unclassified' if er not in (1,2)else
             ('agree'if side_names[er]==label else 'disagree'))
        curvature=m['kappa'][i]
        row.update(used_points=b['mask'][i].sum(),window_begin_f=a['view_to_source'][b['j'][i,0]],
            window_end_f=a['view_to_source'][b['j'][i,-1]],
            centre_x_m=m['points'][i,h,0],centre_y_m=m['points'][i,h,1],
            vx_mps=m['velocity'][i,0],vy_mps=m['velocity'][i,1],
            ax_mps2=m['acc'][i,0],ay_mps2=m['acc'][i,1],
            curve_scale_mps=m['speed'][i],signed_curvature_per_m=curvature if m['speed'][i]>=1. else None,
            radius_m=1./abs(curvature) if screened and abs(curvature)>1.e-6 else None,
            bend_left_m=m['bend'][i],travel_cosine=m['orientation'][i],
            travel={1:'forward',-1:'backward',0:'unclear'}[m['direction'][i]],
            bend_side=label,midpoint_median_error_px=m['median'][i],apparent_bend_px=m['signal'][i],
            span_median_px=m['span'][i],short_bend_m=attr(0,'bend'),long_bend_m=attr(2,'bend'),
            short_travel_cosine=attr(0,'orientation'),long_travel_cosine=attr(2,'orientation'),
            omission_min_bend_m=m['min_bend'][i],omission_max_bend_m=m['max_bend'][i],
            high_mid_bend_m=m['centre_high'][i],high_ends_bend_m=m['ends_high'][i],
            minus3_bend_m=m['pixel_3_minus'][i],plus3_bend_m=m['pixel_3_plus'][i],
            minus6_bend_m=m['pixel_6_minus'][i],plus6_bend_m=m['pixel_6_plus'][i],
            central_test_x_px=m['held_projection'][i,0],central_test_y_px=m['held_projection'][i,1],
            central_test_error_px=m['holdout'][i],steady=m['steady'][i],screened=screened,
            window_ok=m['window_ok'][i],omission_ok=m['omission_ok'][i],
            heights_ok=m['heights_ok'][i],pixel3_ok=m['pixel_3_ok'][i],pixel6_ok=m['pixel_6_ok'][i],comparison=outcome)
        key=(f,int(row['raw_index']))
        if key in test and row['centre_accepted']:
            mark=test[key].mean(0)
            row['manual_test_error_px']=magnitude(mark-m['held_projection'][i])
            row['manual_joint_error_px']=magnitude(mark-a['blade_uv'][v,s].mean(0))
    return rows

def summary(a,g,groups,rows,height):
    b,m=groups[1]
    def values(key):return percentiles([row[key]for row in rows])
    def count(values):
        return {label:sum(row['comparison']==label for row in values)
            for label in ('agree','disagree','unclassified','sensitive','unavailable')}
    def split(key):
        return {str(k):count([row for row in rows if row[key]==k]) for k in sorted(set(r[key]for r in rows))}
    raw=[]
    for f,p,x,y,u,v in g['test']:
        j=a['source_to_view'][int(f)]
        assert a['view_to_source'][j]==f
        raw.append(magnitude(g['uv'][j,int(p)].mean(0)-np.array([x+u,y+v])*.5))
    def condition(r):return r['comparison']in ('agree','disagree')
    return dict(source_sha256=str(g['source_sha256']),units='m, s, 1920x1080 analysis pixels',
        half_widths_samples=[x[0]['h']for x in groups],height_m=float(height),contacts=len(rows),
        classified=sum(r['edge']in('inside','outside')for r in rows),
        fits=[len(x[0]['v'])for x in groups],
        screened=int(sum(bool(r['screened'])for r in rows)),compared=sum(map(condition,rows)),
        counts=count(rows),by_camera=split('camera'),by_side=split('side'),by_support=split('support'),
        pixel3=count([r for r in rows if r['pixel3_ok']]),pixel6=count([r for r in rows if r['pixel6_ok']]),
        holdout_detector_px=values('central_test_error_px'),heldout_marks_raw_px=percentiles(raw),
        heldout_marks_omitted_px=values('manual_test_error_px'),heldout_marks_full_px=values('manual_joint_error_px'),
        disagreements=[[int(r['frame']),r['side']] for r in rows if r['comparison']=='disagree'],
        test='Quadratic plane motion of raw endpoint midpoints. Edge and full-fit motion are not regression inputs. Direction uses raw tail-to-pick order. Lateral bending does not measure force or prove which edge touches the ice.',
        limitations='Overlapping windows share data. Calibration, exposure, body scale, assignment of raw proposals to feet, contact windows and exclusions depend on the production pipeline. The three- and six-pixel tests are additional, outside the main screen. Mark checks are from a readable subset only.')

def calculate(folder=Path('results')):
    summary_file=json.loads((folder/'summary.json').read_text('utf8'))
    with np.load(folder/'pose.npz',allow_pickle=False)as z, np.load(folder/'blade_proposals.npz',allow_pickle=False)as d:
        a={k:z[k] for k in ['time','pts','camera_name','view_to_source','source_to_view','view_to_capture','camera_R',
          'camera_centre','camera_focal','camera_distortion','blade_observation','primary_source','camera_ok','capture_ok',
          'contact','phase','camera_count','view_flags','shot','support','edge','pitch','roll','row_sensitivity','blade_uv','blade']}
        g=dict(d)
    assert summary_file['source']['sha256']==str(g['source_sha256'])
    obs=raw_assign(a,g)
    eb=summary_file.get('entity_binding') or summary_file.get('body_model') or {}
    scale=float(summary_file.get('gear_scale') or eb.get('gear_scale') or summary_file['body_scale'])
    groups=variants(a,obs,scale)
    height=.0055*scale
    rows=contacts(a,g,obs,groups,height)
    stats=summary(a,g,groups,rows,height)
    return a,g,obs,groups,rows,stats

def leave_tables(out,rows,stats):
    out.mkdir(parents=True,exist_ok=True)
    def val(x):
        if isinstance(x,(bool,np.bool_)):return int(x)
        if isinstance(x,(float,np.floating)):
            return format(x,'.10g') if np.isfinite(x) else ''
        return x
    with (out/'blade_arcs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k:val(v)for k,v in r.items()} for r in rows)
        else:f.write('u,motion_s,j,frame,pts_s,side,fit,screened,comparison\n')
    (out/'validation').mkdir(exist_ok=True)
    (out/'validation/arcs.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
    print('Blade windows',stats['fits'],'comparisons',stats['counts'])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--results',type=Path,default=Path('results'))
    cli.add_argument('--out',type=Path,default=Path('trace_export'))
    c=cli.parse_args()
    leave_tables(c.out,*calculate(c.results)[-2:])
