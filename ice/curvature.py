"""A scale cross-check using 2-D body and blade detectors only.

No optimized 3-D poses, fitted ankle heights, or gravity penalty are read.
A row of a low camera can span a large stretch of the rink. Report scatter
and sensitivity, do not estimate a correction to the supplied dimensions.
"""
from pathlib import Path
import numpy as np
from .util import write_json,probe
from .cameras import read
from .timeline import load,samples
from .clocking import Clock
from .events import read_motion
from .skeleton import mass_weights,dot,norm
from .ptz import plane,ray
from .measure import read_tta,fuse
from .export import descriptors

def positions(C,j,keypoint,near):
    """Back-project the image centroid to the vertical plane at the proxy depth."""
    if hasattr(C,'ray'):
        res=C.ray(keypoint,j=j,unit=False)
        centre,r=res.origin_m,res.direction
    else:
        centre=C.center[j]
        r=ray(keypoint,C.cam[j])
    depth=dot((near-centre)[:,:2],r[:,:2])/dot(r[:,:2],r[:,:2])
    return centre+depth[:,None]*r

def solve_quadratic(t,z):
    X=np.column_stack([np.ones(len(t)),t,-.5*t*t])
    par=np.linalg.lstsq(X,z,rcond=None)[0]
    return par,np.sqrt(np.mean(np.square(X@par-z)))

def inspect(C,K,id0,id1,blades,points,weights,window=1,trim=0,drift=0.):
    ends=[]
    if id0-window+1<0 or id1+window>len(C.ids):return {}
    for k,direction in [(id0,-1),(id1,1)]:
        ids=k+direction*np.arange(window)
        if not (C.valid[ids] & ~C.dissolve[ids]).all() or not (C.shot[ids]==C.shot[k]).all():return {}
        v=blades[ids].reshape(-1,4,2)
        foot=v[np.arange(window),v[:,:,1].argmax(1)]
        ground=C.plane(foot,j=ids,z=0.0) if hasattr(C,'plane') else plane(foot,C.cam[ids],C.center[ids])
        ends.append(np.median(ground,axis=0))
    j=np.arange(id0+trim,id1+1-trim)
    if len(j)<5 or np.any(np.diff(K.take[j])!=1):return {}
    t=(K.take[j]-K.take[id0])/K.rate
    dt=(K.take[id1]-K.take[id0])/K.rate
    middle=ends[0]+(ends[1]-ends[0])*t[:,None]/dt
    if drift:
        horizontal=middle[:,:2]-C.center[j,:2]
        middle[:,:2]+=drift*horizontal/norm(horizontal)[:,None]
    centre=np.einsum('nki,k->ni',points[j,:17].astype('d'),weights)
    xyz=positions(C,j,centre,middle)
    if not np.isfinite(xyz).all():return {}
    par,rmse=solve_quadratic(t,xyz[:,2])
    return dict(curvature_mps2=par[2],chord_rise_m=.125*par[2]*dt*dt,rms_m=rmse,initial_z_m=par[0],
                launch_depth_m=norm((ends[0]-C.center[id0])[:2]),landing_depth_m=norm((ends[1]-C.center[id1])[:2]))

def main(folder=Path('results')):
    T=load();C=read();M=read_motion();K=Clock(C,T)
    cache=Path('work/curvature_inputs.npz')
    if Path('work/measure.npz').is_file() and Path('work/rtm.npz').is_file():
        with np.load('work/blade.npz') as b:blades=b['uv'];assert np.array_equal(b['ids'],C.ids)
        with np.load('work/measure.npz') as e:
            points=e['pts'][:,:17]
            sigma=np.maximum(3.,e['boxes'][:,2:4].max(1)*.041)
        views={'consensus':points}
        for prefix in ['rtm','vit']:
            val=read_tta(prefix,T)
            if val is not None:views[prefix]=fuse(val[:,:17],sigma)[0]
        np.savez_compressed(cache,ids=C.ids,sha256=probe()['sha256'],blades=blades,**views)
    else:
        with np.load(cache,allow_pickle=False) as b:
            assert np.array_equal(C.ids,b['ids']) and str(b['sha256'])==probe()['sha256']
            blades=b['blades'];views={k:b[k] for k in ('consensus','rtm','vit') if k in b}
    width=1+samples(K.rate,.08)
    interior=samples(K.rate,.04)
    variations=[('consensus',1,0,0.,1.),('consensus',width,0,0.,1.),('consensus',1,interior,0.,1.),
                ('consensus',1,0,-.35,1.),('consensus',1,0,.35,1.),
                ('consensus',1,0,0.,.8),('consensus',1,0,0.,1.2)]
    variations.extend((k,1,0,0.,1.) for k in views if k!='consensus')
    records=[];results=[]
    for event in M.info['flights']:
        a,b=T.idx[event['start']],T.idx[event['end']]
        if b-a<4 or not np.all(C.shot[a:b+1]==C.shot[a]) or not (C.valid&~C.dissolve)[a:b+1].all():continue
        tests=[]
        for i,(model,w,trim,dd,s) in enumerate(variations):
            weights=mass_weights()
            weights[13:17]*=s;weights/=weights.sum()
            v=inspect(C,K,a,b,blades,views[model],weights,window=w,trim=trim,drift=dd)
            if not v:continue
            row=dict(code=event['code'],type=event['type'],start_frame=C.ids[a],end_frame=C.ids[b],case=i,
                detector=model,contact_window=w,exclude_ends=trim,range_shift_m=dd,leg_weight_scale=s,**v)
            tests.append(row);records.append(row)
        if tests and tests[0]['case']==0:
            values=[r['curvature_mps2']for r in tests]
            results.append(dict(base=tests[0],low=min(values),high=max(values),scenarios=len(values)))
    input_sha=probe()['sha256']
    descriptors(folder,records,'flight_curvature')
    report=dict(sha256=input_sha,flights=results,
        method='Back-project the weighted mean of unfitted 2-D detections. Constrain horizontal camera range by linearly interpolating between ice-plane intersections of the lowest detected blade endpoints before and after the flight. Fit z = a + b t - 0.5 c t² by unweighted least squares, without a gravity term.',
        caveat='Uses shared camera calibration, detector data and reviewed flight boundaries. Projected proxy, depth interpolation, camera and contact assumptions can all bias curvature. No absolute scale correction or measurement certification.',
        trials=f'Alternatives use {width} frames per endpoint, omit {interior} per end, depth +/−0.35 m, distal leg weights +/−20%, separate RTM and ViTPose++ estimates. Each change is applied alone.')
    write_json(folder/'validation/curvature.json',report)
    for e in results:
        b=e['base']
        print(b['code'],round(b['curvature_mps2'],3),round(b['rms_m']*100,2),'cm',round(e['low'],2),round(e['high'],2))
    return report
if __name__=='__main__':main()
