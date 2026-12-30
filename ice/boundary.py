"""Refit alternative takeoff and landing boundaries with the same observations.

One case shifts all eligible, separated flights. Changes are confined to the
flight indicator and blade contact terms. Other priors (in particular initial
pose, orientation, camera and relative smoothness weights) stay fixed. The
per-case results are an uncertainty diagnostic, never used to select an event.
"""
from pathlib import Path
import argparse,gc,itertools
import numpy as np
from .util import probe,write_json
from .skeleton import axis,norm,TAU

def eligible(C,T,M,K):
    # Restrict to observed intervals without cuts, overlaps or nearby events.
    groups=[]
    for j,item in enumerate(M.info['flights']):
        a,b=int(T.idx[item['start']]),int(T.idx[item['end']])
        if a<4 or b+4>=len(C.ids) or b-a<5:continue
        ix=np.arange(a-3,b+4)
        if not (C.valid[ix]&~C.dissolve[ix]).all() or np.ptp(C.shot[ix])>0:continue
        if not np.all(np.diff(K.take[ix])==1) or not np.all(K.count[K.take[ix]]==1):continue
        if not np.all(M.flight[a+1:b]>0) or np.any(M.flight[ix[(ix<=a)|(ix>=b)]]):continue
        if groups and groups[-1][2]+6>=a:continue
        delta=(int(T.idx[item['auto_takeoff']])-a,int(T.idx[item['auto_landing']])-b)
        groups.append((j,a,b,delta))
    return groups

def change(p,groups,shifts):
    import torch
    flight=p.flight.clone()
    weights=p.q.clone()
    for (_,a,b,_),(l,r) in zip(groups,shifts):
        assert (weights[a].max()>.5 and weights[b].max()>.5
                and (flight[a+1:b]>0).all() and not (weights[a+1:b]>.5).any())
        # A frame made airborne loses both contact terms. For every new
        # grounded frame carry the nearest endpoint's original blade weights.
        flight[a-2:b+3]=0
        flight[a+l+1:b+r]=1
        if l>0:weights[a+1:a+l+1]=p.q[a]
        if r<0:weights[b+r:b]=p.q[b]
        weights[a+l+1:b+r]=0
    if all((l,r)==(0,0) for l,r in shifts):
        assert torch.equal(weights,p.q) and torch.equal(flight,p.flight)
    p.q=p.plant=weights
    p.flight=flight
    p.air=flight.bool()
    p.tm['flight']=p.sequence(flight)
    return p

def fit():
    import torch
    from .stress import variant
    torch.set_num_threads(6)
    p=variant('control')
    records=eligible(p.C,p.T,p.M,p.clock)
    if not records:
        print('No isolated flight on one calibrated shot.');return
    grid=[(0,0)]+[x for x in itertools.product((-1,0,1),repeat=2)if x!=(0,0)]
    cases=[[pair]*len(records) for pair in grid]
    extra=[d if max(map(abs,d))==2 and b+d[1]-a-d[0]>=4 else (0,0)for j,a,b,d in records]
    if any(pair!=(0,0)for pair in extra):cases.append(extra)
    indices=np.concatenate([np.arange(a-3,b+4) for j,a,b,d in records])
    compact=dict(sha256=probe()['sha256'],keys=np.array([j for j,a,b,d in records]),
                 events=np.array([[a,b]for j,a,b,d in records]),idx=indices,frames=p.ids[indices],
                 shifts=np.array(cases))
    cache=Path('work/boundary_fits.npz')
    for ix,case in enumerate(cases):
        if ix:p=variant('control')
        print('Boundary refit',ix+1,'/',len(cases),case,flush=True)
        change(p,records,case)
        data=p.train('boundary_tmp',0,(0,160,221),24)
        for k in ('root','xyz','rails','points','blade_uv','angles','height','contact'):
            compact.setdefault(k,[]).append(data[k][indices].copy())
        del data,p
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    np.savez_compressed(cache,**compact)
    print('Saved',cache)

def risk(a,b,w):
    e=norm(a-b)
    w=np.broadcast_to(w,e.shape)
    val=np.isfinite(e)&np.isfinite(w)&(w>0)
    if not val.any():return None
    return float(np.sqrt(np.average(e[val]**2,weights=w[val])))

def report(root=Path('results')):
    from .export import descriptors
    from .events import read_motion
    M=read_motion()
    path=Path('work/boundary_fits.npz')
    if not path.exists():return
    with np.load(path,allow_pickle=False)as z:data=dict(z)
    with np.load(root/'pose.npz',allow_pickle=False)as z:A=dict(z)
    assert str(data['sha256'])==probe()['sha256']
    ix=data['idx']
    assert np.array_equal(data['frames'],A['view_to_source'][ix])
    X=data['xyz'].astype(float)
    shoulder=axis(X,5,6);hip=axis(X,11,12)
    vec=.46*shoulder+.54*hip
    phi=data['angles'].astype(float)
    yaw=phi+np.unwrap(np.arctan2(vec[...,1],vec[...,0])-phi,axis=1)
    rows=[];events=[]
    for ei,(a,b)in enumerate(data['events']):
        obj=M.info['flights'][data['keys'][ei]]
        f0,f1=A['view_to_source'][[a,b]]
        assert int(f0)==obj['start'] and int(f1)==obj['end']
        outside=np.r_[a-2:a+3,b-2:b+3]
        test=np.searchsorted(ix,outside)
        assert np.array_equal(ix[test],outside)
        start=len(rows)
        for k,(l,r)in enumerate(data['shifts'][:,ei]):
            if k>=9 and l==r==0:continue
            x,y=a+l,b+r
            lo,hi=np.searchsorted(ix,[x,y])
            assert not np.any(data['contact'][k,lo+1:hi]>.5)
            assert np.all(data['contact'][k,[lo,hi]].max(1)>.5)
            off,on=A['view_to_capture'][[x,y]]
            dt=A['time'][on]-A['time'][off]
            h=data['root'][k,lo:hi+1,2].astype(float)
            line=np.linspace(h[0],h[-1],len(h))
            horiz=norm(data['root'][k,hi,:2]-data['root'][k,lo,:2])
            body=risk(data['points'][k,test,5:17],A['image_observation'][outside,5:17],A['image_weight'][outside,5:17])
            steel=risk(data['blade_uv'][k,test],A['blade_observation'][outside],A['blade_weight'][outside,:,None])
            fixed=A['centre'][off:on+1,2]
            rows.append(dict(code=obj['code'],case=k,launch_shift=l,landing_shift=r,
                takeoff_f=A['view_to_source'][x],landing_f=A['view_to_source'][y],
                launch_u=off,landing_u=on,duration_s=dt,rotation_turns=(yaw[k,hi]-yaw[k,lo])/TAU,
                center_rise_m=h.max()-h[0],chord_rise_m=(h-line).max(),air_horizontal_m=horiz,
                start_height_m=h[0],end_height_m=h[-1],apex_height_m=h.max(),
                fixed_rise_m=fixed.max()-fixed[0],fixed_rotation_turns=(A['yaw_unwrapped'][on]-A['yaw_unwrapped'][off])/TAU,
                boundary_body_wrms_px=body,boundary_blade_wrms_px=steel,
                takeoff_gap_m=data['height'][k,lo].min(),landing_gap_m=data['height'][k,hi].min(),
                min_midflight_gap_m=data['height'][k,lo+1:hi].min()))
        group=rows[start:start+9]
        assert {(row['launch_shift'],row['landing_shift'])for row in group}==set(itertools.product([-1,0,1],repeat=2))
        bounds={}
        for key in ('duration_s','rotation_turns','center_rise_m','chord_rise_m','air_horizontal_m',
                    'fixed_rise_m','fixed_rotation_turns','boundary_body_wrms_px','boundary_blade_wrms_px',
                    'start_height_m','apex_height_m','end_height_m'):
            v=[z[key]for z in group if z[key] is not None]
            if v:bounds[key]=[float(min(v)),float(max(v))]
        event=dict(code=obj['code'],start_f=f0,end_f=f1,control=group[0],bounds=bounds,
                   first_u=A['view_to_capture'][a-3],last_u=A['view_to_capture'][b+3],trials=rows[start:])
        if len(rows)>start+9:event['automatic_timing_only']=rows[-1]
        events.append(event)
        print('Boundary',obj['code'],'rise',np.round(bounds['center_rise_m'],3),'rotations',np.round(bounds['rotation_turns'],3))
    descriptors(root,rows,'boundary_refits')
    write_json(root/'validation/boundary.json',dict(sha256=str(data['sha256']),
        events=events,case_count=len(data['shifts']),rows=len(rows),
        trials='Cases 0-8 apply all pairs of [-1,0,1] shifts (in unique exposures) jointly to eligible, well separated flights. Case 0 is the matched continuation. Optional case 9 applies a larger detected shift for the affected event only. Bounds include only 0-8.',
        method='Update the flight indicator and contact terms as hard sample labels. New grounded samples inherit contact weights from the nearest original endpoint. Other priors, initialization (fit9), event-conditioned smoothness, observations (ev8) and L-BFGS budget (160 + 221) are fixed. Same camera parameters in all runs.',
        residuals='Weighted RMS vs fitted input observations (not held out) over two fixed five-frame windows centred on the original takeoff and landing. Body uses shoulders to ankles, blade uses both endpoints of both skates. Do not rank timing hypotheses by these residuals alone.',
        caveat='A conditional sensitivity analysis. All fits share observation errors and model bias. Neither probability bounds nor a set of equally likely alternatives. Fixed metrics use original poses, selecting different indices without fitting again.'))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fit',action='store_true')
    args=parser.parse_args()
    if args.fit:fit()
    report()
