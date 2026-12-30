"""Synthetic geometry + field checks for the local, optical blade arc fit."""
from pathlib import Path
import json,itertools,csv
import numpy as np
from examples.blade_arcs import (solve,project,plane,fit,unit,plus,magnitude,
                                raw_assign,gather,calculate)

def synthetic():
    rng=np.random.default_rng(1445519)
    h=6
    n=80
    t=np.broadcast_to(np.linspace(-.24,.24,2*h+1),(n,2*h+1)).copy()
    start=rng.uniform(-2.,2.,(n,2))
    angle=np.linspace(-2.5,3.5,n)
    direction=np.stack([np.cos(angle),np.sin(angle)],axis=1)
    sign,travel,foot=np.tile(list(itertools.product([1,-1],[1,-1],[0,1])),(n//8,1)).T
    speed=rng.uniform(2.,6.,n)
    v=direction*speed[:,None]
    normal_acc=sign*rng.uniform(1.5,6.,n)
    a=plus(direction)*normal_acc[:,None]+direction*rng.uniform(-1.,1.,(n,1))
    xy=start[:,None]+v[:,None]*t[...,None]+.5*a[:,None]*t[...,None]**2
    z=.0056
    pos=np.concatenate([xy,np.full(t.shape+(1,),z)],axis=2)
    camera=np.zeros_like(pos)
    camera[:]=rng.uniform([-7.,-28.,4.],[10.,-14.,17.],(n,1,3))
    camera[:,:,0]+=.65*t
    fwd=unit(pos-camera+rng.uniform(-1.1,1.1,(n,1,3)))
    right=unit(np.cross(fwd,[0.,0.,1.]))
    down=np.cross(fwd,right)
    R=np.stack([right,down,fwd],axis=2)
    F=(1.+.13*t)*rng.uniform(3000.,8000.,(n,1))
    k=np.broadcast_to(rng.uniform(-.025,.025,(n,1)),t.shape)
    # Construct an analytic, distorted view with known temporal motion.
    def pinhole(x):
        y=np.dstack([x,np.full(t.shape,z)])-camera
        dot=lambda axis:(y*axis).sum(2)
        pix=np.stack([dot(right),dot(down)],axis=-1)*(F/dot(fwd))[:,:,None]
        alpha=1.
        for j in range(9):
            alpha=1.+k[...,None]*((pix*alpha)**2).sum(2,keepdims=True)*1e-6
        return pix*alpha+[960.,540.]
    middle=pinhole(xy)
    axis=.12*travel[:,None,None]*unit(v[:,None]+t[...,None]*a[:,None])
    tail,pick=pinhole(xy-axis),pinhole(xy+axis)
    half=(pick-tail)/2
    sample=dict(t=t,C=camera,R=R,F=F,k=k,uv=np.stack([middle-half,middle+half],axis=2),
       q=np.full_like(t,.9),extent=np.full_like(t,164),mask=np.ones_like(t,bool),s=foot,h=h)
    result=solve(sample,z,True)
    assert abs(result['points']-xy).max()<1.e-6
    assert abs(result['velocity']-v).max()<1.e-6
    assert abs(result['acc']-a).max()<1.e-5
    assert abs(result['kappa']-normal_acc/speed**2).max()<1.e-6
    assert abs(result['bend']-.5*normal_acc*.24**2).max()<1.e-6
    assert abs(result['holdout']).max()<1.e-5
    assert abs(plane(middle,z,camera,R,F,k)-xy).max()<1.e-8
    assert abs(project(xy,z,camera,R,F,k)-middle).max()<1.e-7
    expected=sign*travel*(1-2*foot)
    assert np.array_equal(result['towards'],expected)
    # A blunder at the query exposure cannot change its leave-one-out prediction.
    wrong={**sample,'uv':sample['uv'].copy()}
    wrong['uv'][:,h]+=[35.,-21.]
    altered=fit(wrong,z,drop=h)[0]
    assert np.max(abs(altered-xy))<1.e-6
    physical=solve({**sample,'uv':np.stack([tail,pick],axis=2)},z,False)
    assert np.array_equal(physical['towards'],expected)
    assert np.max(magnitude(physical['points'][:,h]-start))<.015
    missing={**sample,'mask':sample['mask'].copy(),'uv':sample['uv'].copy()}
    missing['mask'][:,[1,3,10]]=False
    missing['uv'][:,[1,3,10]]=np.nan
    assert np.max(abs(fit(missing,z)[0]-xy))<1.e-6
    print('PASS',n,'known paths, both feet, both travel senses, mirrored curvature, rotating and translating cameras')

def validate(root,A,rows,stats):
    with np.load(root/'blade_proposals.npz',allow_pickle=False)as g:
        assert str(g['source_sha256'])==stats['source_sha256']
        assert np.array_equal(g['ids'],A['view_to_source'])
        G=dict(g)
    u,s=np.where(A['contact']&(A['camera_count']>0)[:,None]&A['capture_ok'][:,None])
    assert len(rows)==len(u)==stats['contacts']
    obs=raw_assign(A,G)
    selected=set()
    for k,h in enumerate(stats['half_widths_samples']):
        a=gather(A,obs,h)
        assert len(a['v'])==stats['fits'][k]
        if k==1:selected=set(zip(a['v'],a['s']))
    validity={'agree':0,'disagree':0,'sensitive':0,'unavailable':0,'unclassified':0}
    disagreements=[]
    for r,i,f in zip(rows,u,s):
        j=int(r['j'])
        assert int(r['u'])==i and int(r['frame'])==A['primary_source'][i] and r['side']=='LR'[f]
        assert A['view_to_capture'][j]==i and A['view_to_source'][j]==int(r['frame'])
        assert abs(float(r['roll_deg'])-A['roll'][i,f])<.0001
        assert bool(int(r['centre_accepted']))==obs['ok'][j,f]
        assert int(r['raw_index'])==obs['proposal'][j,f]
        validity[r['comparison']]+=1
        assert bool(int(r['fit']))==((j,f)in selected)
        if not int(r['fit']):
            assert r['comparison']=='unavailable' and not r['centre_x_m'] and not int(r['screened'])
            continue
        vx,vy,ax,ay=[float(r[k])for k in ('vx_mps','vy_mps','ax_mps2','ay_mps2')]
        speed=np.hypot(vx,vy)
        assert abs(speed-float(r['curve_scale_mps']))<1.e-5
        h=stats['half_widths_samples'][1]
        gap=A['time'][i+h]-A['time'][i]
        accel=(vx*ay-vy*ax)/max(speed,1.e-8)
        bend=accel*.5*gap**2
        assert abs(bend-float(r['bend_left_m']))<1.e-5
        if r['radius_m']:
            assert np.isclose(abs(float(r['signed_curvature_per_m'])*float(r['radius_m'])),1.,rtol=1e-6)
        if int(r['centre_accepted']):
            centre=np.array([float(r['central_test_x_px']),float(r['central_test_y_px'])])
            point=G['uv'][j,int(r['raw_index'])].mean(0)
            assert abs(float(r['central_test_error_px'])-np.linalg.norm(centre-point))<2.e-6
        else:assert not r['central_test_error_px']
        if not int(r['screened']):
            assert r['comparison']=='sensitive'
            continue
        assert all(int(r[k])for k in ['steady','omission_ok','heights_ok','window_ok'])
        assert all(float(r[k])*bend>0 for k in ('short_bend_m','long_bend_m','high_mid_bend_m','high_ends_bend_m','omission_min_bend_m','omission_max_bend_m'))
        towards=np.sign(bend*float(r['travel_cosine']))*(1-2*f)
        assert r['bend_side']==('outside' if towards>0 else 'inside')
        edge=A['edge'][i,f]
        status='unclassified' if edge not in(1,2)else ('agree' if (edge==1)==(towards>0) else 'disagree')
        assert r['comparison']==status
        if status=='disagree':disagreements.append([int(r['frame']),r['side']])
    assert validity==stats['counts'] and disagreements==stats['disagreements']
    return len(rows)
if __name__=='__main__':
    synthetic()
    root=Path('results')
    data=calculate(root)
    with (root/'blade_arcs.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    stats=json.loads((root/'validation/arcs.json').read_text('utf8'))
    assert data[-1]['counts']==stats['counts']
    assert data[-1]['disagreements']==stats['disagreements']
    print('PASS',validate(root,data[0],rows,stats),'contact rows')
