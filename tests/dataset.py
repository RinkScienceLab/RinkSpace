"""Self-contained release checks. Requires numpy, and optionally ezc3d and input.mp4.
No model files or intermediate cache are used by these tests."""
import hashlib,json,csv,argparse
from pathlib import Path
import numpy as np

def measure(x):
    a=np.asarray(x).ravel()
    a=a[np.isfinite(a)]
    if not len(a):return {'n':0}
    return dict(n=int(a.size),median=float(np.median(a)),p90=float(np.percentile(a,90)),max=float(a.max()))

def measured_summaries(A,metrics):
    """Reproduce the published distributions from the exchanged arrays alone."""
    def check(values,summary,atol):
        assert values.size==summary['n'] and np.isfinite(values).all()
        if not values.size:return
        target=[summary[k] for k in ('median','p90','p95','p99')]
        assert np.allclose(np.percentile(values,[50,90,95,99]),target,atol=atol,rtol=0.)
    measured=A['camera_count']>0
    check(A['speed'][measured],metrics['speed_mps'],1.e-5)
    views=A['camera_ok']&measured[A['view_to_capture']]
    eligible=views[:,None]&(A['image_weight'][:,:17]>np.float32(.64))
    diff=A['body_uv'][:,:17].astype(float)-A['image_observation'][:,:17]
    residual=np.linalg.norm(diff,axis=-1)
    check(residual[eligible],metrics['source_view_errors_px'],.0005)
    cameras=metrics['view_diagnostics']
    assert set(A['camera_name'][views])==set(cameras)
    for name,report in cameras.items():
        use=(A['camera_name']==name)[:,None]&eligible
        check(residual[use],report['image_fit_residual_px'],.0005)

def short_turns(body,forward,measured,hz,contact=None):
    """Independent release check using complex planar rotations and chord length."""
    x=body.astype(float)
    f=forward.astype(float)
    def xy(p):
        return p[...,0]+1j*p[...,1]
    hip=x[:,11]-x[:,12]
    yaw=np.angle(-1j*xy(hip))
    to_local=np.exp(-1j*yaw[:,None])
    ankle=x[:,15:17]-.5*(x[:,11:12]+x[:,12:13])
    a=xy(ankle)*to_local
    q=xy(f)*to_local
    direction=q/np.maximum(abs(q),1.e-9)
    maximum=count=bad=0
    continuous=measured.copy()
    for step in range(1,min(len(x),int(np.floor(.28*hz+1.e-8))+1)):
        continuous=continuous[:-1]&measured[step:]
        d2=abs(a[step:]-a[:-step])**2+(ankle[step:,:,2]-ankle[:-step,:,2])**2
        eligible=continuous[:,None]&(d2<.38**2)
        if not eligible.any():continue
        spatial=abs(q[step:]-q[:-step])**2+(f[step:,:,2]-f[:-step,:,2])**2
        level=np.maximum(abs(f[step:,:,2]),abs(f[:-step,:,2]))<=.60
        if contact is not None:
            level|=contact[step:]&contact[:-step]
        planar=abs(direction[step:]-direction[:-step])**2
        chord=np.maximum(spatial,level*planar)[eligible]
        count+=len(chord)
        maximum=max(maximum,float(chord.max()))
        bad+=int(np.count_nonzero(chord>=(2.*np.sin(np.deg2rad(55.)))**2))
    return dict(tested_windows=count,anomalous_windows=bad,
                maximum_turn_deg=float(np.rad2deg(2*np.arcsin(min(1.,np.sqrt(maximum)/2.)))))

def ice_clearance(A,sections):
    """Independently reconstruct the lower envelope at every visible instant."""
    good=A.get('pose_available',A['capture_ok'])
    forward,up=(A[k][good].astype(float) for k in ('forward','up'))
    lateral=np.cross(up,forward)[...,2]
    middle=A['rocker'][good,:,2,2]
    rows=np.asarray(sections,dtype=float)
    assert rows.ndim==2 and rows.shape[1]==4 and len(rows)>0
    assert np.isfinite(rows).all() and (rows[:,:3]>0).all()
    low=min(float(np.min(middle+z*up[...,2]+x*forward[...,2]
                          -np.hypot(w*lateral,d*forward[...,2]))) for z,w,d,x in rows)
    result={k:float(A[k][good,...,2].min()) for k in ('rocker','body','hand')}
    result['boot']=low
    assert all(v>=-1.e-5 for v in result.values()),result
    return result

def flight_support(A,category,x,y):
    """An airborne interval may include an interpolated exposure.
    The motion phase continues, but the missing image supplies no support code.
    """
    inner=slice(x+1,y)
    counts=A['camera_count'][inner]
    assert len(counts) and np.any(counts>0)
    assert np.all(A['phase'][inner]==(2 if category=='jump' else 3))
    np.testing.assert_array_equal(A['support'][inner],np.where(counts>0,4,0))
    assert not A['contact'][inner].any() and not A['knee_ice'][inner].any()

def landmark_checks(root,A,schema,rows):
    """Recompute every maximum and its decomposition from the public arrays."""
    with np.load(root/'refits.npz',allow_pickle=False)as f:B=dict(f)
    summary=json.loads((root/'validation/landmarks.json').read_text('utf8'))
    cases=B['case'].tolist()
    base=cases.index('control')
    assert str(B['source_sha256'])==summary['source_sha256']==schema['source_sha256']
    assert cases==summary['case']
    u=B['u']
    assert np.array_equal(u,np.where((A['camera_count']>0)&A['capture_ok'])[0])
    assert np.array_equal(B['body'].shape,[len(cases),len(u),25,3])
    for k in summary['fields']:
        assert list(B[k].shape)==summary['fields'][k]['shape'] and np.isfinite(B[k]).all()
    r=list(rows('sensitivity'))
    assert len(r)==len(A['time'])
    for side,letter in enumerate('LR'):
        def column(key):return np.array([float(r[t][letter+'_'+key])if r[t][letter+'_'+key] else np.nan for t in u])
        roll=B['roll'][:,:,side].astype(float)
        a=np.vstack([roll,A['roll'][u,side]])
        on=A['contact'][u,side]
        for bound,fn in [('min',np.min),('max',np.max)]:
            v=column(bound+'_fitted_roll_deg')
            assert np.array_equal(np.isfinite(v),on)
            assert np.max(abs(v[on]-fn(a[:,on],0)),initial=0)<.00012
        for name in ['roll','pitch','knee']:
            b=B[name][:,:,side].astype(float)
            delta=b-b[base]
            if name=='roll':delta=(delta+180.)%360.-180.
            assert abs(column('max_'+name+'_deg')-abs(delta).max(0)).max()<.0001
    nodes=schema['dimensions']['point']+['L_tail','L_pick','R_tail','R_pick']
    assert nodes==summary['markers']
    j=A['source_to_view'][A['primary_source'][u]]
    xyz=np.concatenate((B['body'],B['blade'].reshape(len(cases),len(u),4,3)),axis=2).astype(float)
    d=xyz-xyz[base]
    v=xyz[base]-A['camera_centre'][j,None]
    v/=np.linalg.norm(v,axis=2,keepdims=True)
    w=np.linalg.norm(d,axis=3)
    i=np.linalg.norm(d-(B['centre'].astype(float)-B['centre'][base])[:,:,None],axis=3)
    direction=(v*d).sum(3)
    w[base]=-1;i[base]=-1
    winner=np.argmax(w,axis=0)
    local_winner=np.argmax(i,axis=0)
    along=np.take_along_axis(direction,winner[None],axis=0)[0]
    world=w.max(0)
    local=i.max(0)
    transverse=np.sqrt(np.maximum(0,world**2-along**2))
    err=0
    for nr,r in enumerate(rows('landmarks')):
        a,b=divmod(nr,len(nodes))
        assert int(r['u'])==u[a] and int(r['primary_f'])==A['primary_source'][u[a]] and r['marker']==nodes[b]
        assert r['max_case']==cases[winner[a,b]] and r['max_relative_case']==cases[local_winner[a,b]]
        err=max(err,abs(float(r['max_m'])-world[a,b]),abs(float(r['max_relative_m'])-local[a,b]),
                   abs(float(r['depth_component_m'])-along[a,b]),abs(float(r['transverse_component_m'])-transverse[a,b]))
    assert nr+1==len(u)*len(nodes) and err<.00000011
    return nr+1
def timing_contract(A,schema,summary,events):
    """Use public timestamps and coordinates only. Do not import the solver."""
    hz=float(schema['uniform_hz'])
    m=summary['metrics']
    pts=A['pts']
    assert hz>0 and hz==m['rate_hz'] and np.isfinite(pts).all()
    assert np.array_equal(np.cumsum(~A['repeat'])-1,A['source_to_view'])
    assert np.all(np.diff(pts)>0) and abs(pts[0])<1.e-7
    fps=float(summary['source']['fps'])
    expected=np.arange(len(pts))/fps
    pts_error=float(abs(pts-expected).max())
    if not A['repeat'].any():
        assert np.isclose(fps,hz,rtol=1.e-6)
    if abs(fps-50)<.001 and not A['repeat'].any():
        # Native 50 fps cannot share a view index, even during still holds.
        assert np.array_equal(A['source_to_view'],np.arange(len(pts)))
        assert pts_error<.00011
    # Compare the derivative of the archived trajectory with velocity in
    # seconds. The trajectory uses float32, the solver differentiates doubles.
    good=A['capture_ok']
    t=A['trajectory'].astype(float)
    v=np.zeros_like(t)
    for lo,hi in np.flatnonzero(np.diff(np.r_[False,good,False])).reshape(-1,2):
        if hi-lo>=2:
            v[lo:hi]=np.gradient(t[lo:hi],axis=0)*hz
    max_dv=float(np.abs(v[good]-A['velocity'][good]).max())
    assert max_dv<max(.0002,4.e-6*hz),max_dv
    ds=np.zeros(len(t))
    mask=good[1:]&good[:-1]
    ds[1:][mask]=np.linalg.norm(np.diff(t,axis=0)[mask],axis=-1)
    assert np.max(abs(np.cumsum(ds)[good]-A['distance'][good]))<.005
    assert np.isclose(ds.sum()/m['duration_metric_s'],m['speed_mean_mps'],atol=.0001)
    yaw=A['yaw_unwrapped'].astype(float)
    errors=[]
    for e in events['flights']+events['spins']:
        a,b=e['u0'],e['u1']
        assert 0<=a<b<len(t) and good[a] and good[b]
        assert np.all(good[a:b+1]|((A['capture_flags'][a:b+1]&8192)!=0))
        for name,index in (('start',a),('end',b),('focus',e['u'])):
            frame=e[name+'_frame']
            assert 0<=frame<len(pts)
            if A['camera_count'][index]:
                assert A['view_to_capture'][A['source_to_view'][frame]]==index
        assert abs(e['duration_s']-(A['time'][b]-A['time'][a]))<1.e-7
        turns=(yaw[b]-yaw[a])/(2*np.pi)
        if e['category']=='spin':
            target=e['turns']
            assert np.isclose(e['avg_rpm'],60*abs(target)/e['duration_s'])
            for foot in e['feet']:
                side=1 if foot['side']=='L' else 2
                assert np.all(A['support'][foot['u0']:foot['u1']+1]==side)
        else:
            target=e['rotation_turns']
            assert np.isclose(e['time_to_apex_s'],(e['u']-a)/hz)
            assert np.isclose(e['air_average_rps'],target/e['duration_s'])
            assert np.isclose(e['center_apex_m'],np.max(A['centre'][a:b+1,2][good[a:b+1]]),atol=1.e-6)
        errors.append(abs(turns-target))
    assert max(errors,default=0)<.00005
    return dict(source_fps=fps,exposure_hz=hz,source_pts_max_cfr_deviation_s=pts_error,
                repeat_frames=int(A['repeat'].sum()),velocity_max_component_error_mps=max_dv,
                checked_turn_intervals=len(errors),max_turn_difference=float(max(errors,default=0)))


def marker_error(trc,profile,dims,A):
    """Rebuild named marker positions from the NPZ, including fingers and both blade curves."""
    sub=slice(profile['first_u'],profile['last_u']+1)
    measured=A['capture_ok'][sub] & (A['camera_count'][sub]>0)
    good=A['pose_available'][sub] if 'pose_available' in A else measured
    if 'non_metric_rows' in profile:
        assert np.array_equal(np.flatnonzero(~measured)+1,profile['non_metric_rows'])
        assert np.array_equal(np.flatnonzero(A['capture_flags'][sub]&65536)+1,profile['closeup_rows'])
    assert profile['frame_number_origin']==1 and profile['trc_units']=='m'
    assert np.array_equal(np.flatnonzero(~good)+1,profile['missing_rows'])
    assert np.array_equal(np.isnan(trc),np.broadcast_to(~good[:,None,None],trc.shape))
    x=A['body'][sub].astype(float)
    points={name:x[:,i] for i,name in enumerate(dims['point'])}
    points.update(centre=A['centre'][sub],hip_centre=(points['L_hip']+points['R_hip'])/2,
                  shoulder_mid=(points['L_shoulder']+points['R_shoulder'])/2)
    # Wrist and middle1 share the body wrist and palm points.
    for side,prefix in enumerate(dims['side']):
        for k,label in enumerate(dims['finger']):
            if label not in ('wrist','middle1'):
                points[prefix+'_'+label]=A['hand'][sub,side,k]
        for k,label in enumerate(('tail','rear_rocker','mid_rail','fore_rocker','pick')):
            points[prefix+'_'+label]=A['rocker'][sub,side,k]
    names=profile['markers']
    assert len(points)==len(names)==trc.shape[1] and set(names)==points.keys()
    maximum=0.
    for i,name in enumerate(names):
        error=np.max(np.abs(trc[good,i]-points[name][good]))
        assert error<3.e-6,(name,error)
        maximum=max(maximum,float(error))
    return maximum


def check(path='results',source='input.mp4',require_c3d=False):
    root=Path(path)
    get=lambda name:json.loads((root/name).read_text('utf8'))
    schema=get('schema.json')
    summary=get('summary.json')
    events=get('events.json')
    m=summary['metrics']
    if source and Path(source).is_file():
        with open(source,'rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==summary['source']['sha256']==schema['source_sha256']
    with open(root/'pose.npz','rb') as pf:
        pose_sha256=hashlib.file_digest(pf,'sha256').hexdigest()
    if 'camera_model' in schema and 'camera_model' in summary:
        assert schema['camera_model']==summary['camera_model']
    with np.load(root/'pose.npz',allow_pickle=False) as f:A=dict(f)
    assert set(A)==set(schema['arrays'])
    F,J,U=m['source_frames'],m['effective_samples'],m['capture_instants']
    for k,x in A.items():
        specs=schema['arrays'][k]
        assert specs['shape']==list(x.shape) and specs['dtype']==str(x.dtype),k
        assert len(x)=={'f':F,'j':J,'u':U}[specs['axes'].split()[0]]
    j,u,f=A['source_to_view'],A['view_to_capture'],A['view_to_source']
    assert (np.diff(A['pts'])>0).all()
    assert np.array_equal(j[f],np.arange(J)) and np.array_equal(f,np.where(~A['repeat'])[0])
    assert np.array_equal(A['repeat'],A['source_flags']&4096!=0)
    freq=np.bincount(u,minlength=U)
    v2=schema['version']>=2
    assert np.array_equal(freq,A['view_count'] if v2 else A['camera_count'])
    assert np.array_equal(np.flatnonzero(freq==0),m['missing_capture_instants'])
    assert np.all(A['primary_source'][freq==0]==-1)
    assert (np.abs(np.diff(A['time'])-1/schema['uniform_hz'])<1.e-7).all()
    assert np.array_equal(A['capture_flags']&8192!=0,freq==0)
    assert np.all(np.diff(A['time'])>0)
    obs=A['camera_ok']
    good=A['capture_ok']
    visible=A['pose_available'] if v2 else good
    valid=good&(freq>0)
    if v2:
        cameras=np.bincount(u[obs],minlength=U)
        assert np.array_equal(cameras,A['camera_count'])
        assert np.array_equal(good,cameras>0)
        tail=A['capture_flags']&65536!=0
        assert not (tail&good).any()
        assert not (((A['capture_flags']&131072)!=0)&~tail).any()
        w=schema['display_window']
        if w:
            assert w==summary['display_window'] and w['clip_sha256']==schema['source_sha256']
            assert schema['rink_length_width_radius_m']==summary['rink_length_width_radius_m']
            assert schema['wall_top_m']==summary['wall_top_m']
            if schema['wall_top_m'] is not None:
                assert np.isfinite(schema['wall_top_m']) and schema['wall_top_m']>0.
            first,last=w['clip_frames']
            assert 0<=first<=last<F
            assert w['source_frames'][1]-w['source_frames'][0]==last-first
            start,end=w['u']
            assert [start,end]==[w['u_display_start'],w['u_display_end']]==u[j[[first,last]]].tolist()
            assert 0<=start<=w['first_motion_u']<w['finish_u']<=end<U
            assert visible[start:end+1].all() and visible[good].all()
            assert tail[u[~obs]].all()
            spans=np.zeros(U,bool)
            for span in w['continuations']:
                a,b=span['u']
                spans[a:b+1]=True
                assert np.all(cameras[a:b+1]==0)
                assert all(cameras[x]>0 for x in span['anchors_u'])
                count=max(0,min(b,end)-max(a,start)+1)
                assert span['display_samples']==count and np.isclose(span['display_s'],count/m['rate_hz'])
            assert np.array_equal(spans,tail)
            assert m['continued_instants']==tail.sum()
            for key in ['speed','trajectory','distance','velocity','acceleration','blade_velocity','roll','heading','rps']:
                assert np.isnan(A[key][~good]).all(),key
            for name in ('contact','edge','axis_foot','support','knee_ice'):
                assert not A[name][~good].any(),name
            for name,field in schema['arrays'].items():
                if 'mask' in field:
                    mask=A[field['mask']]
                    if name=='boot_observation' and 'boot_weight' in A:
                        assert np.isnan(A[name][~mask]).all(),name
                        bw=A['boot_weight']
                        assert np.isfinite(bw[mask]).all() and (bw[mask]>=0).all(),'boot_weight'
                        w_pos=mask[:,None]&(bw>0)
                        w_zero=mask[:,None]&(bw==0)
                        assert np.isfinite(A[name][w_pos]).all(),name
                        assert (np.isfinite(A[name][w_zero]).all(axis=-1)|np.isnan(A[name][w_zero]).all(axis=-1)).all(),name
                    else:
                        assert np.isfinite(A[name][mask]).all() and np.isnan(A[name][~mask]).all(),name
    assert obs.sum()==int(freq[good].sum())
    assert int(valid.sum())==m['metric_observed']
    assert np.array_equal(A['capture_ok'][u],obs)
    assert np.isclose((good[:-1]&good[1:]).sum()/m['rate_hz'],m['duration_metric_s'])
    for k in ['body','hand','blade','rocker','centre','forward','up','clearance','speed','trajectory','roll','heading']:
        use=visible if k not in ('speed','trajectory','roll','heading') else good
        assert np.all(np.isfinite(A[k][use])) and not np.isfinite(A[k][~use]).any(),k
    for k in ['camera_centre','camera_R','camera_focal']:
        assert np.all(np.isfinite(A[k][obs])) and not np.isfinite(A[k][~obs]).any(),k
    assert np.all(A['edge'][~good]==0) and not np.any(A['contact'][~good])
    if 'interpolation' in schema:
        for k in ('contact','edge','axis_foot','support','knee_ice'):
            assert not A[k][freq==0].any(),k
        assert not np.any(A['capture_flags'][freq==0]&1024)
        for k in ('contact_index','edge_index'):
            assert np.array_equal(np.isfinite(A[k]).all(axis=1),valid),k
    out=dict(sha256=schema['source_sha256'],source_frames=F,view_samples=J,capture_instants=U,
             observed=int(valid.sum()),invalid_metric_instants=int((~good).sum()),
             overlap_instants=int(np.sum(freq>1)),missing_instants=np.flatnonzero(freq==0).tolist())
    out['timing']=timing_contract(A,schema,summary,events)
    if v2 and schema.get('display_window'):
        measured_summaries(A,m)
        if 'lunge_contact' in A:
            restored=A['lunge_contact']
            assert schema['lunge_contact'] and restored.shape==A['contact'].shape
            assert restored.dtype==bool and not restored[~good].any()
            assert A['contact'][restored].all() and np.all(A['clearance'][restored]<=.006)
        out['short_turns']=short_turns(A['body'],A['forward'],good,schema['uniform_hz'],A['contact'])
        assert not out['short_turns']['anomalous_windows'],out['short_turns']
    X=A['body'].astype('d')
    C=A['camera_centre']
    R=A['camera_R']
    assert np.max(abs(R[obs]@np.swapaxes(R[obs],1,2)-np.eye(3)))<1.e-6
    assert np.min(np.linalg.det(R[obs]))>.999999
    assert np.max(np.abs(np.linalg.norm(A['forward'][visible],axis=-1)-1.))<2.e-5
    assert np.max(np.abs(np.sum(A['forward'][visible]*A['up'][visible],axis=-1)))<2.e-5
    assert np.allclose(A['hand'][visible,:,0],X[visible,9:11],atol=1.e-5)
    assert np.allclose(A['hand'][visible,:,9],X[visible,23:25],atol=1.e-5)
    assert np.allclose(A['rocker'][visible][:,:,(0,4)],A['blade'][visible],atol=1.e-5)
    assert np.max(np.abs(A['centre'][visible]-np.einsum('nki,k->ni',X[visible,:17],schema['body_centre_weights'])))<8.e-6
    # Independent NumPy evaluation of the published camera model from public arrays alone.
    cam_meta=schema.get('camera_model') or {}
    cam_kind=cam_meta.get('kind','legacy_ptz')
    pm_doc=((cam_meta.get('media') or {}).get('pixel_mapping')) or {}
    def _from_native(uv_nat):
        if not pm_doc:
            return uv_nat
        ns=tuple(pm_doc.get('native_size_px',(1920,1080)))
        ws=tuple(pm_doc.get('working_size_px',(1920,1080)))
        crop=np.asarray(pm_doc.get('crop_xy',(0.,0.)),dtype=float)
        scale_xy=np.asarray(pm_doc.get('scale_xy',(1.,1.)),dtype=float)
        pad=np.asarray(pm_doc.get('pad_xy',(0.,0.)),dtype=float)
        if ns==ws and np.all(crop==0) and np.all(scale_xy==1) and np.all(pad==0):
            return uv_nat
        return (uv_nat-crop+.5)*scale_xy-.5+pad

    def _independent_project(world_u_arr):
        world=world_u_arr[u][obs].reshape(obs.sum(),-1,3).astype(float)
        if cam_kind=='chongqing_sp26':
            rel=world-C[obs,None]
            pc=np.einsum('nij,npj->npi',R[obs],rel)
            assert pc[...,2].min()>.1
            d=pc[...,:2]*(A['camera_focal'][obs,None,None]/pc[...,2:])
            r=np.minimum(1.42**2,np.sum(d*d,axis=2,keepdims=True)*1.e-6)
            k1=A['camera_distortion'][obs,None,None]
            k2=A['camera_k2'][obs,None,None]
            factor=np.maximum(.78,1.+r*(k1+k2*r))
            return _from_native(A['camera_principal'][obs,None,:]+d*factor)
        if cam_kind=='ankara_zf6pub':
            # Rolling-shutter independent readback using exported per-row rig/twist/extra/readout + capture-grid velocity
            seq_full=world_u_arr.reshape(U,-1,3).astype(float)
            if U<2:
                vel_u=np.zeros_like(seq_full)
            elif U==2:
                dv=(seq_full[1:2]-seq_full[0:1])*float(schema['uniform_hz'])
                vel_u=np.concatenate([dv,dv],axis=0)
            else:
                hz_f=float(schema['uniform_hz'])
                vel_u=np.concatenate([
                    (seq_full[1:2]-seq_full[0:1])*hz_f,
                    (seq_full[2:]-seq_full[:-2])*(.5*hz_f),
                    (seq_full[-1:]-seq_full[-2:-1])*hz_f,
                ],axis=0)
            vel=vel_u[u][obs]
            R0=R[obs]
            f0=A['camera_focal'][obs]
            k1=A['camera_distortion'][obs]
            ex=A['camera_extra'][obs]
            tw=A['camera_twist'][obs]
            rig=A['camera_rig'][obs]
            ro=A['camera_readout'][obs]
            center_px=np.array([960.,540.])
            def _spin(vec):
                vx,vy,vz=np.moveaxis(vec,-1,0)
                q=vx*0.
                K=np.stack([q,-vz,vy,vz,q,-vx,-vy,vx,q],-1).reshape(vx.shape+(3,3))
                ang=np.linalg.norm(vec,axis=-1)
                ca=np.sinc(ang/np.pi)
                cb=.5*np.sinc(.5*ang/np.pi)**2
                return np.eye(3)+ca[...,None,None]*K+cb[...,None,None]*(K@K)
            def _opt_c(rig_b,R_row,f_row):
                la=np.log(f_row/5000.)
                lv=la/np.sqrt(1.+la*la)
                dd=rig_b[:,None,3]+rig_b[:,None,4]*la+rig_b[:,None,8]*(lv*lv)+rig_b[:,None,9]*(lv*lv*lv)
                H=np.stack([rig_b[:,0],rig_b[:,1],rig_b[:,2]-rig_b[:,7]],axis=-1)[:,None,:]
                return H+rig_b[:,None,5,None]*R_row[...,0,:]-rig_b[:,None,7,None]*R_row[...,1,:]+dd[...,None]*R_row[...,2,:]
            def _tan(px,dtan):
                p=(px-center_px)*.001
                p2=np.sum(p*p,axis=-1,keepdims=True)
                pd=np.sum(p*dtan[:,None,:],axis=-1,keepdims=True)
                return p2*dtan[:,None,:]+2.*pd*p
            v_row=np.full(world.shape[:2],540.,dtype=float)
            uv_nat=np.zeros(world.shape[:2]+(2,),dtype=float)
            for _ in range(10):
                ph=(v_row-540.)/1080.
                R_row=_spin(-ph[...,None]*tw[:,None,:3])@R0[:,None,:,:]
                f_row=f0[:,None]*np.exp(ph*tw[:,None,3])
                C_row=_opt_c(rig,R_row,f_row)
                dt=ph*ro[:,None]
                rel=world-C_row+dt[...,None]*vel
                yc=np.einsum('npij,npj->npi',R_row,rel)
                assert yc[...,2].min()>.1
                q=(yc[...,:2]/yc[...,2:])*f_row[...,None]
                rr=np.sum(q*q,axis=-1)*1.e-6
                aa=rr*k1[:,None]
                bb=ex[:,None,3]*rr*rr
                gg=np.ones_like(rr)
                for _ in range(7):
                    vv=gg*gg
                    gg=gg-((aa+bb*vv)*vv+1.-gg)/np.minimum(-.1,(2.*aa+4.*bb*vv)*gg-1.)
                uv_i=q*gg[...,None]
                uv_i[...,1]*=np.exp(ex[:,None,2])
                targ=uv_i+center_px+ex[:,None,:2]
                res_i=targ
                for _ in range(8):
                    res_i=targ-_tan(res_i,ex[:,4:6])
                uv_nat=res_i
                v_row=np.clip(uv_nat[...,1],-324.,1404.)
            return _from_native(uv_nat)
        rel=world-C[obs,None]
        pc=np.einsum('nij,npj->npi',R[obs],rel)
        assert pc[...,2].min()>.1
        x=pc[...,:2]/pc[...,2:]*A['camera_focal'][obs,None,None]
        delta=A['camera_distortion'][obs,None,None]*np.sum(x*x,axis=2,keepdims=True)*1.e-6
        proj=x*2/(1+np.sqrt(np.maximum(.01,1.-4*delta)))+np.array(schema['camera_principal_px'])
        return _from_native(proj)

    tol_px=.025 if cam_kind=='ankara_zf6pub' else .01
    for key,target in [('body','body_uv'),('hand','hand_uv'),('blade','blade_uv')]:
        proj=_independent_project(A[key])
        ref=A[target][obs].reshape(proj.shape)
        err=np.linalg.norm(proj-ref,axis=-1)
        assert np.max(err)<tol_px,(key,cam_kind,err.max())
        out[key+'_projection_roundtrip_px']=measure(err)
    forward=A['forward'][valid];delta=A['blade'][valid,:,1]-A['blade'][valid,:,0]
    along=np.sum(delta*forward,axis=-1)
    out['rail_m']=measure(along)
    assert np.max(abs(along-schema['boot_dimensions_m']['rail']))<1.e-5
    surface=A['rocker'][...,2].min(2)
    out['minimum_rocker_m']=float(surface[valid].min())
    assert surface[valid].min()>-1.e-5
    if 'boot_sections_m' in schema:
        out['minimum_height_m']=ice_clearance(A,schema['boot_sections_m']['sections'])
        if 'gap_lift_m' in schema:
            assert len(schema['support_zh'])==len(schema['support'])
            assert all(0<=int(k)<U and freq[int(k)]==0 and visible[int(k)] and np.isfinite(v) and v>=-1.e-12
                       for k,v in schema['gap_lift_m'].items())
            assert np.allclose(A['hand'][visible,:,0],X[visible,9:11],atol=1.e-5)
            assert np.allclose(A['hand'][visible,:,9],X[visible,23:25],atol=1.e-5)
            assert np.allclose(A['rocker'][visible][:,:,(0,4)],A['blade'][visible],atol=1.e-5)
            assert np.allclose(np.linalg.norm(A['up'][visible],axis=-1),1.,atol=2.e-5)
            dims=schema['boot_dimensions_m']
            forward,up=A['forward'][visible],A['up'][visible]
            middle=X[visible,15:17]+dims['ankle_back']*forward-dims['ankle_up']*up
            assert np.max(abs(middle-A['rocker'][visible,:,2]))<1.e-5
            delta=A['blade'][visible,:,1]-A['blade'][visible,:,0]
            assert np.max(abs(delta-dims['rail']*forward-(dims['tip_lift']-dims['tail_lift'])*up))<1.e-5
    touch=A['contact']&valid[:,None]
    assert np.all(surface[touch]<.0141)
    assert np.all(~A['contact'][A['support']==4])
    palms=A['support']==8
    if palms.any():
        assert schema['support'][8]=='hands' and not A['contact'][palms].any()
        assert valid[palms].all() and not A['knee_ice'][palms].any()
        out['hand_supported_instants']=int(palms.sum())
    seated=A['support']==9
    if seated.any():
        assert schema['support'][9]=='seated' and not A['contact'][seated].any()
        lower=X[seated,11:13,2].min(1)
        assert valid[seated].all() and np.all((lower>.045)&(lower<.16))
        out['seated_instants']=int(seated.sum())
        out['seated_lower_hip_height_m']=measure(lower)
    out['contact_clearance_constraint_m']=measure(surface[touch])
    out['bones_m']={}
    for p,q in [(5,7),(6,8),(7,9),(8,10),(11,13),(12,14),(13,15),(14,16),(5,6),(11,12)]:
        vals=np.linalg.norm(X[valid,p]-X[valid,q],axis=-1)
        out['bones_m'][str(p)+'-'+str(q)]=dict(**measure(vals),minimum=float(vals.min()))
    t=A['trajectory'].astype(float)
    keep=good[1:]&good[:-1]
    ds=np.linalg.norm(np.diff(t,axis=0)[keep],axis=-1)
    distance=ds.sum()
    assert np.isclose(distance,m['horizontal_path_m'],atol=.005)
    out['reintegrated_path_m']=float(distance)
    assert np.all(np.diff(A['distance'][good])>-.001)
    assert np.allclose(np.linalg.norm(A['velocity'][good],axis=1),A['speed'][good],atol=1.e-5)
    assert np.isclose(np.nanmax(A['speed']),m['peak_speed_mps'])
    assert np.isclose(np.max(np.abs(A['time']-np.arange(U)/m['rate_hz'])),0.)
    dims=schema['rink_length_width_radius_m']
    def rim(x):
        q=np.abs(x[visible,...,:2])-np.asarray(dims[:2])*.5+dims[2]
        return np.linalg.norm(np.maximum(0,q),axis=-1)+np.minimum(q.max(-1),0)-dims[2]
    out['rink_boundary_m']=dict(centre_signed_max=float(np.max(rim(A['centre']))),
       rail_signed_max=float(np.max(rim(A['blade']))))
    assert out['rink_boundary_m']['centre_signed_max']<1.,'Check origin or body outside rink'
    if v2 and schema.get('display_window') and schema.get('wall_top_m') is not None:
        window=schema['display_window']['u']
        show=visible.copy()
        show[:window[0]]=False
        show[window[1]+1:]=False
        for key in ('body', 'hand', 'rocker', 'centre'):
            distance=rim(A[key])[show[visible]]
            below=A[key][show,...,2]<=schema['wall_top_m']
            # The fingertips may reach over the boards to rest on the rail.
            assert np.max(distance[below], initial=0.) < 1.e-5, key
    checked=0
    steps_meta=events['steps']
    assert isinstance(steps_meta,dict),'events.steps must be a dictionary'
    has_step_candidates='candidates' in steps_meta
    has_approved_footwork='approved_footwork_table' in steps_meta
    assert has_step_candidates or has_approved_footwork,'events.steps requires candidates or approved_footwork_table'
    step_candidates=steps_meta['candidates'] if has_step_candidates else []
    for record in events['flights']+events['spins']+events['glides']+step_candidates:
        x,y=record['u0'],record['u1']
        assert 0<=x<=record['u']<=y<U
        assert abs((y-x)/m['rate_hz']-record['duration_s'])<1.e-6
        for name in ('start','end','focus'):
            ix=record[name+'_frame']
            assert 0<=ix<F and abs(A['pts'][ix]-record[name+'_pts_s'])<1.e-5
        if record.get('category') in ('jump','hop'):
            flight_support(A,record['category'],x,y)
        checked+=1
    out['event_rows']=checked
    def _safe_in_root(rel):
        assert isinstance(rel,str) and rel,rel
        rp=Path(rel)
        assert not rp.is_absolute() and '..' not in rp.parts and len(rp.parts)>0,rel
        root_res=root.resolve()
        target=(root/rp).resolve()
        assert target.is_relative_to(root_res) and target!=root_res,rel
        return root/rp
    def _sha256_file(p):
        with open(p,'rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
    def _programme_id():
        ids=[]
        if isinstance(schema.get('entity_binding'),dict) and schema['entity_binding'].get('programme_id'):
            ids.append(schema['entity_binding']['programme_id'])
        if isinstance(schema.get('cq_resolution'),dict) and schema['cq_resolution'].get('programme'):
            ids.append(schema['cq_resolution']['programme'])
        if summary.get('programme'):ids.append(summary['programme'])
        if isinstance(summary.get('entity_binding'),dict) and summary['entity_binding'].get('programme_id'):
            ids.append(summary['entity_binding']['programme_id'])
        if not ids:return None
        assert len(set(ids))==1,ids
        return str(ids[0])
    def rows(filename):
        with (root/(filename+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:
            yield from csv.DictReader(f)
    counts={}
    clock=np.full(U,np.nan)
    csv_specs=[('capture',U),('body',U),('hands',2*U),('skates',2*U),('source_frames',F),('cameras',J),
               ('jumps',len(events['flights'])),('spins',len(events['spins']))]
    if has_step_candidates:
        csv_specs.append(('steps',len(step_candidates)))
    else:
        assert not (root/'steps.csv').exists(),'Unexpected steps.csv without steps.candidates'
    csv_specs.append(('glides',len(events['glides'])))
    for name,n in csv_specs:
        count=0
        for r in rows(name):
            if name=='source_frames':
                assert int(r['f'])==count and int(r['j'])==j[count] and int(r['u'])==u[j[count]]
                assert abs(float(r['pts_s'])-A['pts'][count])<1.e-6
                assert int(r['repeat'])==A['repeat'][count]
                if not obs[j[count]]:assert not r['speed_mps'] and not r['centre_x_m']
            elif name=='capture':
                assert int(r['u'])==count and (int(r['primary_f'] or -1)==A['primary_source'][count])
                assert int(r['interpolated'])==int(freq[count]==0)
                if v2:
                    assert int(r['camera_count'])==A['camera_count'][count]
                    assert int(r['continued'])==tail[count]
                    if not good[count]:assert not r['speed_mps'] and not r['centre_x_m']
                if 'capture_rotation' in schema:
                    for key in ('rotation_clock_turns','rotation_clock_rps'):
                        assert bool(r[key])==good[count]
                        if good[count]:assert np.isfinite(float(r[key]))
                    if good[count]:clock[count]=float(r['rotation_clock_turns'])
                    assert bool(r['torso_heading_index'])==valid[count]
                    if valid[count]:
                        q=float(r['torso_heading_index'])
                        assert 0<=q<=1
                        if A['capture_flags'][count]&32768:assert q==0
            elif name=='hands':
                assert int(r['u'])==count//2 and r['side']=='LR'[count%2]
                if not good[count//2]:assert not r['hand_index']
                if not visible[count//2]:assert not r['wrist_x_m']
                else:assert abs(float(r['middle1_y_m'])-A['hand'][count//2,count%2,9,1])<3.e-6
            elif name=='skates':
                assert int(r['u'])==count//2 and r['side']=='LR'[count%2]
                if not good[count//2]:assert not r['roll_out_deg'] and not r['edge']
            count+=1
        assert count==n,(name,count,n)
        counts[name]=count
    if 'capture_rotation' in schema:
        assert clock[good][0]==0
        errors=[abs(clock[e['u1']]-clock[e['u0']]-e['rotation_clock_turns'])
                for e in events['flights']+events['spins']]
        worst=max(errors,default=0.)
        assert worst<1.1e-7
        out['timing']['max_reference_turn_difference']=float(worst)
    if has_approved_footwork:
        fw_rel=steps_meta['approved_footwork_table']
        fw_expected_sha=steps_meta.get('approved_footwork_sha256')
        assert isinstance(fw_expected_sha,str) and len(fw_expected_sha)==64,'Missing or invalid approved_footwork_sha256'
        fw_file=_safe_in_root(fw_rel)
        assert fw_file.is_file(),f'Missing approved footwork table: {fw_rel}'
        fw_sha256=_sha256_file(fw_file)
        assert fw_sha256==fw_expected_sha,(fw_sha256,fw_expected_sha)
        seq_meta=steps_meta.get('sequence')
        assert isinstance(seq_meta,dict),'events.steps.sequence must be a dictionary'
        assert 0<=seq_meta['u0']<=seq_meta['u']<=seq_meta['u1']<U
        assert abs((seq_meta['u1']-seq_meta['u0'])/m['rate_hz']-seq_meta['duration_s'])<1.e-6
        for name in ('start','end','focus'):
            ix=seq_meta[name+'_frame']
            assert 0<=ix<F and abs(A['pts'][ix]-seq_meta[name+'_pts_s'])<1.e-5
        if isinstance(summary.get('step_window'),dict):
            sw=summary['step_window']
            if 'approved_footwork_table' in sw or 'approved_footwork_sha256' in sw:
                assert sw.get('approved_footwork_table')==fw_rel
                assert sw.get('approved_footwork_sha256')==fw_sha256
            assert [sw['u0'],sw['u1']]==[seq_meta['u0'],seq_meta['u1']]
        fw_doc=json.loads(fw_file.read_text(encoding='utf-8-sig'))
        assert isinstance(fw_doc,dict) and isinstance(fw_doc.get('events'),list) and len(fw_doc['events'])>0
        prog_id=_programme_id()
        if 'programme' in fw_doc and prog_id is not None:
            assert fw_doc['programme']==prog_id,(fw_doc['programme'],prog_id)
        if 'version' in fw_doc:
            assert isinstance(fw_doc['version'],str) and len(fw_doc['version'])>=6 and pose_sha256.startswith(fw_doc['version'])
        sb=fw_doc.get('source_binding')
        assert isinstance(sb,dict) and sb,'Missing source_binding in approved footwork table'
        if 'source_result_sha256' in sb:assert sb['source_result_sha256']==pose_sha256
        if 'source_sha256' in sb:assert sb['source_sha256']==schema['source_sha256']
        if 'motion_hz' in sb:assert float(sb['motion_hz'])==float(schema['uniform_hz'])
        if 'step_window_u' in sb:assert sb['step_window_u']==[seq_meta['u0'],seq_meta['u1']]
        if 'source_frames_sha256' in sb:assert sb['source_frames_sha256']==_sha256_file(root/'source_frames.csv')
        if 'skates_sha256' in sb:assert sb['skates_sha256']==_sha256_file(root/'skates.csv')
        if 'filters_sha256' in sb and (root/'research_selection.csv').is_file():
            assert sb['filters_sha256']==_sha256_file(root/'research_selection.csv')
        media_meta=((schema.get('camera_model') or {}).get('media') or {})
        src_offset=sb.get('source_frame_offset')
        if src_offset is not None and 'source_frame_interval' in media_meta:
            assert int(src_offset)==int(media_meta['source_frame_interval'][0])
        disp_u0=schema['display_window']['u'][0] if schema.get('display_window') else None
        basis_top=fw_doc.get('step_window_basis')
        basis_sb=sb.get('step_window_basis')
        if basis_top is not None and basis_sb is not None:
            assert basis_top==basis_sb,(basis_top,basis_sb)
        sw_basis=basis_top if basis_top is not None else basis_sb
        assert sw_basis in (None,'full_span_u','center_u'),f'Unsupported step_window_basis: {sw_basis!r}'
        main_cnt=basic_cnt=obs_cnt=0
        for rec in fw_doc['events']:
            assert isinstance(rec,dict)
            for req_k in ('identity','kind','layer','foot','direction','start_u','u','end_u',
                          'start_frame','frame','end_frame','duration_s','in_registered_step_sequence',
                          'execution','track_reading','video_reading'):
                assert req_k in rec,req_k
            assert rec['layer'] in ('main','basic','observation'),rec['layer']
            assert isinstance(rec['in_registered_step_sequence'],bool)
            assert isinstance(rec['execution'],dict) and 'grade' in rec['execution']
            assert isinstance(rec['track_reading'],dict) and 'status' in rec['track_reading']
            assert isinstance(rec['video_reading'],dict) and 'status' in rec['video_reading']
            su,umid,eu=int(rec['start_u']),int(rec['u']),int(rec['end_u'])
            sf,fmid,ef=int(rec['start_frame']),int(rec['frame']),int(rec['end_frame'])
            assert 0<=su<=umid<=eu<U,(su,umid,eu)
            assert 0<=sf<=fmid<=ef<F,(sf,fmid,ef)
            assert int(u[j[sf]])==su and int(u[j[fmid]])==umid and int(u[j[ef]])==eu
            assert abs((eu-su)/m['rate_hz']-float(rec['duration_s']))<1.e-6
            if disp_u0 is not None:
                assert abs(float(rec['t_start_s'])-(su-disp_u0)/m['rate_hz'])<1.e-6
                assert abs(float(rec['t_prog_s'])-(umid-disp_u0)/m['rate_hz'])<1.e-6
                assert abs(float(rec['t_end_s'])-(eu-disp_u0)/m['rate_hz'])<1.e-6
            if src_offset is not None:
                off=int(src_offset)
                assert int(rec['start_source_frame'])==sf+off
                assert int(rec['source_frame'])==fmid+off
                assert int(rec['end_source_frame'])==ef+off
            if 'start_pts' in rec and 'source_pts' in rec and 'end_pts' in rec:
                assert rec['start_pts']<=rec['source_pts']<=rec['end_pts']
            if sw_basis=='center_u':
                assert rec['in_registered_step_sequence']==(seq_meta['u0']<=umid<=seq_meta['u1']),(
                    'center_u step_window_basis mismatch',(su,umid,eu),(seq_meta['u0'],seq_meta['u1']))
            elif rec['in_registered_step_sequence']:
                assert seq_meta['u0']<=su and eu<=seq_meta['u1'],(
                    'full_span_u step_window_basis mismatch',(su,umid,eu),(seq_meta['u0'],seq_meta['u1']))
            if rec.get('speed_kmh') is not None:
                assert np.isfinite(float(rec['speed_kmh'])) and float(rec['speed_kmh'])>=0.
            if rec.get('xy_m') is not None:
                assert len(rec['xy_m'])==2 and np.isfinite(rec['xy_m']).all()
            is_obs=bool(rec.get('review_only')) or rec['identity']=='observation' or rec['layer']=='observation'
            if is_obs:
                assert rec['identity']=='observation'
                assert isinstance(rec.get('observation_zh'),str) and rec['observation_zh']
                assert isinstance(rec.get('observation_en'),str) and rec['observation_en']
                obs_cnt+=1
            elif rec['layer']=='basic':
                assert bool(rec.get('is_basic_step')) is True
                basic_cnt+=1
            else:
                assert bool(rec.get('is_basic_step')) is False
                main_cnt+=1
        for seq_key in ('one_foot_sequences','all_one_foot_sequences'):
            for item in fw_doc.get(seq_key,[]):
                u0_s,u1_s=int(item['u_range'][0]),int(item['u_range'][1])
                assert 0<=u0_s<=u1_s<U
                assert item['start_pts']<=item['source_pts'][0]<=item['source_pts'][1]<=item['end_pts']
                if item.get('mean_kmh') is not None:
                    assert np.isfinite(float(item['mean_kmh'])) and float(item['mean_kmh'])>=0.
        counts['approved_footwork']=len(fw_doc['events'])
        out['approved_footwork']=dict(
            table=fw_rel,sha256=fw_sha256,total=len(fw_doc['events']),
            main=main_cnt,basic=basic_cnt,observation=obs_cnt,
            **({'step_window_basis':sw_basis} if sw_basis is not None else {}))
    legacy_sel_cols={
        'u','seconds','primary_source','flags','camera_count','observed',
        'single_view_clear_of_cut','full_velocity_window','pose_screen',
        'velocity_screen','reviewed_support',
        *(f'{s}_{nm}' for s in 'LR' for nm in (
            'foot_screen','steady_contact','classified','boot_evidence',
            'ankle_evidence','boot_prefers_fit','ankle_prefers_fit',
            'shift_gt_residual','forward_stable','edge_evidence',
            'stress_stable','edge_screen','glide_screen')),
    }
    legacy_def_keys={
        'sha256','derivative_radius_samples','stance_radius_samples',
        'stress_available','usage','single_view_clear_of_cut',
        'velocity_screen','pose_screen','foot_screen','steady_contact',
        'edge_evidence','edge_screen','glide_screen','summary',
    }
    has_usage_artifacts=any((root/rel).exists() for rel in (
        'validation/research_usage.json','validation/research_values.csv',
        'validation/research_runs.csv','validation/research_events.csv'))
    has_schema_rbinding=('research' in schema) or ('research_scope' in schema)
    has_secondary_rbinding=(
        isinstance(summary.get('research'),dict)
        or isinstance(summary.get('research_scope'),dict)
        or isinstance(events.get('research'),dict)
        or isinstance(events.get('research_scope'),dict)
    )
    if (
        (root/'research_selection.csv').exists()
        or has_schema_rbinding
        or has_secondary_rbinding
        or has_usage_artifacts
    ):
        assert not ((has_schema_rbinding or has_secondary_rbinding) and has_usage_artifacts),(
            'Conflicting schema research/research_scope and validation/research_usage bindings')
        if has_usage_artifacts:
            assert (root/'validation/research_usage.json').is_file(),'Missing validation/research_usage.json'
        rmeta=None
        rmeta_key=None
        for rkey in ('research','research_scope'):
            if rkey in schema:
                rval=schema[rkey]
                assert isinstance(rval,dict) and rval,f'schema.{rkey} must be a non-empty dictionary'
                if rmeta is None:
                    rmeta=rval;rmeta_key=rkey
                else:
                    for ck in ('pose_sha256','selection_sha256','definitions_sha256','selection','definitions'):
                        assert rval.get(ck)==rmeta.get(ck),(rkey,ck)
        if rmeta is None and has_secondary_rbinding:
            raise ValueError('Missing schema.research / schema.research_scope binding while summary or events binding is present')
        if rmeta is not None:
            for holder_name,holder in (('summary',summary),('events',events)):
                for rkey in ('research','research_scope'):
                    if rkey in holder and not (holder_name=='events' and rkey=='research_scope' and isinstance(holder[rkey],str)):
                        hval=holder[rkey]
                        assert isinstance(hval,dict) and hval,(holder_name,rkey)
                        for ck in ('pose_sha256','selection_sha256','definitions_sha256',
                                   'capture_sha256','skates_sha256','frame_map_sha256','camera_sha256'):
                            if ck in rmeta or ck in hval:
                                assert hval.get(ck)==rmeta.get(ck),(holder_name,rkey,ck)
                        for pk in ('selection','definitions','capture','skates','frame_map','camera'):
                            if pk in hval and pk in rmeta:
                                assert hval[pk]==rmeta[pk],(holder_name,rkey,pk)
        sel_rel=rmeta.get('selection','research_selection.csv') if rmeta else 'research_selection.csv'
        def_rel=rmeta.get('definitions','validation/selection.json') if rmeta else 'validation/selection.json'
        sel_file=_safe_in_root(sel_rel)
        def_file=_safe_in_root(def_rel)
        assert sel_file.is_file() and def_file.is_file()
        sel_sha256=_sha256_file(sel_file)
        def_sha256=_sha256_file(def_file)
        sieve=get(def_rel)
        has_filtered_tables=(
            isinstance(sieve.get('filtered_capture_columns'),dict)
            and bool(sieve['filtered_capture_columns'])
            and isinstance(sieve.get('filtered_skate_columns'),dict)
            and bool(sieve['filtered_skate_columns'])
        )
        if 'sha256' in sieve:assert sieve['sha256']==schema['source_sha256']
        if 'captures' in sieve:assert int(sieve['captures'])==U
        if 'rows' in sieve:assert int(sieve['rows'])==U
        if rmeta is not None:
            assert ('quantities' in sieve) or has_filtered_tables
            assert rmeta['pose_sha256']==pose_sha256
            assert rmeta['selection_sha256']==sel_sha256
            assert rmeta['definitions_sha256']==def_sha256
            if 'pose_sha256' in sieve:assert sieve['pose_sha256']==pose_sha256
            if 'selection_sha256' in sieve:assert sieve['selection_sha256']==sel_sha256
        coverage=sieve['summary']
        tested=0
        with sel_file.open('r',encoding='utf-8-sig',newline='') as sf:
            rs_reader=csv.DictReader(sf)
            rs_fields=list(rs_reader.fieldnames or ())
            rs_rows=list(rs_reader)
        assert len(rs_rows)==U
        for n,row in enumerate(rs_rows):
            assert int(row['u'])==n and int(row['observed'])==valid[n]
            assert (int(row['primary_source']) if row.get('primary_source','')!='' else -1)==A['primary_source'][n]
            if 'seconds' in row:assert abs(float(row['seconds'])-A['time'][n])<1.e-6
            if int(row['velocity_screen']):
                radius=sieve['derivative_radius_samples']
                assert n>=radius and n+radius<U
                q=slice(n-radius,n+radius+1)
                assert (valid[q]&(freq[q]==1)).all()
                assert int(row['pose_screen']) and int(row['full_velocity_window'])
            for leg,c in enumerate('LR'):
                assert (int(row[c+'_classified'])!=0)==(valid[n] and A['edge'][n,leg] in (1,2))
                if int(row[c+'_glide_screen']):
                    assert int(row[c+'_edge_screen']) and A['speed'][n]>.74999
                    tested+=1
                if int(row[c+'_edge_screen']):
                    assert int(row[c+'_edge_evidence']) and int(row[c+'_steady_contact'])
                    if sieve['stress_available']:assert int(row[c+'_stress_stable'])
                    margin=sieve.get('stance_radius_samples',1)
                    assert margin<=n<U-margin and A['contact'][n-margin:n+margin+1,leg].all()
        assert tested==coverage['glide_screen']
        has_use_cols=any(k.startswith(('use_','why_')) for k in rs_fields)
        has_quantities=isinstance(sieve.get('quantities'),dict)
        has_sha12='pose_sha12' in rs_fields
        extra_sel=set(rs_fields)-legacy_sel_cols
        extra_def=set(sieve.keys())-legacy_def_keys
        if has_usage_artifacts:
            assert not has_use_cols and not has_quantities
            usage=get('validation/research_usage.json')
            assert isinstance(usage,dict) and usage
            prog_id=_programme_id()
            assert isinstance(usage.get('program'),str) and usage['program'] and usage['program']==prog_id,(
                usage.get('program'),prog_id)
            ver_u=usage.get('version')
            assert isinstance(ver_u,str) and len(ver_u)>=6 and pose_sha256.startswith(ver_u),ver_u
            if isinstance(summary.get('source'),dict) and summary['source'].get('master_sha256') and 'source' in usage:
                assert usage['source']==summary['source']['master_sha256']
            val_file=_safe_in_root('validation/research_values.csv')
            runs_file=_safe_in_root('validation/research_runs.csv')
            evs_file=_safe_in_root('validation/research_events.csv')
            assert val_file.is_file() and runs_file.is_file() and evs_file.is_file()
            val_sha256=_sha256_file(val_file)
            runs_sha256=_sha256_file(runs_file)
            evs_sha256=_sha256_file(evs_file)
            assert usage.get('pose_sha256')==pose_sha256
            assert usage.get('selection_sha256')==sel_sha256
            assert usage.get('definitions_sha256')==def_sha256
            assert usage.get('values_sha256')==val_sha256
            assert usage.get('runs_sha256')==runs_sha256
            assert usage.get('events_sha256')==evs_sha256
            mvs=usage.get('map_value_to_screen')
            assert isinstance(mvs,dict) and mvs
            with val_file.open('r',encoding='utf-8-sig',newline='') as vf:
                v_reader=csv.DictReader(vf)
                v_fields=list(v_reader.fieldnames or ())
                v_rows=list(v_reader)
            assert len(v_rows)==U and 'u' in v_fields
            val_metric_cols=[c for c in v_fields if c not in ('u','display_k','master_A','shot','seconds','display_s')]
            assert set(val_metric_cols)==set(mvs.keys())
            assert all(scr in rs_fields for scr in mvs.values())
            int_suffixes=('_near_ice','_edge_code','_tendency','_steady_contact','_edge_sign')
            v_counts={col:0 for col in mvs}
            for n,vrow in enumerate(v_rows):
                assert int(vrow['u'])==n
                if 'seconds' in vrow:assert abs(float(vrow['seconds'])-A['time'][n])<1.e-6
                srow=rs_rows[n]
                for sk in ('display_k','master_A','shot','display_s'):
                    if sk in vrow and sk in srow:assert vrow[sk]==srow[sk],(n,sk)
                ready_u=bool(valid[n] and A['camera_count'][n]==1 and A['primary_source'][n]>=0)
                for vcol,scol in mvs.items():
                    sflag=srow[scol]
                    assert sflag in ('0','1'),(n,scol,sflag)
                    cell=vrow[vcol]
                    if sflag=='1':
                        assert ready_u,(n,vcol)
                        assert cell!='' and np.isfinite(float(cell)),(n,vcol,cell)
                        if vcol.endswith(int_suffixes):
                            assert float(int(cell))==float(cell),(n,vcol,cell)
                        v_counts[vcol]+=1
                    else:
                        assert cell=='',(n,vcol,cell)
            if 'counts' in usage:assert usage['counts']==v_counts
            with runs_file.open('r',encoding='utf-8-sig',newline='') as rf:
                for rrow in csv.DictReader(rf):
                    mcol=rrow['metric']
                    assert mcol in mvs,mcol
                    scr=mvs[mcol]
                    u0_r,u1_r,n_r=int(rrow['u0']),int(rrow['u1']),int(rrow['n'])
                    assert 0<=u0_r<=u1_r<U and n_r==u1_r-u0_r+1
                    assert abs(float(rrow['elapsed_s'])-(u1_r-u0_r)/m['rate_hz'])<1.e-6
                    shot0=rs_rows[u0_r].get('shot')
                    rvals=[]
                    for uu in range(u0_r,u1_r+1):
                        assert rs_rows[uu][scr]=='1' and rs_rows[uu].get('shot')==shot0,(mcol,uu)
                        rvals.append(float(v_rows[uu][mcol]))
                    assert abs(float(rrow['mean'])-float(np.mean(rvals)))<1.e-4
                    assert abs(float(rrow['minimum'])-float(np.min(rvals)))<1.e-4
                    assert abs(float(rrow['maximum'])-float(np.max(rvals)))<1.e-4
            with evs_file.open('r',encoding='utf-8-sig',newline='') as ef:
                e_reader=csv.DictReader(ef)
                e_prefixes=[c[:-2] for c in (e_reader.fieldnames or ()) if c.endswith('_n')]
                for erow in e_reader:
                    u0_e,u1_e,n_e=int(erow['u0']),int(erow['u1']),int(erow['n'])
                    assert 0<=u0_e<=u1_e<U and n_e==u1_e-u0_e+1
                    for pfx in e_prefixes:
                        assert pfx in mvs,pfx
                        k_n=int(erow[pfx+'_n'])
                        act_n=sum(1 for uu in range(u0_e,u1_e+1) if v_rows[uu][pfx]!='')
                        assert k_n==act_n,(erow.get('id'),pfx,k_n,act_n)
                        m_key=pfx+'_mean'
                        if m_key in erow:
                            if k_n==n_e and n_e>0:
                                assert erow[m_key]!='' and np.isfinite(float(erow[m_key]))
                            else:
                                assert erow[m_key]==''
            out['research_selection_binding']=dict(
                format='research_usage_v2',program=usage['program'],version=ver_u,
                pose_sha256=pose_sha256,selection_sha256=sel_sha256,
                definitions_sha256=def_sha256,values_sha256=val_sha256,
                runs_sha256=runs_sha256,events_sha256=evs_sha256,
                quantities=len(mvs))
        elif rmeta is not None or has_use_cols or has_quantities or has_filtered_tables or has_sha12 or extra_sel or extra_def:
            if has_filtered_tables and not has_use_cols and not has_quantities:
                assert rmeta is not None,(
                    'Missing schema.research / schema.research_scope binding for screened_tables selection artifacts')
                assert sieve.get('trial') is False and sieve.get('stress_available') is True
                assert isinstance(sieve.get('stress_cases'),dict) and len(sieve['stress_cases'])==12
                if 'columns' in sieve:assert len(rs_fields)==int(sieve['columns'])
                prog_id=_programme_id()
                if 'programme' in sieve and prog_id is not None:
                    assert sieve['programme']==prog_id,(sieve['programme'],prog_id)
                if has_approved_footwork and 'selection_version' in sb and 'version' in sieve:
                    assert sb['selection_version']==sieve['version']
                cap_rel=rmeta.get('capture','capture.csv')
                sk_rel=rmeta.get('skates','skates.csv')
                fm_rel=rmeta.get('frame_map','source_frames.csv')
                cm_rel=rmeta.get('camera','cameras.csv')
                cap_file=_safe_in_root(cap_rel)
                sk_file=_safe_in_root(sk_rel)
                fm_file=_safe_in_root(fm_rel)
                cm_file=_safe_in_root(cm_rel)
                assert cap_file.is_file() and sk_file.is_file() and fm_file.is_file() and cm_file.is_file()
                cap_sha256=_sha256_file(cap_file)
                sk_sha256=_sha256_file(sk_file)
                fm_sha256=_sha256_file(fm_file)
                cm_sha256=_sha256_file(cm_file)
                for dk,actual in [('capture_sha256',cap_sha256),('skates_sha256',sk_sha256),
                                  ('frame_map_sha256',fm_sha256),('camera_sha256',cm_sha256)]:
                    assert rmeta.get(dk)==actual and sieve.get(dk)==actual,(dk,rmeta.get(dk),sieve.get(dk),actual)
                with cap_file.open('r',encoding='utf-8-sig',newline='') as cf:
                    cap_rows=list(csv.DictReader(cf))
                with sk_file.open('r',encoding='utf-8-sig',newline='') as kf:
                    sk_rows=list(csv.DictReader(kf))
                assert len(cap_rows)==U and len(sk_rows)==2*U
                for n,(cap_r,sel_r) in enumerate(zip(cap_rows,rs_rows)):
                    sk_l,sk_r=sk_rows[2*n],sk_rows[2*n+1]
                    assert int(sel_r['u'])==n and cap_r['u']==sel_r['u'] and sk_l['u']==cap_r['u'] and sk_r['u']==cap_r['u']
                    assert (sk_l['side'],sk_r['side'])==('L','R')
                    assert cap_r['motion_s']==sel_r['seconds'] and sel_r['flags']==cap_r['flags']
                    assert sel_r['camera_count']==cap_r['camera_count']
                    assert int(cap_r['primary_f'] or -1)==int(sel_r['primary_source'])
                screen_tags=[c[:-7] for c in rs_fields if c.endswith('_screen')]
                assert len(screen_tags)>0
                smasks={}
                for tag in screen_tags:
                    sc_c,st_c,wh_c=tag+'_screen',tag+'_state',tag+'_why'
                    assert st_c in rs_rows[0] and wh_c in rs_rows[0],tag
                    arr=np.empty(U,bool)
                    for n,r in enumerate(rs_rows):
                        fl=r[sc_c]
                        assert fl in ('0','1') and (fl=='1')==(r[st_c]=='observed') and (fl=='1')==(not r[wh_c]),(tag,n)
                        arr[n]=(fl=='1')
                    smasks[tag]=arr
                    if tag in coverage:
                        assert int(arr.sum())==int(coverage[tag]),(tag,int(arr.sum()),coverage[tag])
                shots_u=[r['shot'] for r in rs_rows]
                rad_cfg=sieve.get('complete_same_shot_radius') or {}
                fs_deps=[
                    ('trajectory',('pose',),9),('velocity',('pose',),10),('acceleration',('pose',),15),
                    ('vertical_velocity',('pose',),6),('speed',('velocity',),0),
                    ('curvature',('velocity','acceleration'),0),('torso_rpm',('torso_heading',),8),
                    ('clock_rps',('torso_heading',),6),('support',('L_contact','R_contact'),0),
                    ('flight',('L_contact','R_contact'),0),
                    *(item for s in 'LR' for item in (
                        (s+'_blade_velocity',(s+'_foot',),4),(s+'_yaw_rate',(s+'_heading',),5),
                        (s+'_contact',(s+'_foot',),0),(s+'_travel',(s+'_blade_velocity',s+'_heading'),0),
                        (s+'_lateral_velocity',(s+'_travel',),0),(s+'_lateral_velocity',(s+'_contact',s+'_heading'),4),
                        (s+'_edge',(s+'_contact',s+'_heading'),4),(s+'_edge',(s+'_roll',s+'_blade_velocity'),0),
                        (s+'_roll',(s+'_ankle',s+'_foot',s+'_pitch',s+'_heading'),0),
                        (s+'_glide',(s+'_edge',s+'_lateral_velocity','speed'),0),
                    )),
                ]
                for child,parents,def_r in fs_deps:
                    if child not in smasks or any(p not in smasks for p in parents):continue
                    rad=int(rad_cfg.get(child,def_r)) if def_r>0 else 0
                    for n in np.flatnonzero(smasks[child]):
                        n=int(n)
                        assert n>=rad and n+rad<U,(child,n,rad)
                        sh0=shots_u[n]
                        assert all(shots_u[t]==sh0 and all(smasks[p][t] for p in parents) for t in range(n-rad,n+rad+1)),(child,n)
                str_cols={'support','phase','L_edge','R_edge','edge'}
                int_cols={'flight_id','L_contact','R_contact','contact','travel_direction','knee_ice'}
                def _chk_cell(cname,raw):
                    assert raw!='',cname
                    if cname in str_cols:
                        if cname in ('L_edge','R_edge','edge'):assert raw in ('inside','outside'),(cname,raw)
                    else:
                        fv=float(raw)
                        assert np.isfinite(fv),(cname,raw)
                        if cname in int_cols:assert float(int(raw))==fv,(cname,raw)
                fcc=sieve['filtered_capture_columns']
                fsc=sieve['filtered_skate_columns']
                for col,tag in fcc.items():
                    use=smasks[tag]
                    for n in np.flatnonzero(use):
                        rec=cap_rows[int(n)]
                        assert rec['calibrated']=='1' and rec['observations']=='1' and rec['camera_count']=='1',(col,n)
                        _chk_cell(col,rec[col])
                for s_i,s in enumerate('LR'):
                    srecs=sk_rows[s_i::2]
                    for col,btag in fsc.items():
                        tag=btag if btag=='cumulative_distance' else f'{s}_{btag}'
                        use=smasks[tag]
                        for n in np.flatnonzero(use):
                            rec=srecs[int(n)]
                            assert rec['calibrated']=='1' and rec['observations']=='1' and rec['camera_count']=='1',(s,col,n)
                            _chk_cell(col,rec[col])
                out['research_selection_binding']=dict(
                    format='screened_tables_v2',
                    **({'binding_key':rmeta_key} if rmeta_key!='research' else {}),
                    pose_sha256=pose_sha256,selection_sha256=sel_sha256,
                    definitions_sha256=def_sha256,capture_sha256=cap_sha256,
                    skates_sha256=sk_sha256,frame_map_sha256=fm_sha256,camera_sha256=cm_sha256,
                    screens=len(screen_tags),capture_fields=len(fcc),skate_fields_per_side=len(fsc))
            else:
                assert rmeta is not None and has_use_cols and has_quantities,(
                    'Missing or incomplete schema.research / schema.research_scope binding for non-legacy selection artifacts')
                if has_approved_footwork and 'selection_version' in sb and 'version' in sieve:
                    assert sb['selection_version']==sieve['version']
                quantities=sieve['quantities']
                assert {k[4:] for k in rs_rows[0] if k.startswith('use_')}==set(quantities)
                owners={}
                for qk,qspec in quantities.items():
                    for col in qspec['fields']:
                        assert col not in owners,col
                        owners[col]=qk
                q_counts={qk:0 for qk in quantities}
                pose_sha12=pose_sha256[:12]
                has_cal_col='calibration' in rs_rows[0]
                int_suffixes=('_near_ice','_edge_code','_tendency')
                for n,row in enumerate(rs_rows):
                    if has_sha12:assert row['pose_sha12']==pose_sha12
                    ready=bool(
                        valid[n] and A['camera_count'][n]==1 and A['primary_source'][n]>=0
                        and row['pose_screen']=='1'
                        and (not has_cal_col or row['calibration'] in ('supported','conditional'))
                    )
                    for qk,qspec in quantities.items():
                        uflag=row['use_'+qk]
                        assert uflag in ('0','1') and bool(row['why_'+qk])==(uflag=='0'),(n,qk)
                        assert ready or uflag=='0',(n,qk)
                        if uflag=='1':
                            q_counts[qk]+=1
                            for col in qspec['fields']:
                                assert row[col]!='' and np.isfinite(float(row[col])),(n,col)
                                if col.endswith(int_suffixes):
                                    assert float(int(row[col]))==float(row[col]),(n,col)
                        else:
                            for col in qspec['fields']:
                                assert row[col]=='',(n,col)
                    assert row['velocity_screen']==row['use_velocity']
                    for c in 'LR':
                        assert row[c+'_edge_screen']==row['use_'+c+'_edge']
                if 'counts' in sieve:assert sieve['counts']==q_counts
                win_cfg=sieve.get('windows') or sieve.get('stencils') or {}
                spec_cfg=sieve.get('stencils_special') or win_cfg
                for derived,parent,default_r in [('velocity','centre',19),('vertical_velocity','centre',10),
                        ('acceleration','centre',28),('rps','heading',14)]:
                    if derived not in quantities or parent not in quantities:continue
                    rad=int(win_cfg[derived][1]) if derived in win_cfg else default_r
                    for n,row in enumerate(rs_rows):
                        if row['use_'+derived]=='1':
                            assert n>=rad and n+rad<U
                            sid=row['shot_id']
                            assert all(rs_rows[t]['use_'+parent]=='1' and rs_rows[t]['shot_id']==sid for t in range(n-rad,n+rad+1)),(derived,n)
                c_rad=int(spec_cfg['contact'][1]) if 'contact' in spec_cfg else 2
                e_rad=int(spec_cfg['edge'][1]) if 'edge' in spec_cfg else 7
                for c in 'LR':
                    e_col=quantities[c+'_edge']['fields'][0] if (c+'_edge') in quantities else (c+'_edge_code')
                    for n,row in enumerate(rs_rows):
                        if row.get('use_'+c+'_contact')=='1':
                            assert n>=c_rad and n+c_rad<U and all(rs_rows[t][c+'_rail_input']=='1' for t in range(n-c_rad,n+c_rad+1))
                        if row.get('use_'+c+'_edge')=='1':
                            sid=row['shot_id']
                            assert row['use_velocity']=='1' and row[c+'_near_ice']=='1' and row[e_col] in ('1','2')
                            assert n>=e_rad and n+e_rad<U and all(rs_rows[t][c+'_rail_input']=='1' and rs_rows[t]['shot_id']==sid for t in range(n-e_rad,n+e_rad+1))
                if 'interval_evidence' in sieve:
                    ie=sieve['interval_evidence']
                    if isinstance(ie,dict):
                        for ikey in ('departure_return','aspect_return'):
                            for item in ie.get(ikey,[]):
                                u0,u1=item['u']
                                f0,f1=item['f']
                                assert 0<=u0<u1<U and 0<=f0<f1<F
                                if item.get('use_interval'):
                                    el=item.get('elapsed_s')
                                    assert el is not None and np.isfinite(float(el)) and float(el)>0.
                                    assert abs((u1-u0)/m['rate_hz']-float(el))<1.e-6
                                    assert not item.get('why')
                                else:
                                    assert item.get('elapsed_s') is None and bool(item.get('why'))
                    elif isinstance(ie,list):
                        for item in ie:
                            assert isinstance(item,dict)
                            u0,u1=item['u']
                            f0,f1=item['f']
                            assert 0<=u0<u1<U and 0<=f0<f1<F
                            if 'hypothesis_bracket_s' in item:
                                b0,b1=item['hypothesis_bracket_s']
                                assert np.isfinite(b0) and np.isfinite(b1) and 0.<=b0<=b1
                            assert not any(k!='use_statistic' and (k.startswith('use_') or k=='approved') for k in item)
                            assert item.get('use_statistic') is False
                            assert item.get('elapsed_s') is None and isinstance(item.get('reason'),str) and item['reason']
                    else:
                        raise AssertionError(f'Unsupported interval_evidence type: {type(ie).__name__}')
                out['research_selection_binding']=dict(
                    **({'binding_key':rmeta_key} if rmeta_key!='research' else {}),
                    pose_sha256=pose_sha256,selection_sha256=sel_sha256,
                    definitions_sha256=def_sha256,quantities=len(quantities))
        counts['research_selection']=U
        eo_blade_uv=A['blade_uv']
        if cam_kind=='ankara_zf6pub' and (freq==0).any():
            covered=np.flatnonzero(freq>0)
            grid=np.arange(U)
            left=np.clip(np.searchsorted(covered,grid,side='right')-1,0,len(covered)-1)
            right=np.minimum(left+1,len(covered)-1)
            alpha=((grid-covered[left])/np.maximum(1,covered[right]-covered[left]))[:,None,None,None]
            packed=A['blade'][covered[left]]*(1.-alpha)+A['blade'][covered[right]]*alpha
            eo_blade_uv=A['blade_uv'].copy()
            eo_blade_uv[obs]=_independent_project(packed).reshape(-1,2,2,2)
        classified=0
        for n,row in enumerate(rows('edge_observability')):
            k,side=divmod(n,2)
            assert int(row['j'])==k and int(row['u'])==u[k] and int(row['source_frame'])==f[k]
            assert row['side']=='LR'[side]
            if int(row['classified']):
                assert A['edge'][u[k],side] in (1,2)
                delta=[]
                for landmark in ['tail','pick','boot','ankle']:
                    a,b=[np.array([float(row[f'{landmark}_{kind}_{c}_px']) for c in 'xy']) for kind in ['original','mirror']]
                    delta.append(np.linalg.norm(a-b))
                    assert abs(delta[-1]-float(row[landmark+'_shift_px']))<.0002
                    if landmark in ('tail','pick'):
                        assert np.linalg.norm(a-eo_blade_uv[k,side,int(landmark=='pick')])<.05
                assert abs(max(delta[:2])-float(row['steeldiff_px']))<.0002
                classified+=1
            else:assert not row['ankle_mirror_x_px']
        assert n+1==2*J
        assert classified==get('validation/edge_observability.json')['view_foot_rows']
        counts['edge_observability']=n+1
    if (root/'support_sensitivity.csv').exists():
        ss=get('validation/support_sensitivity.json')
        assert ss['source']==schema['source_sha256'] and ss['identical_baseline_decoding']
        tags=list(ss['params_L_R_transition'])
        assert len(tags)==ss['count']
        votes=0
        for n,row in enumerate(rows('support_sensitivity')):
            assert int(row['u'])==n and int(row['observed'])==valid[n]
            ref=int(A['contact'][n,0])+2*int(A['contact'][n,1])
            assert int(row['base_contact'])==ref
            vals=[int(row[k])for k in tags]
            assert int(row['contact_equal'])==vals.count(ref)
            assert int(row['L_contact_count'])==sum(x in (1,3) for x in vals)
            assert int(row['R_contact_count'])==sum(x in (2,3) for x in vals)
            votes+=int(bool(valid[n]) and vals.count(ref)==len(tags))
        assert votes==ss['accepted_all_equal'] and n+1==U
        footwork=list(rows('step_sensitivity'))
        assert len(footwork)==len(events['steps']['candidates'])
        for rec,row in zip(events['steps']['candidates'],footwork):
            assert row['id']==rec['id'] and int(row['u'])==rec['u']
            shifts=[abs(int(row[k+'_shift_u']))for k in tags if row[k+'_shift_u']]
            assert len(shifts)==int(row['match_count'])==ss['matched'][row['id']]
            if shifts:assert max(shifts)<=ss['tolerance_u'] and abs(max(shifts)/m['rate_hz']-float(row['max_shift_s']))<1.e-6
        assert sum(int(r['all_matched']) for r in footwork)==ss['all_events']['all_matched']
        counts.update(support_sensitivity=U,step_sensitivity=len(footwork))
    if (root/'automatic/pose.npz').is_file():
        test=get('validation/review_effect.json')
        assert test['sha256']==schema['source_sha256']
        assert get('automatic/schema.json')['source_sha256']==test['sha256']
        with np.load(root/'automatic/pose.npz',allow_pickle=False)as f:B=dict(f)
        assert set(A)==set(B)
        assert np.all(B['review_support']==-1)
        for field in ['camera_R','camera_centre','camera_focal','camera_distortion','box','primary_source','time','view_to_capture']:
            assert np.array_equal(A[field],B[field],equal_nan=True)
        assert not get('automatic/events.json')['source_graphics']
        assert not any(q['timing_reviewed']for q in get('automatic/events.json')['flights'])
        d=np.linalg.norm(A['centre']-B['centre'],axis=1)
        assert test['support_mismatch']==int((valid&(A['support']!=B['support'])).sum())
        for n,row in enumerate(rows('review_effect')):
            assert int(row['u'])==n and int(row['observed'])==valid[n]
            assert int(row['auto_support'])==B['support'][n]
            if valid[n]:
                assert abs(float(row['centre_shift_m'])-d[n])<1.e-6
                assert abs(float(row['speed_difference_mps'])-abs(B['speed'][n]-A['speed'][n]))<1.e-6
            else:assert not row['centre_shift_m']
        assert n+1==U
        counts['review_effect']=U
    if (root/'variants.npz').is_file():
        test=get('validation/replication.json')
        with np.load(root/'variants.npz',allow_pickle=False)as f:V=dict(f)
        assert test['sha256']==schema['source_sha256']==str(V['sha256'])
        data=list(rows('replication'))
        assert set(r['case']for r in data)==set(test['cases'])
        for label,stats in test['cases'].items():
            mask=label+'_'
            B={k[len(mask):]:v for k,v in V.items()if k.startswith(mask)}
            u=B['u']
            assert str(B['sha256'])==stats['sha256']
            assert (np.diff(u)>0).all() and valid[u].all()
            if label=='rerun':assert np.array_equal(u,np.flatnonzero(valid))
            z=[r for r in data if r['case']==label]
            assert len(u)==len(z)==stats['count']
            assert all(int(r['u'])==i and int(r['primary_f'])==A['primary_source'][i]for r,i in zip(z,u))
            delta=B['centre']-A['centre'][u]
            centre=np.linalg.norm(delta,axis=1)
            relative=np.linalg.norm(B['body']-A['body'][u]-delta[:,None],axis=2).mean(1)
            speed=np.abs(B['speed']-A['speed'][u])
            knee=np.abs(B['knee']-A['knee'][u])
            alert=(centre>.1)|(speed>.5)|(knee.max(1)>25)
            for k,expected in [('centre_m',centre),('relative_mean_m',relative),('speed_mps',speed),
                ('L_knee_deg',knee[:,0]),('R_knee_deg',knee[:,1]),('body_alert',alert),
                ('support_change',A['support'][u]!=B['support'])]:
                assert np.allclose([float(x[k])for x in z],expected,atol=1.e-6,rtol=0),(label,k)
            assert alert.sum()==stats['review_body']
        counts['replication']=len(data)
    if (root/'boundary_refits.csv').is_file():
        test=get('validation/boundary.json')
        assert test['sha256']==schema['source_sha256']
        data=list(rows('boundary_refits'))
        assert len(data)==test['rows']==sum(len(r['trials'])for r in test['events'])
        ordered=[r for ev in test['events']for r in ev['trials']]
        for row,g in zip(data,ordered):
            assert row['code']==g['code'] and int(row['case'])==g['case']
            for field in ['duration_s','center_rise_m','chord_rise_m','rotation_turns','air_horizontal_m',
                          'apex_height_m','start_height_m','end_height_m','fixed_rotation_turns','fixed_rise_m']:
                assert abs(float(row[field])-float(g[field]))<1.e-6
            l,r=g['launch_u'],g['landing_u']
            assert l<r and valid[l:r+1].all()
            assert abs(g['duration_s']-(A['time'][r]-A['time'][l]))<1.e-8
            assert abs(g['center_rise_m']-g['apex_height_m']+g['start_height_m'])<1.e-6
            assert A['primary_source'][l]==g['takeoff_f'] and A['primary_source'][r]==g['landing_f']
            h=A['centre'][l:r+1,2]
            assert abs(g['fixed_rise_m']-(h.max()-h[0]))<1.e-6
            turn=(A['yaw_unwrapped'][r]-A['yaw_unwrapped'][l])/(2*np.pi)
            assert abs(g['fixed_rotation_turns']-turn)<1.e-6
        for ev in test['events']:
            assert {(r['launch_shift'],r['landing_shift'])for r in ev['trials'][:9]}=={(i,j) for i in [-1,0,1] for j in [-1,0,1]}
            for key,bounds in ev['bounds'].items():
                x=[g[key]for g in ev['trials'][:9]if g[key]is not None]
                assert np.allclose([min(x),max(x)],bounds,atol=1.e-7)
        counts['boundary_refits']=len(data)
    if (root/'refits.npz').is_file():counts['landmarks']=landmark_checks(root,A,schema,rows)
    if (root/'blade_arcs.csv').is_file():
        from tests.arc_numeric import validate as validate_blade_arcs
        arc_summary=get('validation/arcs.json')
        assert arc_summary['source_sha256']==schema['source_sha256']
        counts['blade_arcs']=validate_blade_arcs(root,A,list(rows('blade_arcs')),arc_summary)
    if (root/'crossview.csv').is_file():
        cv=get('validation/crossview.json')
        mono=cv['training']
        assert cv['source']==mono['source']==schema['source_sha256']
        recs=list(rows('crossview'))
        marks=get('validation/overlap_check.json')['records']
        assert len(recs)==cv['n_predictions']==len(marks)*2
        pts={(tuple(x['frames']),x['name']):x for x in marks}
        assert all(item['matched_images']==mono['design']['per_clip'] for item in mono['clips'])
        def reproj(point,frame):
            q=A['source_to_view'][frame]
            v=A['camera_R'][q]@(point-A['camera_centre'][q])
            assert v[2]>.01
            px=A['camera_focal'][q]*v[:2]/v[2]
            r=A['camera_distortion'][q]*np.dot(px,px)*1.e-6
            return px*2/(1+np.sqrt(max(.01,1.-4*r)))+schema['camera_principal_px']
        used=set()
        for r in recs:
            s,d,swap=map(int,[r['source_frame'],r['target_frame'],r['alternate_source']])
            pt=r['name']
            assert (s,d,pt) not in used
            used.add((s,d,pt))
            sources=tuple(sorted([s,d]))
            ref=pts[(sources,pt)]
            L=int(d<s)
            co=np.asarray(ref['image_points'])
            k=mono['names'].index(pt)
            def body(frame):
                return np.asarray(mono['views'][str(frame)]['body'][k])
            loc=body(s)
            xy=reproj(loc,d)
            assert np.linalg.norm(xy-[float(r['predicted_x_px']),float(r['predicted_y_px'])])<.001
            assert int(r['u'])==ref['u']==A['view_to_capture'][A['source_to_view'][d]]
            assert abs(A['view_to_capture'][A['source_to_view'][swap]]-ref['u'])==1
            for key,v in [('held_error_px',xy-co[1-L]),('own_error_px',reproj(loc,s)-co[L]),
                ('joint_error_px',reproj(np.array(ref['estimate_m']),d)-co[1-L]),
                ('swapped_error_px',reproj(body(swap),d)-co[1-L]),
                ('mono_to_midpoint_m',loc-ref['midpoint_m']),('mono_gap_m',loc-body(d))]:
                assert abs(float(r[key])-np.linalg.norm(v))<(.002 if key.endswith('px') else 1.e-5),(r,key)
        for key in ['held_error_px','own_error_px','joint_error_px','swapped_error_px','mono_gap_m']:
            a=np.asarray([float(r[key])for r in recs])
            assert np.allclose(np.percentile(a,[50,90]),[cv['all'][key][stat]for stat in ('median','p90')])
        counts['crossview']=len(recs)
    film=root/'validation/movie_checks.json'
    if film.exists():
        movie=get('validation/movie_checks.json')
        samples=np.array(movie['samples'])
        assert movie['source_sha256']==schema['source_sha256'] and len(samples)==movie['frames']==F
        assert np.array_equal(samples[:,0],np.arange(F))
        assert np.max(abs(samples[:,1]-A['pts']))<.00011
        assert np.array_equal(samples[:,2],A['view_to_capture'][A['source_to_view']])
        assert np.max(samples[:,3])<1.
        assert movie['max_encoded_pts_difference_s']<.00001 and movie['encoded_picture_checks']>=F//12
        if movie['audio'] is not None:assert movie['audio_matches_input']
        out['comparison_video_frames']=F
    out['table_rows']=counts
    profile=get('markers.json')
    names=profile['markers']
    with (root/'motion.trc').open(encoding='ascii') as reader:
        lines=reader.read().splitlines()
    assert len(lines)-6==profile['rows']
    hz=profile['rate_hz']
    header=lines[2].split('\t')
    assert hz==m['rate_hz']==float(header[0])==float(header[1])==float(header[5])
    assert int(header[2])==len(lines)-6 and int(header[3])==len(names)
    samples=np.arange(len(lines)-6)
    frames,times=np.array([line.split('\t',2)[:2] for line in lines[6:]],float).T
    assert np.array_equal(frames,samples+1)
    assert np.max(abs(times-samples/hz))<1.e-7
    trc=np.array([[float(x) if x else np.nan for x in line.split('\t')[2:]]for line in lines[6:]]).reshape(-1,len(names),3)
    assert lines[3].split('\t')[2::3]==names
    if schema.get('display_window'):
        assert [profile['first_u'],profile['last_u']]==schema['display_window']['u']
        assert profile['display_window']==schema['display_window'] and not profile['missing_rows']
        assert np.isfinite(trc).all()
    else:
        assert profile['first_u']==np.flatnonzero(good)[0] and profile['last_u']==np.flatnonzero(good)[-1]
    assert names[3:28]==schema['dimensions']['point']
    out['trc_npz_max_difference_m']=marker_error(trc,profile,schema['dimensions'],A)
    if (root/'motion.glb').is_file():
        from .scene import test
        out['glb']=test(root,trc,profile,A)
    out['marker_count']=len(names)
    out['trc_samples']=len(trc)
    if (root/'motion.c3d').is_file():
        try:import ezc3d
        except ImportError:
            if require_c3d:raise
        else:
            c=ezc3d.c3d(str(root/'motion.c3d'))
            assert c['parameters']['POINT']['UNITS']['value'][0]=='mm'
            assert abs(c['parameters']['POINT']['RATE']['value'][0]-hz)<.001
            assert abs(c['header']['points']['frame_rate']-hz)<.001
            assert c['parameters']['POINT']['LABELS']['value']==names
            b=c['data']['points'][:3].transpose(2,1,0)*.001
            assert np.array_equal(np.isnan(b),np.isnan(trc))
            out['trc_c3d_max_difference_m']=float(np.nanmax(abs(b-trc)))
            assert out['trc_c3d_max_difference_m']<2.e-6
    elif require_c3d:raise ValueError('Missing C3D')
    out['ok']=True
    (root/'validation/invariants.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print('PASS',counts,out['body_projection_roundtrip_px'],out['rink_boundary_m'])
    return out
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--path',default='results');cli.add_argument('--source',default='input.mp4')
    cli.add_argument('--require-c3d',action='store_true')
    check(**vars(cli.parse_args()))
