"""Release tables and arrays. Run from the working directory of ONE broadcast.
Indices: f=decoded, j=effective view sample, u=estimated exposure instant.
A change in u can be nonmonotone at a camera cut. Never differentiate f.
"""
from pathlib import Path
import argparse,csv,shutil
import numpy as np
from .kinematics import Program,FLAGS,PHASE
from .kinematics import EDGE,EDGE_ZH,SUPPORT,SUPPORT_ZH,PHASE_ZH
from .skeleton import NAMES,GEAR,BOOT_SECTIONS,mass_weights
from .ptz import basis
from .technique import jumps,spins
from .steps import analyze,glides
from .recurrence import matches
from .exchange import exchange,FINGER
from .util import probe,write_json

def fval(x):
    """Serialization with locale-independent decimal points and blank nulls."""
    if isinstance(x,(float,np.floating)):
        if not np.isfinite(x):return ''
        if abs(x)<5.e-8:return '0'
        return f'{x:.7f}'.rstrip('0').rstrip('.')
    if isinstance(x,(bool,np.bool_)):return int(x)
    return x

def table(path,columns):
    size={len(c) for c in columns.values()}
    if len(size)!=1:raise ValueError((path,size))
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(columns)
        w.writerows(map(fval,row) for row in zip(*columns.values()))

def descriptors(folder,rows,name):
    def flatten(row,prefix=''):
        result={}
        for key,x in row.items():
            k=prefix+key
            if isinstance(x,dict):result.update(flatten(x,k+'_'))
            elif isinstance(x,(list,tuple,np.ndarray)):
                if len(x)>4 or (len(x) and isinstance(x[0],dict)):continue
                for j,v in enumerate(x):result[k+'_'+str(j)]=v
            else:result[k]=x
        return result
    rows=[flatten(r) for r in rows]
    head=dict.fromkeys(k for row in rows for k in row)
    if not head:head=dict.fromkeys(['start_frame','end_frame','focus_frame','duration_s'])
    table(folder/(name+'.csv'),{k:[d.get(k) for d in rows] for k in head})

def masked(array,valid):
    x=np.asarray(array,dtype=np.float64).copy()
    x[~valid]=np.nan
    return x
def parts(nm,x,units='_m'):
    return {nm+'_'+c+units:x[...,i] for i,c in enumerate('xyz'[:x.shape[-1]])}
def wrapped(deg):
    return (np.asarray(deg,dtype='d')+180.)%360.-180.

def event_tables(p,out):
    steps=analyze(p)
    rec=matches(p)
    flying=jumps(p)
    rotations=spins(p,rec)
    gliding=glides(p)
    records=dict(source_graphics=p.M.info['score_graphics'],flights=flying,spins=rotations,steps=steps,glides=gliding)
    write_json(out/'events.json',records)
    write_json(out/'validation/recurrence.json',rec)
    for key,rows in [('jumps',flying),('spins',rotations),('steps',steps['candidates']),('glides',gliding)]:
        descriptors(out,rows,key)
    for key in ('phases','feet'):
        phases=[dict(code=e['code'],**z) for e in rotations for z in e[key]]
        descriptors(out,phases,'spin_'+key)
    return records

def brief(p):
    view=p.ic
    return dict(phase=np.asarray(PHASE)[p.phase],support=np.asarray(SUPPORT)[p.support],
           speed_mps=p.speed,distance_m=p.distance,**parts('centre',p.root),**parts('smooth',p.center),
           vx_mps=p.v[:,0],vy_mps=p.v[:,1],vz_mps=p.vz,
           **parts('acc',p.acc,'_mps2'),curvature_per_m=p.curvature,
           torso_heading_deg=p.face_heading,torso_unwrapped_turns=(p.yaw-p.yaw[p.good][0])/(2*np.pi),
           torso_rpm=p.rps*60,trunk_from_vertical_deg=p.trunk,shoulder_pelvis_yaw_deg=p.twist,
           **{s+'_'+name:x[:,i] for i,s in enumerate('LR') for name,x in [
              ('edge',np.asarray(EDGE)[p.edge]),('contact',p.touch),('knee_deg',p.knee),('elbow_deg',p.elbow),
              ('roll_deg',p.roll),('pitch_deg',p.pitch),('clearance_m',np.maximum(0.,p.h))]})

def select(columns,valid,ix=None):
    out={}
    for k,values in columns.items():
        x=values if ix is None else values[ix]
        if np.asarray(x).dtype.kind in ('U','S','O'):out[k]=np.where(valid,x,'')
        else:out[k]=masked(x,valid)
    return out

def motion_tables(p,out):
    T,C,K,V=p.T,p.C,p.K,p.V
    j=T.idx
    u=K.take[j]
    good=p.good
    got=good&(K.count>0)
    valid=p.observed[j]
    view_flags=p.flags[j]+4096*T.dup.astype('i')
    b=brief(p)
    b['flight_id']=p.flight
    b['spin_id']=p.spin
    b['review_support']=np.asarray(['','L','R'])[K.labels(p.M.support+1)]
    q=dict(body_index=p.body_q,left_skate_index=p.foot_q[:,0],right_skate_index=p.foot_q[:,1],
           left_hand_index=p.H.confidence[:,0],right_hand_index=p.H.confidence[:,1],row_sensitivity_m=p.m_per_px)
    f=dict(f=np.arange(len(j)),pts_s=T.pts,repeat=T.dup,j=j,representative_f=C.ids[j],u=u,motion_s=p.time[u],
           shot=C.shot[j],view=C.label[j],calibrated=valid,flags=view_flags,**select(b,valid,u),**select(q,valid,j))
    table(out/'source_frames.csv',f)
    ids=dict(u=p.k,motion_s=p.time,primary_f=p.frames.astype(object),
             observations=K.count,camera_count=p.camera_count,calibrated=good,
             interpolated=(K.count==0),continued=p.continued,flags=p.flags_acq)
    ids['primary_f'][p.frames<0]=''
    delta={} if p.alt is None else dict(no_steel_centre_delta_m=p.root_delta,no_steel_speed_delta_mps=np.abs(p.speed-p.alt_v))
    # A tilted torso can briefly change heading against the spin. Preserve
    # both that azimuth and the fitted rotation reference on the same clock.
    ref=(p.rotation_clock-p.rotation_clock[good][0])/(2*np.pi)
    phase=dict(rotation_clock_turns=ref,rotation_clock_rps=p.clock_rps)
    table(out/'capture.csv',dict(**ids,**select(b,good),**select(q,got,p.ic),**select(delta,good),
                                  **select(phase,good),torso_heading_index=masked(p.yaw_q,got)))
    body={name+'_'+axis+'_m':p.xyz[:,k,i] for k,name in enumerate(NAMES) for i,axis in enumerate('xyz')}
    table(out/'body.csv',dict(**ids,**select(body,p.visible)))
    hand=p.hand_xyz
    fingers={name+'_'+axis+'_m':hand[:,:,k,i].ravel() for k,name in enumerate(FINGER) for i,axis in enumerate('xyz')}
    table(out/'hands.csv',dict(**{k:np.repeat(v,2) for k,v in ids.items()},side=np.tile(['L','R'],len(p.k)),
             hand_index=masked(K.pack(p.H.confidence).ravel(),np.repeat(got,2)),**select(fingers,np.repeat(p.visible,2))))
    sk=dict(side=np.tile(['L','R'],len(p.k)))
    raw=dict(edge=np.asarray(EDGE)[p.edge],contact=p.touch,travel_direction=p.dir,
         clearance_m=np.maximum(0.,p.h),knee_ice=p.near,pitch_deg=p.pitch,roll_out_deg=p.roll,
         heading_deg=wrapped(p.heading),yaw_rate_dps=p.spin_blade,xy_speed_mps=p.blade_speed,
         speed_3d_mps=p.blade_speed3,along_mps=p.along,across_left_mps=p.across,
         path_contact_xy_m=p.ice_length,path_3d_m=p.foot_length,
         **parts('v',p.blade_velocity,'_mps'),**parts('forward',p.F,''),**parts('up',p.U,''),
         **parts('ankle',p.xyz[:,15:17]),**parts('tail',p.rails[:,:,0]),**parts('pick',p.rails[:,:,1]),
         **parts('rail_centre',p.boot),**parts('rocker_low',p.pivot[np.arange(len(p.k))[:,None],np.arange(2),p.pivot[...,2].argmin(2)]))
    if hasattr(V,'lunge_contact'):raw['lunge_contact']=K.labels(V.lunge_contact)
    evidence=dict(skate_index=p.conf,contact_index=p.pcontact,edge_index=p.edge_q)
    if p.alt is not None:evidence.update(no_steel_roll_delta_deg=p.roll_delta,no_steel_forward_delta_deg=p.fd)
    for d,mask in [(raw,good),(evidence,got)]:
        sk.update(select({k:v.ravel() for k,v in d.items()},np.repeat(mask,2)))
    table(out/'skates.csv',dict(**{k:np.repeat(v,2) for k,v in ids.items()},**sk))
    R=C.rotation_matrices()
    focal=C.focal_px()
    pp=C.model.principal_px()
    cams=dict(**parts('camera',C.center),focal_px=focal,cx_px=pp[:,0],cy_px=pp[:,1],
              pan_rad=C.cam[:,0],tilt_rad=C.cam[:,1],
              roll_rad=C.cam[:,2],radial_k=C.cam[:,4],**{'R'+str(a)+str(b):R[:,a,b] for a in range(3) for b in range(3)})
    cam_cols=dict(j=np.arange(len(C.ids)),f=C.ids,u=K.take,pts_s=T.pts[C.ids],
          view=C.label,shot=C.shot,flags=p.flags,valid=p.observed)
    if hasattr(C.model,'master_f'):
        cam_cols['master_f']=C.model.master_f
    if hasattr(C.model,'cal_frame'):
        cam_cols['cal_frame']=C.model.cal_frame
    table(out/'cameras.csv',dict(**cam_cols,**select(cams,p.observed)))

def arrays(p,out):
    """Manifest generated alongside the archive to prevent drift in shape/dtype."""
    T,C,K,V,E,H=p.T,p.C,p.K,p.V,p.E,p.H
    values={}
    manifest={}
    def add(key,x,dims,unit='1',mask=None,precision='f4'):
        a=np.asarray(x)
        if mask is not None:a=masked(a,mask)
        if a.dtype.kind=='f':a=a.astype(precision)
        elif a.dtype.kind in 'iu':a=a.astype('i4')
        if len(a.shape)!=len(dims.split()):raise ValueError((key,dims,a.shape))
        values[key]=a
        manifest[key]=dict(axes=dims,unit=unit,shape=a.shape,dtype=str(a.dtype))
        if mask is not None:
            manifest[key]['mask']=('camera_ok' if dims.startswith('j') else
                                   'pose_available' if mask is p.visible else 'capture_ok')
    ok=p.observed
    good=p.good
    add('pts',T.pts,'f','s',precision='f8')
    add('repeat',T.dup,'f')
    add('source_to_view',T.idx,'f','j')
    add('source_flags',p.flags[T.idx]+4096*T.dup.astype('i'),'f','bitmask')
    add('view_to_source',C.ids,'j','f')
    add('view_to_capture',K.take,'j','u')
    add('camera_name',C.label,'j')
    add('shot',C.shot,'j')
    add('camera_ok',ok,'j')
    if C.local_body.any():add('local_body',C.local_body,'j')
    add('camera_centre',C.center,'j xyz','m',ok,'f8')
    add('camera_R',C.rotation_matrices(),'j camera_axis xyz','1',ok,'f8')
    add('camera_focal',C.focal_px(),'j','px',ok,'f8')
    add('camera_distortion',C.cam[:,4],'j','1',ok,'f8')
    if getattr(C.model,'kind','legacy_ptz')=='chongqing_sp26':
        add('camera_principal',C.model.principal_px(),'j uv','px',ok,'f8')
        add('camera_k2',C.model._k2,'j','1',ok,'f8')
        add('master_frame',C.model.master_f,'j','A')
    elif getattr(C.model,'kind','legacy_ptz')=='ankara_zf6pub':
        add('camera_principal',C.model.principal_px(),'j uv','px',ok,'f8')
        add('camera_extra',C.model._ex,'j ank_ex','1',ok,'f8')
        add('camera_twist',C.model._tw,'j ank_tw','1',ok,'f8')
        add('camera_rig',C.model._rig,'j ank_rig','m',ok,'f8')
        add('camera_readout',C.model._readout,'j','s',ok,'f8')
        add('camera_cal_frame',C.model.cal_frame,'j','frame')
    add('box',p.box[:,:4],'j cx_cy_w_h','px')
    add('body_uv',V.points,'j point uv','px')
    add('hand_uv',H.uv,'j side finger uv','px')
    add('blade_uv',V.blade_uv,'j side tail_pick uv','px',ok)
    add('image_observation',E.uv,'j point uv','px')
    add('image_weight',E.weight,'j point')
    add('image_dispersion',E.spread,'j point','px')
    add('blade_observation',E.blade,'j side tail_pick uv','px',ok)
    add('blade_weight',E.bladeq,'j side','1',ok)
    add('boot_observation',E.boot,'j side uv','px',ok)
    add('boot_weight',E.bootq,'j side','1',ok)
    add('body_index',p.body_q,'j')
    add('foot_index',p.foot_q,'j side','1',ok)
    add('hand_index',H.confidence,'j side')
    add('row_sensitivity',p.m_per_px,'j','m/px',ok)
    add('view_flags',p.flags,'j','bitmask')
    add('view_count',K.count,'u')
    add('camera_count',p.camera_count,'u')
    add('pose_available',p.visible,'u')
    add('primary_source',p.frames,'u','f')
    add('time',p.time,'u','s',precision='f8')
    add('capture_flags',p.flags_acq,'u','bitmask')
    add('capture_ok',good,'u')
    add('body',p.xyz,'u point xyz','m',p.visible)
    add('hand',p.hand_xyz,'u side finger xyz','m',p.visible)
    add('centre',p.root,'u xyz','m',p.visible)
    add('forward',p.F,'u side xyz','1',p.visible)
    add('up',p.U,'u side xyz','1',p.visible)
    add('rocker',p.pivot,'u side rail5 xyz','m',p.visible)
    add('blade',p.rails,'u side tail_pick xyz','m',p.visible)
    add('blade_velocity',p.blade_velocity,'u side xyz','m/s',good)
    add('contact_index',p.pcontact,'u side','1',good&(K.count>0))
    add('edge_index',p.edge_q,'u side','1',good&(K.count>0))
    add('contact',p.touch,'u side')
    if hasattr(V,'lunge_contact'):add('lunge_contact',K.labels(V.lunge_contact),'u side')
    add('edge',p.edge,'u side','enum')
    add('phase',p.phase,'u','enum')
    add('support',p.support,'u','enum')
    add('review_support',p.M.support,'j','enum')
    # The discrete side used for spin-axis tracking in frames with two contacts
    # is a kinematic choice, not a force estimate.
    add('axis_foot',np.where((p.spin>0)&(p.flight==0)&good&(K.count>0),1+(p.preference<=.5).astype(int),0),'u','enum')
    add('knee_ice',p.near,'u side')
    for k,x in dict(roll=p.roll,pitch=p.pitch,heading=wrapped(p.heading),knee=p.knee,elbow=p.elbow).items():
        add(k,x,'u side','deg',good)
    for k,x,dims,unit in [('speed',p.speed,'u','m/s'),('distance',p.distance,'u','m'),('trajectory',p.center,'u xy','m'),
        ('velocity',p.v,'u xy','m/s'),('acceleration',p.acc,'u xy','m/s^2'),('v_z',p.vz,'u','m/s'),
        ('yaw_unwrapped',p.yaw,'u','rad'),('rps',p.rps,'u','turn/s'),('trunk_tilt',p.trunk,'u','deg'),
        ('clearance',np.maximum(0.,p.h),'u side','m')]:
        add(k,x,dims,unit,p.visible if k=='clearance' else good)
    np.savez_compressed(out/'pose.npz',**values)
    boot_dims = dict(p.gear) if getattr(p,'gear',None) is not None else {k:v*p.s for k,v in GEAR.items()}
    dims_meta = dict(
       f='decoded source index, includes repeated pictures',j='deduplicated view observation',u='estimated acquisition instant',
       point=NAMES,side=['L','R'],finger=FINGER,tail_pick=['tail','pick'],rail5=['tail','rear','mid','fore','pick'],
       xyz=['long axis','away from main side','up'],uv=['image right','image down'],camera_axis=['right','down','front'])
    if getattr(C.model,'kind','legacy_ptz')=='ankara_zf6pub':
        dims_meta.update(
            ank_ex=['dx_px','dy_px','log_aspect_y','k2_div','tan_d0','tan_d1'],
            ank_tw=['wx_rad','wy_rad','wz_rad','dlog_f'],
            ank_rig=['Px','Py','Pz','d0','d1','side','drop_to_T','h','d2','d3'],
        )
    schema=dict(version=2,display_window=p.display_window,source_sha256=probe()['sha256'],arrays=manifest,dimensions=dims_meta,
       origin='rink centre at ice surface (m)',camera_principal_px=[960,540],calibration_canvas_px=list(C.media.pixel_mapping.native_size_px),
       camera_model=C.model.metadata_dict(),
       time_base=list(getattr(T,'time_base',[1,1000000])),
       wall_top_m=p.wall_top_m,rink_length_width_radius_m=C.dim,body_centre_weights=mass_weights(),boot_dimensions_m=boot_dims,
       uniform_hz=p.hz,phase=PHASE,phase_zh=PHASE_ZH,support=SUPPORT,support_zh=SUPPORT_ZH,
       edge=EDGE,edge_zh=EDGE_ZH,flags=FLAGS,missing='NaN for masked estimates. primary_source is -1 at a missing exposure.',
       measurement='camera_count counts calibrated, non-dissolve views. capture_ok equals camera_count > 0. All scientific metrics require capture_ok.',
       display='pose_available includes illustrative closeups (65536) and skipped acquisitions (8192). view_count includes unregistered views. Source and capture display bounds are inclusive.',
       review_support={'-1':'not reviewed here','0':'L','1':'R'},axis_foot=['no grounded spin axis','L','R'],
       interpolation='At camera_count == 0, support, edge and axis_foot are unknown. A false contact there is not evidence of flight.',
       warning='Quality indices are heuristic. Use only camera_count > 0 for measurement. See markers.json for the illustrative rows of the motion files.')
    if getattr(p,'binding',None) is not None:
        schema['entity_binding']=p.binding.body_model_summary()
    if 'lunge_contact' in values:
        schema['lunge_contact']='True only on measured blade contacts recovered by the travelling lunge refit. A kinematic inference, not a force measurement.'
    if C.local_body.any():
        schema['local_body']='Illustrative full body in an uncalibrated view. No metric position or path.'
    if p.M.info.get('segment_clearance') or getattr(p,'boot_sections',None) is not None:
        if p.M.info.get('segment_clearance'):
            schema['interpolation']+=(' At missing metric instants the boot geometry is reconstructed '
                'from the interpolated ankles and orthonormal axes. The common lift to clear the ice is in gap_lift_m.')
            schema['gap_lift_m']={str(int(i)):float(p.gap_lift[i]) for i in np.flatnonzero(p.gap_lift)}
        sec_arr = np.asarray(p.boot_sections,dtype=float) if getattr(p,'boot_sections',None) is not None else np.asarray(BOOT_SECTIONS)*p.s
        schema['boot_sections_m']=dict(origin='rocker.mid',
            columns=['height','half_width','half_depth','fore_aft_offset'],
            sections=sec_arr)
    schema['capture_rotation']=dict(
        rotation_clock_turns='Signed fitted rotation reference in capture.csv, zeroed at the first calibrated instant. Differences give the rotation_clock_turns in events.json.',
        rotation_clock_rps='Derivative of the smoothed reference in turns per second.',
        torso_heading_index='Heuristic visibility of horizontal torso heading. Zero when bridged and blank without a calibrated observation.')
    if p.yaw_bridges:
        schema['yaw_method']=(
            'Azimuth of the weighted transverse axis (0.46 shoulders, 0.54 pelvis). '
            'Flag 32768 marks a near-vertical interval where residual azimuth is interpolated '
            'between reliable bracketing samples in a frame rotating with the reviewed head cycles. '
            'See spins[].yaw_bridges in events.json for raw and reported turns between anchors. '
            'Do not interpret the instantaneous heading or spin rate there as directly observed.')
    write_json(out/'schema.json',schema)

def _verify_prewrite_binding_invariants(p):
    """Fail-closed before writing any export table if bound body/gear geometry drifted (covers observed, gaps, and continuations)."""
    from .binding import ArtifactIntegrityError
    b = getattr(p, 'binding', None)
    if b is None:
        return
    vis = p.visible
    if not np.any(vis):
        return
    X = p.xyz[vis].astype(np.float64)
    rigid_pairs = [
        ('femur', X[:, 11:13] - X[:, 13:15]),
        ('tibia', X[:, 13:15] - X[:, 15:17]),
        ('upper', X[:, 5:7] - X[:, 7:9]),
        ('fore', X[:, 7:9] - X[:, 9:11]),
        ('palm', X[:, 9:11] - X[:, 23:25]),
        ('hip', (X[:, 11] - X[:, 12])[:, None]),
        ('shoulder', (X[:, 5] - X[:, 6])[:, None]),
        ('ears', (X[:, 3] - X[:, 4])[:, None]),
        ('nose', (X[:, 0] - .5*(X[:, 3] + X[:, 4]))[:, None]),
    ]
    # Bound coordinates come from float32/float64 FK; require numerical precision (< 0.025 mm, 20x tighter than 0.5 mm display limit).
    for seg_name, diff_vec in rigid_pairs:
        err = float(np.max(np.abs(np.linalg.norm(diff_vec, axis=-1) - b.segments_m[seg_name])))
        if err > 2.5e-5:
            raise ArtifactIntegrityError(
                f'[ice.export] Solved segment {seg_name!r} max deviation {err:.8f} m exceeds numerical-precision bound (2.5e-5 m)',
                program_key=b.program_key,
                conflict_field=f'segments_m.{seg_name}',
                entry_point='ice.export.package',
            )
    F = p.F[vis].astype(np.float64)
    U = p.U[vis].astype(np.float64)
    mid_expected = X[:, 15:17] + b.gear_m['ankle_back']*F - b.gear_m['ankle_up']*U
    mid_err = float(np.max(np.abs(p.pivot[vis, :, 2] - mid_expected)))
    rail_vec = p.rails[vis, :, 1] - p.rails[vis, :, 0]
    rail_err = float(np.max(np.abs(np.sum(rail_vec * F, axis=-1) - b.gear_m['rail'])))
    if mid_err > 2.5e-5 or rail_err > 2.5e-5:
        raise ArtifactIntegrityError(
            f'[ice.export] Solved skate gear mismatch (mid_err={mid_err:.6e} m, rail_err={rail_err:.6e} m)',
            program_key=b.program_key,
            conflict_field='gear_m',
            entry_point='ice.export.package',
        )


def package(folder='results',with_c3d=True):
    p=Program()
    _verify_prewrite_binding_invariants(p)
    out=Path(folder)
    quality=out/'validation'
    quality.mkdir(exist_ok=True,parents=True)
    for fname in ('cadence','camera_stats','body_scale','registration','registration_wide','registration_overhead','clock_report','sync_audit',
                  'blade_test_report','hand_report','support_report','posture_review','ground','spot_report','spot_errors',
                  'overlap_check','invariants','stress','event_check','sampling_study','browser_pts','edge_browser','edge_full','controls',
                  'reusable','mixed_clip','intervals','planar_calibration','radial_calibration','flatclip','dependencies','render_checks','camera_test','calibration_checks','repeatability','contact_checks','label_audit',
                  'gltf_validation','gltf_render','playback_final','report_checks','fallback','preview_checks','movie_checks','start_checks','crossview_checks','arc_checks','arc_pts','stability_checks','refit_checks','variant_checks','boundary_checks','repeat_export','view_sync','edge_cases'):
        f=Path('work',fname+'.json')
        if f.exists():shutil.copyfile(f,quality/f.name)
    print('Events')
    records=event_tables(p,out)
    print('Frame, acquisition, body, skates and camera tables')
    motion_tables(p,out)
    print('Arrays and point trajectories')
    arrays(p,out)
    markers=exchange(p,out,with_c3d)
    write_json(out/'markers.json',markers)
    from .scene import create
    create(p,out)
    report=dict(source=probe(),display_window=p.display_window,wall_top_m=p.wall_top_m,
           rink_length_width_radius_m=p.C.dim,body_scale=p.s,
           camera_model=p.C.model.metadata_dict(),
           entity_binding=p.binding.body_model_summary() if getattr(p,'binding',None) is not None else None,
           metrics=p.stats(),rotational_jumps=sum(e['category']=='jump' for e in records['flights']),
           other_flights=sum(e['category']=='hop' for e in records['flights']),
           spins=len(records['spins']),step_window=records['steps']['sequence'],automatic_step_window=records['steps']['auto_density'],
           step_candidates=records['steps']['counts_all'],glide_intervals=len(records['glides']),
           blade_penalty_sensitivity_run=p.alt is not None)
    if p.alt is None:report['metrics']['sensitivity_no_steel']=None
    write_json(out/'summary.json',report)
    if getattr(p,'binding',None) is not None:
        from .binding import build_result_binding_reference
        write_json(out/'result_binding_ref.json',build_result_binding_reference(p.binding,out))
    print('Exported',out.name)
    return p,records,report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results')
    parser.add_argument('--no-c3d',action='store_true')
    args=parser.parse_args()
    package(args.out,not args.no_c3d)
