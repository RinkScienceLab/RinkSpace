"""Image leverage for edge identification, timing sensitivity, and example masks.

Post-fit only. Never used by the tracking, training or fit. The isolated roll
reflection is a question about projection geometry. It is not an alternate
biomechanical fit and cannot establish a true loaded contact edge.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter1d
from .skeleton import GEAR,norm,unit,dot,UP
from .kinematics import Program,EDGE,roll_angle,summarize,planar_path,delta_deg
from .ptz import project
from .util import write_json,probe
from .bg import config
from .clocking import Clock
from .timeline import samples
from .export import table,masked

def mirror(p):
    """Reverse signed roll while leaving middle, forward axis, pitch, and all 5 contact heights invariant."""
    F=unit(p.V.F.astype(float))
    U=unit(p.V.U.astype(float))
    upright=unit(UP-F[...,2:]*F)
    other=2*dot(U,upright)[...,None]*upright-U
    angle=roll_angle(F,U)
    usable=p.observed[:,None] & np.isin(p.K.expand(p.edge),[1,2])
    if usable.any():
        assert abs(delta_deg(roll_angle(F,other),-angle)[usable]).max()<.001
        assert abs((U-other)[usable][:,2]).max()<.00001
    middle=p.V.rocker[:,:,2].astype(float)
    gear_m=getattr(p,'gear',None)
    if gear_m is not None:
        ankle_up_m=float(gear_m['ankle_up'])
        ankle_back_m=float(gear_m['ankle_back'])
        rail_half_m=.5*float(gear_m['rail'])
        tail_lift_m=float(gear_m['tail_lift'])
        tip_lift_m=float(gear_m['tip_lift'])
        gs=float(getattr(p,'gear_scale',p.s))
    else:
        ankle_up_m=GEAR['ankle_up']*p.s
        ankle_back_m=GEAR['ankle_back']*p.s
        rail_half_m=.1185*p.s
        tail_lift_m=GEAR['tail_lift']*p.s
        tip_lift_m=GEAR['tip_lift']*p.s
        gs=p.s
    def landmarks(up):
        ankle=middle+(ankle_up_m*up-ankle_back_m*F)
        shoe=ankle+(.024*F-.037*up)*gs
        tail=middle+(-rail_half_m*F+tail_lift_m*up)
        pick=middle+(rail_half_m*F+tip_lift_m*up)
        return np.stack([tail,pick,shoe,ankle],2)
    base=landmarks(U)
    alt=landmarks(other)
    if usable.any():
        err=norm((base[:,:,:2]-p.V.rails)[usable])
        assert err.max()<.00004,err.max()
        assert norm((base[:,:,3]-p.V.xyz[:,15:17])[usable]).max()<.00004
    def uv(x):
        flat=x.reshape(len(x),-1,3)
        vel=None
        if getattr(p.C.model,'has_rolling_shutter',False):
            from .hands import _rolling_velocity
            vel=_rolling_velocity(p.C,flat,p.K)
        return p.C.project(flat,velocity=vel).reshape(x.shape[:-1]+(2,))
    a,b=uv(base),uv(alt)
    shifts=norm(a-b)
    # Diagnostic for the particular observations used during the fit. These
    # residuals compare two fixed projections in the same camera, in pixels.
    obs=np.concatenate([p.E.blade,p.E.boot[:,:,None],p.E.uv[:,15:17,None]],2)
    q=np.stack([p.E.bladeq,p.E.bladeq,p.E.bootq,p.E.weight[:,15:17]],2)
    fit=norm(a-obs)
    rev=norm(b-obs)
    # Report raw evidence separately. No classifier benefits by silently
    # treating a missing ankle or shoe observation as a zero-error estimate.
    return dict(defined=usable,steeldiff=shifts[:,:,:2].max(2),bootdiff=shifts[:,:,2],anklediff=shifts[:,:,3],
          original=a,mirror=b,geometry=alt,fit=fit,reverse=rev,index=q,observations=obs)

def save_mirror(p,t,out):
    val=t['defined']
    n=len(p.C.ids)
    m=p.K
    frame=lambda v:np.repeat(v,2)
    rows=dict(j=frame(np.arange(n)),u=frame(m.take),source_frame=frame(p.C.ids),
              camera=frame(p.C.label),side=np.tile(['L','R'],n),
              edge=np.asarray(EDGE)[m.expand(p.edge)].reshape(-1),classified=val.ravel())
    def add(key,x,cond=val):
        rows[key]=masked(x.ravel(),cond.ravel())
    add('roll_deg',m.expand(p.roll))
    add('pitch_deg',m.expand(p.pitch))
    add('steeldiff_px',t['steeldiff'])
    aux={}
    primary=(~m.is_second[:,None])&val
    for i,name in enumerate(['tail','pick','boot','ankle']):
        quality=t['index'][:,:,i]
        fit=t['fit'][:,:,i];opposite=t['reverse'][:,:,i]
        a,b=t['original'][:,:,i],t['mirror'][:,:,i]
        diff=norm(a-b)
        add(name+'_shift_px',diff)
        for k,c in enumerate('xy'):
            add(name+'_mirror_'+c+'_px',b[:,:,k])
            add(name+'_original_'+c+'_px',a[:,:,k])
        add(name+'_observation_index',quality)
        add(name+'_residual_px',fit,val&(quality>0.))
        add(name+'_mirror_residual_px',opposite,val&(quality>0.))
        defined=primary&(quality>=.5)
        aux[name]=dict(shift_px=summarize(diff[primary]),
            with_index_ge_05=int(defined.sum()),in_sample_residual_px=summarize(fit[defined]),
            reverse_residual_px=summarize(opposite[defined]),
            reverse_fits_closer=int(np.sum(defined&(opposite<fit))),
            shift_le_fitted_residual=int(np.sum(defined&(diff<=fit))))
    table(out/'edge_observability.csv',rows)
    stats=dict(sha256=probe()['sha256'],units='pixels on the 1920x1080 analysis canvas',
        test='Reflect the boot up vector through the upright plane with blade centre, forward direction and pitch fixed. All rocker heights are unchanged.',
        caveat='Hypothetical image displacement with a fixed local pivot. No refit, no joint feasibility check. In-sample residual comparisons are not validation.',
        summary_scope='Estimated inside or outside only. One primary view per observed instant and foot. CSV also contains secondary views.',
        view_foot_rows=int(val.sum()),primary_foot_samples=int(primary.sum()),landmarks=aux,
        max_endpoint_shift_px=summarize(t['steeldiff'][primary]),below_one_pixel=int((primary&(t['steeldiff']<1.)).sum()))
    write_json(out/'validation/edge_observability.json',stats)
    np.savez_compressed('work/edge_test.npz',ids=p.C.ids,valid=val,
        shift=np.where(val[:,:,None],np.stack([t[k] for k in ['steeldiff','bootdiff','anklediff']],2),0.),
        alternate_uv=np.where(val[:,:,None,None],t['mirror'],0.),
        alternate_3d=np.where(val[:,:,None,None],t['geometry'],0.))
    print('Roll reversal',stats['primary_foot_samples'],stats['max_endpoint_shift_px'],stats['below_one_pixel'])
    print('Boot',aux['boot'],'Ankle',aux['ankle'])
    return stats

def timing_trials(p,views):
    """Change only one displacement at a time for nonuniform schedules."""
    c=p.C
    cuts=np.flatnonzero(np.diff(c.shot))+1
    cuts=cuts[p.observed[cuts]&p.observed[cuts-1]]
    delays={}
    for shot in views:
        delays.setdefault(shot['id'],set()).add(shot.get('acquisition_offset',0))
    varying=any(v.get('acquisition_steps') for v in views) or any(len(v)>1 for v in delays.values())
    if varying:
        steps=np.flatnonzero((np.diff(c.shot)==0)&(np.diff(p.K.take)>1))+1
        steps=steps[p.observed[steps]&p.observed[steps-1]]
        for kind,indices in [('cut',cuts),('spacing',steps)]:
            for j in indices:
                for change in (-1,1):
                    yield kind,str(c.label[j]),change,[j],p.K.shifted(j,change)
        return
    # Legacy broadcast chains have a constant latency per camera ID.
    for camera in sorted(set(c.label)):
        indices=set(c.shot[c.label==camera])
        if not any(views[k].get('acquisition_offset',0) for k in indices):
            continue
        selected=[j for j in cuts if c.label[j-1]!=c.label[j] and camera in c.label[j-1:j+1]]
        for change in (-1,1):
            v=[dict(q) for q in views]
            for k in indices:
                v[k]['acquisition_offset']=int(v[k].get('acquisition_offset',0))+change
            yield 'camera',str(camera),change,selected,Clock(c,p.T,v)


def measured_positions(clock, root, observed):
    """Average overlapping calibrated views, without mixing in a close-up."""
    use = clock.take[observed]
    counts = np.bincount(use, minlength=len(clock.grid))
    pos = np.zeros((len(clock.grid), root.shape[1]), dtype=float)
    np.add.at(pos, use, root[observed])
    pos /= np.maximum(1, counts[:,None])
    return pos, counts > 0


def timing(p,out):
    """Freeze solved positions and repeat smoothing under timing changes."""
    rows=[]
    C=p.C
    K=p.K
    baseline=K.expand(p.speed)
    for kind,camera,change,indices,k in timing_trials(p,config()['views']):
        pos,mask=measured_positions(k,p.V.root,p.observed)
        _,_,s,d=planar_path(pos,p.hz,mask,.096)
        sp=k.expand(s)
        dw=abs(sp-baseline)
        for j in indices:
            window=(np.abs(np.arange(len(C.ids))-(j-.5))<=round(p.hz*.4))&p.observed
            ind=np.argmax(np.where(window,dw,-1))
            rows.append(dict(kind=kind,camera=camera,change_samples=change,cut_frames=[C.ids[j-1],C.ids[j]],
                 baseline_gap=K.take[j]-K.take[j-1],scenario_gap=k.take[j]-k.take[j-1],
                 baseline_path_m=p.distance[-1],scenario_path_m=d[-1],duration_change_s=(len(k.grid)-len(K.grid))/p.hz,
                 speed_change_mps=summarize(dw[window]),max_speed_change_mps=dw[ind],frame_at_max=C.ids[ind],
                 speed_before_mps=baseline[ind],speed_after_mps=sp[ind]))
    per_step=any(r['kind']!='camera' for r in rows)
    mode=('Change the interval between the two named views by one sample and preserve all subsequent intervals.'
          if per_step else 'Change one delayed camera at a time by one sample.')
    stats=dict(sha256=probe()['sha256'],rows=rows,rate_hz=p.hz,per_interval=per_step,
        definition=mode+' Average overlapping calibrated states, then filter and differentiate each measured run. '
                   'Compare matching source observations within 0.4 s of each calibrated transition.',
        caveat='Frozen solved positions. Does not include changes in the solution that re-optimizing the temporal model could cause. Scenario distance refers to the whole program.')
    write_json(out/'validation/timing_sensitivity.json',stats)
    return stats


def screening(p,test,out):
    """One reproducible, conservative example filter, no use of holdout labels."""
    K=p.K
    j=K.primary;obs=p.good & (K.count>0)
    flags=p.flags_acq
    clean=(K.count==1)&obs&((flags&(1|2|4|2048))==0)
    raw=(K.count==1)&obs
    # A velocity at u uses both neighbours, each of which is a 0.096 s
    # Gaussian with truncation radius round(3.65 * sigma). All its source
    # inputs must belong to the same calibrated shot as u.
    r=int(3.65*.096*p.hz+.5)+1
    change=np.r_[False,np.diff(p.C.shot[j])!=0]
    def window(v,r):return minimum_filter1d(v.astype('u1'),2*r+1,axis=0,mode='constant',cval=0).astype(bool)
    deriv=clean&window(raw&~change,r)
    body=clean&(p.body_q[j]>=.53)
    review=(K.labels(p.M.support,-1)>=0)&obs
    skate=body[:,None]&(p.foot_q[j]>=.5)
    # Require an unambiguous state for 40 ms on both sides.
    # A single supported blade index need not imply that the other is raised.
    radius=samples(p.hz,.04)
    stance=window(clean[:,None]&p.touch&(p.pcontact>=.80)&~p.near,radius)&skate
    candidate=test['defined'][j]&obs[:,None]
    boot=test['index'][j,:,2]>=.5
    ankle=test['index'][j,:,3]>=.5
    better=test['reverse'][j,:,2:] > test['fit'][j,:,2:]
    resolvable=(test['bootdiff'][j]>test['fit'][j,:,2])&(test['anklediff'][j]>test['fit'][j,:,3])
    direction=p.fd<=16.
    agrees=stance&candidate&boot&ankle&better.all(2)&resolvable&direction
    stress=Path('work/sensitivity.npz')
    consistent=None
    if stress.exists() and Path('work/stress.json').exists():
        with np.load(stress) as run:
            if not np.array_equal(run['ids'],p.k) or not np.array_equal(run['sample'],candidate):
                raise ValueError('Sensitivity sample set differs')
            consistent=run['robust']
    edge=agrees if consistent is None else (agrees&consistent)
    glide=edge&((p.flight==0)&(p.spin==0)&(p.speed>.75))[:,None]
    col=dict(u=p.k,seconds=K.seconds,primary_source=p.frames,flags=flags,camera_count=p.camera_count,
             observed=obs,single_view_clear_of_cut=clean,full_velocity_window=deriv,
             pose_screen=body,velocity_screen=deriv&body,reviewed_support=review)
    for i,c in enumerate('LR'):
        for name,x in [('foot_screen',skate),('steady_contact',stance),('classified',candidate),
                ('boot_evidence',boot&candidate),('ankle_evidence',ankle&candidate),
                ('boot_prefers_fit',boot&better[:,:,0]&candidate),('ankle_prefers_fit',ankle&better[:,:,1]&candidate),
                ('shift_gt_residual',resolvable&candidate),('forward_stable',direction&candidate),
                ('edge_evidence',agrees),('stress_stable',consistent),('edge_screen',edge),('glide_screen',glide)]:
            col[c+'_'+name]=x[:,i] if x is not None else np.full(len(p.k),'')
    table(out/'research_selection.csv',col)
    info=dict(sha256=probe()['sha256'],derivative_radius_samples=r,stance_radius_samples=radius,stress_available=consistent is not None,
        usage='Illustrative exclusion masks. No external validation or probability calibration. Never mask positions before differentiation. These screens are independent of holdout labels.',
        single_view_clear_of_cut='One observed valid view, no transition, near-cut or near-gap flags.',
        velocity_screen='Pose screen and complete same-shot measured derivative and smoothing window.',
        pose_screen='Single view clear of cuts and body index >= 0.53.',
        foot_screen='Pose screen and this foot image index >= 0.50.',
        steady_contact=f'Foot screen and {2*radius+1} consecutive clean non-knee estimates with contact index >= 0.80 and modelled contact.',
        edge_evidence='Stable contact, inside/outside, blade heading changes <= 16 degrees on no-steel fit. Both ankle and boot have observation index >= 0.5, prefer fitted roll, and move by more than their local image residual when reversed.',
        edge_screen='Edge evidence plus unchanged sign and angle thresholds in all stress scenarios when available.',
        glide_screen='Edge screen, horizontal speed > 0.75 m/s outside flight or spin. Reviewed support is tagged, never a mask criterion.',
        summary=dict(observed=obs.sum(),pose=body.sum(),whole_speed_window=deriv.sum(),velocity=(deriv&body).sum(),
            classified=candidate.sum(),foot=skate.sum(),steady_contact=stance.sum(),edge_evidence=agrees.sum(),
            edge_screen=edge.sum(),glide_screen=glide.sum(),glide_outside=(((p.edge==1)&glide).sum()),
            glide_inside=(((p.edge==2)&glide).sum()),glide_without_explicit_support=(glide&~review[:,None]).sum()))
    write_json(out/'validation/selection.json',info)
    print('Screening',info['summary'])
    return info

def main(out=Path('results')):
    p=Program()
    test=mirror(p)
    save_mirror(p,test,out)
    timing(p,out)
    screening(p,test,out)

if __name__=='__main__':main()
