"""Recompute review-ablation comparisons from two delivery-format NPZ files.
This comparison uses exactly the same rink cameras. Only the second fit omits
the complete action/support/pose review file. It still has prior knowledge of
the film through the camera annotations, boxes, blade training and thresholds.
"""
from pathlib import Path
import json
import numpy as np
from .cameras import summarize
from .supportstudy import match
from .export import table
from .util import write_json

def read(folder):
    with np.load(folder/'pose.npz',allow_pickle=False) as z: a=dict(z)
    def get(n):return json.loads((folder/f'{n}.json').read_text('utf8'))
    return a,get('events'),get('summary')

def norm(v):return np.linalg.norm(v,axis=-1)
def compare(folder=Path('results')):
    alt=folder/'automatic'
    if not (alt/'pose.npz').is_file():return
    a,x,m=read(folder);b,y,n=read(alt)
    assert m['source']['sha256']==n['source']['sha256']
    for name in ['pts','repeat','camera_ok','camera_count','camera_R','camera_centre','camera_focal','camera_distortion',
                 'source_to_view','view_to_capture','primary_source','time','capture_ok','view_to_source','box']:
        if not np.array_equal(a[name],b[name],equal_nan=True):raise ValueError(f'Unmatched cameras or clock at {name}')
    assert np.all(b['review_support']==-1)
    assert not y['source_graphics'] and all(not f['timing_reviewed']for f in y['flights'])
    rate=m['metrics']['rate_hz']
    valid=a['capture_ok']&(a['camera_count']>0)
    seen=a['camera_ok']
    delta=a['centre']-b['centre']
    gap=norm(delta)
    residual=norm((a['body']-b['body'])-delta[:,None])
    steel=norm(a['blade']-b['blade']).mean(2)
    speed=np.abs(a['speed']-b['speed'])
    tilt=np.abs((a['roll']-b['roll']+180.)%360.-180.)
    flex=np.abs(a['knee']-b['knee'])
    different=a['support']!=b['support']
    same=a['contact']&b['contact']&valid[:,None]
    contact_change=(a['contact']!=b['contact'])&valid[:,None]
    classified=np.isin(a['edge'],[1,2])&valid[:,None]
    z=np.arange(len(valid))
    f=a['primary_source']
    raw=lambda v:np.where(valid,v,np.nan)
    fields=dict(u=z,motion_s=a['time'],primary_f=f,observed=valid,
         phase=a['phase'],auto_phase=b['phase'],support=a['support'],auto_support=b['support'],
         centre_shift_m=raw(gap),speed_difference_mps=raw(speed),
         relative_mean_m=raw(residual.mean(1)),relative_max_m=raw(residual.max(1)))
    for i,k in enumerate('LR'):
        for key,v in [('blade_end_mean_m',steel),('roll_difference_deg',tilt),('knee_difference_deg',flex)]:
            fields[k+'_'+key]=raw(v[:,i])
        fields[k+'_edge']=a['edge'][:,i];fields[k+'_auto_edge']=b['edge'][:,i]
    table(folder/'review_effect.csv',fields)
    where={key:dict(f=int(f[np.nanargmax(raw(v))]),value=float(np.nanmax(raw(v))))
           for key,v in [('centre_m',gap),('speed_mps',speed),('relative_mean_m',residual.mean(1)),('blade_mean_m',steel.max(1))]}
    info=dict(sha256=m['source']['sha256'],
              scope='Remove annotations/review.json before event detection and 3-D fitting. Same movie, camera calibration, boxes, primary detector outputs, shoe appearance, custom blade training, segmentation, and processing choices. No manual action boundaries, pose/grasp hints, foot support hints or graphic text in this fit. Not out-of-sample evaluation.',
              observed=int(valid.sum()),path_base_m=m['metrics']['horizontal_path_m'],path_auto_m=n['metrics']['horizontal_path_m'],
              peak_base_mps=m['metrics']['peak_speed_mps'],peak_auto_mps=n['metrics']['peak_speed_mps'],
              centre_m=summarize(gap[valid]),relative_joint_m=summarize(residual[valid]),speed_mps=summarize(speed[valid]),
              blade_mean_endpoint_m=summarize(steel[valid]),knee_deg=summarize(flex[valid]),
              common_contact_roll_deg=summarize(tilt[same]),common_contacts=int(same.sum()),
              support_mismatch=int((different&valid).sum()),foot_mismatch=int(contact_change.sum()),
              classified=int(classified.sum()),classified_changed=int(((a['edge']!=b['edge'])&classified).sum()),
              body_projection_px=summarize(norm(a['body_uv'][seen]-b['body_uv'][seen])),
              examples=where,event_comparison={},stats_by_phase={})
    main=json.loads((folder/'schema.json').read_text('utf8'))
    for phase,key in enumerate(main['phase']):
        keep=valid&(a['phase']==phase)
        if not keep.any():continue
        info['stats_by_phase'][key]=dict(samples=int(keep.sum()),support_mismatch=int((keep&different).sum()),
            centre_m=summarize(gap[keep]),relative_joint_m=summarize(residual[keep]),speed_mps=summarize(speed[keep]))
    for kind in ('flights','spins'):
        rows=[]
        for e in x[kind]:
            overlap=lambda s:max(0,min(e['u1'],s['u1'])-max(e['u0'],s['u0']))/max(1,max(e['u1'],s['u1'])-min(e['u0'],s['u0']))
            other=max(y[kind],key=overlap,default=None)
            if other is None or overlap(other)<.25:continue
            out=dict(code=e['code'],automatic_code=other['code'],time_intersection_over_union=overlap(other),
                     base_frames=[e['start_frame'],e['end_frame']],auto_frames=[other['start_frame'],other['end_frame']])
            for k in ('duration_s','rotation_turns','turns','center_rise_from_launch_m','air_horizontal_m','avg_rpm'):
                if k in other:
                    out['auto_'+k]=other[k];out['base_'+k]=e[k]
            rows.append(out)
        info['event_comparison'][kind]=dict(reference=len(x[kind]),automatic=len(y[kind]),pairs=rows)
    original=x['steps']['candidates'];test=y['steps']['candidates']
    ix=match(original,test,int(np.floor(.16*rate+1.e-8)))
    window=np.array([e['in_review_window'] for e in original],bool)
    info['steps']=dict(base=len(original),auto=len(test),same_side_type_160ms=int((ix>=0).sum()),
                       base_window=int(window.sum()),matched_in_base_window=int((window&(ix>=0)).sum()),
                       match={e['id']:test[j]['id'] if j>=0 else None for j,e in zip(ix,original)})
    for key,file in [('auto_checks',alt/'spot_report.json'),('base_checks',folder/'validation/spot_report.json')]:
        if file.is_file():
            q=json.loads(file.read_text('utf8'))
            info[key]=dict(body_px=q['all']['error_px'],blade_px=q['blade']['readable']['error_px'])
    write_json(folder/'validation/review_effect.json',info)
    print('Timing and camera match.',info['centre_m'],info['speed_mps'],info['support_mismatch'],where)
    print('Steps',len(original),len(test),(ix>=0).sum())
    return info
if __name__=='__main__':compare()
