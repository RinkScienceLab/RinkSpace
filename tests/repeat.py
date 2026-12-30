"""Compare two complete results directories without using any image labels."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,numpy as np
from .dataset import measure

def load(path):
    info=json.loads((path/'summary.json').read_text('utf8'))
    events=json.loads((path/'events.json').read_text('utf8'))
    with np.load(path/'pose.npz',allow_pickle=False) as file:data=dict(file)
    return info,events,data

def norm(x):return np.linalg.norm(x,axis=-1)
def turn(a,b):return np.abs((a-b+180.)%360.-180.)
def angular(x,y):return np.degrees(np.arctan2(norm(np.cross(x,y)),(x*y).sum(-1)))

def compare(first,second):
    a,x,A=load(first);b,y,B=load(second)
    assert a['source']['sha256']==b['source']['sha256'],'different videos'
    assert set(A)==set(B)
    equal={k:np.array_equal(A[k],B[k],equal_nan=True) if A[k].dtype.kind in 'fc' else np.array_equal(A[k],B[k])for k in A}
    for k in ['pts','repeat','capture_ok','view_to_capture','source_to_view','view_to_source',
              'camera_count','camera_name','camera_ok','time']:assert equal[k],k
    u=A['capture_ok']&(A['camera_count']>0)
    cv=A['camera_ok']
    both=A['contact']&B['contact']&u[:,None]
    active=A['contact']|B['contact']
    edge=u[:,None]&np.isin(A['edge'],[1,2])
    stats=dict(source_sha256=a['source']['sha256'],observations=int(cv.sum()),metric_instants=int(u.sum()),
           fields=len(A),equal_fields=int(sum(equal.values())),differing_fields=[k for k,v in equal.items()if not v],
           scope='Comparison of two runs on identical frames, priors, event reviews and custom blade weights. Excludes unobserved capture instants. Not an accuracy test.')
    def diff(name):return A[name].astype(float)-B[name]
    old=a['metrics'];new=b['metrics']
    delta=diff('body')
    centre=diff('centre')
    stats.update(path_first_m=old['horizontal_path_m'],path_repeat_m=new['horizontal_path_m'],
        peak_first_mps=old['peak_speed_mps'],peak_repeat_mps=new['peak_speed_mps'],peak_frames=[old['peak_frame'],new['peak_frame']],
        camera_centres_m=measure(norm(diff('camera_centre')[cv])),camera_focal_px=measure(abs(diff('camera_focal')[cv])),
        centre_m=measure(norm(centre[u])),speed_mps=measure(abs(diff('speed')[u])),vertical_m=measure(abs(centre[u,2])),
        knee_flexion_deg=measure(abs(diff('knee')[u])),body_joint_m=measure(norm(delta[u])),
        body_relative_m=measure(norm((delta-centre[:,None])[u])),
        blade_endpoints_m=measure(norm(diff('blade')[u])),hand_points_m=measure(norm(diff('hand')[u])),
        blade_heading_deg=measure(angular(A['forward'][u],B['forward'][u])),
        contact_roll_deg=measure(turn(A['roll'][both],B['roll'][both])),
        projected_2d_px=measure(norm(diff('body_uv')[cv])),blade_2d_px=measure(norm(diff('blade_uv')[cv])),
        support_changes=int((A['support'][u]!=B['support'][u]).sum()),
        union_contacts=int((active&u[:,None]).sum()),contact_disagreements=int((active&~both&u[:,None]).sum()),
        shared_contacts=int(both.sum()),edge_state_changes_common=int((A['edge'][both]!=B['edge'][both]).sum()),
        classified_first=int(edge.sum()),classified_differences=int((A['edge'][edge]!=B['edge'][edge]).sum()),
        spin_rpm=measure(abs(diff('rps')[u])*60),all_tables_match=x==y)
    stats['events']=[]
    for kind in ('flights','spins'):
        assert [q['code']for q in x[kind]]==[q['code']for q in y[kind]],kind
        for r,t in zip(x[kind],y[kind]):
            pair=dict(code=r['code'],first=[r['start_frame'],r['end_frame']],repeat=[t['start_frame'],t['end_frame']])
            for k in ('rotation_turns','turns','avg_rpm','peak_rpm','center_rise_from_launch_m','air_horizontal_m'):
                if k in r:pair[k+'_change']=t[k]-r[k]
            stats['events'].append(pair)
    step=lambda ev:Counter((v['type'],v.get('side',''),v['focus_frame']) for v in ev['steps']['candidates'])
    s,t=step(x),step(y)
    stats['step_comparison']=dict(first=sum(s.values()),repeat=sum(t.values()),same_type_side_frame=sum((s&t).values()))
    return stats

def run(other=Path('work/from_scratch'),primary=Path('.'),out=Path('work/repeatability.json'),frozen=False):
    stats=compare(primary/'results',other/'results')
    if frozen:stats['scope']='Comparison of the delivered numeric arrays with an offline re-export from the same fitted states in a separate Python environment. Not an independent run of the 3-D solver.'
    desc=other/'work/progress.json'
    if desc.is_file() and not frozen:
        state=json.loads(desc.read_text('utf8'))
        steps=state['completed']
        stats.update(stages=len(steps),runtime_s=round(sum(x['seconds'] for x in steps),2),
                      commands=[x['step']for x in steps])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
    print('Results',stats['equal_fields'],'/',stats['fields'],'identical arrays')
    for k in ['centre_m','speed_mps','body_relative_m','contact_disagreements','step_comparison']:print(k,stats[k])
    if frozen:
        assert stats['equal_fields']==stats['fields'] and stats['all_tables_match'],stats['differing_fields']
    return stats
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('other',type=Path)
    cli.add_argument('--primary',type=Path,default=Path('.'))
    cli.add_argument('--out',type=Path,default=Path('work/repeatability.json'))
    cli.add_argument('--frozen',action='store_true')
    run(**vars(cli.parse_args()))
