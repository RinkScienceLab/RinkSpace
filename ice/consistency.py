"""Post-fit checks. These tests measure consistency, not metric accuracy."""
from pathlib import Path
import json,numpy as np
from .kinematics import Program,summarize,ray,unit,norm,dot,ang,probe,NAMES
from .util import write_json
from .technique import jumps,spins

def triangulate(c,r):
    A=np.stack([r[0],-r[1]],axis=1)
    length=np.linalg.lstsq(A,c[1]-c[0],rcond=None)[0]
    hits=c+r*length[:,None]
    return hits.mean(0),norm(hits[0]-hits[1])

def check_pairs(p,path=Path('annotations/pairs.json')):
    if not path.is_file():return None
    rec=json.loads(path.read_text('utf8'))
    if rec['sha256']!=probe()['sha256']:return None
    rows=[]
    for pair in rec['pairs']:
        j=p.T.idx[pair['frames']]
        a,b=p.K.take[j]
        if a!=b:raise ValueError('Pair hypothesis has changed')
        support=int(p.h[a].argmin())
        boxes=p.box[j]
        c=p.C.center[j]
        # Gridded crop uses uniform scale with no rotation.
        scale=np.maximum(boxes[:,2]/480.,boxes[:,3]/600.)*rec['pad']
        for name,x in pair['points'].items():
            k=name.replace('S_', 'LR'[support]+'_').replace('A_', 'LR'[1-support]+'_')
            if k=='head':y=p.head[a]
            elif k.endswith(('tail','pick')):y=p.rails[a,'LR'.index(k[0]),int(k.endswith('pick'))]
            else:y=p.xyz[a,NAMES.index(k)]
            uv=boxes[:,:2]+(np.reshape(x,(2,2))-[240.,300.])*scale[:,None]
            ray_res=p.C.ray(uv,j=j,unit=True)
            rays,c_orig=ray_res.direction,ray_res.origin_m
            w,gap=triangulate(c_orig,rays)
            angle=ang(*rays)
            shift=[]
            for dim in range(4):
                d=np.eye(4)[dim].reshape(2,2)
                r_lo=p.C.ray(uv-d,j=j,unit=True)
                r_hi=p.C.ray(uv+d,j=j,unit=True)
                first=triangulate(r_lo.origin_m,r_lo.direction)[0]
                last=triangulate(r_hi.origin_m,r_hi.direction)[0]
                shift.append(norm(first-last)*.5)
            rows.append(dict(frames=pair['frames'],u=int(a),name=k,image_points=uv,crossing_angle_deg=angle,
                          closest_ray_distance_m=gap,midpoint_m=w,estimate_m=y,distance_m=norm(w-y),
                          vertical_difference_m=w[2]-y[2],largest_change_per_pixel_m=max(shift)))
    def agg(rows):
        return {k:summarize([r[k] for r in rows]) for k in ('distance_m','closest_ray_distance_m','crossing_angle_deg','largest_change_per_pixel_m')}
    result=dict(note=rec['method'],all=agg(rows),per_pair={str(r['frames'][0]):agg([a for a in rows if a['frames']==r['frames']]) for r in rows},records=rows)
    write_json('work/overlap_check.json',result)
    return result

def event_check(p):
    flight=jumps(p)
    table=[]
    for e in flight:
        a,b=e['u0'],e['u1']
        row=dict(code=e['code'],candidate_frame=e['automatic_peak_frame'],onset_reviewed=e['timing_reviewed'])
        for name,t,z in [('takeoff',a,'auto_takeoff'),('landing',b,'auto_landing')]:
            row[name+'_change_s']=(t-p.um(e[z]))/p.hz if e[z] is not None else None
        row['elapsed_change_s']=(row['landing_change_s']-row['takeoff_change_s']
                                 if row['candidate_frame'] is not None else None)
        row['aerial_turns_delta_clock']=e['rotation_turns']-e['rotation_clock_turns']
        row['delta_shoulder_pelvis_turns']=e['shoulder_turns']-e['pelvis_turns']
        table.append(row)
    report=dict(candidates=table,note='Change from image-based automatic boundaries to reviewed ones. A check on timing sensitivity within this clip.')
    write_json('work/event_check.json',report)
    return report

if __name__=='__main__':
    p=Program()
    a=check_pairs(p)
    if a:
        print(a['all'])
        for r in a['records']:
            print(r['frames'][0],r['name'],*(round(r[key],3) for key in ['closest_ray_distance_m','distance_m','vertical_difference_m']))
    print(event_check(p))
