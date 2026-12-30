"""Per-landmark changes under matched stress refits on a fixed support grid.

Public refits only contain observed instants. Derivatives are computed before
excluding gaps. Ray components use the unperturbed primary camera and the point
from the matched control, not a moving coordinate frame for each alternative.
"""
from pathlib import Path
import json
import numpy as np
from .skeleton import NAMES,unit,norm
from .cameras import summarize
from .util import probe,write_json
from .export import table

TITLES={
    'control':('等预算续算','保持原有目标和支撑，从统一起点再优化一次。'),
    'no_steel':('撤去刀端项','移除两端点的直接投影误差项，保持其他约束。'),
    'tilt_plus':('俯角增加','固定相机中心，向下多转约一个像素对应的角度。'),
    'tilt_minus':('俯角减小','固定相机中心，向上多转约一个像素对应的角度。'),
    'shoe_plus':('加高加长鞋刀','踝到刃底增高约 8 mm，刀长增加约 12 mm。'),
    'shoe_minus':('降低缩短鞋刀','踝到刃底降低约 8 mm，刀长减少约 12 mm。'),
    'ankle_relaxed':('放松踝约束','小腿与鞋侧向对齐的容差扩大至两倍。'),
    'ankle_stiff':('加强踝约束','小腿与鞋侧向对齐的容差缩小至一半。'),
    'free_z':('放松空中重力项','腾空期间取消竖直重力目标，保留较松的平滑约束。'),
    'no_grasp':('撤去抓握项','移除复核过的手腕与肢体、鞋刀之间的抓握关系。'),
    'shorter':('缩短肢段','各肢段长度目标减小 1.5%。'),
    'longer':('加长肢段','各肢段长度目标增大 1.5%。'),
    'focal_plus':('焦距增大','原标定的像素焦距增加 0.5%。'),
    'focal_minus':('焦距减小','原标定的像素焦距减少 0.5%。'),
    'no_outline':('撤去轮廓项','移除直接的外轮廓贴合项，仍使用点观测。'),
}
NODES=NAMES+['L_tail','L_pick','R_tail','R_pick']
FIELDS=dict(body='xyz',blade='rails',centre='root',forward='heading',up='up',knee='knee',
            speed='speed',yaw_unwrapped='yaw',rps='rps',roll='roll',pitch='pitch')

def sample(trace,u):
    return {field:getattr(trace,src)[u].astype(np.float32) for field,src in FIELDS.items()}

def store(out,u,cases,states):
    assert len(states)==len(cases)==len(set(cases)) and len(states)>1
    data={name:np.stack([state[name] for state in states])for name in FIELDS}
    if not all(np.isfinite(x).all()for x in data.values()):raise ValueError('Non-finite refit')
    np.savez_compressed(out/'refits.npz',source_sha256=probe()['sha256'],u=u.astype(np.int32),case=cases,**data)

def analysis(A,B):
    u=B['u']
    cases=B['case'].tolist()
    base=cases.index('control')
    j=A['source_to_view'][A['primary_source'][u]]
    assert np.array_equal(A['view_to_capture'][j],u)
    assert np.array_equal(u,np.flatnonzero(A['capture_ok']&(A['camera_count']>0)))
    xyz=np.concatenate([B['body'],B['blade'].reshape(len(cases),len(u),4,3)],axis=2).astype(float)
    origin=xyz[base]
    sight=unit(origin-A['camera_centre'][j,None])
    diff=xyz-origin
    shift=B['centre'].astype(float)-B['centre'][base].astype(float)
    relative=diff-shift[:,:,None]
    world=norm(diff)
    local=norm(relative)
    # Resolve ties in case order, excluding the control itself.
    changed=np.delete(np.arange(len(cases)),base)
    icase=changed[world[changed].argmax(0)]
    ilocal=changed[local[changed].argmax(0)]
    ix=np.arange(len(u))[:,None]; iy=np.arange(len(NODES))
    worst=diff[icase,ix,iy]
    along=np.sum(worst*sight,axis=-1)
    across=norm(worst-along[...,None]*sight)
    columns=dict(max_m=norm(worst),max_case=B['case'][icase],depth_component_m=along,transverse_component_m=across,
                 max_relative_m=local[ilocal,ix,iy],max_relative_case=B['case'][ilocal])
    stats={}
    def freq(ix):
        return {str(k):int((ix==n).sum())for n,k in enumerate(cases) if (ix==n).any()}
    def by_rows(k):
        return dict(world_m=summarize(columns['max_m'][k]),centre_relative_m=summarize(columns['max_relative_m'][k]),
                  absolute_ray_m=summarize(abs(along[k])),transverse_m=summarize(across[k]),
                  max_world_case_counts=freq(icase[k]),max_relative_case_counts=freq(ilocal[k]))
    for i,key in enumerate(NODES):
        stats[key]=by_rows((slice(None),i))
        for title,field in [('world','max_m'),('relative','max_relative_m')]:
            at=columns[field][:,i].argmax()
            stats[key][title+'_peak']=dict(value_m=columns[field][at,i],u=u[at],primary_f=A['primary_source'][u[at]])
    views={str(key):by_rows(A['camera_name'][j]==key) for key in np.unique(A['camera_name'][j])}
    summary=dict(source_sha256=str(B['source_sha256']),observations=len(u),markers=NODES,case=cases,by_marker=stats,by_camera=views,
            fields={field:dict(shape=list(B[field].shape),axes='case,observed_u,then same as pose.npz')for field in FIELDS},
            details='Maxima over perturbations relative to the matched continuation (control), excluding gaps. World and centre-relative winners need not be the same. At the maximum world change, depth is signed along the ray from the original primary camera to the control marker and transverse is the residual magnitude. No probabilities or accuracy bounds. All positions are metres, and refit units follow pose.npz.')
    return columns,summary

def map_page(out,A,B,columns,schema):
    import base64
    cases=B['case'].tolist()
    u=B['u']
    primary=A['primary_source'][u]
    v=A['source_to_view'][primary]
    settings=dict(source=str(B['source_sha256']),cases=cases,titles=[TITLES[k]for k in cases],names=NODES,
                 rate=schema['uniform_hz'],u=u.tolist(),frames=primary.tolist(),
                 cameras=A['camera_name'][v].tolist(),blocks={})
    for key,x in columns.items():
        a=np.asarray(x)
        if a.dtype.kind=='U':
            target=np.zeros(a.shape,'u1')
            for i,c in enumerate(cases):target[a==c]=i
            assert np.array_equal(B['case'][target],a)
        else:target=a.astype('<f4')
        settings['blocks'][key]=base64.b64encode(target.tobytes()).decode('ascii')
    payload=json.dumps(settings,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    template=Path(__file__).with_name('stability.html').read_text('utf8')
    js=Path(__file__).with_name('stability.js').read_text('utf8')
    (out/'stability.html').write_text(template.replace('/*__SCRIPT__*/',js).replace('/*__PACK__*/',payload),encoding='utf8')
def analyse(out=Path('results')):
    schema=json.loads((out/'schema.json').read_text('utf8'))
    with np.load(out/'pose.npz',allow_pickle=False)as z:
        A={k:z[k]for k in ('source_to_view','primary_source','view_to_capture','camera_centre','camera_count',
                         'capture_ok','camera_name','time','capture_flags')}
    with np.load(out/'refits.npz',allow_pickle=False)as z:B=dict(z)
    assert str(B['source_sha256'])==schema['source_sha256']
    u=B['u']
    results,summary=analysis(A,B)
    rep=lambda x:np.repeat(x,len(NODES))
    base=dict(u=rep(u),motion_s=rep(A['time'][u]),primary_f=rep(A['primary_source'][u]),flags=rep(A['capture_flags'][u]),
              marker=np.tile(NODES,len(u)))
    table(out/'landmarks.csv',dict(base,**{k:v.reshape(-1)for k,v in results.items()}))
    map_page(out,A,B,results,schema)
    write_json(out/'validation/landmarks.json',summary)
    print('Landmark sensitivity',len(u),len(NODES),len(B['case']),'including control')
    return summary
if __name__=='__main__':analyse()
