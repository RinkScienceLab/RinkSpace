"""Conditional cross-view prediction at four hypothesized shared instants.

Use tests.crossview for separate training and four blind, single-view solves.
This module only reads completed solves and never passes annotations back. The
calibration, potential exposure matches and interpretation of sides are shared.
"""
import argparse, base64, csv, json
from pathlib import Path
import av, cv2
import numpy as np
from .skeleton import NAMES,norm,center,unit
from .timeline import load
from .cameras import read,summarize
from .ptz import ray,project
from .consistency import triangulate
from .util import write_json,probe

names=NAMES+['L_tail','L_pick','R_tail','R_pick','head']
def get(file):return json.loads(Path(file).read_text('utf8'))
def exposure(pose,frame):
    j=int(pose['source_to_view'][frame])
    u=int(pose['view_to_capture'][j])
    assert pose['view_to_source'][j]==frame and pose['capture_ok'][u] and pose['camera_ok'][j]
    x=pose['body'][u].astype(float)
    rails=pose['blade'][u].astype(float)
    pts=np.vstack([x,rails.reshape(-1,3),center(x,3)])
    assert len(pts)==len(names) and np.isfinite(pts).all()
    return dict(body=pts,centre=pose['centre'][u].astype(float),support=int(pose['support'][u]),u=u)
def source_pair(t,exp):
    j=t.idx[exp['frames']]
    assert np.array_equal(t.frames[j],exp['frames'])
    return j

def collect(folder):
    from tests.crossview import clips,N,TRAIN,CUTS,PAD
    from run import sha
    t,C=load(),read()
    digest=probe()['sha256']
    meta=get(folder/'design.json')
    assert digest==meta['input']==sha('input.mp4')
    labels=get('annotations/blades.json')
    train=get(folder/'train/annotations/blades.json')
    assert train=={k:v for k,v in labels.items() if v['subset']=='train' and min(abs(v['frame']-c) for c in CUTS)>PAD}
    weights={f'blade_full_{k}.pt':sha(folder/f'train/weights/blade_full_{k}.pt') for k in TRAIN}
    views={}
    targets=set(x for pair in get('annotations/pairs.json')['pairs'] for x in pair['frames'])
    entries=[]
    for name,frames in clips(t):
        root=folder/name
        info=get(root/'source.json')
        assert info['source']==digest and info['exact_images']==N
        assert np.array_equal(frames,info['frames']) and sha(root/'input.mp4')==info['clip']
        run=get(root/'trial.json')
        assert run['info']['settings']['weights']==weights and len(run['completed'])==len(run['info']['commands'])
        assert not list((root/'annotations').glob('*.json'))
        assert get(root/'results/validation/invariants.json')['ok']
        assert get(root/'results/schema.json')['source_sha256']==info['clip']
        sub=read(root/'work/cameras.npz')
        j=t.idx[frames]
        assert np.max(abs(sub.center-C.center[j]))<1.e-7 and np.max(abs(sub.cam-C.cam[j]))<1.e-7
        with np.load(root/'results/pose.npz',allow_pickle=False)as z:
            for i,f in enumerate(frames):
                if f in targets:views[int(f)]=exposure(z,i)
        entries.append(dict(sha256=info['clip'],frame_range=[int(frames[0]),int(frames[-1])],matched_images=N))
    assert set(views)==targets
    return dict(source=digest,design=meta,clips=entries,train_count=len(train),excluded_count=sum(
           v['subset']=='train' for v in labels.values())-len(train),train_sha256=sha(folder/'train/annotations/blades.json'),
           weights=weights,names=names,views=views,notes='Four monocular fits. Shared full-film calibration and inferred synchronization, same generic priors. No review labels or poses in the fits. Specialist training excludes all four clips and a buffer. The named landmarks use the same post-fit interpretation of stance side as overlap_check.json.')

def summarize_rows(rows):
    fields=['own_error_px','held_error_px','joint_error_px','held_height_percent','mono_to_midpoint_m',
            'joint_to_midpoint_m','mono_gap_m','ray_gap_m','swapped_error_px','swapped_ray_gap_m']
    result={k:summarize([row[k] for row in rows]) for k in fields}
    result['lower_error_than_swapped']=sum(r['held_error_px']<r['swapped_error_px'] for r in rows)
    result['smaller_ray_gap_than_swapped']=sum(r['ray_gap_m']<r['swapped_ray_gap_m'] for r in rows)
    return result

def evaluate(data):
    assert data['source']==probe()['sha256'] and data['names']==names
    t,C=load(),read()
    overlap=get('work/overlap_check.json')['records']
    specs=get('annotations/pairs.json')['pairs']
    stats=[];pairs=[]
    with np.load('results/pose.npz',allow_pickle=False) as z:
        for index,spec in enumerate(specs):
            frames=spec['frames']
            j=source_pair(t,spec)
            poses=[np.array(data['views'][str(f)]['body']) for f in frames]
            combined=exposure(z,frames[0])
            assert combined['u']==exposure(z,frames[1])['u']
            xyz=np.stack(poses+[combined['body']])
            if hasattr(C,'project'):
                uv=np.stack([np.stack([C.project(xyz[p_i],j=int(j_k)) for j_k in j],axis=0) for p_i in range(len(xyz))],axis=0)
            else:
                uv=project(xyz[:,None],C.cam[j][None,:,None],C.center[j][None,:,None])
            # A within-cut, wrong-time comparison uses exactly the other
            # paired instant (40 ms earlier or later). Preserve marker labels.
            other=specs[index^1]
            oj=source_pair(t,other)
            observed=[r for r in overlap if r['frames']==frames]
            swapped={r['name']:r for r in overlap if r['frames']==other['frames']}
            assert len(observed)==len(swapped)==len(spec['points'])
            boxes=z['box'][j]
            marks=[]
            for m in observed:
                name=m['name'];k=names.index(name)
                x=np.array(m['image_points'])
                assert norm(xyz[2,k]-m['estimate_m'])<2.e-5
                errs=norm(uv[:,:,k]-x)
                radii=norm(xyz[:,k]-m['midpoint_m'])
                gap=norm(xyz[0,k]-xyz[1,k])
                mark=dict(name=name,k=k,observed=x,tri=m['midpoint_m'],angle=m['crossing_angle_deg'],
                          skew=m['closest_ray_distance_m'],gap=gap,distances=radii,errors=errs)
                if hasattr(C,'ray'):
                    res_r=C.ray(x,j=j,unit=True)
                    r,orig_pair=res_r.direction,res_r.origin_m
                else:
                    r,orig_pair=unit(ray(x,C.cam[j])),C.center[j]
                lengths=np.linalg.lstsq(np.column_stack([r[0],-r[1]]),orig_pair[1]-orig_pair[0],rcond=None)[0]
                hits=orig_pair+lengths[:,None]*r
                assert min(lengths)>0 and norm(hits.mean(0)-mark['tri'])<1.e-5
                mark.update(rays=r,hits=hits)
                marks.append(mark)
                for a in (0,1):
                    b=1-a
                    alt=other['frames'][a]
                    q=np.array(data['views'][str(alt)]['body'][k])
                    alt_xy=np.array(swapped[name]['image_points'])[a]
                    if hasattr(C,'ray'):
                        res_alt=C.ray(np.array([alt_xy,x[b]]),j=np.array([oj[a],j[b]]),unit=True)
                        r,orig_alt=res_alt.direction,res_alt.origin_m
                        swap_proj=C.project(q[None],j=int(j[b]))[0]
                    else:
                        r,orig_alt=unit(ray(np.array([alt_xy,x[b]]),C.cam[[oj[a],j[b]]])),C.center[[oj[a],j[b]]]
                        swap_proj=project(q,C.cam[j[b]],C.center[j[b]])
                    _,dg=triangulate(orig_alt,r)
                    row=dict(pair=index+1,u=combined['u'],source_frame=frames[a],target_frame=frames[b],
                             alternate_source=alt,name=name,source_self_x_px=x[a,0],source_self_y_px=x[a,1],
                             measured_x_px=x[b,0],measured_y_px=x[b,1],predicted_x_px=uv[a,b,k,0],predicted_y_px=uv[a,b,k,1],
                             own_error_px=errs[a,a],held_error_px=errs[a,b],joint_error_px=errs[2,b],
                             held_height_percent=100*errs[a,b]/boxes[b,3],mono_to_midpoint_m=radii[a],
                             joint_to_midpoint_m=radii[2],mono_gap_m=gap,ray_gap_m=m['closest_ray_distance_m'],
                             ray_angle_deg=m['crossing_angle_deg'],swapped_error_px=norm(swap_proj-x[b]),
                             swapped_ray_gap_m=dg)
                    stats.append(row)
            pairs.append(dict(frames=frames,u=combined['u'],view_id=[str(C.label[k]) for k in j],
                 centre=C.center[j],camera=C.cam[j],boxes=boxes,xyz=xyz,uv=uv,marks=marks,
                 difference_m=norm(xyz[0,:25]-xyz[1,:25]),body_centre_gap_m=norm(
                 np.array(data['views'][str(frames[0])]['centre'])-data['views'][str(frames[1])]['centre'])))
    summary=dict(source=data['source'],n_pairs=len(pairs),n_marks=sum(len(item['marks']) for item in pairs),
        n_predictions=len(stats),all=summarize_rows(stats),pairs=[summarize_rows([r for r in stats if r['pair']==n+1])
        for n in range(len(pairs))],by_target=dict(before=summarize_rows([r for r in stats if r['source_frame']>r['target_frame']]),
        after=summarize_rows([r for r in stats if r['source_frame']<r['target_frame']])),
        notes='Self/held errors compare disjoint single-view solutions to image labels, joint includes both views. Percent is relative to target detector box height. Swapped uses the adjacent instant for the source only. Each ray pair and mono_gap_m appears twice, once per direction. Paired instants and points are correlated. No external metric truth.')
    return pairs,stats,summary

def photos(pairs):
    # One original, non-resampled crop from each view. A video rather than
    # a saved webpage screen shot is the source for these 8 measurements.
    t=load()
    src={}
    with av.open('input.mp4') as stream:
        v=stream.streams.video[0]
        v.thread_type='AUTO'
        for shot in [0,2]:
            frames=sorted(f for pair in pairs[shot:shot+2] for f in pair['frames'])
            times=[t.pts[f] for f in frames]
            stream.seek(int((times[0]-.05)/v.time_base),stream=v)
            for frame in stream.decode(v):
                ts=float(frame.pts*frame.time_base)
                if ts>times[-1]+.0001:break
                for f,pt in zip(frames,times):
                    if abs(pt-ts)<.0001:src[f]=frame.to_ndarray(format='bgr24')
    assert len(src)==8
    for p in pairs:
        p['photos']=[]
        for i,f in enumerate(p['frames']):
            a=np.vstack([p['uv'][:,i].reshape(-1,2),[m['observed'][i] for m in p['marks']]])
            x,y,w,h=p['boxes'][i]
            a=np.vstack([a,[x-w*.5,y-h*.5],[x+w*.5,y+h*.5]])
            mid=(a.min(0)+a.max(0))*.5
            unit_px=int(np.ceil(max(np.ptp(a[:,0])/4,np.ptp(a[:,1])/5)*1.18))
            tw,th=unit_px*4,unit_px*5
            assert tw<=1920 and th<=1080,(f,tw,th)
            left,top=np.rint(np.clip(mid-[tw/2,th/2],[0,0],[1920-tw,1080-th])).astype(int)
            assert ((a>=[left,top])&(a<[left+tw,top+th])).all(),(f,a.min(0),a.max(0))
            roi=src[f][top:top+th,left:left+tw]
            ok,buf=cv2.imencode('.png',roi,[cv2.IMWRITE_PNG_COMPRESSION,6])
            assert ok
            p['photos'].append(dict(rect=[left,top,tw,th],image=base64.b64encode(buf).decode('ascii')))

def html(pairs,summary,data):
    base=Path(__file__).with_name('crossview.html').read_text('utf8')
    js=Path(__file__).with_name('crossview.js').read_text('utf8')
    def clean(v):
        if isinstance(v,np.ndarray):return v.round(8).tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    payload=dict(pairs=pairs,summary=summary,train=data['train_count'],excluded=data['excluded_count'])
    encoded=json.dumps(payload,allow_nan=False,default=clean,separators=(',',':')).replace('<','\\u003c')
    return base.replace('/*__SCRIPT__*/',js).replace('/*__PACK__*/',encoded)
def export(source=None,output=Path('results')):
    assert output.is_dir()
    base=Path('work/crossview_fits.json')
    if source is not None:write_json(base,collect(source))
    data=get(base)
    pairs,rows,stats=evaluate(data)
    photos(pairs)
    result=html(pairs,stats,data)
    (output/'validation').mkdir(exist_ok=True)
    write_json(output/'validation/crossview.json',dict(stats,training=data))
    with (output/'crossview.csv').open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    (output/'crossview.html').write_text(result,encoding='utf8')
    print('Cross-view predictions',len(rows),'median',stats['all']['held_error_px']['median'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--collect',type=Path)
    args=cli.parse_args()
    export(args.collect)
