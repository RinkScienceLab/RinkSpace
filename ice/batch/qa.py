"""Build offline, paired image / reprojection / side-view review plates.

Joints come from the export, reviewed contours from the original masks.
Times are resolved through the same
f -> j -> u mapping checked by tests.dataset, including views which share u.
The third pane deliberately rotates the image sightline by a quarter-turn.
"""
from collections import defaultdict
from html import escape
from pathlib import Path
import cv2
import numpy as np
from ice.util import get, read_many
from ice.cameras import summarize
from ice.timeline import samples
from . import load, save, sha

DEST = Path('results/validation/visual')
DARK = (36,28,23)
WHITE = (250,246,235)
SIDES = [(241,222,9),(57,136,255)]
BONES = ((5,7),(7,9),(9,23),(5,11),(11,13),(13,15))
CW, CH, SW = 268,294,218


def cadence(data):
    return 1./np.median(np.diff(data['time']))


def line(im, a, b, color, thickness=2, border=True):
    if border:
        cv2.line(im,tuple(a),tuple(b),DARK,thickness+2,cv2.LINE_AA)
    cv2.line(im,tuple(a),tuple(b),color,thickness,cv2.LINE_AA)


def text(im,x,y,msg,color=WHITE,sz=.54):
    cv2.putText(im,str(msg),(x,y),cv2.FONT_HERSHEY_SIMPLEX,sz,color,1,cv2.LINE_AA)


def skeleton(im, p, rail, hands, touch, full=True):
    p = np.rint(p).astype('i')
    if rail is not None:
        rail = np.rint(rail).astype('i')
    hands = np.rint(hands).astype('i')
    neck = (p[5]+p[6])//2
    head = (p[3]+p[4])//2
    if full:
        line(im,p[11],p[12],WHITE,1)
    for a,b in ((neck,head),(head,p[0]),(p[5],p[6])):
        line(im,a,b,WHITE,1)
    for i,color in enumerate(SIDES):
        for a,b in BONES if full else BONES[:3]:
            line(im,p[a+i],p[b+i],color)
        if rail is not None:
            mid = rail[i].mean(0).astype('i')
            line(im,p[15+i],mid,color)
            line(im,rail[i,0],rail[i,1],color,3)
            cv2.circle(im,tuple(rail[i,1]),3,(55,255,255),-1,cv2.LINE_AA)
            if touch[i]:
                cv2.circle(im,tuple(mid),5,WHITE,1,cv2.LINE_AA)
        for k in ([5,7,9,11,13,15] if full else [5,7,9]):
            cv2.circle(im,tuple(p[k+i]),3,DARK,-1,cv2.LINE_AA)
            cv2.circle(im,tuple(p[k+i]),2,color,-1,cv2.LINE_AA)
        for digit in hands[i,1:].reshape(5,4,2):
            cv2.polylines(im,[np.vstack([hands[i,0],digit])],False,color,1,cv2.LINE_AA)
    return im


def side_view(d,j,u):
    im = np.full((CH,SW,3),DARK,np.uint8)
    body,blade,hand = (d[k][u] for k in ('body','blade','hand'))
    x = d['camera_R'][j,2].copy()
    x[2]=0
    x/=np.maximum(1.e-8,np.linalg.norm(x))
    pts = np.vstack([body,blade.reshape(-1,3),hand.reshape(-1,3)])
    mid = d['centre'][u]
    extent = (pts-mid)@x
    cx = .5*(extent.max()+extent.min())
    ppm = min((SW-18)/max(1.22,np.ptp(extent)), (CH-42)/max(1.83,pts[:,2].max()))
    def project(a):
        return np.stack([SW*.5+((a-mid)@x-cx)*ppm,CH-25-a[...,2]*ppm],-1)
    for t in np.arange(.5,2.51,.5):
        y = round(CH-25-ppm*t)
        if y>0:
            cv2.line(im,(0,y),(SW,y),(62,51,45))
    cv2.line(im,(0,CH-25),(SW,CH-25),(135,144,126))
    skeleton(im,project(body),project(blade),project(hand),d['contact'][u])
    mm = np.round(d['rocker'][u,...,2].min(-1)*1000).astype('i')
    text(im,9,CH-6,f'L {mm[0]}',SIDES[0],.45)
    text(im,91,CH-6,f'R {mm[1]} mm',SIDES[1],.45)
    return im


def review_crop(d,j):
    """Enclose the observed AND fitted limbs, even after a tight person crop."""
    x,y,w,h=d['box'][j]
    if d['camera_ok'][j]:
        visible=d['image_observation'][j,d['image_weight'][j]>.29]
        pts=np.concatenate([visible,d['body_uv'][j],d['blade_uv'][j].reshape(-1,2),
                            d['hand_uv'][j].reshape(-1,2)],axis=0)
        # Reject unassigned zeros and unrelated, distant proposals.
        inside=(np.abs(pts-[x,y])<=max(w,h)*1.3).all(1)&np.any(pts!=0,axis=1)
        bounds=np.vstack((pts[inside],[x-w/2,y-h/2],[x+w/2,y+h/2]))
        x,y=(bounds.min(0)+bounds.max(0))*.5
        w,h=np.ptp(bounds,axis=0)
    return x,y,max(w/CW,h/CH,.28)*1.16


def outline_layer(src,d,j,crop):
    mask,M=d['_outlines'][j]
    def xy(v):
        return np.rint(crop((v-M[:,2])/M[0,0])).astype('i')
    im=src.copy()
    p,q=xy(np.array([[0,0],[255,255]]))
    cv2.rectangle(im,tuple(p),tuple(q),(202,104,242),1,cv2.LINE_AA)
    curves=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(im,[xy(v) for v in curves],-1,(69,244,119),1,cv2.LINE_AA)
    return im


def frame(d,item):
    f = item['frame']
    j = d['source_to_view'][f]
    u = d['view_to_capture'][j]
    raw = get(f)
    x,y,a = review_crop(d,j)
    if item['tag']=='outline_omissions':
        a*=1.22
    ok = d['camera_ok'][j]
    A = np.array([[1/a,0,CW*.5-x/a],[0,1/a,CH*.5-y/a]])
    def crop(p):
        return (p-[x,y])/a+[CW*.5,CH*.5]
    src = cv2.warpAffine(raw,A,(CW,CH),flags=cv2.INTER_CUBIC,borderValue=DARK)
    layer=outline_layer(src,d,j,crop) if item['tag']=='outline_omissions' else src.copy()
    if ok:
        overlay = skeleton(layer,*(crop(d[k][j]) for k in ('body_uv','blade_uv','hand_uv')),d['contact'][u])
        side = side_view(d,j,u)
    else:
        # Only the uncalibrated image-plane pose is defined here.
        full = 'local_body' in d and d['local_body'][j]
        overlay = skeleton(layer,crop(d['body_uv'][j]),None,crop(d['hand_uv'][j]),None,full)
        side = np.full((CH,SW,3),DARK,np.uint8)
        text(side,12,CH//2-8,'Local pose only',WHITE,.55)
        text(side,12,CH//2+14,'No rink position',SIDES[0],.47)
    tile = np.full((CH+35,CW*2+SW+8,3),DARK,np.uint8)
    tile[31:31+CH,:CW] = src
    tile[31:31+CH,CW+2:2*CW+2] = overlay
    tile[31:31+CH,CW*2+4:CW*2+4+SW] = side
    text(tile,7,21,'f '+str(f)+'    '+format(d['pts'][f],'.3f')+' s')
    text(tile,CW+7,21,f"{d['camera_name'][j]}    u {u}")
    text(tile,CW*2+10,21,item.get('label',item['tag'])[:25],(138,224,250),.49)
    return tile


def positions(d,events,review,flags):
    # Each row is one event, one cut or one posture change.
    ids = d['view_to_source']
    idx = d['source_to_view']
    rate = cadence(d)
    groups = defaultdict(list)
    def add(group,title,frames,tags):
        row = []
        for f,tag in zip(frames,tags):
            f = int(ids[idx[max(0,min(len(idx)-1,int(f)))]])
            j = int(idx[f])
            row.append(dict(frame=f,view=j,capture=int(d['view_to_capture'][j]),
                            calibrated=bool(d['camera_ok'][j]),tag=tag))
        groups[group].append(dict(title=title,items=row))
    for e in events['flights']:
        major = e['category']=='jump'
        a,b = e['u0'],e['u1']
        u = a+np.argmax(d['centre'][a:b+1,2])
        f = d['primary_source'][u]
        if f<0:
            f = e['focus_frame']
        add('jumps' if major else 'hops',e['label'],
            [e['start_frame'],f,e['end_frame']],[e['code']+' / '+x for x in ('off','apex','on')])
    for e in events['spins']:
        a,b = e['start_frame'],e['end_frame']
        n = np.linspace(idx[a],idx[b],9).round().astype('i')
        add('spins',e['label'],ids[n],[e['code']+' / '+str(i+1) for i in range(len(n))])
        for entry in e.get('yaw_bridges',[]):
            left,right=entry['anchors']
            n = np.linspace(idx[left],idx[right],9).round().astype('i')
            add('spins',e['label']+' · 肩髋横轴接近竖直',ids[n],['angle bridge']*9)
        phases = [s for s in e['phases'] if s['duration_s']>.19]
        if phases:
            add('phases',e['label']+' · '+'、'.join(s['name'] for s in phases),
                [s['focus_frame'] for s in phases],[e['code']+' / P'+str(i+1) for i in range(len(phases))])
    cuts = np.flatnonzero(np.diff(d['shot'])!=0)+1
    for i in cuts:
        span = samples(rate,.20)
        seq = (np.array([-span,-1,0,span-1])+i).clip(0,len(ids)-1)
        add('cuts',str(ids[i])+' · '+str(d['camera_name'][i-1])+' → '+str(d['camera_name'][i]),
            ids[seq],[f'out -{span}','out -1','in',f'in +{span-1}'])
    steps = np.diff(d['view_to_capture'])
    for i in np.flatnonzero((np.diff(d['shot'])==0)&(steps>1)):
        seq = np.array([i-1,i,i+1]) if i and d['shot'][i-1]==d['shot'][i] else [i,i+1]
        add('spacing',f'{ids[i]} → {ids[i+1]} · 镜内间隔 {steps[i]/rate*1000:.0f} 毫秒',
            ids[seq],['reference','before',f'+{steps[i]} samples'][-len(seq):])
    for typ,group in [('pose_relations','grips'),('overhead_catch','grips'),('held_spin','spins'),('held_skate','spins'),
                      ('low_visibility','visibility'),('boot_occluded','visibility'),('outline_omissions','outline'),
                      ('hand_ice','low'),('forearm_ice','low'),('knee_slide','low'),('low_lunge','low'),('boot_slide','low'),
                      ('settled_kneel','low'),('legs_occluded','low'),
                      ('limb_review','limbs'),('held_air','limbs'),('image_order','limbs'),('rail_order','limbs'),('occlusion_order','limbs'),('visible_free','limbs'),
                      ('above_knee','limbs'),('toe_steps','limbs'),('pick_contact','limbs')]:
        for item in review.get(typ,[]):
            a,b = item[:2]
            n = np.linspace(idx[a],idx[b],3).round().astype('i')
            title = typ+' · '+' / '.join(str(t) for t in item[2:] if isinstance(t,str))
            add(group,title,ids[n],[typ]*3)
            if group=='outline':
                for record in groups[group][-1]['items']:
                    record['label']='mask gap / '+' '.join(item[2:])
    for typ,mask in [('double',d['contact'].all(1)),('single',d['contact'].sum(1)==1)]:
        mask = mask & d['capture_ok'] & (d['camera_count']>0) & ~d['knee_ice'].any(1)
        runs = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
        runs = sorted([(a,b) for a,b in runs if b-a>=samples(rate,.12)],key=lambda r:r[0]-r[1])[:6]
        for a,b in sorted(runs):
            n = np.linspace(a,b-1,3).round().astype('i')
            add(typ,f'{b-a} 个采集时刻',d['primary_source'][n],[typ]*3)
    for name,seq in flags.items():
        if seq:
            add('outliers',name,seq,[name]*len(seq))
    return groups


def finger_rail_gap(hand,rail):
    """Exact distance between any digital bone and the finite rail chord."""
    hand=np.asarray(hand,dtype=float)[:,1:].reshape(len(hand),5,4,3)
    a=hand[:,:,:-1]
    b=hand[:,:,1:]
    c,d=np.asarray(rail,dtype=float).transpose(1,0,2)[:, :,None,None,:]
    return segment_distance(a,b,c,d).min(axis=(1,2))


def segment_distance(a,b,c,d):
    """The nearest pair includes an endpoint or two internal points.

    Parallel, zero-length and collinear segments need only the endpoint cases.
    """
    dot=lambda x,y:np.sum(x*y,axis=-1)
    def endpoint(p,q,v):
        t=np.clip(dot(p-q,v)/np.maximum(dot(v,v),1.e-20),0.,1.)
        return np.linalg.norm(p-q-v*t[...,None],axis=-1)
    f,g=b-a,d-c
    gap=np.minimum(np.minimum(endpoint(a,c,g),endpoint(b,c,g)),
                   np.minimum(endpoint(c,a,f),endpoint(d,a,f)))
    n=np.cross(f,g)
    area=dot(n,n)
    t=dot(np.cross(c-a,g),n)
    u=dot(np.cross(c-a,f),n)
    interior=(area>1.e-20)&(t>=0)&(t<=area)&(u>=0)&(u<=area)
    perpendicular=np.abs(dot(c-a,n))/np.sqrt(np.maximum(area,1.e-20))
    return np.where(interior,np.minimum(gap,perpendicular),gap)


def separation_check(d, *, include_gaps=False):
    """Screen internal geometric consistency, without relying on the fit loss."""
    x = d['body'].astype(float)
    u = d['primary_source']
    a,b = d['blade'].astype(float).transpose(2,0,1,3)
    rec = {}
    regions = [('rail',a[:,0],b[:,0],a[:,1],b[:,1],5.),
               ('shin',x[:,13],x[:,15],x[:,14],x[:,16],45.),
               ('thigh',x[:,11],x[:,13],x[:,12],x[:,14],55.),
               ('forearm',x[:,7],x[:,9],x[:,8],x[:,10],34.)]
    for key,start,end,c,e,limit in regions:
        value = 1000.*segment_distance(start,end,c,e)
        use = d.get('pose_available',d['capture_ok']) if include_gaps else d['capture_ok']
        valid = use & np.isfinite(value)
        if not include_gaps:
            valid &= (d['camera_count']>0) & (u>=0)
        if not valid.any():
            continue
        k = int(np.argmin(np.where(valid,value,np.inf)))
        rec[key] = dict(minimum_mm=float(value[k]),frame=int(u[k]),capture=int(k),threshold_mm=limit,
                        below=int(np.count_nonzero(valid & (value<limit))))
    return rec


def _refine_sweep(paths, j, mm, limit):
    """Bound the distance between the probes, subdividing only near the limit.

    Under linear interpolation any relative point velocity on the two
    segments is a convex combination of the four relative endpoint
    velocities. Their maximum norm L bounds the change of the minimum
    distance, including switches of closest features or sides. Hence on
    an interval of width h, distance >= (d_left + d_right - L*h) / 2.
    """
    velocity = [p[j+1]-p[j] for p in paths]
    speed = 1000.*np.maximum.reduce([np.linalg.norm(a-b, axis=-1).max(1)
                                    for a in velocity[:2] for b in velocity[2:]])
    if not np.isfinite(mm).all() or not np.isfinite(speed).all():
        raise ValueError('Non-finite swept geometry')
    below = mm.min(0)<limit
    phase, k = np.unravel_index(np.argmin(mm),mm.shape)
    width = 1./(len(mm)-1)
    best = (float(mm[phase,k]),int(k),float(phase*width))
    probe, idx = np.nonzero((mm[:-1]+mm[1:] < 2*limit+width*speed) & ~below)
    left, right = mm[probe,idx],mm[probe+1,idx]
    fraction = (probe+.5)*width
    extra = 0
    for _ in range(16):
        if not len(idx) or len(idx)>100000:
            break
        frames = j[idx]
        def middle(p):
            return p[frames]+fraction[:,None,None]*(p[frames+1]-p[frames])
        value = 1000.*segment_distance(*(middle(p) for p in paths)).min(1)
        extra += len(value)
        at = value.argmin()
        if value[at]<best[0]:
            best = (float(value[at]),int(idx[at]),float(fraction[at]))
        below[idx[value<limit]] = True
        width *= .5
        bound = 2*limit+width*speed[idx]
        lo = (left+value<bound) & ~below[idx]
        hi = (right+value<bound) & ~below[idx]
        left, right = np.r_[left[lo],value[hi]],np.r_[value[lo],right[hi]]
        fraction = np.r_[fraction[lo]-.5*width,fraction[hi]+.5*width]
        idx = np.r_[idx[lo],idx[hi]]
    unresolved = len(np.unique(idx[~below[idx]]))
    return best,dict(below=int(below.sum()),additional_probes=extra,unresolved=unresolved)


def _body_regions(x, tail, tip, a, b, scale):
    """Rebuild the other capsule pairs directly from the exported landmarks.

    Use 65% of the scaled outer distance as a hard review threshold.
    Exclude intended hand-to-skate and hand-to-calf contact.
    """
    from ice.skeleton import unit
    shoulder,elbow,wrist,palm=x[:,5:7],x[:,7:9],x[:,9:11],x[:,23:25]
    hip,knee,ankle=x[:,11:13],x[:,13:15],x[:,15:17]
    head=x[:,3:5].mean(1)
    top=unit(np.cross(x[:,0]-head,x[:,3]-x[:,4]))
    trunk=hip.mean(1,keepdims=True),shoulder.mean(1,keepdims=True)
    skull=(head-.021*scale*top)[:,None],(head+.026*scale*top)[:,None]
    arm,fore,hand=(shoulder,elbow),(elbow,wrist),(wrist,palm)
    thigh,shin,boot,rail=(hip,knee),(knee,ankle),(tail,tip),(a,b)
    threshold=.65*scale
    yield ('upper_arm',shoulder[:,:1],elbow[:,:1],shoulder[:,1:],elbow[:,1:],61.*threshold)
    for name,first,(c,d),radius in [
            ('arm_forearm',arm,fore,58.),('forearm_palm',fore,hand,44.),
            ('thigh_boot',thigh,boot,88.),('shin_boot',shin,boot,75.),
            ('thigh_rail',thigh,rail,65.),('boot_rail',boot,rail,46.)]:
        yield (name,*first,c[:,::-1],d[:,::-1],radius*threshold)
    for name,ends,radius in [('forearm',fore,27.),('palm',hand,18.),('rail',rail,8.),('boot',boot,38.)]:
        yield (name+'_trunk',*ends,*trunk,(radius+94.)*threshold)
        yield (name+'_head',*ends,*skull,(radius+74.)*threshold)


def swept_check(d, *, include_gaps=False, include_limbs=False, include_body=False, certify=False):
    """Screen straight paths between measured instants at 1/8 intervals.

    Include the endpoints once per interval. This finer diagnostic is
    independent of the optimizer's quadrature and collision model.
    """
    from ice.skeleton import GEAR
    u=d['primary_source']
    seen=(d.get('pose_available',d['capture_ok']) if include_gaps else d['capture_ok']).copy()
    if not include_gaps:
        seen&=(d['camera_count']>0)&(u>=0)
    j=np.flatnonzero(seen[1:]&seen[:-1])
    if not len(j):
        return {}
    f=d['forward'].astype(float)
    x=d['body'].astype(float)
    a,b=d['blade'].astype(float).transpose(2,0,1,3)
    scale=np.median(((b[seen]-a[seen])*f[seen]).sum(-1))/GEAR['rail']
    mid=d['rocker'][:,:,2]+.075*scale*d['up']
    tail,tip=mid-.055*scale*f,mid+.101*scale*f
    hip,knee,ankle=x[:,11:13],x[:,13:15],x[:,15:17]
    regions=[('thigh_shin',hip,knee,knee[:,::-1],ankle[:,::-1],52.),
             ('shin_rail',knee,ankle,a[:,::-1],b[:,::-1],35.),
             ('boot',tail[:,:1],tip[:,:1],tail[:,1:],tip[:,1:],49.),
             ('rail',a[:,:1],b[:,:1],a[:,1:],b[:,1:],4.)]
    if include_limbs:
        for key,base,limit in [('shin',13,45.),('thigh',11,55.),('forearm',7,34.)]:
            left,right=x[:,base:base+1],x[:,base+1:base+2]
            regions.append((key,left,x[:,base+2:base+3],right,x[:,base+3:base+4],limit))
    if include_body:
        regions.extend(_body_regions(x,tail,tip,a,b,scale))
    rec={}
    for key,start,end,c,e,limit in regions:
        def interpolate(y):
            p=y[j]
            return p[None]+(np.arange(9)/8.)[:,None,None,None]*(y[j+1]-p)[None]
        paths=start,end,c,e
        mm=1000.*segment_distance(*(interpolate(y) for y in paths)).min(axis=2)
        if certify:
            (minimum,k,fraction),stats=_refine_sweep(paths,j,mm,limit)
        else:
            phase,k=np.unravel_index(np.argmin(mm),mm.shape)
            minimum,fraction=float(mm[phase,k]),float(phase/8.)
            stats=dict(below=int((mm.min(0)<limit).sum()))
        rec[key]=dict(intervals=len(j),minimum_mm=minimum,first_capture=int(j[k]),
                      frames=[int(u[j[k]]),int(u[j[k]+1])],fraction=fraction,
                      threshold_mm=limit,**stats)
    return rec


def boot_heights(d):
    """Recover shell clearance using the centre rocker sample, not the chord."""
    from ice.skeleton import boot_clearance,GEAR
    good=d['capture_ok']
    forward=d['forward'].astype(float)
    blade=d['blade'].astype(float)
    rail=blade[good,:,1]-blade[good,:,0]
    # Project onto the fore-aft axis so unequal pick and tail lifts cancel.
    scale=np.median((rail*forward[good]).sum(-1))/GEAR['rail']
    return boot_clearance(d['rocker'][:,:,2],forward,d['up'],scale)


def numerical(d,review):
    ids = d['view_to_source']
    valid = d['camera_ok']
    good = d['capture_ok']
    flags,summary = {},{}
    rate = cadence(d)
    def rank(name,frames,values,eligible):
        ok = eligible & np.isfinite(values) & (frames>=0)
        summary[name] = summarize(values[ok])
        keep = []
        for k in np.argsort(np.where(ok,-values,np.inf)):
            if not ok[k] or len(keep)>=6:
                break
            if all(abs(int(frames[k])-f)>samples(rate,.60) for f in keep):
                keep.append(int(frames[k]))
        flags[name] = keep
    norm = lambda a: np.linalg.norm(a,axis=-1)
    # Exclude the eyes and the internally generated toe landmarks from this diagnostic.
    ix = list(range(5,17))
    uv = norm(d['body_uv'][:,ix]-d['image_observation'][:,ix])
    w = d['image_weight'][:,ix]
    err = np.sqrt((w*uv**2).sum(1)/np.maximum(w.sum(1),1.e-8))
    rank('body RMS % box',ids,100*err/np.maximum(1.,d['box'][:,2:].max(1)),valid&(w.sum(1)>4))
    steel = norm(d['blade_uv']-d['blade_observation']).mean(-1)
    keep = d['blade_weight']>.45
    rank('steel mean px',ids,np.where(keep,steel,0).max(-1),valid&keep.any(1))
    xyz = d['body'].astype(float)
    u = d['primary_source']
    observed = good & (d['camera_count']>0)
    step = observed[:-1]&observed[1:]
    # Remove trunk yaw from inter-sample displacements without interpolating gaps.
    def rotating(points):
        y = d['yaw_unwrapped'][:,None].astype(float)
        c,s = np.cos(y),np.sin(y)
        a,b,z = points.transpose(2,0,1)
        return np.stack([c*a+s*b,c*b-s*a,z],-1)
    local = rotating(xyz-d['centre'][:,None])
    exchanges = {}
    for part,joints in [('ankle',[15,16]),('wrist',[9,10]),('knee',[13,14]),('elbow',[7,8])]:
        pair = local[:,joints]
        delta = norm(np.diff(pair,axis=0))
        if part in ('ankle','wrist'):
            rank(part+' step m',u[1:],delta.max(1),step)
        alternate = norm(pair[1:,::-1]-pair[:-1]).mean(1)
        gain = delta.mean(1)-alternate
        # A prompt for reinspection, never used to permute an exported joint.
        suspect = np.flatnonzero(step & (gain>.055*25/rate) & (delta.min(1)>.085*25/rate) & (u[1:]>=0))
        exchanges[part] = [dict(frame=int(u[i+1]),same_m=float(delta[i].mean()),
                                reversed_m=float(alternate[i])) for i in suspect]
        if len(suspect):
            flags[part+' L/R?'] = [int(u[i+1]) for i in suspect[np.argsort(-gain[suspect])[:9]]]
    # Check the screen separately. A mislabeled crossing can be smooth in
    # depth but implausible in projection. Exclude rapid turns and cuts.
    yaw = d['yaw_unwrapped'][d['view_to_capture']]
    stable = valid[1:]&valid[:-1]&(np.diff(d['shot'])==0)&(np.abs(np.diff(yaw))<np.deg2rad(600/rate))
    screen = {}
    for part,j in [('ankle',15),('wrist',9)]:
        offset = (d['body_uv'][:,j]-d['body_uv'][:,j+1])*.5
        improvement = norm(np.diff(offset,axis=0))-norm(offset[1:]+offset[:-1])
        ratio = improvement/np.maximum(1.,d['box'][1:,2:].max(1))
        hits = np.flatnonzero(stable&(ratio>.08))
        screen[part] = [dict(frame=int(ids[i+1]),fraction_of_box=float(ratio[i])) for i in hits]
        if len(hits):
            flags[part+' screen?'] = [int(ids[i+1]) for i in hits[np.argsort(-ratio[hits])[:9]]]
    chord = norm(np.diff(rotating(d['forward']),axis=0)).max(1)
    rank('boot step deg',u[1:],np.rad2deg(2*np.arcsin(np.clip(chord*.5,0,1))),step)
    jump = norm(np.diff(d['trajectory'],axis=0))
    rank('centre step m',u[1:],jump,step)
    # Descriptive grip distances, independent of the fitter's loss code.
    grip = []
    for a,b,hand,dest,radius in review.get('pose_relations',[]):
        if not dest.endswith('skate'):
            continue
        j = np.flatnonzero(valid&(ids>=a)&(ids<=b))
        k = np.unique(d['view_to_capture'][j])
        rail = d['blade'][k,'LR'.index(dest[0])]
        base = rail[:,0]
        axis = rail[:,1]-base
        palm = xyz[k,23+'LR'.index(hand[0])]
        alpha = np.sum((palm-base)*axis,1)/np.maximum(1.e-6,np.sum(axis*axis,1))
        gap = norm(palm-base-axis*np.clip(alpha,0,1)[:,None])
        wrist = xyz[k,9+'LR'.index(hand[0])]
        t = np.sum((wrist-base)*axis,1)/np.maximum(1.e-6,np.sum(axis*axis,1))
        fingers = finger_rail_gap(d['hand'][k,'LR'.index(hand[0])],rail)
        grip.append(dict(range=[a,b],hand=hand,boot=dest,palm_to_rail_m=summarize(gap),
                         finger_to_rail_m=summarize(fingers),above_25mm=int((fingers>.025).sum()),
                         maximum_finger_gap_mm=1000.*float(fingers.max()) if len(k) else None,
                         peak_finger_gap_frame=int(u[k[fingers.argmax()]]) if len(k) else None,
                         wrist_to_rail_m=summarize(norm(wrist-base-axis*t.clip(0,1)[:,None])),
                         peak_gap_frame=int(u[k[gap.argmax()]]) if len(k) else None))
    far = [g['peak_finger_gap_frame'] for g in grip if g['above_25mm']]
    if far:
        flags['grip gap'] = far
    lifts = []
    for a,b,side,shape in review.get('overhead_catch',[]):
        k = np.unique(d['view_to_capture'][valid&(ids>=a)&(ids<=b)])
        leg = 'LR'.index(side)
        # Ear midpoint, not a model-dependent hair or skull surface.
        delta = d['blade'][k,leg,:,2].mean(1)-xyz[k,3:5,2].mean(1)
        lifts.append(dict(range=[a,b],leg=side,shape=shape,rail_minus_ears_m=summarize(delta),
                          fraction_above=float((delta>0).mean()) if len(k) else None,
                          ankle_minus_hip_m=summarize(xyz[k,15+leg,2]-xyz[k,11+leg,2])))
    if review.get('knee_slide') or review.get('hand_ice'):
        heights = {
            'boot':boot_heights(d),
            'hand':d['hand'][...,2].min(-1),
            'toe_heel':xyz[:,17:23,2].reshape(-1,2,3).min(-1),
            'steel':d['rocker'][...,2].min(-1)}
        floor = {}
        for key,z in heights.items():
            low = z.min(axis=1)
            use = good & (u>=0) & np.isfinite(low)
            if not use.any():
                continue
            worst = int(np.argmin(np.where(use,low,np.inf)))
            floor[key] = dict(minimum_mm=1000.*float(low[worst]),frame=int(u[worst]),
                              below_5mm=int(np.sum(use&(low<-.005))),
                              below_10mm=int(np.sum(use&(low<-.010))))
            if floor[key]['below_5mm']:
                flags[key+' floor'] = [int(u[worst])]
        summary['floor'] = floor
    if review.get('segment_clearance'):
        probes = summary['separation'] = separation_check(d)
        flags['closest axes'] = [v['frame'] for v in probes.values()]
        swept=summary['interframe']=swept_check(d)
        if swept:
            flags['swept axes']=list(dict.fromkeys(f for v in swept.values() for f in v['frames']))
    expected = d['review_support']
    checked = valid & (expected>=0)
    j = np.flatnonzero(checked)
    k = d['view_to_capture'][j]
    rocker = d['rocker'][k,expected[j],:,2].min(-1)
    summary['reviewed_support_height_m'] = summarize(rocker)
    summary['reviewed_support_over_14mm'] = int((rocker>.0141).sum())
    gaps = []
    for i in np.flatnonzero(np.diff(d['shot'])!=0)+1:
        first,last = d['view_to_capture'][i-1:i+1]
        a,b = int(min(first,last)),int(max(first,last))
        q = d['centre'][a:b+1]
        if np.isfinite(q).all():
            gaps.append(dict(cut=int(ids[i]),capture_delta=int(last-first),
                             center_displacement_m=float(norm(q[0]-q[-1])),
                             largest_adjacent_m=float(norm(np.diff(q,axis=0)).max(initial=0))))
    return dict(views=summary,grips=grip,lifts=lifts,cuts=gaps,possible_exchanges=exchanges,
                possible_screen_exchanges=screen),flags


def spin_direction(d,events,group='spins'):
    """Find brief reversals without differentiating the reported torso yaw.

    Fit a planar rotation to the head, shoulders and hips after subtracting
    translation. This stays informative in a sideways camel even when the
    horizontal projection of the shoulder line nearly vanishes. The direction
    is a review cue only. Choreography can include a genuine reversal.
    """
    rate=cadence(d)
    records=[]
    for spin in events[group]:
        if group=='flights' and spin['category']!='jump':continue
        a,b=spin['u0'],spin['u1']
        span=min(b-a,samples(rate,.16))
        if span<=0:continue
        xyz=d['body'][a:b+1].astype(float)
        head=xyz[:,[0,3,4]].mean(1,keepdims=True)
        points=np.concatenate((head,xyz[:,[5,6,11,12]]),axis=1)
        z=points[...,0]+1j*points[...,1]
        z-=z.mean(axis=1,keepdims=True)
        step=np.angle((z[1:]*z[:-1].conj()).sum(1))/(2*np.pi)
        if group=='flights':
            sign=1 if spin['rotation_turns']>=0 else -1
        else:
            sign=1 if spin['direction']=='CCW' else -1
        sums=np.r_[0.,np.cumsum(step)]
        tempo=sign*(sums[span:]-sums[:-span])*rate/span
        if not len(tempo) or not np.isfinite(tempo).all():
            continue
        start=a+int(tempo.argmin())
        ids=d['primary_source'][start:start+span+1]
        ids=ids[ids>=0]
        records.append(dict(code=spin['code'],turns=float(sums[-1]),span=span,
                            minimum_directed_rps=float(tempo.min()),start_capture=start,
                            frames=ids.tolist(),reverse=bool(tempo.min()<-.2)))
    return records


def spin_projections(d,events):
    """Check spin travel against raw detections, bypassing the body optimizer.

    A single imaged pixel does not localize an unknown point in 3D. Intersect
    rays with three hypothetical planes. Near-horizontal shots especially
    amplify uncertainty about boot height and image vertical position.
    """
    from ice.cameras import read
    from ice.ptz import plane
    cameras = read()
    rate = cadence(d)
    window = samples(rate,.84)
    minimum = samples(rate,.20)
    f = d['view_to_source']
    t = d['view_to_capture']
    with np.load('work/blade.npz') as proposals:
        if not (np.array_equal(cameras.ids,f) and np.array_equal(proposals['ids'],f)):
            raise ValueError('Spin projection clocks differ')
        confidence = proposals['confidence']
        points = proposals['uv'].mean(2)
    ok = (confidence>.4) & np.isfinite(points).all(-1)
    lower = np.where(ok,points[...,1],-np.inf).argmax(1)
    chosen = points[np.arange(len(f)),lower]
    valid = ok.any(1) & d['camera_ok'] & d['capture_ok'][t] & (d['axis_foot'][t]>0)
    with np.errstate(invalid='ignore',divide='ignore'):
        z = np.stack([plane(chosen,cameras.cam,cameras.center,z=h)[:,:2]
                      for h in (0,.015,.030)],1)
    plausible = np.isfinite(z).all((1,2)) & (np.abs(z[:,1])<np.array(cameras.dim[:2])/2+1).all(1)
    groups = []
    for item in events['spins']:
        windows = []
        mask = (f>=item['start_frame']) & (f<=item['end_frame'])
        j = np.flatnonzero(mask & valid & plausible)
        for shot in np.unique(d['shot'][j]):
            view = j[d['shot'][j]==shot]
            start = int(np.flatnonzero(mask & (d['shot']==shot))[0])
            timeblock = (view-start)//window
            for group in np.unique(timeblock):
                k = view[timeblock==group]
                if len(k)<minimum:
                    continue
                u = t[k]
                foot = d['axis_foot'][u]-1
                fitted = d['blade'][u,foot,:,:2].mean(1)
                estimate = np.median(fitted,0)
                raw = np.median(z[k],0)
                scatter = np.linalg.norm(z[k,1]-raw[1],axis=1)
                windows.append(dict(frames=[int(f[k[0]]),int(f[k[-1]])],views=len(k),
                         camera=str(d['camera_name'][k[0]]),shot=int(shot),
                         raw_xy_m=raw[1].round(4).tolist(),fitted_xy_m=estimate.round(4).tolist(),
                         gap_m=float(np.linalg.norm(estimate-raw[1])),
                         spread_m=float(np.median(scatter)),
                         height_sensitivity_m=float(np.linalg.norm(raw[2]-raw[0])*.5)))
        groups.append(dict(code=item['code'],range=[item['start_frame'],item['end_frame']],
                           candidate_views=int((mask&valid).sum()),in_bounds_views=len(j),
                           windows=windows,gap_m=summarize([v['gap_m'] for v in windows])))
    return dict(spins=groups,threshold=.4,window_views=window,
       method=f'按镜头每 {window} 个有效视图分窗。选置信度超过 0.4 的候选中图像位置较低的刀刃中点，'
              f'用已标定射线与 15 毫米等高面求交。窗口内至少 {minimum} 个候选，舍弃超出冰面外接矩形一米以上的交点。'
              '比较候选与重建支撑刀中点的平面位置中位数。spread 为到窗口中位点距离的中位数。'
              'height_sensitivity 为假设刀中点在 0 与 30 毫米时，两个中位点间距的一半。'
              '原始候选也是拟合输入。此项检查位移是否在图像证据中出现，不能证明三维位置准确。')


TITLES = dict(jumps='跳跃 · 起跳、最高点、落冰',hops='跳接与编排小跳',spins='持续旋转',
              spacing='镜内长间隔 · 前后原帧',
              visibility='雾区、低对比与局部出画',outline='轮廓漏分 · 原始边界与修正后投影',
              phases='旋转姿态分段',grips='手部关系与抓刀',cuts='切镜前后',low='触冰与遮挡',
              limbs='伸展与遮蔽肢体',double='双脚滑行',single='单足支撑',outliers='重点复查帧')


def render(groups, name, trace):
    pages = {}
    for group,rows in groups.items():
        cols = 4 if group=='cuts' else 3
        pages[group] = []
        items = [it for row in rows for it in row['items']]
        for i in range(0,len(items),cols*4):
            tag = f'{group}-{i//(cols*4)+1:02}.jpg'
            page = items[i:i+cols*4]
            tiles = list(read_many(page,lambda item:frame(trace,item),5))
            while len(tiles)%cols:
                tiles.append(np.full_like(tiles[0],DARK))
            sheet = np.vstack([np.hstack(tiles[k:k+cols]) for k in range(0,len(tiles),cols)])
            if not cv2.imwrite(str(DEST/tag),sheet,[cv2.IMWRITE_JPEG_QUALITY,95]):
                raise IOError(tag)
            pages[group].append(dict(file=tag,frames=[it['frame'] for it in page],sha256=sha(DEST/tag)))
    page_index(groups,name,pages)
    return pages


def page_index(groups,name,pages):
    """Rebuild navigation independently of the signed image inventory."""
    html = []
    for group,rows in groups.items():
        title = TITLES[group]
        cols = 4 if group=='cuts' else 3
        html.append(f'<section id="{group}"><h2>{title}</h2>')
        for i,sheet in enumerate(pages[group],1):
            tag = sheet['file']
            width = cols*(CW*2+SW+8)
            height = ((len(sheet['frames'])+cols-1)//cols)*(CH+35)
            html.append(f'<a href="{tag}"><img alt="{title} {i}" loading="lazy" '
                        f'width="{width}" height="{height}" src="{tag}"></a>')
        html.append('<details><summary>取样帧与复核项目</summary>')
        for row in rows:
            frames = '、'.join(f'<a href="../../../replay/index.html?f={f}&amp;mode=fusion">{f}</a>'
                              for f in (int(it['frame']) for it in row['items']))
            html.append(f'<p>{escape(row["title"])}　{frames}</p>')
        html.append('</details></section>')
    links = ''.join(f'<a href="#{key}">{TITLES[key].split(" · ")[0]}</a>' for key in groups)
    legend=('<p>轮廓漏分组中，投影格的绿线为原始分割边界，紫线为裁框边界。'
            '画面范围放大后，可能只看到裁框的一部分。漏掉的肢体单独解除轮廓外侧惩罚。</p>'
            if 'outline' in groups else '')
    out = f"""<!doctype html>
<html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(name)} · 投影复核</title><style>
body{{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;margin:0 auto;max-width:1580px;padding:3vw;background:#f5f6f4;color:#192731}}
h1{{font-size:clamp(24px,3vw,42px)}} h2{{margin-top:2.3em;font-size:1.35rem}}
img{{display:block;width:100%;height:auto;margin:.8em 0;border-radius:8px}}a{{color:#116572;text-underline-offset:4px}}
nav{{display:flex;flex-wrap:wrap;gap:.4em 1em;padding:1em 0}}summary{{cursor:pointer}}details{{color:#53646b}}
p{{max-width:78em}}body>p b{{color:#9e4b21}}
</style><a href="../../analysis.html">← 返回分析</a>　<a href="../../../replay/index.html">打开回放</a>
<h1>{escape(name)} <small> / 投影复核</small></h1>
<p>每格从左至右为原片、同机位投影和沿相机侧向观察的三维重建。青色为运动员左侧，橙色为右侧，黄色为刀齿端，白圈表示接触估计。
侧视图水平线相隔 0.5 米，下方数字为两刀最低点离冰高度，单位为毫米。<b>侧视图由同一模型生成，不能作为另一台相机的实测画面。</b></p>
<p>f 为解码帧，u 为对齐机位时延后的采集时刻。跳跃中间一格取估计身体中心最高点。特写仅叠加局部姿态，没有绝对定位与刀高读数。点图可看原尺寸，展开各组取样记录可点帧号进入叠加回放。</p>
{legend}<nav>{links}<a href="manifest.json">数据清单</a></nav>{''.join(html)}</html>"""
    (DEST/'index.html').write_text(out,encoding='utf8')


def retire_sheets(pages):
    """Only move previously generated and unmodified surplus images to work."""
    manifest = DEST/'manifest.json'
    if not manifest.is_file():
        return
    old = load(manifest)
    present = {sheet['file'] for group in pages.values() for sheet in group}
    for group in old['pages'].values():
        for sheet in group:
            name = sheet['file']
            if name in present or Path(name).name!=name or not name.endswith('.jpg'):
                continue
            path = DEST/name
            if path.is_file() and not path.is_symlink() and sha(path)==sheet['sha256']:
                archive = Path('work/previous_sheets')/sha(manifest)[:16]
                archive.mkdir(parents=True,exist_ok=True)
                if not (archive/name).exists():
                    path.rename(archive/name)


def build():
    DEST.mkdir(parents=True,exist_ok=True)
    with np.load('results/pose.npz',allow_pickle=False) as npz:
        data = dict(npz)
    review = load('annotations/review.json')
    meta = load('meta.json')
    digest = sha('input.mp4')
    if not (digest==meta['clip_sha256']==review['sha256']==load('results/schema.json')['source_sha256']):
        raise ValueError('Visual review source mismatch')
    events = load('results/events.json')
    profile = load('program.json')
    project = load('ice-project.json')
    publication = dict(sha256=digest,name=meta['skater_name'],source_slice_s=meta['source_slice_s'],
                       blade_profile=project.get('blade_profile','frozen'),appearance=profile['appearance'],
                       clock=profile.get('clock_review',''),notes=review.get('review_notes',[]),
                       spin_groups=review.get('spin_groups',[]),
                       shots=[{k:v.get(k) for k in ('id','type','range','acquisition_offset','acquisition_steps')}
                              for v in profile['views']])
    if project.get('boot_profile'):
        test = load('work/instep_test.json')
        if not (test['applied'] and test['sha256']==digest and test['profile']==project['boot_profile']):
            raise ValueError('Shoe observations are out of date')
        publication['instep'] = test
    if any(v.get('acquisition_steps') for v in profile['views']):
        from .spacing import outline_steps
        publication['spacing_outlines']=outline_steps(profile['views'])
    save('results/validation/program_review.json',publication)
    metrics,flags = numerical(data,review)
    metrics['spin_projection'] = spin_projections(data,events)
    for group,name in [('spins','spin'),('flights','jump')]:
        direction = metrics[name+'_direction'] = spin_direction(data,events,group)
        flags[name+' reversal'] = [f for r in direction if r['reverse'] for f in r['frames']]
    groups = positions(data,events,review,flags)
    if 'outline' in groups:
        ids=np.unique([it['view'] for row in groups['outline'] for it in row['items']])
        with np.load('work/seg.npz',allow_pickle=False) as seg:
            if not np.array_equal(seg['ids'],data['view_to_source']):
                raise ValueError('Review masks belong to different views')
            masks=np.unpackbits(seg['masks'][ids],axis=-1)
            data['_outlines']={j:(mask,M) for j,mask,M in zip(ids,masks,seg['affine'][ids])}
    pages = render(groups,meta['skater_name'],data)
    retire_sheets(pages)
    count = sum(len(row['items']) for v in groups.values() for row in v)
    distinct = len({it['frame'] for rows in groups.values() for row in rows for it in row['items']})
    save(DEST/'manifest.json',dict(sha256=digest,pose_sha256=sha('results/pose.npz'),
         review_sha256=sha('annotations/review.json'),positions=count,distinct_frames=distinct,
         titles=TITLES,pages=pages,groups=groups,diagnostics=metrics))
    print('review positions',count,'distinct',distinct,'sheets',sum(map(len,pages.values())))


if __name__=='__main__':
    build()
