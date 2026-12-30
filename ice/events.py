"""Two-pass event model. Never infer a jump name from flight time or a score from the video.
Stage one is image-only. Optional review is keyed to the SHA of a single movie.
"""
from pathlib import Path
import json,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d,binary_closing,median_filter
from .util import probe,write_json
from .cameras import read
from .timeline import load,samples
from .clocking import Clock
from .phase import ranges,TAU
from .flights import detect

def review_file(file='annotations/review.json'):
    if file and Path(file).is_file():
        r=json.loads(Path(file).read_text('utf8'))
        if r.get('sha256')==probe()['sha256']:return r
    return {}

def spin_windows(C,T,q,jumps):
    v,phi=q['v'],q['phase']
    hz=float(T.rate)
    out=[]
    for sign in [1,-1]:
        mask=(sign*v>1.10)&C.valid
        on=binary_closing(mask,structure=np.ones(max(1,round(hz*.75)),bool))
        for start,end in ranges(on):
            if (end-start)/hz<1.75:continue
            if np.mean(mask[start:end])<.63:continue
            for j in jumps:
                # A flying entry can have a spinning approach. Begin at the landing.
                if start<=j['b']<start+1.55*hz:start=j['b']
            b=end-1
            if sign*(phi[b]-phi[start])<3.3:continue
            out.append(dict(a=int(start),b=int(b),start=int(C.ids[start]),end=int(C.ids[b]),
                            rev=float(phi[b]-phi[start]),sign=int(sign)))
    return sorted(out,key=lambda j:j['a'])

def reviewed_candidates(T,auto,r):
    """An exhaustive, clip-bound review may add missed events or reject false ones.

    Never attach a nearby, unrelated automatic candidate to a manual addition.
    Missing automatic boundaries remain null throughout the data product.
    """
    rate=float(T.rate)
    if not r.get('complete_events'):
        for row in auto:
            edit=next((j for j in r.get('flights',[]) if abs(T.idx[j['near']]-T.idx[row['candidate']])<=.18*rate),{})
            if row['type']!='weak' or edit:
                yield row,edit
        return
    end=-1
    used=set()
    for j in r['flights']:
        off,peak,on=(int(j[k]) for k in ('off','near','on'))
        if not 0<=off<peak<on<len(T.idx) or T.idx[off]<end or T.idx[on]-T.idx[off]<2:
            raise ValueError('Invalid reviewed flight '+str(j))
        end=T.idx[on]
        kind=j['type']
        if kind not in ('rotational','hop'):raise ValueError(kind)
        matches=[v for v in auto if off<=v['candidate']<=on and v['candidate'] not in used]
        if matches:
            best=min(matches,key=lambda v:abs(v['candidate']-peak))
            used.add(best['candidate'])
            row=dict(best,type=kind)
        else:
            row=dict(type=kind,candidate=None,takeoff_near=None,landing_near=None)
        yield row,j

def reviewed_spins(C,T,q,r):
    out=[]
    end=-1
    for item in r['spins']:
        lo,hi=item['range']
        if not 0<=lo<=item['near']<=hi<len(T.idx):raise ValueError(item)
        a,b=int(T.idx[lo]),int(T.idx[hi])
        if a<=end or b<=a:raise ValueError('Invalid spin range')
        end=b
        rev=float(q['phase'][b]-q['phase'][a])
        out.append(dict(a=a,b=b,start=int(C.ids[a]),end=int(C.ids[b]),rev=rev,
                        sign=1 if rev>=0 else -1,reviewed=True))
    return out

def head_passes(C,T,spins,review,dt):
    """Local fallback for a sustained spin that falls below the frequency gate.

    A pass is a successive same-side extremum of the head's horizontal
    offset from the pelvis, verified in the footage. Require a single view
    and an intervening opposite excursion. Never extrapolate to the entry,
    exit or a flight. Keep the automatic phase in work/phase.npz for audit.
    """
    passes=review.get('head_passes',[])
    if not passes:return
    from scipy.interpolate import PchipInterpolator
    from scipy.signal import find_peaks
    with np.load('work/measure.npz') as m:
        p=m['pts']
        x=(p[:,[0,3,4],0].mean(1)-p[:,11:13,0].mean(1))/m['scale']
    x=gaussian_filter1d(x,.048*float(T.rate))
    last=-1
    for frames in passes:
        if len(frames)<3 or min(frames)<0 or max(frames)>=len(T.idx):
            raise ValueError('Invalid reviewed head passes')
        ids=T.idx[np.asarray(frames,dtype=int)]
        a,b=int(ids[0]),int(ids[-1])
        spin=next((s for s in spins if s['a']<=a<b<=s['b']),None)
        if (a<=last or spin is None or np.any(np.diff(ids)<samples(T.rate,.16))
                or np.any(C.shot[a:b+1]!=C.shot[a]) or not C.valid[a:b+1].all()
                or not np.all(np.isfinite(x[a:b+1]))):
            raise ValueError('Head passes require one continuous measured spin')
        side=np.sign(x[a])
        opposite=[]
        for i,j in zip(ids[:-1],ids[1:]):
            y=side*x[i:j+1]
            opposite.append(i+int(np.argmin(y)))
            skipped,_=find_peaks(y,height=.15,prominence=.30)
            if (len(skipped) or min(y[0],y[-1])<.15 or y.min()>-.15
                    or max(y)-min(y[0],y[-1])>.12):
                raise ValueError('Check head excursion against frames '+str(frames))
        # Interpolate in effective samples, allowing rates to change. A PTZ
        # camera's image-right direction has azimuth -pan in rink coordinates.
        pan=np.unwrap(C.cam[a:b+1,0])/TAU
        knots=spin['sign']*np.arange(len(ids))-pan[ids-a]
        phase=PchipInterpolator(ids,knots)(np.arange(a,b+1))
        # A hand-supported entry can accelerate within a single turn. If
        # the automatic clock is monotone and tracks every cycle, keep its
        # timing when it predicts the intervening excursions more closely.
        clock=spin['sign']*np.r_[0.,np.cumsum(dt[a:b])]
        at=ids-a
        if np.all(np.diff(clock)>0) and np.all(abs(np.diff(clock[at])-1.)<.125):
            warped=PchipInterpolator(clock[at],knots)(clock)
            mid=np.asarray(opposite)-a
            expected=spin['sign']*(np.arange(len(mid))+.5)-pan[mid]
            def miss(p):
                return np.mean(abs(p[mid]-expected)*np.diff(ids))
            if miss(warped)+1.<miss(phase):
                phase=warped
        spin.setdefault('head_passes',[]).append(dict(frames=frames,
            automatic_turns=float(dt[a:b].sum()),observed_turns=float(phase[-1]-phase[0])))
        dt[a:b]=np.diff(phase)
        last=b

def aerial_cycle(yaw,agreement,transverse,rate):
    """Identify a missed wrap of the 3D axis inside one reviewed flight.

    Demand independent image evidence of a full passage (e.g. front,
    back, front) in BOTH the shoulders and hips. A briefly reversed
    3D trace must disagree across estimators and return to its original
    value instead of advancing. Do not infer turns from the jump label.
    """
    step=np.diff(yaw)
    sign=np.sign(np.median(step))
    if sign==0 or np.median(step)*sign*rate<2 or np.min(agreement)>.43:
        return
    back=np.flatnonzero(step*sign<0)
    if not len(back) or step[back].sum()*sign>-.25:
        return
    q=np.asarray(transverse)
    near=np.where((q>.07).all(1),1,np.where((q<-.07).all(1),-1,0))
    strong=np.flatnonzero(near)
    if not len(strong):
        return
    runs=np.split(strong,np.flatnonzero(np.diff(near[strong]))+1)
    peaks=[r[abs(q[r]).sum(1).argmax()] for r in runs]
    for i,j,k in zip(peaks,peaks[1:],peaks[2:]):
        if not (i<=back[0]<j<=back[-1]+1<=k and
                .06*rate<=min(j-i,k-j)<=max(j-i,k-j)<=.20*rate):
            continue
        if (min(agreement[i],agreement[k])<.75 or agreement[i:k].min()>.43
                or abs(yaw[k]-yaw[i])>.22 or not np.isfinite(q[i:k+1]).all()):
            continue
        delta=yaw[k]-yaw[i]+sign
        if 2.5<=abs(delta)*rate/(k-i)<=6:
            return int(i),int(j),int(k),float(delta)

def merge(C,T,auto,q,r):
    anchors=np.full(len(T.t),-1,'i')
    spin=np.zeros_like(anchors)
    flight=np.zeros_like(anchors)
    for a,b,side in r.get('observed_support',[]):
        anchors[(C.ids>=a)&(C.ids<=b)]='LR'.index(side)
    jumps=[]
    for row,edit in reviewed_candidates(T,auto,r):
        off=edit.get('off',row['takeoff_near'])
        on=edit.get('on',row['landing_near'])
        a,b=T.idx[off],T.idx[on]
        item=dict(a=int(a),b=int(b),start=int(C.ids[a]),end=int(C.ids[b]),auto_peak=row['candidate'],
                  auto_takeoff=row['takeoff_near'],auto_landing=row['landing_near'],type=row['type'],
                  reviewed=bool(edit),code=edit.get('code','J'+str(len(jumps)+1)),
                  name=edit.get('name','空中转体候选' if row['type']=='rotational' else '小跳候选'),
                  score_frame=edit.get('score_frame'),uncertainty_samples=edit.get('uncertainty',2))
        if 'off_side' in edit:anchors[a]='LR'.index(edit['off_side'])
        if 'on_side' in edit:anchors[b]='LR'.index(edit['on_side'])
        jumps.append(item)
        flight[a+1:b]=len(jumps)
    ss=reviewed_spins(C,T,q,r) if r.get('complete_events') else spin_windows(C,T,q,jumps)
    for i,j in enumerate(ss):
        a,b=j['a'],j['b']
        edit=next((e for e in r.get('spins',[]) if j['start']<=e['near']<=j['end']),{})
        j.update(code=edit.get('code','SP'+str(i+1)),name=edit.get('name','持续旋转 '+str(i+1)),score_frame=edit.get('score_frame'),support_review=edit.get('support',[]))
        spin[a:b+1]=i+1
        for start,end,leg in j['support_review']:
            anchors[(C.ids>=start)&(C.ids<=end)]='LR'.index(leg)
    anchors[flight>0]=-1
    return jumps,ss,anchors,flight,spin

def smooth_turns(delta,sigma,clock):
    """Smooth unwrapped angle increments on the acquisition clock.

    Across a cut the next displayed image can go back in time. Integrate
    before combining simultaneous views, then filter equal-duration steps.
    Returning to display order preserves a hold, a gap or a reversed cut.
    """
    if not clock.active:
        return gaussian_filter1d(delta,sigma)
    angle=clock.pack(np.r_[0.,np.cumsum(delta,dtype=float)],mean=True)
    increments=gaussian_filter1d(np.diff(angle),sigma)
    return np.diff(clock.expand(np.r_[0.,np.cumsum(increments)]))


def build(review=True):
    C,T=read(),load()
    rate=float(T.rate)
    q=np.load('work/phase.npz')
    r=review_file() if review else {}
    auto=detect()
    d=np.load('work/flight_signal.npz')
    jumps,spins,support,flight,spin=merge(C,T,auto,q,r)
    # Smooth frame-to-frame rotations in a moving body frame. The signed rate itself
    # is not a physical angular momentum or a technical panel rotation count.
    yaw=d['yaw']
    raw=np.diff(yaw)
    clock=Clock(C,T)
    with np.load('work/measure.npz') as m:
        xy=m['pts']
        transverse=(xy[:,[5,11],0]-xy[:,[6,12],0])/m['scale'][:,None]
    agreement=d['agree']
    for event in jumps:
        if event['type']!='rotational' or not event['reviewed']:continue
        a,b=event['a'],event['b']
        s=slice(a,b+1)
        if (not C.valid[s].all() or np.any(C.shot[s]!=C.shot[a])
                or np.any(np.diff(clock.take[s])!=1)):continue
        cycle=aerial_cycle(yaw[s],agreement[s],transverse[s],rate)
        if cycle:
            i,j,k,delta=cycle
            event['aerial_cycle']=dict(frames=C.ids[[a+i,a+j,a+k]].tolist(),
                                       raw_turns=float(yaw[a+k]-yaw[a+i]),
                                       unwrapped_turns=delta)
            raw[a+i:a+k]=delta/(k-i)
    spectral=np.diff(q['phase'])
    # Account for occasional 180 degree swaps where the two image cues disagree.
    reliable=(np.minimum(d['agree'][1:],d['agree'][:-1])>.43)
    dy=raw.copy()
    allowed=.147*25/rate
    bad=abs(dy-spectral)>allowed
    shoulder=samples(rate,.16)
    for j in jumps:
        if j['type']=='rotational':bad[max(0,j['a']-shoulder):j['b']+shoulder]=False
    dy[bad|~reliable]=spectral[bad|~reliable]
    s=smooth_turns(dy,.045*rate,clock)
    rapid=smooth_turns(raw,.79*rate/25,clock)
    blend=np.clip(gaussian_filter1d((spin>0).astype(float),.075*rate)[:-1]*1.35,0,1)
    dt=(spectral*.48+s*.52)*(1-blend)+spectral*blend
    for j in jumps:
        a,b=j['a'],j['b']
        width=samples(rate,.20)
        f=np.arange(max(a-width,0),min(b+width,len(dt)))
        if j['type']=='rotational':
            k=np.clip(np.minimum(f-a+width,b+width-f)/shoulder,0,1)
            dt[f]=dt[f]*(1-k)+rapid[f]*k
        print(j['code'],j['start'],j['end'],round(T.t[b]-T.t[a],3),'s, delta yaw',round(d['yaw'][b]-d['yaw'][a],2))
    head_passes(C,T,spins,r,dt)
    for j in spins:
        if 'head_passes' in j:
            j['automatic_rev']=j['rev']
            j['rev']=float(dt[j['a']:j['b']].sum())
        print(j['code'],j['start'],j['end'],round(j['rev'],2),'turns')
    phi=np.r_[0,dt].cumsum()
    phi=clock.expand(clock.pack(phi,mean=True))
    omega=clock.expand(np.gradient(clock.pack(phi)))*rate
    info=dict(flights=jumps,spins=spins,step_review=r.get('step_review'),score_graphics=r.get('score_graphics',[]),relations=r.get('pose_relations',[]))
    if r.get('held_spin'):
        from .posture import held_spin_steps
        held_spin_steps(C.ids,clock.take,spin,flight,r['held_spin'])
        info['held_spin'] = r['held_spin']
    if r.get('boot_occluded'):
        from .posture import hidden_boot
        for j,_ in hidden_boot(C.ids,r,below=True):
            if not len(j) or np.ptp(C.shot[j]) or not C.valid[j].all() or C.dissolve[j].any():
                raise ValueError('An ankle below the image needs one calibrated shot')
    if r.get('outline_omissions'):
        from .posture import outline_omissions
        list(outline_omissions(C.ids,C.shot,r))
        info['outline_omissions']=r['outline_omissions']
    if r.get('limb_review'):
        from .posture import free_sweeps,arm_reaches,hidden_wrists
        legs=list(free_sweeps(C.ids,C.shot,C.valid,r))
        arms=list(arm_reaches(C.ids,C.shot,C.valid,r))
        hidden=list(hidden_wrists(C.ids,r))
        if legs or arms or hidden:
            info['limb_review']=r['limb_review']
    if r.get('rail_order'):
        from .posture import rail_order
        list(rail_order(C.ids,C.shot,C.valid,r))
        info['rail_order']=r['rail_order']
    if r.get('occlusion_order'):
        from .posture import occlusion_order
        list(occlusion_order(C.ids,C.shot,C.valid,r))
        info['occlusion_order']=r['occlusion_order']
    if r.get('held_air'):
        from .posture import air_steps
        air_steps(C.ids,clock.take,flight,r)
        info['held_air']=r['held_air']
    if r.get('held_skate'):
        from .posture import held_skate_pairs
        list(held_skate_pairs(C.ids,clock.take,spin,flight,support,r,rate))
        info['held_skate']=r['held_skate']
    if r.get('settled_kneel'):
        from .posture import settled_pairs
        settled_pairs(C.ids,clock.take,spin,flight,C.valid|C.local_body,r,rate)
        info['settled_kneel']=r['settled_kneel']
    if r.get('boot_slide'):
        from .posture import sliding_boots
        slide=sliding_boots(C.ids,r)
        conflict=(flight>0)|(spin>0)|~(C.valid|C.local_body)
        if np.any(slide&(conflict[:,None]|(support[:,None]==np.arange(2)))):
            raise ValueError('Conflicting review for sliding boot')
        # When a trailing boot lies on its side with the knee raised,
        # the opposite blade must still carry the lunge.
        for a,b,leg in r.get('low_lunge',[]):
            k='LR'.index(leg)
            j=(C.ids>=a)&(C.ids<=b)&slide[:,k]
            if np.any(support[j]!=1-k):
                raise ValueError('A sliding lunge needs opposite blade support')
        info['boot_slide']=r['boot_slide']
        if r.get('low_lunge'):
            info['low_lunge']=r['low_lunge']
    if r.get('segment_clearance'):
        info['segment_clearance'] = True
    if r.get('seated'):
        from .posture import seated
        active=seated(C.ids,r)
        if np.any(np.isin(clock.take,clock.take[active])&((flight>0)|(spin>0)|~C.valid|(support>=0))):
            raise ValueError('Seated contact requires a grounded, calibrated span without blade support')
        info['seated']=r['seated']
    if r.get('hand_support'):
        from .posture import hand_support
        active=hand_support(C.ids,r).any(1)
        if np.any(np.isin(clock.take,clock.take[active])&((flight>0)|(spin>0)|~C.valid|(support>=0))):
            raise ValueError('A hand-supported interval conflicts with flight or skate support')
        info['hand_support']=r['hand_support']
    if 'grip_fit' in r:
        if r['grip_fit'] != 'wrap':
            raise ValueError('Unknown grip fit')
        info['grip_fit'] = 'wrap'
    for a,b,side in r.get('visible_free',[]):
        # A positive support review alone does not rule out two feet on ice.
        # This stronger cue is reserved for an unambiguously lifted mate.
        j=(C.ids>=a)&(C.ids<=b)
        if not j.any() or not np.all((C.valid[j]|C.local_body[j]) & (support[j]==1-'LR'.index(side))):
            raise ValueError('Visible free foot requires reviewed opposite support')
    from .posture import toe_steps,extra_contacts,check_knee_support
    if r.get('knee_slide'):
        check_knee_support(C.ids,clock.take,support,r)
    raised=toe_steps(C.ids,r)
    if r.get('observed_support'):
        # Keep overlapping reviews at a two-foot glide. The last listed
        # foot remains the anchor for legacy single-side fields.
        required=extra_contacts(C.ids,dict(observed_support=r['observed_support']))
        both=required.all(1)
        if both.any():
            if np.any(both&((flight>0)|(spin>0)|~C.valid)):
                raise ValueError('Bilateral glide requires calibrated, grounded skating')
            for key in ('visible_free','boot_slide','knee_slide'):
                for a,b,*_ in r.get(key,[]):
                    if np.any(both&(C.ids>=a)&(C.ids<=b)):
                        raise ValueError('Bilateral contact conflicts with '+key)
            info['observed_support']=r['observed_support']
    for a,b,side in r.get('pick_contact',[]):
        j=(C.ids>=a)&(C.ids<=b)
        if side not in ('L','R') or not j.any() or np.any(~C.valid[j]|(flight[j]>0)):
            raise ValueError('A toe pick contact requires a calibrated, grounded interval')
        if not raised[j,'LR'.index(side)].all():
            raise ValueError('Review the heel lift for the pick contact')
        if any(k==side and c<=b and a<=d for c,d,k in r.get('visible_free',[])):
            raise ValueError('Contradictory pick and free foot review')
    for key in ('knee_slide','hand_ice','forearm_ice','overhead_catch','legs_occluded','boot_occluded',
                'visible_free','above_knee','toe_steps','pick_contact'):
        if key in r:info[key]=r[key]
    for key in ('turn_support','paired_glide','swing_through','toe_brush'):
        if key in r:
            for a,b,side in r[key]:
                rows=(C.ids>=a)&(C.ids<=b)
                if (side not in ('L','R') or rows.sum()<3 or not C.valid[rows].all()
                        or np.any((flight[rows]>0)|(spin[rows]>0)) or np.ptp(C.shot[rows])):
                    raise ValueError('Invalid reviewed motion span '+key)
            info[key]=r[key]
    write_json('work/events.json',info)
    np.savez('work/motion.npz',ids=C.ids,spin=spin,flight=flight,support=support,phi=phi,
             omega=omega,theta=phi*TAU,tempo=q['v'],spectrum=q['confidence'],raw_yaw=d['yaw'])
    return info
def read_motion():
    with np.load('work/motion.npz') as f:
        info=json.loads(Path('work/events.json').read_text('utf8'))
        return type('Motion',(),dict(dict(f),info=info))()
if __name__=='__main__':build('--auto' not in sys.argv)
