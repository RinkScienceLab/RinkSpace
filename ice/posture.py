"""Visibility and topological cues from an optional, hash-bound posture review.

A hand holding a skate above the shoulder cannot be observed as a second
grounded ankle. These cues reject contradictory evidence. Their only metric
scale comes from the fitted body, never from a target jump height or speed.
"""
import numpy as np
from .skeleton import UP, unit, norm, normals, center, axis, LENGTHS


# Pair offsets in the COCO + skate + palm model. Calf uses the knee as
# origin for a sliding grip. A skate relation points to the blade, not the ankle.
RELATION_JOINT = dict(ear=3, shoulder=5, elbow=7, wrist=9, hip=11, knee=13, calf=13, ankle=15, laces=15, skate=15)


def paired_palms(source, target, distance):
    """A symmetric distance between the bases of the two middle fingers."""
    if not (source.endswith('_palm') or target.endswith('_palm')):
        return False
    if ({source, target} != {'L_palm', 'R_palm'} or isinstance(distance, bool)
            or not isinstance(distance, (float, int)) or not 0 < distance < np.inf):
        raise ValueError('Joined hands require opposite palms and a positive finite separation')
    return True


def held_spin_steps(ids, take, spin, flight, ranges):
    """Adjacent capture pairs in a reviewed, steady part of a spin.

    Keep each physical pair once. No velocity cue across a gap, a change
    of position or a flying entry, even for adjacent source frames.
    """
    steps = []
    for a,b in ranges:
        j = (ids>=a)&(ids<=b)
        labels = np.unique(spin[j])
        if len(labels)!=1 or not labels[0] or flight[j].any() or a>=b:
            raise ValueError('A held pose must lie within one grounded spin')
        times = np.unique(take[j])
        steps.extend(times[:-1][np.diff(times)==1])
    return np.unique(np.asarray(steps,dtype=int))


def air_steps(ids,take,flight,review):
    """Adjacent instants inside a visually confirmed airborne ankle lock."""
    steps=[]
    for a,b in review.get('held_air',[]):
        j=(ids>=a)&(ids<=b)
        labels=np.unique(flight[j])
        if not ids[0]<=a<b<=ids[-1] or len(labels)!=1 or not labels[0]:
            raise ValueError('An airborne hold must be inside one flight')
        times=np.unique(take[j])
        at=times[:-1][np.diff(times)==1]
        if not len(at):
            raise ValueError('An airborne hold needs adjacent captures')
        steps.extend(at)
    return np.unique(np.asarray(steps,dtype=int))


def held_pairs(steps, rate, durations=(.16,.36)):
    """Longer baselines catch slow left/right drift through a foreshortening."""
    from .timeline import samples
    pairs = []
    for run in np.split(steps,np.flatnonzero(np.diff(steps)!=1)+1):
        for lag in sorted({samples(rate,s) for s in durations}):
            if 1<lag<=len(run):
                start = run[:len(run)-lag+1]
                pairs.append(np.stack((start,start+lag),1))
    return np.concatenate(pairs) if pairs else np.empty((0,2),int)


def held_skate_pairs(ids,take,spin,flight,support,review,rate):
    """Capture pairs for a steady free boot while the arms can change pose."""
    intervals = {'L':[], 'R':[]}
    for a,b,side in review.get('held_skate',[]):
        j = (ids>=a)&(ids<=b)
        if (side not in intervals or not ids[0]<=a<b<=ids[-1] or
                not np.all(support[j]==1-'LR'.index(side))):
            raise ValueError('A held free boot requires the opposite support')
        intervals[side].append((a,b))
    for leg,windows in enumerate(intervals.values()):
        if not windows:
            continue
        steps = held_spin_steps(ids,take,spin,flight,windows)
        if not len(steps):
            raise ValueError('A held boot needs adjacent captures')
        pairs = np.vstack((np.stack((steps,steps+1),1),held_pairs(steps,rate)))
        yield leg,pairs


def settled_views(ids,shot,valid,review):
    """Registered views of the same stationary lower body across a cut."""
    for a,b in review.get('settled_kneel',[]):
        j=np.flatnonzero((ids>=a)&(ids<=b)&valid)
        if len(j) and np.ptp(shot[j]):
            yield j


def settled_anchor(C,j,E,scale,wrist=None):
    """Check a reviewed support for drift across a camera cut.

    A steady pose is also possible during a slide. Only use landmarks that
    agree on a stationary location in every view. Weight each shot equally
    so a long shot cannot dominate depth. A wrist must be close to the ice.
    """
    from .ptz import ray
    shots=C.shot[j]
    groups=np.unique(shots)
    if len(groups)<2 or not C.valid[j].all() or C.dissolve[j].any():
        return
    points={}
    for k in (range(13,17) if wrist is None else [wrist]):
        visible=E['weight'][j,k]>.60
        if any(visible[shots==g].sum()<max(4,.6*(shots==g).sum()) for g in groups):
            continue
        idx=j[visible]
        d=C.ray_directions(E['uv'][idx,k],j=idx,unit=True) if hasattr(C,'ray_directions') else unit(ray(E['uv'][idx,k],C.cam[idx]))
        origin=C.optical_centers(idx) if hasattr(C,'optical_centers') else C.center[idx]
        # Squared perpendicular distance to each ray, in metres.
        P=np.eye(3)-d[:,:,None]*d[:,None,:]
        _,bins,n=np.unique(shots[visible],return_inverse=True,return_counts=True)
        w=1./(n[bins]*len(groups))
        H=(P*w[:,None,None]).sum(0)
        if np.linalg.eigvalsh(H)[0]<.04:
            continue
        b=(P@origin[:,:,None])[:,:,0]
        x=np.linalg.solve(H,(b*w[:,None]).sum(0))
        err=norm(P@x-b)
        if (((x-origin)*d).sum(1)<1.).any() or not 0.<x[2]<(scale if wrist is None else .12*scale):
            return
        if any(np.percentile(err[C.shot[idx]==g],90)>.029*scale for g in groups):
            return
        points[k]=x[:2]
    if len(points)>=(2 if wrist is None else 1):
        return list(points),np.array(list(points.values()))


def seed_settled(C,review,X,F,U):
    """Initialize occluded legs from the visible part of a stationary hold.

    A boot concealed by the seated skater can be assigned to the other
    ankle for a whole shot. Transfer only hip-relative pose, in the rink
    frame. The bundle adjustment is free to move both legs independently.
    """
    visible=C.valid.copy()
    for j,_ in hidden_boot(C.ids,review):
        visible[j]=False
    visible[masks(C.ids,review)]=False
    for j in settled_views(C.ids,C.shot,C.valid,review):
        ref=j[visible[j]]
        if len(ref)<3 or len(ref)==len(j):
            continue
        # Choose an actual pose near the median, preserving its link lengths.
        rel=X[ref,11:17]-center(X[ref],11)[:,None]
        k=np.argmin(norm(rel-np.median(rel,axis=0)).sum(1))
        missing=j[~visible[j]]
        X[missing,11:17]=center(X[missing],11)[:,None]+rel[k]
        F[missing]=F[ref[k]]
        U[missing]=U[ref[k]]


def settled_pairs(ids,take,spin,flight,visible,review,rate):
    """Steady lower body in a reviewed kneel. The upper body remains free.

    A near-ice hand sliding across the boots can look like a moving ankle.
    Only compare relative positions. A local close-up has no rink origin.
    """
    pairs = []
    for a,b in review.get('settled_kneel',[]):
        j = (ids>=a)&(ids<=b)
        knee = any(c<=a<b<=d and side in ('L','R') for c,d,side in review.get('knee_slide',[]))
        if not (ids[0]<=a<b<=ids[-1] and knee and visible[j].all()) or spin[j].any() or flight[j].any():
            raise ValueError('Steady kneel requires a reviewed knee down and a visible body')
        times = np.unique(take[j])
        steps = times[:-1][np.diff(times)==1]
        if not len(steps):
            raise ValueError('Steady kneel requires adjacent captures')
        pairs.extend([np.stack((steps,steps+1),1),held_pairs(steps,rate,(.16,.36,.9))])
    return np.unique(np.vstack(pairs),axis=0) if pairs else np.empty((0,2),int)


def hand_support(ids,review):
    """Palms carrying the body while both blades are visibly clear of ice.

    A hand brushing the surface alone is insufficient to infer this state.
    Support is distinct from free flight, even with both skates overhead.
    """
    palms=np.zeros((len(ids),2),bool)
    for a,b,side in review.get('hand_ice',[]):
        palms[(ids>=a)&(ids<=b),'LR'.index(side)]=True
    used=np.zeros(len(ids),bool)
    for a,b in review.get('hand_support',[]):
        rows=(ids>=a)&(ids<=b)
        if not (ids[0]<=a<=b<=ids[-1] and rows.any() and palms[rows].any(1).all()):
            raise ValueError('Hand support requires continuous observed palm contact')
        used|=rows
    for key in ('knee_slide','pick_contact','boot_slide'):
        for a,b,*_ in review.get(key,[]):
            if np.any(used&(ids>=a)&(ids<=b)):
                raise ValueError('Conflicting hand and lower-limb contact')
    return palms&used[:,None]


def seated(ids,review):
    """Body supported through the pelvis, including the slide after a fall.

    Hands, knees and boot shells may also touch. A loaded blade or an
    inverted hand balance is a separate support state.
    """
    use=np.zeros(len(ids),bool)
    for a,b in review.get('seated',[]):
        j=(ids>=a)&(ids<=b)
        if not (ids[0]<=a<=b<=ids[-1] and j.any()) or use[j].any():
            raise ValueError('Invalid seated interval')
        use|=j
    for key in ('hand_support','pick_contact','observed_support'):
        for a,b,*_ in review.get(key,[]):
            if np.any(use&(ids>=a)&(ids<=b)):
                raise ValueError('Conflicting support while seated')
    return use


def sliding_boots(ids,review,kind=None):
    """Boot shell near ice during a knee slide, seated posture or lunge.

    Neither the near boot nor its mate has to be carrying weight when a
    knee is down. A knee slide alone does not imply a sideways boot.
    """
    contact = np.zeros((len(ids),2),bool)
    supported = seated(ids,review)
    for a,b,_ in review.get('knee_slide',[]):
        supported |= (ids>=a)&(ids<=b)
    eligible = np.repeat(supported[:,None],2,axis=1)
    for a,b,side in review.get('low_lunge',[]):
        if side not in ('L','R') or not ids[0]<=a<=b<=ids[-1]:
            raise ValueError('Invalid trailing leg interval')
        eligible[(ids>=a)&(ids<=b),'LR'.index(side)] = True
    if kind not in (None,'toe','side'):
        raise ValueError('Bad shoe surface')
    occupied = np.zeros_like(contact)
    for a,b,side,*detail in review.get('boot_slide',[]):
        surface = detail[0] if detail else 'side'
        if len(detail)>1 or surface not in ('side','toe'):
            raise ValueError('Boot slide expects the side or toe of the boot')
        j = (ids>=a)&(ids<=b)
        if side not in ('L','R') or not ids[0]<=a<=b<=ids[-1] or not j.any() or not eligible[j,'LR'.index(side)].all():
            raise ValueError('Boot contact requires a reviewed knee slide, seat or trailing leg')
        for cue in ('pick_contact','visible_free','toe_steps'):
            if any(c<=b and a<=d and k in (side,'both') for c,d,k,*_ in review.get(cue,[])):
                raise ValueError('Conflicting boot contact and '+cue)
        k='LR'.index(side)
        if occupied[j,k].any():
            raise ValueError('Overlapping sliding boot cues')
        occupied[j,k]=True
        if kind is None or surface==kind:
            contact[j,k]=True
    return contact


def extra_contacts(ids,review):
    """Bilateral glides and picked toes can require a second contact.

    The single support label is useful as a reference foot on a transition,
    but cannot encode both edges of a spread eagle.
    """
    required=np.zeros((len(ids),2),bool)
    for key in ('observed_support','pick_contact'):
        for a,b,side in review.get(key,[]):
            required[(ids>=a)&(ids<=b),'LR'.index(side)]=True
    return required


def check_knee_support(ids,take,support,review):
    """A reviewed kneeling leg is excluded from the blade contact decoder.

    Check all views of the same exposure, including cut overlaps. A lifted
    heel alone is a pose cue and is allowed while rising from the ice.
    """
    required=extra_contacts(ids,review)|(support[:,None]==np.arange(2))
    for a,b,leg in review.get('knee_slide',[]):
        on_ice=(ids>=a)&(ids<=b)
        if leg not in ('L','R') or not on_ice.any():
            raise ValueError('Invalid knee slide')
        same=np.isin(take,take[on_ice])
        bad=ids[same&required[:,'LR'.index(leg)]]
        if len(bad):
            raise ValueError(f'Conflicting {leg} knee and blade support at frame {bad[0]}')


def toe_steps(ids,review,*,steep=False):
    """A reviewed heel lift is a pitch cue, not an assertion of weight bearing."""
    mask=np.zeros((len(ids),2),bool)
    for a,b,side,*detail in review.get('toe_steps',[]):
        if (side not in ('L','R','both') or not ids[0]<=a<=b<=ids[-1]
                or detail not in ([],['steep'])):
            raise ValueError('Invalid toe step review')
        if steep and not detail:
            continue
        where=(ids>=a)&(ids<=b)
        if side=='both':
            mask[where]=True
        else:
            mask[where,'LR'.index(side)]=True
    return mask


def support_rails(C,clock,M,E,px_m,contact):
    """Image normals of well resolved support blades around reviewed flights.

    At impact the tip can stay fixed while the heel drops very quickly.
    Require a consistent sighting across three consecutive captures in one
    shot. Only measure the projected line, without assuming level steel in 3D.
    """
    from .timeline import samples
    radius=samples(clock.rate,.12)
    q=E['bladeq']
    allowed=np.zeros_like(q,dtype=bool)
    for event in M.info.get('flights',[]):
        if not event.get('reviewed'):
            continue
        for t,sign in ((event['a'],-1),(event['b'],1)):
            leg=M.support[t]
            if leg<0:
                continue
            delta=sign*(clock.take-clock.take[t])
            on=(M.support==leg)|((M.support<0)&(contact[:,leg]>.65))
            allowed[:,leg]|=(delta>=0)&(delta<=radius)&(C.shot==C.shot[t])&on
    visible=C.valid&~C.dissolve&(M.flight==0)&(M.spin==0)
    allowed&=visible[:,None]&~toe_steps(C.ids,M.info)
    v=(E['blade'][:,:,0]-E['blade'][:,:,1])/px_m[:,None,None]
    width=np.abs(v[:,:,0])
    good=allowed&(q>=.07)&(width>.125)&(width<.30)&(np.abs(v[:,:,1])<.33*width)
    adjacent=((np.diff(C.shot)==0)&(np.diff(clock.take)==1))[:,None]
    close=adjacent&(np.linalg.norm(np.diff(v,axis=0),axis=2)<.063)
    triple=good[:-2]&good[1:-1]&good[2:]&close[:-1]&close[1:]
    scores=[q[:-2],q[1:-1],q[2:]]
    peak=np.maximum.reduce(scores)
    triple&=(peak>.50)|((peak>.25)&(np.minimum.reduce(scores)>.11))
    keep=np.zeros_like(good)
    for offset in range(3):
        keep[offset:offset+len(triple)]|=triple
    j,leg=np.where(keep)
    normal=v[j,leg,::-1]*np.array([-1.,1.])
    return j,leg,normal/np.linalg.norm(normal,axis=1,keepdims=True)


def image_order(ids, review, part):
    """Side on the left (x) or at the top (y) in an unmirrored frame.

    This is an ordinal cue, only entered when tracing both limbs through a
    crossing. Never insert a new position, a confidence, or a ground contact.
    """
    for a,b,kind,coord,side in review.get('image_order',[]):
        if kind not in ('ankle','knee','hip','wrist','elbow','shoulder','ear') or coord not in ('x','y') or side not in ('L','R'):
            raise ValueError('Invalid image order')
        if kind!=part:
            continue
        j = np.flatnonzero((ids>=a)&(ids<=b))
        if len(j):
            yield j, 'xy'.index(coord), 1 if side=='L' else -1


def rail_order(ids,shot,valid,review):
    """Which blade endpoint appears leftmost (x) or uppermost (y).

    Use only when the two endpoints can be distinguished, e.g. a heel
    emerging from behind a kneeling skater. No depth or contact is given.
    """
    occupied = np.zeros((len(ids),2,2),bool)
    for a,b,side,coord,end in review.get('rail_order',[]):
        j = np.flatnonzero((ids>=a)&(ids<=b))
        if (not len(j) or not ids[0]<=a<=b<=ids[-1] or side not in ('L','R')
                or coord not in ('x','y') or end not in ('heel','tip')
                or not valid[j].all() or np.ptp(shot[j])):
            raise ValueError('Blade order needs a side, axis, endpoint and one registered shot')
        leg,dim = 'LR'.index(side),'xy'.index(coord)
        if occupied[j,leg,dim].any():
            raise ValueError('Overlapping blade order')
        occupied[j,leg,dim] = True
        yield j,leg,dim,1 if end=='tip' else -1


def suppress_reversed_rails(orders,blade,confidence,px_m):
    """Reject a detection contradicting a reviewed heel/pick order.

    Looking down the blade, a detector can follow the boot shaft or the
    other skate for several frames. Keep the original coordinates. Do not
    flip endpoints or reject near ties at the limit of image resolution.
    """
    for j,leg,dim,sign in orders:
        heel,tip=blade[j,leg,:,dim].T
        wrong=sign*(heel-tip)<-np.maximum(3.,.035*px_m[j])
        confidence[j[wrong],leg]=0.


def toe_rail_gaps(orders,raised,blade,px_m):
    """Recover a foreshortened toe step only with corroborating image evidence.

    A weak endpoint detection can put a whole blade almost along a camera
    ray. Require both manually reviewed axes and a run of three compatible
    projections close to full rail length. A single axis, a collapsed
    detection or a sign disagreement leaves just the ordinal cue.
    """
    signs=np.zeros_like(blade[:,:,0])
    for ids,leg,dim,sign in orders:
        signs[ids,leg,dim]=sign
    v=(blade[:,:,0]-blade[:,:,1])/px_m[:,None,None]
    gap=v*signs
    size=np.linalg.norm(v,axis=2)
    good=raised&(gap>.02).all(axis=2)&(size>.17)&(size<.27)
    coherent=(np.diff(v,axis=0)**2).sum(axis=2)<.05**2
    mid=good[:-2]&good[1:-1]&good[2:]&coherent[:-1]&coherent[1:]
    keep=np.zeros_like(good)
    for j in range(3):
        keep[j:j+len(mid)]|=mid
    return .90*gap*keep[...,None]


def outline_omissions(ids,shot,review):
    """A visible limb may be missing from a segmentation or its crop.

    Leave all underlying landmarks, blade proposals and mask pixels intact.
    Never transfer a manual exception to additional views of an instant.
    """
    for a,b,side,limb in review.get('outline_omissions',[]):
        j=np.flatnonzero((ids>=a)&(ids<=b))
        if (not len(j) or not ids[0]<=a<=b<=ids[-1] or np.ptp(shot[j])
                or side not in ('L','R') or limb not in ('arm','leg')):
            raise ValueError('Outline omission needs a side, limb and one shot')
        yield j,'LR'.index(side),limb


ARM_REACH = {'reach_far':1,'reach_near':-1,'reach':0}


def arm_reaches(ids,shot,valid,review):
    """Extended arm foreshortened in one view. Depth is relative to the
    shoulder. A zero sign leaves the direction of travel unconstrained.
    """
    seen=np.zeros((len(ids),2),bool)
    for a,b,side,mode in review.get('limb_review',[]):
        if mode not in ARM_REACH:
            continue
        j=np.flatnonzero((ids>=a)&(ids<=b))
        if (side not in ('L','R') or not ids[0]<=a<b<=ids[-1]
                or len(j)<2 or np.ptp(shot[j]) or not valid[j].all()):
            raise ValueError('An arm reach needs one registered camera')
        k='LR'.index(side)
        if seen[j,k].any():
            raise ValueError('Overlapping arm reaches')
        seen[j,k]=True
        yield j,k,ARM_REACH[mode]


def hidden_wrists(ids,review):
    """An unseen hand can be misidentified as a dress edge or other wrist."""
    for a,b,side,mode in review.get('limb_review',[]):
        if mode!='wrist_occluded':
            continue
        j=np.flatnonzero((ids>=a)&(ids<=b))
        if not len(j) or not ids[0]<=a<=b<=ids[-1] or side not in ('L','R'):
            raise ValueError('Invalid wrist occlusion')
        yield j,'LR'.index(side)


def free_sweeps(ids,shot,valid,review):
    """Reviewed free leg crossing the line of sight in a single camera.

    Only constrain the branch of the depth ambiguity and, for an extension,
    the continuity of the straight leg. A flexed lift is free to bend.
    """
    modes={'extend_far':1,'extend_near':-1,'lift_far':1}
    seen=np.zeros((len(ids),2),bool)
    for a,b,side,mode in review.get('limb_review',[]):
        if mode in ('arm_occluded','extend_leg','wrist_occluded') or mode in ARM_REACH:
            continue
        j=np.flatnonzero((ids>=a)&(ids<=b))
        if (mode not in modes or side not in ('L','R') or not ids[0]<=a<b<=ids[-1]
                or len(j)<2 or not valid[j].all() or np.ptp(shot[j])):
            raise ValueError('A free leg sweep needs one registered camera')
        leg='LR'.index(side)
        if seen[j,leg].any() or not any(lo<=a and b<=hi and s==side
                for lo,hi,s in review.get('visible_free',[])):
            raise ValueError('Review one sweep per free foot with opposite support')
        seen[j,leg]=True
        yield j,leg,modes[mode],mode!='lift_far'


def occlusion_order(ids,shot,valid,review):
    """Joint nearer the camera at a reviewed crossing, one shot at a time.

    A side must be traceable on both sides of the occlusion. Use the paired
    joints' approximate radii for the soft barrier, never a measured depth.
    """
    margins = dict(ankle=.085,knee=.09,shoulder=.103,elbow=.055,wrist=.044,ankle_knee=.087)
    seen = set()
    for a,b,kind,side in review.get('occlusion_order',[]):
        j = np.flatnonzero((ids>=a)&(ids<=b))
        if (not len(j) or kind not in margins or side not in ('L','R')
                or not valid[j].all() or np.ptp(shot[j])):
            raise ValueError('Occlusion order needs a single registered shot')
        # At a landing the unwrapping free boot can occlude the opposite
        # knee. Comparing just the two ankles leaves the shin depth ambiguous.
        front,_,back=kind.partition('_')
        near = 'LR'.index(side)
        for k in j:
            if (k,kind) in seen:
                raise ValueError('Overlapping occlusion order')
            seen.add((k,kind))
        yield j,RELATION_JOINT[front]+near,RELATION_JOINT[back or front]+1-near,margins[kind]


def order_cost(cost, ids, review, upper, pixels, scale):
    """Prefer a 3D hypothesis consistent with the observed ordering."""
    for part in (('shoulder','elbow','wrist','ear') if upper else ('ankle','knee','hip')):
        index = RELATION_JOINT[part]
        for j,dim,sign in image_order(ids,review,part):
            gap = sign*(pixels[j,:,index+1,dim]-pixels[j,:,index,dim])
            cost[j] += 14.*np.clip(.25-gap/(.09*scale[j,None]),0,1)
    if not upper:
        for j,leg in above_knee(ids,review):
            gap = pixels[j,:,14-leg,1]-pixels[j,:,15+leg,1]
            cost[j] += 15.*np.clip(.12-gap/(.09*scale[j,None]),0,1)


def above_knee(ids,review):
    """Free ankle projects above the opposite knee, even at foreshortening."""
    for a,b,side in review.get('above_knee',[]):
        if side not in ('L','R') or a>b:
            raise ValueError('Invalid lifted ankle review')
        yield np.flatnonzero((ids>=a)&(ids<=b)), 'LR'.index(side)


def order_chains(points, flips, ids, review, scale):
    # Apply the same permutation to an entire observed chain, including its
    # corresponding foot or hand landmarks (through the flip mask).
    # The pelvis, shoulders and paired eye/ear detections have distinct
    # flip masks. In a folded pose the wrist
    # can be directly over the opposite wrist while the elbows stay apart.
    chains = [('ankle',(13,15),4), ('knee',(13,15),4), ('shoulder',(5,),1),
              ('wrist',(7,9),2), ('elbow',(7,9),2), ('hip',(11,),3), ('ear',(1,3),0)]
    for part,chain,slot in chains:
        index = RELATION_JOINT[part]
        for j,dim,sign in image_order(ids,review,part):
            gap = sign*(points[j,index+1,:,dim]-points[j,index,:,dim])
            visible = np.minimum(points[j,index,:,2],points[j,index+1,:,2])>.085
            swap = (gap<-.012*scale[j,None]) & visible
            for k in chain:
                pair = points[j,k:k+2]
                points[j,k:k+2] = np.where(swap[:,None,:,None],pair[:,::-1],pair)
            flips[j,slot] ^= swap
    # A majority of crops can duplicate the supporting boot when the
    # outstretched free leg is pointing at the camera. Gate before fusion
    # so a minority high-ankle mode can survive. No coordinates are added.
    for j,leg in above_knee(ids,review):
        knee = points[j,14-leg]
        duplicate = ((points[j,15+leg,:,1] > knee[...,1]+.03*scale[j,None])
                     & (knee[...,2]>.18))
        points[j,15+leg,:,2] *= ~duplicate
        points[j,13+leg,:,2] *= np.where(duplicate,.12,1.)


def masks(ids, review):
    covered = np.zeros(len(ids),bool)
    for a,b in review.get('legs_occluded',[]):
        covered |= (ids>=a)&(ids<=b)
    return covered


def hidden_boot(ids,review,*,below=False):
    """A hidden boot is not necessarily outside the image. Only an explicit
    lower crop bounds the ankle projection, independently of blade contact.
    """
    for a,b,side,*detail in review.get('boot_occluded',[]):
        if a>b or side not in ('L','R') or detail not in ([],['below']):
            raise ValueError('Invalid boot occlusion')
        if below and not detail:
            continue
        yield np.flatnonzero((ids>=a)&(ids<=b)), 'LR'.index(side)


def suppress(ids, review, uv, confidence, scale):
    occ = masks(ids,review)
    confidence[occ,13:23] = 0.
    for j,side in hidden_wrists(ids,review):
        confidence[j,9+side]=0.
        confidence[j,7+side]*=.15
        if confidence.shape[1]>23+side:
            confidence[j,23+side]=0.
    for j,leg in hidden_boot(ids,review):
        confidence[j,15+leg] = 0.
        confidence[j,17+3*leg:20+3*leg] = 0.
    for j,leg in above_knee(ids,review):
        for k in (15+leg,*range(17+leg*3,20+leg*3)):
            bad = uv[j,k,1]>uv[j,14-leg,1]+.07*scale[j]
            confidence[j[bad],k] *= .01
    for a,b,side,shape in review.get('overhead_catch',[]):
        free = 'LR'.index(side)
        take = (ids>=a)&(ids<=b)
        # In a high catch both the ankle and boot are distinctly above the
        # pelvis. Reject the detector's common duplicate of the supporting leg.
        hip = uv[:,11:13,1].mean(1)
        for k in [15+free,*range(17+free*3,20+free*3)]:
            bad = take & (uv[:,k,1]>hip-.125*scale)
            confidence[bad,k] *= .015
        if shape=='split':
            bad = take & (uv[:,13+free,1]>hip+.04*scale)
            confidence[bad,13+free] *= .05


def suppress_skates(ids,review,uv,scale,boot,conf):
    conf[masks(ids,review)] = 0.
    for j,leg in hidden_boot(ids,review):
        conf[j,leg] = 0.
    for j,leg in above_knee(ids,review):
        bad = boot[j,leg,1]>uv[j,14-leg,1]+.07*scale[j]
        conf[j[bad],leg] *= .01
    for a,b,side,shape in review.get('overhead_catch',[]):
        leg = 'LR'.index(side)
        take = (ids>=a)&(ids<=b)
        hip = uv[:,11:13,1].mean(1)
        bad = take & (boot[:,leg,1]>hip-.10*scale)
        conf[bad,leg] *= .01


def seed_catches(ids,info,G,lift,scale):
    """Recover from a collapsed free leg before soft-constrained refinement.

    Start with a two-link inverse kinematic chain from hip to the vicinity of
    the visible wrist. The later optimization can move both the grip and blade.
    """
    for a,b,side,shape in info.get('overhead_catch',[]):
        k = 'LR'.index(side)
        i = np.flatnonzero((ids>=a)&(ids<=b))
        if not len(i):
            continue
        free = 15+k
        hip = G[i,11+k]
        left = unit(G[i,11]-G[i,12])
        back = unit(np.cross(UP,left))
        outer = left*(1-2*k)
        split = shape=='split'
        # A single hand may hold the blade while the other supports the
        # shin or stays completely free. Seed only from reviewed grips.
        hold = np.zeros((len(i),2),bool)
        for lo,hi,hand,target,_ in info.get('relations',[]):
            if target==side+'_skate':
                hold[:, 'LR'.index(hand[0])] |= (ids[i]>=lo)&(ids[i]<=hi)
        hold[~hold.any(1)] = True
        grip = (G[i,9:11]*hold[:,:,None]).sum(1)/hold.sum(1,keepdims=True)
        arm = (grip-hip)/scale
        arm = np.where(arm[:,2:]<.32, .64*UP+.11*outer+.04*back, arm)
        if split:
            pole = -back
            leg = unit(.68*arm+.13*outer+.16*UP)*.703
        else:
            pole = back
            leg = unit(arm+.12*back)*np.clip(norm(arm)-.089,.41,.58)[:,None]
        delta = G[i,free]-hip
        good = (delta[:,2]/scale>(.55 if split else .34))&(norm(delta)<.76*scale)
        ankle = hip+np.where(good[:,None],.60*delta+.4*leg*scale,leg*scale)
        vec = unit(ankle-hip)
        dist = np.clip(norm(ankle-hip)/scale,.25,.703)
        axial = .5*(dist+(LENGTHS['femur']**2-LENGTHS['tibia']**2)/dist)
        radial = np.sqrt(np.maximum(.00005,LENGTHS['femur']**2-axial**2))
        knee = hip+scale*(axial[:,None]*vec+radial[:,None]*normals(pole,vec))
        G[i,13+k] = knee
        G[i,free] = ankle
        lift[i,k] = ankle+unit(ankle-knee)*(.095*scale)
    return G
