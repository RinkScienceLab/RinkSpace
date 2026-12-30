"""Illustrative motion in unregistered shots. Never a camera observation.

Work on copies on the capture grid. Keep the image-space fit and the calibrated
states immutable. Boundary tangents come only from the adjacent measured run.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .phase import ranges
from .separation import separate
from .skeleton import (UP, boot_clearance, boot_sections_arg, center, dot, foot_shape,
                       gear_kwargs, length, mass, norm, normals, turn, unit)

CLOSEUP = 1 << 16
INFERRED_LEGS = 1 << 17


def display_window(meta, timeline, clock):
    """Closed clip, broadcast and acquisition indices for the reviewed cut.

    A source slice has an exclusive end. The last available exposure, including
    a container repeat if present, is the last eligible display frame. Allow
    one millisecond for decimal PTS and edit-list rounding.
    """
    review = meta['cut_review']
    if review['sha256'] != meta['clip_sha256']:
        raise ValueError('Cut review belongs to another clip')
    start, end = meta['source_slice_s']
    first, finish = (review[k+'_source_s'] for k in ('first_motion', 'finish'))
    pts = np.asarray(timeline.pts, float)
    f0, stop = meta['source_frame_interval']
    if not (start <= first < finish <= end and stop-f0 == len(pts)
            and (np.diff(pts) > 0.).all()):
        raise ValueError('Invalid reviewed source interval')
    lo, hi = max(start, first-1.), min(end, finish+1.)
    source = start + pts - pts[0]
    a = int(np.searchsorted(source, lo-.001))
    b = int(np.searchsorted(source, hi+.001, side='right')-1)
    def capture(f):
        return int(clock.take[timeline.idx[f]])
    i, j = [int(np.argmin(abs(source-t))) for t in (first, finish)]
    if not (0 <= a <= i < j <= b < len(pts) and capture(a) <= capture(i) < capture(j) <= capture(b)):
        raise ValueError('Edit and acquisition clocks disagree')
    window = dict(source_s=[lo, hi], clip_s=[lo-start, hi-start], clip_frames=[a, b],
                  source_frames=[f0+a, f0+b], u=[capture(a), capture(b)],
                  u_display_start=capture(a), u_display_end=capture(b),
                  first_motion_source_s=first, finish_source_s=finish,
                  first_motion_u=capture(i), finish_u=capture(j),
                  frame_bounds='inclusive', clip_sha256=review['sha256'])
    hold = review.get('board_hold')
    if hold is not None:
        t = hold['start_source_s']
        if hold['hand'] not in ('L', 'R') or not first < t <= finish:
            raise ValueError('Invalid reviewed board hold')
        exposure = int(np.argmin(abs(source-t)))
        window['board_hold'] = dict(hand=hold['hand'], start_source_s=t,
                                    start_u=capture(exposure), inferred=True)
    return window


def smoothstep(x):
    s = np.clip(x, 0., 1.)
    return s*s*(3.-2.*s)


def slide(anchor, tangent, elapsed, duration):
    """Travel from an anchor to rest. Reverse time and velocity for an opening.

    Integrating 1-smoothstep gives unit initial speed, zero terminal speed and
    zero acceleration at both ends. Shapes can also include unwrapped yaw.
    """
    t = np.asarray(elapsed, float)
    if duration <= 0:
        return np.broadcast_to(anchor, t.shape + np.shape(anchor)).copy()
    s = np.clip(t/duration, 0., 1.)[..., None]
    return np.asarray(anchor) + duration*(s-s**3+.5*s**4)*np.asarray(tangent)


def hermite(a, b, da, db, elapsed, duration):
    """Cubic positions with endpoint velocities in physical units per second."""
    s = np.clip(np.asarray(elapsed, float)/duration, 0., 1.)[..., None]
    return (a + smoothstep(s)*(b-a)
            + duration*s*(1.-s)*((1.-s)*da-s*db))


def outside(xy, dimensions):
    """Positive part outside a rounded rink, in metres."""
    length_m, width_m, radius = dimensions
    q = np.maximum(0., np.abs(xy) - (np.array([length_m, width_m])*.5-radius))
    return np.maximum(0., norm(q)-radius)


def _path(p, a, b, ix, yaw, velocities, *, braced=False):
    """Extrapolate over the open interval [a,b), leaving anchors untouched."""
    hz, window = p.hz, p.display_window
    first, finish = window['first_motion_u'], window['finish_u']
    def sample(u, sign):
        pos = np.r_[p.root[u, :2], yaw[u]]
        nearby = np.arange(u, u+sign*(round(.09*hz)+1), sign)
        nearby = nearby[(nearby >= 0) & (nearby < len(yaw))]
        nearby = nearby[np.cumprod(p.good[nearby]).astype(bool)]
        dt = (nearby-u)/hz
        spin = dot(dt, yaw[nearby]-yaw[u])/max(float(dot(dt, dt)), 1.e-9)
        return pos, np.r_[velocities[u], np.clip(spin, -3.5, 3.5)]
    if a and b < len(yaw):
        left, v0 = sample(a-1, -1)
        right, v1 = sample(b, 1)
        right[2] = left[2]+np.angle(np.exp(1j*(right[2]-left[2])))
        start = a-1
        # A cutaway within the opening pose can straddle the first movement.
        # Leave exactly the stationary part still if the left anchor is at rest.
        if start < first < b and norm(v0[:2]) < .4:
            start, v0 = first, np.zeros(3)
        return hermite(left, right, v0, v1, (ix-start)/hz, (b-start)/hz)
    opening = a == 0
    sign = -1 if opening else 1
    u = b if opening else a-1
    anchor, v = sample(u, -sign)
    duration = sign*((first if opening else finish)-u)/hz
    if opening and norm(v[:2]) < .4:
        v[:2] = 0.
    v[2] = np.clip(v[2], -2.4/max(.1, duration), 2.4/max(.1, duration))
    elapsed = sign*(ix-u)/hz
    path = slide(anchor, sign*v, elapsed, duration)
    if braced:
        # A knee, blade and palm on the ice resist a prolonged swivel.
        # Keep the angular tangent but damp it earlier than translation.
        path[:, 2] = slide(anchor[2:], sign*v[2:], elapsed, min(duration, .18))[:, 0]
    return path


def _blend(a, b, w):
    shape = (len(w),)+(1,)*(a.ndim-1)
    return a+(b-a)*w.reshape(shape)


def _bones(raw, hands, reference, mix, segments=None):
    """Restore lengths after smoothing or blending, working from the hips out."""
    x = raw.copy()
    def distance(ref, seg_key=None):
        # Interpolating the coordinates of two different poses can collapse
        # a raised arm or bent leg to zero. Interpolate only scalar lengths.
        if segments is not None and seg_key is not None and seg_key in segments:
            return np.full((len(raw), 1), float(segments[seg_key]), dtype=np.float64)
        d = length(ref)
        return _blend(d[:1], d[-1:], mix)
    def link(v, ref, seg_key=None):
        d_target = distance(ref, seg_key)
        if v.ndim == 3:
            d_target = d_target[:, :, None] if d_target.ndim == 2 else d_target
        return unit(v)*d_target
    hip = center(raw, 11)
    chest = hip + link(center(raw, 5)-hip, center(reference, 5)-center(reference, 11))
    head = chest + link(center(raw, 3)-center(raw, 5), center(reference, 3)-center(reference, 5))
    for k, origin, skey in [(11, hip, 'hip'), (5, chest, 'shoulder')]:
        half = .5*link(raw[:, k]-raw[:, k+1], reference[:, k]-reference[:, k+1], skey)
        x[:, k], x[:, k+1] = origin+half, origin-half
    for k, skey in [(11, 'femur'), (13, 'tibia'), (5, 'upper'), (7, 'fore')]:
        child, parent = slice(k+2,k+4), slice(k,k+2)
        if segments is not None and skey in segments:
            x[:, child] = x[:, parent]+unit(raw[:, child]-raw[:, parent])*float(segments[skey])
        else:
            x[:, child] = x[:, parent]+link(raw[:, child]-raw[:, parent], reference[:, child]-reference[:, parent])
    # Keep a single orthonormal face triad (nose and two ears).
    f = unit(raw[:, 0]-center(raw, 3))
    l = normals(raw[:, 3]-raw[:, 4], f)
    u = np.cross(f, l)
    ears_len = distance(reference[:, 3]-reference[:, 4], 'ears')
    nose_len = distance(reference[:, 0]-center(reference, 3), 'nose')
    s = ears_len/.134
    half_ear = .5*ears_len
    eye_fwd = nose_len*(.081/.104)
    eye_lat = half_ear*(.028/.067)
    x[:, 0] = head+nose_len*f
    for k, sign in enumerate((1, -1)):
        x[:, 3+k] = head+sign*half_ear*l
        x[:, 1+k] = head+eye_fwd*f+.022*s*u+sign*eye_lat*l
    h = hands.copy()
    h[:, :, 0] = x[:, 9:11]
    # Hands store offsets from the wrist in the same unyawed local basis.
    for finger in range(5):
        j = 1+finger*4
        h[:, :, j:j+4] += x[:, 9:11, None]
    x[:, 23:25] = h[:, :, 9]
    return x, h

def _arm_basis(x):
    up = unit(center(x, 5)-center(x, 11))
    side = normals(x[:, 5]-x[:, 6], up)
    return np.stack((np.cross(side, up), side, up), axis=1)


def _refold_arm(x, hands, j, indices, target, fingers, scale):
    """Keep the two arm lengths while moving the elbow pole and wrist."""
    shoulder, elbow, wrist = (x[indices, k+j] for k in (5, 7, 9))
    upper, lower = length(elbow-shoulder), length(wrist-elbow)
    reach = target[:, 1]-shoulder
    axis = np.where(length(reach) > 1.e-5, unit(reach), unit(wrist-shoulder))
    chord = np.clip(length(reach), abs(upper-lower)+.002*scale, upper+lower-.002*scale)
    along = (upper**2-lower**2+chord**2)/(2.*chord)
    pole = normals(target[:, 0]-shoulder, axis)
    # At a straight elbow the pole direction is unresolved.
    fallback = np.eye(3)[np.argmin(abs(axis), axis=1)]
    pole = np.where(length(pole) > .5, pole, normals(fallback, axis))
    x[indices, 7+j] = shoulder+axis*along+pole*np.sqrt(np.maximum(0., upper**2-along**2))
    x[indices, 9+j] = shoulder+axis*chord
    hands[indices, j] = x[indices, 9+j, None]+fingers
    x[indices, 23+j] = hands[indices, j, 9]


def _arm_gaps(seen, covered, compact, height, first, edge, hz):
    """Use a nearby hand-on-hip pose or two raised observations flanking a crop."""
    from scipy.ndimage import uniform_filter1d
    flank = max(3, round(.16*hz))
    near = uniform_filter1d(compact.astype(float), flank, origin=-(flank//2), mode='constant')
    live = np.flatnonzero(seen[:edge+1])
    # A wrist at the crop boundary can still have high keypoint confidence
    # when most fingers and the depth of the hand are unresolved.
    support = np.flatnonzero(compact & (near >= .74))
    support = support[(support > first) & (support <= min(first+2.*hz, edge))]
    if len(support):
        k = support[0]
        before = live[live < k]
        if not len(before) or (before[0] > first+flank and k-before[0] < .65*hz
                               and covered[before].mean() < .20 and np.max(height[before]) < -.13):
            # Pick a supported sample near the middle of the first stable run.
            candidates = support[support < k+flank]
            yield 'waist', 0, candidates[len(candidates)//2]
    for a, b in zip(live, live[1:]):
        if b-a < flank or b <= first or b-a > 1.5*hz:
            continue
        high = min(height[a], height[b])
        if high > .085 and height[a:b].min() < high-.12:
            yield 'raise', a, b


def _paired_waist(x, uv, weight, hands, first, hz, scale):
    """Detect a profile where both hand detections track the *same* glove.

    Require a sustained foreshortened shoulder line, resting wrists, fingers
    behind the near wrist and an elbow on that same side of the image. A
    frontal clasp, two distinct palm tracks or a transient overlap fail.
    """
    start = first-round(.44*hz)
    if start < 0:
        return
    idx = slice(start, first+1)
    x, uv, weight, hands = (y[idx] for y in (x, uv, weight, hands))
    torso = norm(center(uv, 5)-center(uv, 11)).clip(1.)
    tip = hands[:, :, 12]
    side_on = norm(uv[:, 5]-uv[:, 6]) < .45*torso
    duplicate = (norm(uv[:, 9]-uv[:, 10]) < .085*torso) & (norm(tip[:, 0]-tip[:, 1]) < .14*torso)
    near = (norm(x[:, 9:11]-x[:, 11:13]).max(1) < .29*scale) & (norm(x[:, 9]-x[:, 10]) < .13*scale)
    low = (x[:, 5:7, 2]-x[:, 9:11, 2]).min(1) > .17*scale
    for j, sign in enumerate((1., -1.)):
        trusted = (weight[:, 7+j] > .70) & (weight[:, 9+j] > .60)
        hidden = (weight[:, 8-j] < .55) & (weight[:, 10-j] < .55)
        finger = tip[:, j]-uv[:, 9+j]
        behind = (sign*finger[:, 0] > .20*torso) & (abs(finger[:, 1]) < .22*torso)
        elbow = sign*(uv[:, 7+j, 0]-uv[:, 9+j, 0]) > .12*torso
        ok = side_on & duplicate & near & low & trusted & hidden & behind & elbow
        if ok.mean() >= .70 and ok[-2:].any():
            delta = np.median(finger[ok]/torso[ok, None], axis=0)
            return j, delta


def _resting_arms(x, h, sample, pose, hz, scale):
    """Put the two palms on opposite flanks, then release into the observed motion."""
    j, delta = pose
    first = sample[0]
    blend = 1.-smoothstep((sample-first)/(.32*hz))
    sel = np.flatnonzero(blend > 0.)
    frame = _arm_basis(x[sel])
    hip = center(x[sel], 11)
    # Keep the visible glove's finger shape. Its middle finger follows the
    # measured slope towards the back, with the thumb pointing down. Resolve
    # the hidden palm by reflection only within the supported resting pose.
    glove = h[first, j]-h[first, j, 0]
    along = unit(glove[12])
    across = normals(glove[5]-glove[17], along)
    if min(norm(along), norm(across)) < .5:
        return
    lateral = np.cross(along, across)
    back = unit(np.array([-abs(delta[0]), 0., -delta[1]]))
    down = normals(-UP, back)
    fingers = glove @ np.stack((along, across, lateral)).T @ np.stack((back, down, np.cross(back, down)))
    fingers[:, 1] *= .2  # an open hand resting against a nearly flat flank
    forward = -.5*fingers[12, 0]
    height = np.clip(dot(x[first, 9+j]-center(x[first], 11), frame[0, 2]), .10*scale, .135*scale)
    for side, sign in enumerate((1., -1.)):
        pole = np.array([-.055, sign*.30, .22])*scale
        wrist = np.array([forward, sign*.155*scale, height])
        goal = hip[:, None]+np.stack((pole, wrist)) @ frame
        w = blend[sel]
        arc = (4.*w*(1.-w))[:, None]
        target = _blend(x[sel, 7+side:10+side:2], goal, w)
        # Sweep the wrist around the waist. The hand turns down before
        # swinging forward, avoiding a chord through the abdomen.
        reach = .075 if side == j else .105
        target[:, 1] += sign*reach*scale*arc*frame[:, 1]
        offset = h[sel, side]-h[sel, side, :1]
        mirror = [1., 1. if side == j else -1., 1.]
        local = _blend(offset, (fingers*mirror) @ frame, w)
        local -= .65*length(offset)*arc[:, None]*frame[:, 2:3]
        _refold_arm(x, h, side, sel, target, local, scale)


def _starting_arms(z, weak, sample, start, uv, weight, zoom, shot, hz, scale):
    """Hold a visible resting arm when its sweep precedes the first push.

    Look only within the reviewed lead-in, in one view. Require agreement
    between a stable shoulder-relative 2-D wrist track and a stable local
    arm, then appreciable motion in both. Blend relative to the chest so
    that root motion and the measured side of the edit cannot change.
    """
    from .ptz import CENTER
    first = sample[0]
    rise = .44*hz
    buffer = round(.32*hz)
    lo, hi = max(start, first-round(.94*hz)), first-round(.34*hz)
    if (hi-lo < .30*hz or first+rise+buffer >= len(z)
            or (shot[lo:first+int(rise)+1] != shot[first]).any()):
        return
    lead = np.arange(lo, hi+1)
    w = 1.-smoothstep((sample-first)/rise)
    sel = np.flatnonzero(w > 0.)
    src, dst = _arm_basis(weak), _arm_basis(z[sel])
    for j in range(2):
        ids = [5+j, 7+j, 9+j]
        good = ((weight[:, ids].min(1) > .54)
                & ((uv[:, ids] > 24) & (uv[:, ids] < 2*CENTER-24)).all((1, 2))
                & np.isfinite(zoom) & (zoom > 0.))
        stable = lead[good[lead]]
        if not good[first] or len(stable) < .8*len(lead):
            continue
        ix = np.r_[stable, first]
        projected = (uv[ix, 9+j]-uv[ix, 5+j])/zoom[ix, None]
        local = (weak[ix, 7+j:10+j:2]-weak[ix, 5+j:6+j]) @ src[ix].transpose(0, 2, 1)
        delta = norm(local-np.median(local[:-1], axis=0)).max(1)
        drift = norm(projected-np.median(projected[:-1], axis=0))
        scatter = np.maximum(delta, drift)
        if (np.percentile(scatter[:-1], 80) > .032*scale
                or min(delta[-1], drift[-1]) < .075*scale):
            continue
        k = stable[np.argmin(scatter[:-1])]
        arm = [7+j, 9+j]
        digits = slice(25+21*j, 46+21*j)
        # Carry the path of the wrist around the body. A chord to a
        # fully extended arm can go straight through the chest. Let the
        # moving arm catch up to the unmodified local clock before the cut.
        time = sample[sel]-.10*hz*w[sel]
        left = np.floor(time).astype(int)
        phase = smoothstep((sample[sel]-first)/(.08*hz))
        local = np.concatenate([weak[:, arm]-weak[:, 5+j:6+j], weak[:, digits]], 1)
        local = local @ src.transpose(0, 2, 1)
        path = _blend(local[left], local[left+1], time-left)
        track = _blend(local[k:k+1], path, phase) @ dst
        z[sel[:, None], arm] = track[:, :2]+z[sel, 5+j:6+j]
        z[sel, digits] = track[:, 2:]


def _opening_arms(p, ix, x, hands, sample, anchor):
    """Transfer an arm in the chest frame while preserving the visible partner."""
    from .ptz import CENTER
    if not len(ix) or sample[0] == ix[-1]:
        return
    edge = int(ix[-1])+1
    stop = min(len(p.k), edge+round(.22*p.hz)+1)
    views = p.ic[:stop]
    if not np.any(p.E.weight[views, 9:11] > .54):
        return
    def interior(uv):
        return ((uv > 24) & (uv < 2*CENTER-24)).all(-1)
    valid = p.frames[:stop] >= 0
    seen = interior(p.E.uv[views, 9:11]) & (p.E.weight[views, 9:11] > .54) & valid[:, None]
    covered = interior(p.H.uv[views]).mean(2) >= .90
    y = p.xyz[:stop]
    paired = _paired_waist(y, p.E.uv[views], p.E.weight[views], p.H.uv[views], sample[0], p.hz, p.s)
    if paired is not None and edge-sample[0] > .32*p.hz:
        support = slice(sample[0]-round(.44*p.hz), sample[0]+1)
        if valid[support].all() and np.unique(p.C.shot[views[support]]).size == 1:
            _resting_arms(x, hands, sample, paired, p.hz, p.s)
            return
    height = (y[:, 9:11, 2]-y[:, 5:7, 2])/p.s
    compact = seen & covered & (norm(y[:, 9:11]-y[:, 11:13]) < .255*p.s) & (height < -.15)
    base = np.concatenate((x, anchor[None, :25]))
    basis = _arm_basis(base)
    for j in range(2):
        offsets = np.concatenate((hands[:, j]-hands[:, j, :1], anchor[None, 25+21*j:46+21*j]))
        offset = offsets @ basis.transpose(0, 2, 1)
        for mode, a, b in _arm_gaps(seen[:, j], covered[:, j], compact[:, j],
                                    height[:, j], sample[0], edge, p.hz):
            if mode == 'waist':
                blend = 1.-smoothstep((sample-b)/(.16*p.hz))
                sel = np.flatnonzero(blend > 0.)
                w = blend[sel]
                source = (base[b, [7+j, 9+j]]-base[b, 11+j]) @ basis[b].T
                goal = base[sel, 11+j, None]+source @ basis[sel]
                target = _blend(base[sel, 7+j:10+j:2], goal, w)
                fingers = _blend(offset[sel], offset[b], w)
            else:
                sel = np.flatnonzero((sample >= a) & (sample <= b))
                w = smoothstep((sample[sel]-a)/(b-a))
                local = (base[:, 7+j:10+j:2]-base[:, 5+j:6+j]) @ basis.transpose(0, 2, 1)
                target = _blend(local[a:a+1], local[b:b+1], w) @ basis[sel]+x[sel, 5+j:6+j]
                fingers = _blend(offset[a:a+1], offset[b:b+1], w)
            _refold_arm(x, hands, j, sel, target, fingers @ basis[sel], p.s)


def _finger_lengths(x, h, anchors, mix, segments=None):
    """Remove chord shortening of fingers during a smoothed change of hand direction."""
    def links(hand):
        digits = hand[:, :, 1:].reshape(len(hand), 2, 5, 4, 3)
        wrist = np.broadcast_to(hand[:, :, :1, None], digits[:, :, :, :1].shape)
        return np.diff(digits, axis=3, prepend=wrist)
    ref = links(anchors[:, 25:67].reshape(len(anchors), 2, 21, 3))
    target = _blend(length(ref[:1]), length(ref[-1:]), mix)
    if segments is not None and 'palm' in segments:
        target[:, :, 2, 0, 0] = float(segments['palm'])
    direction = unit(links(h))
    nearest = np.where(mix > .5, len(ref)-1, 0)
    direction = np.where(length(direction) > .5, direction, unit(ref[nearest]))
    digits = np.cumsum(direction*target, axis=3)
    h[:, :, 1:] = h[:, :, :1]+digits.reshape(len(h), 2, 20, 3)
    x[:, 23:25] = h[:, :, 9]


def _plant(x, f, u, weight, scale):
    """Level a cropped standing pose, with two-link IK at fixed ankle XY.

    Do not stand up a seated, kneeling or split anchor. Near the measured
    boundary the anchor pose takes precedence, even on a single support.
    """
    ids = np.flatnonzero(weight > 0.)
    if not len(ids):
        return
    w = weight[ids]
    hip, knee, ankle = (x[ids, j:j+2] for j in (11, 13, 15))
    a, b = norm(hip-knee), norm(knee-ankle)
    xy = ankle[..., :2]-hip[..., :2]
    # Both reach spheres must include the ice. Choose the lower feasible
    # pelvis height, preserving the more bent of the two knees.
    down = np.sqrt(np.maximum(0., (a+b-.003*scale)**2-dot(xy, xy)))
    height = np.maximum(hip[..., 2]-down, ankle[..., 2]).max(1)
    aim = ankle.copy()
    aim[..., 2] = height[:, None]
    line = unit(aim-hip)
    chord = norm(aim-hip).clip(.01)
    t = (a*a-b*b+chord*chord)/(2.*chord)
    pole = normals(knee-hip+.03*f[ids], line)
    middle = hip+t[..., None]*line+np.sqrt(np.maximum(0., a*a-t*t))[..., None]*pole
    mid = hip+unit(_blend(knee, middle, w)-hip)*a[..., None]
    x[ids, 13:15] = mid
    x[ids, 15:17] = mid+unit(_blend(ankle-knee, aim-middle, w))*b[..., None]
    f[ids] = unit(_blend(f[ids], normals(f[ids], UP), w))
    u[ids] = normals(_blend(u[ids], UP, w), f[ids])


def _minimum(x, hands, profile, f, u, scale, *, boot_sections=None):
    shell = boot_clearance(profile[:, :, 2], f, u, scale, boot_sections=boot_sections)
    return np.minimum.reduce([x[..., 2].min(1), hands[..., 2].min((1, 2)),
                              profile[..., 2].min((1, 2)), shell.min(1)])


def _brake_approach(target, anchor, fraction, offsets, dim):
    """Brake the outward component early enough to fit the entire gesture.

    The opening is the same problem run backwards. Integrate the decreasing
    speed (1-s)**q * (1+q*s), q >= 2. It agrees with the original slide at
    q=2, has unit speed at the cut and zero acceleration at both ends. A
    single exponent for the shot avoids following a moving hand along the
    boards. Preserve tangential motion unless the rink corner prevents it.
    """
    radius = dim[2]
    box = np.asarray(dim[:2])*.5-radius
    cloud = target[:, None]+offsets
    delta = cloud-np.clip(cloud, -box, box)
    worst = delta.reshape(-1, 2)
    i = np.argmax(np.sum(worst*worst, axis=1))
    if norm(worst[i]) <= radius:
        return target
    normal = unit(worst[i])
    travel = target-anchor
    s = np.clip(fraction, 0., 1.)[:, None]
    base = s-s**3+.5*s**4
    for component in ((travel@normal)[:, None]*normal, travel):
        if np.max(norm(component)) < 1.e-8:
            continue
        def candidate(q):
            progress = (2.-(1.-s)**(q+1.)*(2.+q*s))/(q+2.)
            return target+component*(progress/np.maximum(base, 1.e-12)-1.)
        def fits(q):
            z = candidate(q)[:, None]+offsets
            return norm(z-np.clip(z, -box, box)).max() <= radius-.015
        lo, hi = 2., 4.
        while hi < 64. and not fits(hi):
            lo, hi = hi, hi*2.
        if fits(hi):
            for _ in range(17):
                q = .5*(lo+hi)
                if fits(q):
                    hi = q
                else:
                    lo = q
            return candidate(hi)
    # A moving limb may reach outside even at the fixed anchor. The rigid
    # projection remains a final feasibility check for this degenerate case.
    return target


def _settle(x, h, f, u, target, scale, dim, approach=None, *, gear_kw=None, boot_sections=None):
    """Translate the whole articulated state, including palms and steel."""
    dots, _, profile = foot_shape(x[:, 15:17], f, u, scale, **(gear_kw or {}))
    x[:, 17:23] = dots.reshape(len(x), 6, 3)
    dz = -_minimum(x, h, profile, f, u, scale, boot_sections=boot_sections)
    # All points must remain inside the rounded boards. Project on the
    # convex constraints of any offending marker, using translation alone.
    cloud = np.concatenate([x, h.reshape(len(x), -1, 3), profile.reshape(len(x), -1, 3)], 1)
    xy0 = cloud[..., :2]
    root = mass(x)[:, :2]
    if approach is not None:
        target = _brake_approach(target, *approach, xy0-root[:, None], dim)
    xy = target-root
    r = dim[2]
    box = np.asarray(dim[:2])*.5-r
    for _ in range(12):
        z = xy0+xy[:, None]
        d = z-np.clip(z, -box, box)
        excess = norm(d)-r
        if excess.max() <= 1.e-8:
            break
        j = np.arange(len(x)), excess.argmax(1)
        xy -= unit(d[j])*np.maximum(0., excess[j])[:, None]
    else:
        raise ValueError('Continuation cannot fit within rink')
    delta = np.c_[xy, dz]
    return x+delta[:, None], h+delta[:, None, None], profile+delta[:, None, None]


def _local(p, ids, yaw):
    # The optimizer already fits the weak camera against the visible body,
    # face and hand rays, with local_angles_deg and HMR pose priors. Transfer
    # only articulation. The weak camera has no absolute range or rink yaw.
    x = p.xyz[ids]
    h = p.hand_xyz[ids]-p.hand_xyz[ids, :, :1]
    raw = np.concatenate([x-center(x, 11)[:, None], h.reshape(len(x), -1, 3),
                          p.F[ids], p.U[ids]], 1)
    return turn(raw, -yaw[ids])


def _low_bridge(z, weak, edges, mix, visible, weight, hz):
    """Keep the support pose when a cutaway shows only the skater's face.

    Both measured boundaries have low hips. A standing body prior in the
    middle of a face crop carries no information about a rise to the feet.
    Start with the two local poses. Admit observed leg and upper-body
    motion separately, retaining the facial rotation relative to the ears.
    """
    bridge = _blend(edges[:1], edges[1:], mix)
    upper = smoothstep((weight[:, 5:11].mean(1)-.24)/.44)
    upper = gaussian_filter1d(upper, .065*hz)
    # Vanish with zero derivative at both anchors. Keeping a constant mix
    # before the first movement must also freeze all visibility weights.
    envelope = 4.*mix*(1.-mix)
    result = _blend(bridge, z, upper*envelope)
    lower = [*range(11, 17), *range(67, 71)]
    result[:, lower] = _blend(bridge[:, lower], z[:, lower], visible*envelope)
    # In a face-only shot translation relative to the hips is unknown.
    # Use the weak-camera face triad around its own ear midpoint. Remove
    # the chord of its endpoints so no absolute orientation jumps the cut.
    face = weak[:, :5]-center(weak, 3)[:, None]
    change = face-_blend(face[:1], face[-1:], mix)
    trust = smoothstep((weight[:, :5].mean(1)-.25)/.40)
    trust = gaussian_filter1d(trust, .045*hz)
    result[:, :5] += change*((1.-upper)*trust*envelope)[:, None, None]
    return result


def _finishing_arms(x, uv, quality, magnification, shot, hz, scale):
    """Confidence in the final gesture of each arm during a low hold.

    The other arm can be out of view or assigned the same glove. Require
    a shoulder-relative vertical excursion in the image and the local
    pose, throughout a reliable run. Keep the less certain duplicate
    attached to its own anchor.
    """
    weights = np.zeros((len(x), 2))
    duplicate = norm(uv[:, 9]-uv[:, 10]) < .055*scale*magnification
    cuts = np.flatnonzero(np.diff(shot))+1
    for j in range(2):
        visible = quality[:, [5+j, 7+j, 9+j]].min(1) > .57
        visible &= ~duplicate | (quality[:, 9+j] > quality[:, 10-j]+.1)
        dh = x[:, 9+j, 2]-x[:, 5+j, 2]
        dv = (uv[:, 5+j, 1]-uv[:, 9+j, 1])/magnification
        for a, b in ranges(visible):
            if b-a < max(4, round(.18*hz)) or np.any(shot[a:b] != shot[a]):
                continue
            width = max(1, round(.045*hz))
            def excursion(d):
                return np.median(d[b-width:b])-np.median(d[a:a+width])
            world, image = excursion(dh), excursion(dv)
            if (world*image > 0. and min(abs(world), abs(image)) > .12*scale
                    and abs(world-image) < .06*scale):
                weights[a:b, j] = 1.
    for section in np.split(np.arange(len(x)), cuts):
        if len(section):
            weights[section] = gaussian_filter1d(weights[section], .065*hz, axis=0, mode='nearest')
    return weights


def _raised_arms(x, uv, weight, shot, hz, scale):
    """Keep visible upper-body articulation above a cropped, low stance.

    A later palm or knee on the ice can anchor missing legs but cannot
    prescribe an earlier overhead gesture. Require both wrists to clear
    the shoulders in the fitted pose and image, then follow the descent
    into the crop. Use a finite taper within the original shot.
    """
    visible = weight[:, 5:11].min(1) > .54
    high = (x[:, 9:11, 2]-x[:, 5:7, 2]).min(1) > .12*scale
    span = norm(uv[:, 5]-uv[:, 6])
    raised = (uv[:, 5:7, 1]-uv[:, 9:11, 1]).min(1) > np.maximum(12., .16*span)
    support = visible & high & raised
    result = np.zeros(len(x))
    i = np.arange(len(x))
    same = np.cumsum(np.r_[False, shot[1:] != shot[:-1]])
    for a, b in ranges(support):
        cuts = np.flatnonzero(np.diff(shot[a:b]))+a+1
        for span in np.split(np.arange(a, b), cuts):
            if len(span) < max(3, round(.12*hz)):
                continue
            # Allow the wrists to fall below the frame without snapping
            # back to the distant anchor. Never extrapolate across a cut.
            lo, hi = int(span[0]), int(span[-1])
            dist = np.maximum(lo-i, i-hi)
            w = 1.-smoothstep((dist/hz-.10)/.62)
            result = np.maximum(result, w*(same == same[lo]))
    return result


def _lowering_arc(z, weight, confidence, shot, hz):
    """Redistribute angular motion inside a cropped arm swing.

    When the disappearing and returning upper arms nearly oppose one
    another, normalizing a linear blend concentrates the swing in a few
    samples. Follow the fitted path on the unit sphere at a smooth pace.
    Keep both visible endpoints, both original lengths and the hand shape.
    """
    for j in range(2):
        hidden = weight[:, [7+j, 9+j]].max(1) < .45
        for a, b in ranges(hidden):
            if (b-a < .20*hz or not a or b >= len(z) or confidence[a] <= 0.
                    or np.any(shot[a-1:b+1] != shot[a])):
                continue
            rows = np.arange(a-1, b+1)
            for k in (7+j, 9+j):
                v = z[rows, k]-z[rows, k-2]
                if np.min(norm(v)) < 1.e-5:
                    continue
                axis = unit(v)
                step = np.arccos(dot(axis[1:], axis[:-1]).clip(-1., 1.))
                if step.max() < max(6./hz, 1.6*step.mean()) or step.max() > .90*np.pi:
                    continue
                arc = np.r_[0., np.cumsum(step)]
                t = np.linspace(0., 1., len(arc))
                first, last = np.minimum(step[[0, -1]]/step.mean(), 1.5)
                s = hermite(0., 1., first, last, t, 1.)[:, 0]
                target = np.array([np.interp(s*arc[-1], arc, col) for col in axis.T]).T
                target = gaussian_filter1d(target, .035*hz, axis=0, mode='nearest')
                if np.min(norm(target)) < .25:
                    continue
                change = (unit(target)*length(v)-v)[1:-1]
                z[a:b, k] += change
                if k < 9:
                    z[a:b, k+2] += change


def _floor_evidence(p, indices, seen):
    """Support annotations can resolve a folded pose under partial occlusion.

    Require a visible local body and the corresponding joint close to the
    ice in the fitted local pose. A hand on the ice only corroborates the
    upper body. Neither case raises the reported leg visibility.
    """
    lower = np.zeros(len(indices), bool)
    upper = np.zeros_like(lower)
    info = p.M.info
    source = p.frames[indices]
    for key in ('knee_slide', 'hand_ice', 'forearm_ice'):
        for first, last, side in info.get(key, []):
            relevant = seen & (source >= first) & (source <= last)
            if not relevant.any():
                continue
            j = 'LR'.index(side)
            if key == 'knee_slide':
                lower |= relevant & (abs(p.xyz[indices, 13+j, 2]) < .095*p.s)
            elif key == 'forearm_ice':
                upper |= relevant & (abs(p.xyz[indices, 7+j, 2]) < .075*p.s)
            else:
                upper |= relevant & (abs(p.hand_xyz[indices, j, :, 2]).min(1) < .05*p.s)
    return gaussian_filter1d(np.stack((lower, upper | lower)).astype(float), .075*p.hz, axis=1)


def _stable_kneel(p, ix, weak, yaw, path):
    """Use two views of a held kneel within the *same* opening shot.

    When the trunk covers a raised knee, the weak fit can collapse an ankle
    onto the pelvis and turn the horizontal hip line through a half-turn.
    Check both observed boots before sharing any shape. Do not mistake a
    change of pose or a new camera for a stationary lower body.
    """
    intervals = sorted(p.M.info.get('settled_kneel', []))
    if len(intervals) < 2:
        return None
    frames = p.frames[ix]
    for (a, b), (c, d) in zip(intervals, intervals[1:]):
        if not a <= frames[0] <= b or c-b > .65*p.hz or d >= frames[-1]:
            continue
        support = {side for i, j, side in p.M.info.get('knee_slide', []) if i <= a and j >= d}
        if len(support) != 1:
            continue
        views = p.ic[ix]
        if not p.C.local_body[views].all() or np.ptp(p.C.shot[views]) != 0:
            continue
        early = (frames >= a) & (frames <= b)
        late = (frames >= c) & (frames <= d)
        q = p.E.weight[views, 15:17]
        reliable = q.min(1) > .46
        early &= reliable
        late &= reliable
        if min(early.sum(), late.sum()) < max(4, .18*p.hz):
            continue
        uv = p.E.uv[views, 15:17]
        first, last = (np.median(uv[group], axis=0) for group in (early, late))
        span = norm(last[1]-last[0])
        if span < 45. or norm(first-last).max() > .14*span:
            continue
        err = norm(p.V.points[views, 15:17]-uv)
        if (np.median(err[late], axis=0).max() > .22*span
                or np.median(err[early], axis=0).max() < .32*span):
            continue
        # Work in the common camera basis until the hips can be resolved.
        # Otherwise unyawing each pose by its own occluded hip line moves
        # the visible head and arm even when they are stationary.
        heading = np.median(yaw[ix[late]])
        target = _local(p, ix, np.full_like(yaw, heading))
        fields = [*range(11, 17), *range(67, 71)]
        target[:, fields] = np.median(weak[late][:, fields], axis=0)
        w = smoothstep((d-frames)/(.18*p.hz))
        weak[:] = _blend(weak, target, w)
        # Keep the stance facing the same way until its observed release.
        # The angular speed on arrival still comes from the calibrated run.
        edge = ix[-1]+1
        release = np.flatnonzero(frames <= d)[-1]
        dt = (edge-ix[release])/p.hz
        if dt >= .32:
            stop = yaw[edge]
            start = stop+np.angle(np.exp(1j*(heading-yaw[ix[-1]])))
            speed = (stop-path[-1, 2])*p.hz
            path[:, 2] = hermite(start, stop, 0., speed, (ix-ix[release])/p.hz, dt)[:, 0]
        return w, 'LR'.index(support.pop())
    return None


def _plant_kneel(x, f, u, side, weight, scale, *, gear_kw=None, boot_sections=None):
    """Fit the knee pad and two stationary boot shells to a common plane.

    Work relative to the pelvis. Solve for the floor height and preserve the
    two lengths and knee pole on each leg. A genuinely lifted foot, a fully
    extended limb or a distant knee must not be snapped down to the ice.
    """
    hip, knee, ankle = (x[:, k:k+2] for k in (11, 13, 15))
    profile = foot_shape(ankle, f, u, scale, **(gear_kw or {}))[2]
    soles = np.minimum(profile[..., 2].min(2), boot_clearance(profile[:, :, 2], f, u, scale, boot_sections=boot_sections))
    floor = soles.min(1)
    resting = ((np.ptp(soles, axis=1) < .10*scale) &
               (abs(knee[:, side, 2]-floor-.057*scale) < .055*scale))
    a, b = norm(hip-knee), norm(knee-ankle)
    level = floor.copy()
    def links(shift):
        end = ankle+shift[..., None]*UP
        direction = unit(end-hip)
        chord = norm(end-hip).clip(.001)
        along = .5*(chord+(a*a-b*b)/chord)
        radial = np.sqrt(np.maximum(0., a*a-along*along))
        pole = normals(knee-hip, direction)
        return hip+direction*along[..., None]+pole*radial[..., None], end
    for _ in range(5):
        mid, _ = links(level[:, None]-soles)
        level = np.clip(mid[:, side, 2]-.057*scale, floor-.045*scale, floor+.045*scale)
    mid, end = links((level[:, None]-soles)*weight[:, None])
    ok = (resting & (weight > 0.) & (norm(mid-knee).max(1) < .09*scale)
          & (abs(norm(mid-hip)-a).max(1) < 1.e-6)
          & (abs(norm(mid-end)-b).max(1) < 1.e-6))
    knee[ok], ankle[ok] = mid[ok], end[ok]


def _braced_hands(p, edge, ix):
    """A cropped hand can retain a measured, reviewed support at a cut.

    Require a sustained three-point stance. A clearly visible wrist or
    hand in the new view takes precedence, as does any return of the legs.
    """
    from .ptz import CENTER
    first = edge-round(.12*p.hz)
    if first < 0 or not p.good[first:edge+1].all():
        return {}
    if (center(p.xyz[edge], 11)[2] > .4*p.s or p.h[edge].min() > .008*p.s
            or p.xyz[edge, 13:15, 2].min() > .095*p.s):
        return {}
    views = p.ic[ix]
    if p.C.local_body[views].any():
        return {}
    def inside(uv):
        return ((uv > 24) & (uv < 2*CENTER-24)).all(-1)
    carry = {}
    for a, b, side in p.M.info.get('hand_ice', []):
        if not a <= p.frames[first] <= p.frames[edge] <= b:
            continue
        j = 'LR'.index(side)
        gap = p.hand_xyz[first:edge+1, j, :, 2].min(1)
        if gap.max() > .025*p.s:
            continue
        seen = inside(p.E.uv[views, 9+j]) & (p.E.weight[views, 9+j] > .54)
        seen |= inside(p.H.uv[views, j]).mean(1) > .85
        if not seen.any():
            carry[j] = max(0., gap[-1])
    return carry


def _floor_hand(x, h, j, gap, floor, scale):
    """Retain finger clearance by flexing the elbow at fixed arm lengths."""
    ids = np.arange(len(x))
    target = x[:, [7+j, 9+j]].copy()
    dz = floor+gap-h[:, j, :, 2].min(1)
    target[:, 0, 2] += .65*dz
    target[:, 1, 2] += dz
    shoulder, elbow, wrist = (x[:, k+j] for k in (5, 7, 9))
    maximum = norm(shoulder-elbow)+norm(wrist-elbow)-.002*scale
    offset = target[:, 1]-shoulder
    radius = np.sqrt(np.maximum(0., maximum**2-offset[:, 2]**2))
    factor = np.minimum(1., radius/np.maximum(norm(offset[:, :2]), 1.e-8))
    target[:, 1, :2] = shoulder[:, :2]+offset[:, :2]*factor[:, None]
    _refold_arm(x, h, j, ids, target, h[:, j]-h[:, j, :1], scale)


def _support_level(x, f, u, scale, *, gear_kw=None, boot_sections=None):
    profile = foot_shape(x[:, 15:17], f, u, scale, **(gear_kw or {}))[2]
    return np.minimum.reduce([x[:, 13:17, 2].min(1), profile[..., 2].min((1, 2)),
                              boot_clearance(profile[:, :, 2], f, u, scale, boot_sections=boot_sections).min(1)])


def _supporting_palm(p, source, x, h, f, u, weight, *, gear_kw=None, boot_sections=None):
    """Restore reviewed hand support lost while correcting a kneeling pose."""
    floor = _support_level(x, f, u, p.s, gear_kw=gear_kw, boot_sections=boot_sections)
    for a, b, side in p.M.info.get('hand_ice', []):
        j = 'LR'.index(side)
        w = weight*smoothstep((b-source)/(.18*p.hz)+1.)*smoothstep((source-a)/(.18*p.hz)+1.)
        ids = np.flatnonzero(w > 0.)
        if not len(ids):
            continue
        target = x[ids][:, [7+j, 9+j]].copy()
        dz = w[ids]*(floor[ids]-h[ids, j, :, 2].min(1))
        target[:, 0, 2] += .7*dz
        target[:, 1, 2] += dz
        fingers = h[ids, j]-h[ids, j, :1]
        _refold_arm(x, h, j, ids, target, fingers, p.s)


def _board_hand(x, hands, profile, sample, first, j, top, dim, scale, hz, path, approach):
    """Fit a reviewed finish with one hand resting on the top of a straight board.

    Find a common wrist position reachable throughout the hold. Preserve
    arm and finger lengths. Allow earlier braking normal to the boards
    while retaining the measured velocity and tangential glide.
    """
    from scipy.spatial.transform import Rotation
    anchor, time = approach
    contact = sample >= first
    if not contact.any() or first < .38*hz:
        raise ValueError('Insufficient approach to board support')
    root = mass(x)[:, :2]
    wall = np.array(dim[:2])*.5
    offset = wall-abs(root[-1])
    k = int(np.argmin(offset))
    along = 1-k
    side = np.sign(root[-1, k])
    if offset[along] <= dim[2] or offset[k] > 1.4*scale:
        raise ValueError('Board support requires a nearby straight wall')
    # Orient the reaching fingers towards the top edge, leaving the
    # fingertips inside the boards by the radius of the rendered digit.
    shape = hands[:, j]-hands[:, j, :1]
    rest = shape[first]
    finger = unit(rest[np.argmax(norm(rest))])
    axis = np.eye(3)[k]*side
    if abs(finger[2]) > .95 or dot(finger, axis) < .2:
        raise ValueError('Hand does not reach towards the board')
    rotate = np.cross(finger, axis)
    shape0 = Rotation.from_rotvec(unit(rotate)*np.arccos(dot(finger, axis).clip(-1., 1.))).apply(rest)
    wrist = np.array([0., 0., top+.005*scale])
    wrist[k] = side*(wall[k]-max(shape0@axis)-.005*scale)
    shoulder, elbow, hand = (x[:, i+j] for i in (5, 7, 9))
    wrist[along] = np.median(shoulder[first:sample[-1]+1, along])
    reach = norm(shoulder-elbow)+norm(elbow-hand)-.023*scale
    across = np.sqrt(np.maximum(0., reach**2-((wrist-shoulder)[:, [along, 2]]**2).sum(1)))
    shift = ((wrist-shoulder)@axis-across)[contact].max()
    travel = side*(root[-1, k]-anchor[k])+shift
    free = side*(path[-1, k]-anchor[k])
    if not 0. < travel <= free or abs(shift) > .28*scale:
        raise ValueError('Infeasible board reach at the measured velocity')
    q = 4.*free/travel-2.
    s = np.clip(time, 0., 1.)
    root[:, k] = anchor[k]+side*travel*(1.-(1.-s)**(q+1.)*(1.+q*s/2.))
    weight = smoothstep(1.+(sample-first)/(.38*hz))
    delta = np.c_[root-mass(x)[:, :2], np.zeros(len(x))]
    target = x[:, [7+j, 9+j]]+delta[:, None]
    target[:, 1, :2] = _blend(target[:, 1, :2], wrist[:2], weight)
    target[:, 1, 2] = _blend(target[:, 1, 2], wrist[2], smoothstep(1.+(sample-first)/(.16*hz)))
    fingers = _blend(shape, shape0, weight)
    digits = fingers[:, 1:].reshape(-1, 5, 4, 3)
    links = np.diff(digits, axis=2, prepend=np.zeros_like(digits[:, :, :1]))
    original = shape[:, 1:].reshape(-1, 5, 4, 3)
    size = length(np.diff(original, axis=2, prepend=np.zeros_like(digits[:, :, :1])))
    digits[:] = np.cumsum(unit(links)*size, axis=2)
    # The arm also contributes to the centroid. Recenter the whole pose
    # and re-solve the elbow until the hand and path agree.
    moving = np.flatnonzero(weight > 0.)
    for _ in range(6):
        x += delta[:, None]
        hands += delta[:, None, None]
        profile += delta[:, None, None]
        _refold_arm(x, hands, j, moving, target[moving], fingers[moving], scale)
        delta[:, :2] = root-mass(x)[:, :2]
    if norm(hands[contact, j, 0]-wrist).max() > .001:
        raise ValueError('Unreachable board anchor')


def _continue_run(p, a, b, yaw, velocities):
    opening, ending = a == 0, b == len(p.k)
    if opening and ending:
        raise ValueError('An uncalibrated program has no boundary anchor')
    window, scale = p.display_window, p.s
    ix = np.arange(a, b)
    carry = _braced_hands(p, a-1, ix) if ending else {}
    path = _path(p, a, b, ix, yaw, velocities, braced=bool(carry))
    weak = _local(p, ix, yaw)
    held = _stable_kneel(p, ix, weak, yaw, path) if opening else None
    # Smooth only the local estimate, never the measured side of the cut.
    smooth = gaussian_filter1d(weak, .045*p.hz, axis=0, mode='nearest')
    seen = p.K.labels(p.C.local_body)[ix]
    observed = p.ic[ix]
    legs = p.E.weight[observed, 11:17].reshape(-1, 3, 2).min(1).mean(1)
    visible = gaussian_filter1d(seen*smoothstep((legs-.18)/.48), .065*p.hz)
    # Clamp the local expression outside the reviewed movement. The first
    # and last anatomical pose are held along with root and yaw.
    sample = np.clip(ix, window['first_motion_u'], window['finish_u']).clip(a, b-1)-a
    z, visible = smooth[sample], visible[sample]
    edges = ([a-1] if a else [])+([b] if not ending else [])
    planting = np.zeros(len(ix))
    carried = np.zeros(len(ix), bool) if held is None else held[0][sample] > 0.
    if opening or ending:
        floor = _floor_evidence(p, ix, seen)[:, sample]
    for edge in edges:
        side = 1 if edge < a else -1
        time = side*(ix[sample]-edge)/p.hz
        blend = 1.-smoothstep(time/.32)
        near = _local(p, np.array([edge]), yaw)
        goal = np.broadcast_to(near, z.shape).copy()
        low = center(p.xyz[edge], 11)[2] < .53*scale
        if low and (opening or ending):
            # Never replace a split or a knee slide by a standing HMR prior
            # when the framing cuts off the supporting limbs. Preserve a
            # supporting hand as well, retaining visible upper articulation.
            strength = 1.-np.maximum(visible, floor[1])
            if opening:
                expression = _raised_arms(p.xyz[ix], p.E.uv[observed], p.E.weight[observed],
                                          p.C.shot[observed], p.hz, scale)
                strength *= 1.-expression[sample]
            for leg in range(2):
                if p.hand_xyz[edge, leg, :, 2].min() < .055*scale:
                    fields = [7+leg, 9+leg, 23+leg, *range(25+21*leg, 46+21*leg)]
                    z[:, fields] = _blend(z[:, fields], goal[:, fields], strength)
            z[:, :11] = _blend(z[:, :11], goal[:, :11], .64*strength)
        # Extrapolate very short local tangents about a cut, with a bounded
        # horizon so that a rapidly changing foreshortened joint cannot fly off.
        other = edge-side
        if 0 <= other < len(p.k) and p.good[other]:
            diff = near-_local(p, np.array([other]), yaw)
            slope = diff*p.hz
            slope *= np.minimum(1., 1.9/length(slope).clip(.001))
            horizon = time*np.exp(-time/(.026 if carry else .066))
            goal += slope*horizon[:, None, None]
        z = _blend(z, goal, blend)
        if ending and low and not carry and np.any(p.E.weight[observed, 9:11] > .57):
            stop = sample[-1]+1
            views = observed[:stop]
            attend = _finishing_arms(p.xyz[ix[:stop]], p.E.uv[views], p.E.weight[views],
                                     np.exp(p.V.weak[views, 2]), p.C.shot[views], p.hz, scale)
            for j in range(2):
                if not attend[:, j].any() or p.hand_xyz[edge, j, :, 2].min() < .055*scale:
                    continue
                arm = [7+j, 9+j]
                source = smooth[sample]
                target = source[:, arm]+(z[:, 5+j]-source[:, 5+j])[:, None]
                start = goal[:, arm]+(z[:, 5+j]-goal[:, 5+j])[:, None]
                pose = _blend(start, target, smoothstep(time/.20))
                z[:, arm] = _blend(z[:, arm], pose, attend[sample, j])
        if low and (opening or ending):
            lower = 1.-np.maximum(visible, floor[0])
        else:
            lower = (1.-visible)*(1.-smoothstep(time/.56))
        fields = [*range(11, 17), *range(67, 71)]
        z[:, fields] = _blend(z[:, fields], goal[:, fields], lower)
        if ending and low:
            # A reviewed settled kneel can span a lens change. Keep the
            # measured lower body in its local basis as the arm completes
            # the gesture, even when the new view is a confident crop.
            for first, last in p.M.info.get('settled_kneel', []):
                if first <= p.frames[edge] <= last:
                    hold = smoothstep(1.+(last-p.frames[ix[sample]])/(.18*p.hz))
                    z[:, fields] = _blend(z[:, fields], near[:, fields], hold)
                    carried |= hold > 0.
        if opening and not low:
            planting = (1.-visible)*smoothstep(time/.48)
        if opening and low:
            _lowering_arc(z, p.E.weight[observed][sample], expression[sample],
                          p.C.shot[observed][sample], p.hz)
    # Reference segment lengths come from the measured boundary. In an
    # interior cut interpolate lengths, never the world joint coordinates.
    anchors = _local(p, np.asarray(edges), yaw)
    reference = anchors[:, :25]
    mix = smoothstep((sample+1)/(b-a+1))
    if len(edges) == 2:
        first = window['first_motion_u']
        if a <= first < b and norm(velocities[a-1]) < .4:
            mix = smoothstep((ix-first)/(b-first))
        if (center(p.xyz[edges], 11)[:, 2] < .53*scale).all():
            z = _low_bridge(z, smooth[sample], anchors, mix, visible,
                            p.E.weight[observed][sample], p.hz)
    standing_opening = opening and center(p.xyz[b], 11)[2] > .53*scale
    if standing_opening and np.any(p.E.weight[observed, 9:11] > .54):
        shots = np.where(p.frames[ix] >= 0, p.C.shot[observed], -1)
        _starting_arms(z, smooth, sample, window['u'][0], p.E.uv[observed],
                       p.E.weight[observed], np.exp(p.V.weak[observed, 2]), shots, p.hz, scale)
    segs = getattr(p, 'segments', None)
    x, h = _bones(z[:, :25], z[:, 25:67].reshape(len(ix), 2, 21, 3), reference, mix, segments=segs)
    if standing_opening:
        _opening_arms(p, ix, x, h, sample, anchors[0])
    _finger_lengths(x, h, anchors, mix, segments=segs)
    f = unit(z[:, -4:-2])
    u = normals(z[:, -2:], f)
    _plant(x, f, u, planting, scale)
    gkw = gear_kwargs(p)
    bs_arg = boot_sections_arg(p)
    if carry:
        level = _support_level(x, f, u, scale, gear_kw=gkw, boot_sections=bs_arg)
        for j, gap in carry.items():
            _floor_hand(x, h, j, gap, level, scale)
    if held is not None:
        weight = held[0][sample]
        _plant_kneel(x, f, u, held[1], weight, scale, gear_kw=gkw, boot_sections=bs_arg)
        _supporting_palm(p, p.frames[ix[sample]], x, h, f, u, weight, gear_kw=gkw, boot_sections=bs_arg)
    x, f, u = [turn(v, path[:, 2]) for v in (x, f, u)]
    h = turn(h.reshape(len(ix), -1, 3), path[:, 2]).reshape(h.shape)
    approach = None
    if opening or ending:
        edge = edges[0]
        rest = window['first_motion_u'] if opening else window['finish_u']
        if (opening and rest < edge) or (ending and rest > edge):
            approach = p.root[edge, :2], (ix-edge)/(rest-edge)
    x, h, profile = _settle(x, h, f, u, path[:, :2], scale, p.C.dim, approach, gear_kw=gkw, boot_sections=bs_arg)
    # Include both chords adjoining a cut. The calibrated anchors are fixed.
    seq = np.arange(max(0, a-1), min(len(p.k), b+1))
    movable = (seq >= a) & (seq < b)
    hold = seq.copy()
    hold[movable] = ix[sample]
    body, hands = p.xyz[seq], p.hand_xyz[seq]
    front, up = p.F[seq], p.U[seq]
    body[movable], hands[movable], front[movable], up[movable] = x, h, f, u
    separate(body, hands, front, up, scale, p.hz, movable, holds=hold)
    x, h, profile = _settle(body[movable], hands[movable], f, u, path[:, :2],
                            scale, p.C.dim, approach, gear_kw=gkw, boot_sections=bs_arg)
    if ending and 'board_hold' in window:
        hold = window['board_hold']
        if approach is None:
            raise ValueError('Missing approach for reviewed support')
        _board_hand(x, h, profile, sample, hold['start_u']-a, 'LR'.index(hold['hand']),
                    p.wall_top_m, p.C.dim, scale, p.hz, path, approach)
    p.xyz[ix], p.hand_xyz[ix], p.F[ix], p.U[ix] = x, h, f, u
    p.pivot[ix], p.rails[ix] = profile, profile[:, :, (0, 4)]
    p.h[ix], p.root[ix] = profile[..., 2].min(2), mass(x)
    p.inferred_legs[ix] = (visible < .5) | carried
    p.continued[ix] = True


def continue_motion(p, velocities):
    """Fill unregistered runs only. Ordinary timing gaps have their own flag."""
    left = p.xyz[:, 11]-p.xyz[:, 12]
    yaw = np.unwrap(np.arctan2(-left[:, 0], left[:, 1]))
    spans = []
    lo, hi = p.display_window['u']
    for a, b in ranges(~p.good):
        if not p.K.count[a:b].any():
            continue
        _continue_run(p, a, b, yaw, velocities)
        kind = 'opening' if a == 0 else ('ending' if b == len(p.k) else 'interior')
        shown = max(0, min(b, hi+1)-max(a, lo))
        spans.append(dict(kind=kind, u=[int(a), int(b-1)],
                          anchors_u=[int(i) for i in (a-1, b) if 0 <= i < len(p.k)],
                          display_samples=int(shown), display_s=float(shown/p.hz)))
    p.display_window['continuations'] = spans
