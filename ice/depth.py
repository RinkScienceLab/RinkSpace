"""Geometry-only depth hypotheses for foreshortened, crossed or concealed limbs.

These functions propose starting states. Reconciliation still checks them
against the original camera and motion evidence and continuous clearance.
"""
import numpy as np


def lunge_gaps(x, f, rails, root, contact, height, free, eligible, shot, missing, rate, scale):
    """Propose planted intervals on the deep knee of a travelling lunge.

    The free fit can float a flat, loaded edge by several cm along a
    grazing camera ray. Project the smoothed centroid acceleration to ice
    as a *side* cue only. Segment angular momentum and skate forces are
    unknown. A missing exposure is never a source of contact evidence.
    """
    from scipy.ndimage import gaussian_filter1d
    from .phase import ranges
    from .skeleton import dot, norm, unit
    if len(x) < rate:
        return
    knee = x[:, 13:15]
    bend = dot(unit(knee-x[:, 11:13]), unit(x[:, 15:17]-knee))
    flex = np.degrees(np.arccos(np.clip(bend, -1., 1.)))
    xy = rails[..., :2].mean(2)
    velocity = rate*np.gradient(gaussian_filter1d(xy, .042*rate, axis=0), axis=0)
    acceleration = rate**2*np.gradient(np.gradient(
        gaussian_filter1d(root, .145*rate, axis=0), axis=0), axis=0)
    point = root[:, :2]-root[:, 2:3]*acceleration[:, :2]/np.maximum(5., 9.81+acceleration[:, 2:3])
    line = xy-xy[:, ::-1]
    span = norm(line)
    support = dot(point[:, None]-xy[:, ::-1], line)/np.maximum(span**2, .01)
    pad = round(.32*rate)
    for j in (0, 1):
        near = ((height[:, j] < .056*scale) & (free[:, j] < .056*scale)
                & (np.abs(f[:, j, 2]) < .21) & (contact[:, 1-j] > .5))
        for start, end in ranges(contact[:, j] < .5):
            if end == len(x) or not near[end-1]:
                continue
            # For a landing, consider only the contiguous flat approach
            # to renewed contact. Never fill the preceding lifted stride.
            away = np.flatnonzero(~near[start:end] & ~missing[start:end])
            a = start+away[-1]+1 if len(away) else start
            closed = a == start and end-a <= .48*rate
            if a < pad or end+pad > len(x) or missing[a] or missing[end-1]:
                continue
            context = slice(a-pad, end+pad)
            seen = ~missing[context]
            if (not eligible[context][seen].all() or np.ptp(shot[context][seen])
                    or missing[context].sum() > 1 or missing[end] or missing[a-1]):
                continue
            use = a+np.flatnonzero(~missing[a:end])
            if not round((.12 if closed else .16)*rate) <= len(use) <= 1.2*rate:
                continue
            deep, straight = np.median(flex[use], axis=0)[[j, 1-j]]
            if deep < 60 or straight > 40 or deep-straight < 30:
                continue
            v = velocity[use, j]
            alignment = np.abs(dot(unit(v), unit(f[use, j, :2])))
            if (np.median(span[use, j]) > .50*scale and np.median(support[use, j]) > .55
                    and np.median(norm(v)) > 1.2 and np.median(alignment) > (.75 if closed else .90)):
                yield j, use, closed


def spread_breaks(x, f, load, active, rate, scale):
    """A glide changing sign and back between two sustained spread edges.

    The direction of travel need not be parallel to the line between the
    ankles. During a deep arch both feet can even pass abeam of each other.
    Use the partner's continuous travel sense and *both* flanks of the
    interval. Do not infer a sign merely because two blades are parallel.
    """
    from scipy.ndimage import binary_closing, gaussian_filter1d
    from .phase import ranges
    from .skeleton import norm, dot, unit
    observed = np.flatnonzero(active)
    if len(observed) < .5*rate:
        return
    # Evaluate the velocity stencil on a uniform clock, interpolating only
    # from usable ankles. Require actual observations for every direction
    # test, and reject gaps longer than a single absent exposure.
    feet = x[:, 15:17, :2]
    grid = np.arange(len(active))
    xy = np.stack([np.interp(grid, observed, z[observed])
                   for z in feet.reshape(len(x), 4).T], 1).reshape(feet.shape)
    v = rate*np.gradient(gaussian_filter1d(xy, .082*rate, axis=0), axis=0)
    direction = unit(v)
    travel = unit(f[..., :2])
    along = dot(direction, travel)
    width = norm(feet[:, 0]-feet[:, 1])
    low = x[:, 15:17, 2].max(1) < .22*scale
    together = dot(direction[:, 0], direction[:, 1])
    usable = active & (norm(v).min(1) > 1.7) & (together > .70) & low & (width > .41*scale)
    flared = usable & (abs(along).min(1) > .78) & (dot(travel[:, 0], travel[:, 1]) < -.55)
    parallel = usable & (along[:, 0]*along[:, 1] > .31)
    radius = round(.52*rate)
    for a, b in ranges(binary_closing(parallel, np.ones(max(2, round(.10*rate)), bool))):
        # A sustained spread can continue across a camera change for several
        # seconds. Use flanking edges and continuous travel, not a time cap.
        if b-a < .09*rate or usable[a:b].mean() < .72:
            continue
        m = np.flatnonzero(usable[a:b])+a
        if (width[m].max() < .55*scale or load[m].mean(0).min() < .34
                or (abs(f[m, :, 2]) > .52).any()):
            continue
        left = np.arange(max(0, a-radius), a)
        right = np.arange(b, min(b+radius, len(x)))
        for j in (0, 1):
            side = 1-j
            sense = np.sign(np.median(along[m, side]))
            if (along[m, side]*sense).mean() < .69:
                continue
            flank = flared & (sense*along[:, side] > .76)
            before, after = left[flank[left]], right[flank[right]]
            if min(len(before), len(after)) < .14*rate:
                continue
            span = np.arange(before[-1], after[0]+1)
            rows = span[active[span]]
            if (np.diff(rows).max() > 2 or (sense*along[rows, side] < .42).any()
                    or (load[rows, side] > .45).mean() < .74):
                continue
            target = -sense*unit(.7*direction[rows, j]+.3*direction[rows, side])
            yield j, rows, target


def heel_evidence(rails, ankle, px, support, toe_above, extended, rate):
    """Recognize the raised toe of a sliding, extended leg.

    Heel and pick labels can exchange as the skater faces the camera.
    Require an independently reviewed endpoint order, a sustained near-
    vertical *unsigned* segment next to the ankle and support on the
    opposite knee. An isolated order or detection cannot pitch the boot.
    """
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    from .phase import ranges
    from .skeleton import norm
    for a, b in ranges(support):
        i = np.arange(a, b)
        if (len(i) < .3*rate or (toe_above[i] & extended[i]).sum() < .1*rate
                or not np.all(np.isfinite(px[i]) & (px[i] > 0.))):
            continue
        v = rails[i, 0]-rails[i, 1]
        delta = rails[i].mean(1)-ankle[i]
        tall = ((abs(v[:, 1]) > .145*px[i]) & (norm(v) < .32*px[i])
                & (abs(v[:, 0]) < .54*abs(v[:, 1])) & (norm(delta) < .16*px[i]))
        tall &= uniform_filter1d(tall.astype(float), 2*round(.06*rate)+1, mode='constant') > .5
        if tall.sum() < .12*rate or (tall & toe_above[i]).sum() < .05*rate:
            continue
        t = np.flatnonzero(tall)
        if np.diff(t).max() > round(.1*rate):
            continue
        # In the absence of a further detection carry the pitch only while
        # the independent toe order and extended-leg observations persist.
        tail = np.arange(t[-1]+1, len(i))
        if len(tail) and not (toe_above[i[tail]] & extended[i[tail]]).all():
            i = i[:t[-1]+1]
        idx = i[t]
        dx = np.median((v[t, 0]*np.sign(v[t, 1]))/px[idx])
        shift = np.median(delta[t, 0]/px[idx])
        midline = gaussian_filter1d(ankle[i, 0]+shift*px[i], .05*rate)
        w = np.clip((i-idx[0])/(.155*rate)+.55, 0., 1.)
        yield i, idx, w*w*(3.-2.*w), midline, dx


def slide_depth(x, eye, valid, shot, supported, rate, scale):
    """Estimate passive braking along a poorly conditioned depth axis.

    At a cut, the loss of the two-sided temporal stencil can reverse the
    last few centimetres of a low slide. Fit the incoming calibrated track
    only. No motion from the following unregistered shot is used.
    """
    from scipy.integrate import cumulative_trapezoid
    from scipy.optimize import least_squares
    from .skeleton import center, mass, norm, unit
    live = np.flatnonzero(valid)
    span, flank = round(.4*rate), round(.16*rate)
    if not len(live) or live[-1] == len(valid)-1 or live[-1] < span+flank:
        return
    end = live[-1]
    start = end-span
    idx = np.arange(start, end+1)
    history = np.arange(start-flank, end+1)
    if (not valid[history].all() or np.any(shot[history] != shot[end])
            or not supported[idx].all() or np.max(norm(eye[idx]-eye[end])) > .10
            or np.max(center(x[idx], 11)[:, 2]) > .4*scale):
        return
    path = mass(x)[:, :2]
    axis = unit(eye[end, :2]-path[end])
    entry = path[start+span//2]-path[start]
    if abs(unit(entry) @ axis) < .94 or norm(entry) < .09*scale:
        return
    axis *= np.sign(entry @ axis)
    along = (path-path[start]) @ axis
    # Reject an established turn or stop. Require a short, shallow
    # backtrack at the unsupported end of a decelerating forward trace.
    peak = np.argmax(along[idx])
    recoil = along[start+peak]-along[end]
    if (peak < .55*span or not .004*scale < recoil < .055*scale
            or np.min(np.diff(along[idx[:peak+1]]))*rate < -.075):
        return
    t = np.arange(span+1)/rate
    earlier = np.arange(-flank, 1)
    speed = np.polyfit(earlier/rate, along[start+earlier], 2)[1]
    if not .35 < speed < 3.5 or along[end]/t[-1] >= speed:
        return
    # dv/dt = -k (1-t/T) v gives a positive speed with zero terminal
    # acceleration, matching the initial acceleration of the continuation.
    def travelled(k):
        velocity = speed*np.exp(-k*t*(1.-.5*t/t[-1]))
        return cumulative_trapezoid(velocity, t, initial=0.)
    drag = least_squares(lambda k: travelled(k)-along[idx], 2., bounds=(0., 15.),
                         loss='soft_l1', f_scale=.012*scale)
    w = np.minimum(t/.16, 1.)
    delta = (travelled(drag.x)-along[idx])*w*w*(3.-2.*w)
    if (not drag.success or np.max(abs(delta)) > .065*scale
            or (np.diff(along[idx]+delta) <= 0.).any()):
        return
    return idx, delta[:, None]*axis


def leg_restart(raw, load, valid, shots, rows, rate, scale):
    """Reopen a trapped knee in the rotating pelvis frame.

    A knee can appear to move through the opposite shin between exposures.
    Pushing the intersecting samples apart can leave the legs braided. For
    a single support, interpolate both knee poles and only the free ankle
    between two clear anchors. Keep the support ankle, root, both skates'
    orientations and all observations. This is only an optimizer seed.
    """
    from .skeleton import turn
    m = max(3, round(.14*rate))
    hip = raw[:, 9]-raw[:, 10]
    yaw = np.arctan2(-hip[:, 0], hip[:, 1])
    local = turn(raw, -yaw)
    pelvis = local[:, 9:11].mean(1)
    used = []
    for k in sorted({k for k, i, j, *_ in rows if 8 <= min(i, j) and max(i, j) <= 11}):
        a, b = k-m, k+1+m
        if a < 0 or b >= len(raw) or (used and k-used[-1] <= m):
            continue
        if not valid[a:b+1].all() or np.any(shots[a:b+1] != shots[k]):
            continue
        q = load[k:k+2].mean(0)
        if q.min() > .35 or q.max() < .70:
            continue
        fields = [11, 12, 13+int(q.argmin())]
        t = np.arange(1, b-a)[:, None, None]/(b-a)
        start, end = local[a, fields]-pelvis[a], local[b, fields]-pelvis[b]
        local[a+1:b, fields] = pelvis[a+1:b, None]+start*(1.-t)+end*t
        local[a+1:b, 11:13, 1] += .022*scale*np.sin(np.pi*t[:, 0])*np.array([1., -1.])
        used.append(k)
    proposed = raw.copy()
    if used:
        proposed[:, 11:15] = turn(local[:, 11:15], yaw)
    return proposed, used


def spin_sections(valid, shots, spin, load, before, current, weight, rate, scale):
    """Find a sustained image miss bracketed by reliable free-leg observations.

    A separating plane can move the worst residual away from a crossing.
    Require a serious miss in either fit and a remaining discrepancy in
    the current fit. Never replace a contact, a shot boundary or a gap.
    """
    error = np.maximum(before, current)
    pad = max(1, round(rate*.074))
    for leg in range(2):
        trusted = valid & (spin > 0) & (weight[:, leg] > .53)
        free = load[:, leg] < .4
        failed = np.flatnonzero(trusted & free & (error[:, leg] > .115*scale))
        good = trusted & free & (error[:, leg] < .078*scale)
        for run in np.split(failed, np.flatnonzero(np.diff(failed) > max(2, round(rate*.12)))+1):
            if (len(run) < max(3, round(.08*rate))
                    or np.median(error[run, leg]) < .255*scale
                    or np.max(current[run, leg]) < .155*scale):
                continue
            i, j = run[0], run[-1]
            left = np.flatnonzero(good[:max(0, i-pad+1)])
            right = np.flatnonzero(good[j+pad:])
            if not len(left) or not len(right):
                continue
            a, b = left[-1], j+pad+right[0]
            sel = slice(a, b+1)
            if (b-a > .85*rate or not valid[sel].all() or not free[sel].all()
                    or (spin[sel] != spin[i]).any() or (shots[sel] != shots[i]).any()):
                continue
            yield leg, a, b


def spin_depth(x, angle, rays, eye, weight, valid, shots, spin, frames, leg, rate):
    """Estimate knee and ankle positions by intersecting nearby camera rays.

    Subtract the translating pelvis and rotate rays and camera centres back
    by the independently estimated spin phase. In this frame approximate
    the motion of a joint by a local position and velocity. Each sightline
    supplies two constraints perpendicular to the ray. The ridge pulls
    unobservable depth towards the starting joint in a slow spin.
    """
    from .skeleton import center, norm, turn, unit
    hip = center(x, 11)
    local = turn(x-hip[:, None], -angle)
    camera = turn(eye-hip, -angle)
    sight = turn(unit(rays), -angle)
    result = np.empty((len(frames), 2, 3))
    sigma = .064*rate
    radius = round(2.8*sigma)
    reg = np.diag([.010]*3+[.075]*3)
    for index, i in enumerate(frames):
        window = np.arange(max(0, i-radius), min(i+radius+1, len(x)))
        near = window[valid[window] & (shots[window] == shots[i]) & (spin[window] == spin[i])]
        for joint, k in enumerate((leg, leg+2)):
            strong = (weight[near, k] > .31) & np.isfinite(sight[near, k]).all(1)
            ids = near[strong]
            prior = local[i, 13+k]
            if len(ids) < 3:
                result[index, joint] = prior
                continue
            directions = sight[ids, k]
            projection = np.eye(3)-directions[:, :, None]*directions[:, None, :]
            time = (ids-i)/sigma
            w = np.exp(-.5*time**2)*np.minimum(weight[ids, k], .9)**2
            design = np.concatenate([projection, projection*time[:, None, None]], 2).reshape(-1, 6)
            target = np.einsum('ijk,ik->ij', projection, camera[ids]).ravel()
            centre = np.r_[prior, np.zeros(3)]
            for _ in range(3):
                wt = design.T*np.repeat(w, 3)
                estimate = np.linalg.solve(wt@design+reg, wt@target+reg@centre)
                residual = norm((design@estimate-target).reshape(-1, 3))
                w /= np.maximum(residual/.052, 1.)
            result[index, joint] = estimate[:3]
    return turn(result, angle[frames])+hip[frames, None]


def spin_leg_restart(raw, angle, held, sections, predict):
    """Seed a free leg from sightlines while retaining a reviewed grip."""
    from .skeleton import turn
    local = turn(raw, -angle)
    changed = []
    for leg, a, b in sections:
        ids = np.arange(a+1, b)
        # The fit parameters are relative to a whole-body mass centre.
        # Apply position differences. Absolute positions would move the root.
        offset = turn(predict(ids, leg), -angle[ids])
        local[ids[:, None], [11+leg, 13+leg]] += offset
        if not held[a:b+1, leg].any():
            t = ((ids-a)/(b-a))[:, None, None]
            axes = [17+leg, 19+leg]
            local[ids[:, None], axes] = local[a, axes]*(1.-t)+local[b, axes]*t
        changed.extend(ids)
    proposed = raw.copy()
    if changed:
        proposed[changed] = turn(local[changed], angle[changed])
    return proposed, changed


def pelvis_restart(raw, angle, valid, shots, spin, rate):
    """Restore a collapsed pelvis axis between two well-resolved postures.

    A near-vertical hip line is normal during some spirals. Test its angle
    to the torso and the left/right shoulder order, never its world tilt.
    Interpolate in the independently estimated rotation frame. Keep ankles
    anchored during a step. During a spin the hands and free boot have to
    move together, so initialize the entire local pose.
    """
    from .skeleton import unit, turn, dot as inner
    hip = unit(raw[:, 9]-raw[:, 10])
    trunk = unit(raw[:, 3:5].mean(1)-raw[:, 9:11].mean(1))
    shoulders = unit(raw[:, 3]-raw[:, 4])
    skew, align = abs(inner(hip, trunk)), inner(hip, shoulders)
    bad = np.flatnonzero(((skew > .74) | (align < -.28)) & valid)
    reliable = (skew < .55) & (align > .27)
    margin = max(3, round(.17*rate))
    local = turn(raw, -angle)
    changed = []
    for cluster in np.split(bad, np.flatnonzero(np.diff(bad) > 3*margin)+1):
        if not len(cluster):
            continue
        i, j = int(cluster[0]), int(cluster[-1])
        a, b = i-margin, j+margin
        while a > 0 and not reliable[a] and a > i-3*margin:
            a -= 1
        while b < len(raw) and not reliable[b] and b < j+3*margin:
            b += 1
        if (a < 0 or b >= len(raw) or not reliable[a] or not reliable[b]
                or not valid[a:b+1].all() or (shots[a:b+1] != shots[i]).any()):
            continue
        t = np.arange(1, b-a)[:, None, None]/(b-a)
        rotating = spin[i] and np.all(spin[a:b+1] == spin[i])
        fields = list(range(21)) if rotating else [9,10,11,12,17,18,19,20]
        local[a+1:b, fields] = (1.-t)*local[a, fields]+t*local[b, fields]
        changed.extend(range(a+1, b))
    result = raw.copy()
    if changed:
        result[changed] = turn(local[changed], angle[changed])
    return result, changed


def crossing_order(x, cameras, load, valid, shots, rows):
    """Suggest depth order for a persistent projected shin crossing.

    A nearest separating plane can alternate sides of a fast leg swing.
    When the hip line has measurable depth, try the order of the hips in
    the reference camera. Only for a free boot passing a loaded leg, and
    include the adjacent chords on the same side of the cut. Do not use
    this prior for ordinary crossed steps or across a view change.
    """
    from .skeleton import center, dot as inner, unit
    axis = unit(cameras-center(x, 11))
    orientation = inner(axis, unit(x[:, 11]-x[:, 12]))
    candidates = {}
    for k, i, j, *_ in rows:
        if (i, j) != (10, 11):
            continue
        start, stop = max(0, k-1), min(len(x)-1, k+2)
        window = slice(start, stop+1)
        q = load[k:k+2].mean(0)
        if (q.min() > .35 or q.max() < .70 or not valid[window].all()
                or (shots[window] != shots[k]).any()
                or not np.all(orientation[window]*np.sign(orientation[k]) > .18)):
            continue
        for t in range(start, stop):
            candidates[t] = (t, 10, 11, .050, axis[t]*np.sign(orientation[t]))
    return [candidates[t] for t in sorted(candidates)]


def double_holds(gripped, observed, spin, load, angle, rate):
    """Sustained grasp of both skates during a turn on one foot."""
    candidates = np.flatnonzero(gripped.all(1) & observed & (spin > 0))
    for ids in np.split(candidates, np.flatnonzero(np.diff(candidates) != 1)+1):
        if len(ids) < max(4, .45*rate):
            continue
        if abs(np.unwrap(angle[ids])[-1]-angle[ids[0]]) < 2.*np.pi:
            continue
        support = load[ids].mean(0)
        if support.max() > .6 and support.min() < .4:
            yield ids, int(np.argmin(support))


def folded_seed(raw, angle, area, ids):
    """Robust co-rotating pose from repeated views of the same folded legs."""
    from .skeleton import turn
    # The tracked spin has a little phase noise. Refine its orientation
    # against the head, shoulders, hips and knees (never against the
    # ambiguous ankles). Keep the absolute phase and every hand unchanged.
    u = ids-area[0]
    local = turn(raw[area], -angle[area])
    reference = np.median(local[u], axis=0)
    points = [0, 3, 4, 9, 10, 11, 12]
    z = local[:, points, 0]+1j*local[:, points, 1]
    for _ in range(4):
        basis = reference[points, 0]+1j*reference[points, 1]
        phase = np.angle(np.sum(z*np.conj(basis), axis=1))
        reference = np.median(turn(local[u], -phase[u]), axis=0)
    falloff = np.interp(area, [area[0], ids[0], ids[-1], area[-1]], [0., 1., 1., 0.])
    weight = (falloff**2*(3.-2.*falloff))[:, None, None]
    leg = [9, 10, 11, 12, 13, 14, 17, 18, 19, 20]
    proposed = raw[area].copy()
    target = turn(np.broadcast_to(reference[leg], proposed[:, leg].shape), angle[area]+phase)
    proposed[:, leg] += weight*(target-proposed[:, leg])
    return proposed


def settled_anchors(frames, valid, shots, intervals, slide, rows, errors, weight, rate, scale):
    """Find a reliable pose just before an interlock on the way into a kneel.

    The annotation describes constant lower-body shape, not a fixed position
    on the ice. Carry it into a tight crop only when both skates have already
    entered the reviewed slide, and a well seen ankle has been displaced.
    """
    pad = max(2, round(.20*rate))
    for first, last in intervals:
        hold = np.flatnonzero((frames >= first) & (frames <= last))
        measured = hold[valid[hold]]
        if not len(measured) or measured[0] != hold[0]:
            continue
        start = hold[0]
        crossing = [k for k, i, j, *_ in rows
                    if min(i, j) >= 8 and start-pad <= k <= start+pad]
        if not crossing:
            continue
        failed = (errors[measured, 2:] > .11*scale) & (weight[measured, 2:] > .55)
        if failed.sum(0).max() < max(3, .10*rate):
            continue
        candidates = np.arange(max(0, start-2*pad), min(start, min(crossing)))
        good = (valid[candidates] & (shots[candidates] == shots[start])
                & slide[candidates].all(1) & (weight[candidates].min(1) > .51)
                & (errors[candidates].max(1) < .048*scale))
        candidates = candidates[good]
        if len(candidates) < 3:
            continue
        # Stay back from the crossing and use the last frame of a stable
        # observation run. No landmark is read from an uncalibrated camera.
        cutoff = min(crossing)-max(2, round(.16*rate))
        candidates = candidates[2:][candidates[2:]-candidates[:-2] == 2]
        prior = candidates[candidates <= cutoff]
        if len(prior) and valid[prior[-1]:start+1].all():
            yield prior[-1], hold, measured


def settled_seed(raw, k, hold, rate):
    """Transport the supported leg shape about the translating pelvis."""
    start = max(0, k-round(.06*rate))
    area = np.arange(start, hold[-1]+1)
    fields = [*range(9, 15), 17, 18, 19, 20]
    seed = raw[area].copy()
    target = np.broadcast_to(raw[k, fields], seed[:, fields].shape).copy()
    hips = raw[:, 9:11].mean(1)
    target[:, :6] += (hips[area]-hips[k])[:, None]
    w = np.interp(area, [start, k, k+.10*rate], [0., .2, 1.])
    seed[:, fields] += w[:, None, None]*(target-seed[:, fields])
    return area, seed


def landing_windows(x, prior, valid, shots, flight, load, rows, rate, scale):
    """Find a free foot trapped behind the support calf after a jump.

    Require a swept knee/shin collision, one loaded skate, a recent landing,
    and a sustained *opposite* depth order in the independent local pose.
    The anterior axis is attached to the pelvis, not to the TV camera.
    """
    from .skeleton import UP, dot, unit
    forward = unit(np.cross(x[:, 11]-x[:, 12], UP))
    pad = round(.32*rate)
    end_air = np.flatnonzero((flight[:-1] > 0) & (flight[1:] == 0))+1
    used = np.zeros(len(x), bool)
    for k in sorted({k for k,i,j,*_ in rows if 8 <= min(i,j) and max(i,j) <= 11}):
        if used[k] or k < pad or k+pad >= len(x)-1:
            continue
        near = end_air[(end_air <= k) & (end_air > k-.30*rate)]
        if not len(near):
            continue
        landing = near[-1]
        v = slice(landing, k+1)
        q = load[v].mean(0)
        if q.min() > .3 or q.max() < .7:
            continue
        side = int(np.argmin(q))
        area = np.arange(k-pad, k+pad+1)
        if not valid[area].all() or (shots[area] != shots[k]).any():
            continue
        def relative(y):
            return dot(y[v, 15+side]-y[v, 16-side], forward[v])
        raw, fitted = relative(prior), relative(x)
        reversed_depth = np.count_nonzero((raw > .08*scale) & (fitted < -.025*scale))
        # A forward reach can collapse just as the ankles exchange lateral
        # order. Look for a sustained shortfall and simultaneous crossings
        # in both axes. Leave large instantaneous jumps to swapped_limbs,
        # which restarts the whole wrap rather than just the free leg.
        direction = forward[k:k+2]
        swing = x[k:k+2, 15+side]-x[k:k+2, 16-side]
        lateral = dot(swing, np.cross(UP, direction))
        anterior = dot(swing, direction)
        prior_swing = prior[k:k+2, 15+side]-prior[k:k+2, 16-side]
        short = (raw > .20*scale) & (raw-fitted > .15*scale)
        missing = (np.count_nonzero(short) >= max(3, .08*rate)
                   and np.prod(lateral) < 0. and np.prod(anterior) < 0.
                   and np.hypot(np.ptp(lateral), np.ptp(anterior)) < .36*scale
                   and np.mean(dot(prior_swing, direction)) > .08*scale)
        if (np.count_nonzero(raw > .10*scale) < max(4, .10*rate)
                or (reversed_depth < max(2, .06*rate) and not missing)):
            continue
        used[area] = True
        yield area, k, side, forward


def landing_seed(raw, x, initial, f, u, area, k, side, forward, rate, scale):
    """Reopen the reach using a second 3-D branch, with the loaded ankle fixed."""
    from .skeleton import center, dot
    proposed = raw[area].copy()
    phase = np.abs((area-k)/(k-area[0]))
    w = np.interp(phase, [0., .56, 1.], [1., 1., 0.])
    w = (w*w*(3.-2.*w))[:, None]
    shift = center(x[area], 11)-center(initial[area], 11)
    crossing = (area >= k-round(.28*rate)) & (area < k+round(.066*rate))
    for joint in (13+side, 15+side):
        a = joint-2
        proposed[:, a] += w*(initial[area, joint]+shift-x[area, joint])
        delta = dot(proposed[:, a]-proposed[:, a+1-2*side], forward[area])
        proposed[crossing, a] += (np.maximum(.10*scale-delta[crossing], 0.)[:, None]
                                  *forward[area[crossing]])
    for axis, vector, length in ((17, f, .136), (19, u, .116)):
        v = proposed[:, axis+side]
        v += w*(vector[area, side]*length*scale-v)
    return proposed


def bracketed_crossings(x, initial, valid, shots, flight, spin, load, rows, rate, scale):
    """Detect a transient ankle depth swap between two agreeing flanks.

    Perspective can superimpose both boots during a crossover. In that case
    the local pose at the crossing itself has very little depth information.
    Use both flanks of the same shot, away from the overlap. The skater must
    be on two feet or releasing a wrap whose order agrees with both flanks.
    """
    from .skeleton import norm, turn
    pad, inner = round(.29*rate), round(.16*rate)
    if pad <= inner or pad < 2:
        return
    def difference(y):
        left = y[:, 11]-y[:, 12]
        return turn(y[:, 15]-y[:, 16], -np.arctan2(-left[:, 0], left[:, 1]))
    fitted, prior = difference(x), difference(initial)
    candidates = []
    for k in sorted({t for t, i, j, *_ in rows if min(i, j) >= 8}):
        if k < pad or k+pad >= len(x)-1 or np.any(flight[k:k+2]):
            continue
        section = slice(k-pad, k+pad+1)
        if (not valid[section].all() or np.any(shots[section] != shots[k])
                or spin[section].any()):
            continue
        step = norm(fitted[k+1]-fitted[k])
        baseline = norm(prior[k+1]-prior[k])
        if step <= max(.2, 7./rate)*scale or step <= 1.5*baseline+.09*scale:
            continue
        earlier, later = fitted[k-pad:k-inner, 0], fitted[k+1+inner:k+pad+1, 0]
        a, b = np.median(earlier), np.median(later)
        if (a*b <= 0. or min(abs(a), abs(b)) < .055*scale
                or min(np.mean(a*earlier > 0.), np.mean(b*later > 0.)) < .7):
            continue
        q = load[k:k+2].mean(0)
        if q.min() < .75:
            air = flight[k-pad:k] > 0
            if (q.max() < .65 or air.sum() < max(2, round(.06*rate))
                    or np.sign(a)*np.median(prior[k-pad:k, 0][air]) < .035*scale):
                continue
        candidates.append((k, int(a < 0)))
    # Two edge crossings of one false reversal share one local estimate.
    while candidates:
        k, side = candidates.pop(0)
        run = [k]
        while candidates and candidates[0][0]-k <= inner and candidates[0][1] == side:
            run.append(candidates.pop(0)[0])
        k = int(np.median(run))
        yield np.arange(k-pad, k+pad+1), k, 'stride crossing', side


def _limb_gaps(y, pivot):
    from .skeleton import turn
    lateral = y[:, pivot]-y[:, pivot+1]
    angle = np.arctan2(-lateral[:, 0], lateral[:, 1])
    return turn(y[:, pivot+2:pivot+5:2]-y[:, pivot+3:pivot+6:2], -angle)


def transfer_crossings(x, initial, valid, shots, flight, spin, load, rows, rate, scale, missing):
    """Reopen a crossed step while transferring weight from foot to foot.

    Both loaded blades must remain observed across the swept collision.
    The fit swaps both depths in a single exposure, yet the independent
    pose indicates consistent knee and ankle order. Permit one dropped
    exposure on a flank, counting no evidence from that missing instant.
    """
    from .skeleton import norm
    pad, half = max(3, round(.29*rate)), max(1, round(.13*rate))
    for k in sorted({t for t, i, j, *_ in rows if min(i, j) >= 8 and max(i, j) <= 11}):
        if k < pad or k+pad >= len(x) or not valid[k:k+2].all() or load[k:k+2].min() < .70:
            continue
        area = np.arange(k-pad, k+pad+1)
        seen = area[valid[area]]
        if len(seen) != len(area):
            if (missing is None or len(seen)+1 != len(area) or not valid[area[[0, -1]]].all()
                    or not missing[area[~valid[area]]].all()):
                continue
        if (shots[seen] != shots[k]).any() or spin[seen].any() or flight[seen].any():
            continue
        before, after = load[seen[seen <= k-half]], load[seen[seen >= k+half]]
        if min(len(before), len(after)) < 2:
            continue
        a, b = np.median(before, axis=0), np.median(after, axis=0)
        if (max(a.min(), b.min()) > .30 or min(a.max(), b.max()) < .70
                or a.argmax() == b.argmax()):
            continue
        inner = seen[abs(seen-k) <= half]
        if load[inner].mean(0).min() < .70:
            continue

        current = _limb_gaps(x[k:k+2], 11)
        start = _limb_gaps(initial[inner], 11)
        i = np.searchsorted(inner, k)
        prior = norm(start[i+1]-start[i])
        jump = norm(current[1]-current[0])
        gap = np.median(start[:, 1, 0])
        if (jump[0] > max(.16*scale, 5.*scale/rate, 2.*prior[0]+.06*scale)
                and jump[1] > max(.19*scale, 6.*scale/rate, 1.5*prior[1]+.08*scale)
                and np.all(current[0, :, 0]*current[1, :, 0] < 0.)
                and abs(gap) > .08*scale
                and np.median(start[:, 0, 0])*np.sign(gap) > .025*scale
                and np.min(np.mean(start[:, :, 0]*np.sign(gap) > 0., axis=0)) > .75):
            yield area, k, 'stride crossing', int(gap < 0)


def swapped_limbs(x, initial, valid, shots, flight, spin, load, rows, rate, scale, *, missing=None):
    """Find a depth swap faster than both anatomy and the initial local pose.

    Use a rotating shoulder or pelvis frame. Reconsider only continuously
    observed crossings, keeping the independently ordered wrists, loaded
    foot or aerial wrap as evidence for which side should pass in front.
    """
    from .skeleton import norm
    pad = max(3, round(.29*rate))
    half = max(1, round(.13*rate))
    occupied = np.zeros(len(x), bool)
    for stride in transfer_crossings(x, initial, valid, shots, flight, spin, load, rows, rate,
                                      scale, missing):
        if not occupied[stride[1]]:
            occupied[stride[0]] = True
            yield stride
    for stride in bracketed_crossings(x, initial, valid, shots, flight, spin, load, rows, rate, scale):
        if not occupied[stride[1]]:
            occupied[stride[0]] = True
            yield stride
    for k, i, j, *_ in sorted(rows, key=lambda row: row[:3]):
        arm = min(i, j) >= 2 and max(i, j) <= 5
        if not arm and min(i, j) < 8:
            continue
        if occupied[k] or k < pad or k+pad >= len(x)-1:
            continue
        area = np.arange(k-pad, k+pad+1)
        if not valid[area].all() or (shots[area] != shots[k]).any():
            continue
        pivot = 5 if arm else 11
        start = _limb_gaps(initial[area], pivot)
        current = _limb_gaps(x[area], pivot)
        # Relative motion over one swept interval. A rapid whole-body
        # turn alone does not qualify. A calf can cross a boot on landing
        # even when neither knee has made a large excursion.
        jump = norm(current[pad+1]-current[pad])
        prior = norm(start[pad+1]-start[pad])
        proximal = (arm or max(i, j) <= 11) and jump[0] > max(.16, 5./rate)*scale
        proximal = proximal and jump[0] > 2.*prior[0]+.06*scale
        distal = not arm and jump[1] > .36*scale and jump[1] > 1.65*prior[1]+.09*scale
        if not (proximal or distal):
            continue
        inner = slice(pad-half, pad+half+1)
        if arm:
            gap = float(np.median(current[pad-1:pad+3, 1, 2]))
            if abs(gap) < .06*scale:
                continue
            kind, side = 'arm crossing', int(gap < 0)
        elif (flight[k:k+2] > 0).all():
            # Determine wrap sign from the local pose during this flight.
            anterior = start[(flight[area] > 0), :, 0]
            gap = float(np.median(anterior))
            if abs(gap) < .035*scale:
                continue
            kind, side = 'flight crossing', int(gap < 0)
        else:
            q = load[area[inner]].mean(0)
            if np.any(spin[area[inner]]) or np.any(flight[k:k+2]):
                continue
            # On release from a jump or a rapid transfer of weight, the
            # reference supplies the sign of the ankle order, independent
            # of the fitted knee. Require an observable fore-aft gap.
            gap = float(np.median(start[inner, 1, 0]))
            recent = (flight[area[:pad]] > 0).any()
            if distal and recent and abs(gap) > .10*scale:
                kind, side = 'landing crossing', int(gap < 0)
            elif (proximal and distal and not recent and q.min() <= .25 and q.max() >= .75
                  and not np.any(flight[area[inner]]) and abs(gap) > .10*scale
                  and abs(gap) > abs(np.median(start[inner, 1, 1]))
                  and np.median(start[inner, 0, 0])*np.sign(gap) > .05*scale
                  and np.median(start[inner, 0, 1]) < .075*scale
                  and np.all(current[pad, :, 0]*current[pad+1, :, 0] < 0.)):
                # Both the knee and ankle exchange fore-aft order in one
                # exposure during a crossover. When the lateral gap is
                # small, opening the knees sideways can tip the hip line
                # vertical. Try the order seen by the local pose instead.
                kind, side = 'stride crossing', int(gap < 0)
            elif (distal and not recent and not proximal and abs(gap) > .065*scale
                  and abs(gap) > abs(np.median(start[inner, 1, 1]))):
                kind, side = 'stride crossing', int(gap < 0)
            elif (proximal and np.median(start[inner, 0, 1]) >= .075*scale
                  and q.min() <= .25 and q.max() >= .75 and not np.any(flight[area[inner]])):
                kind, side = 'support crossing', int(np.argmin(q))
            else:
                continue
        occupied[area] = True
        yield area, k, kind, side


def crossing_seed(raw, reference, area, k, kind, side, rate, scale, *, signed=False):
    """Reopen the crossing with a smooth taper to unchanged boundary poses."""
    from .skeleton import dot, unit, UP
    saved, prior = raw[area], reference[area]
    seed = saved.copy()
    phase = np.abs((area-k)/(k-area[0]))
    w = np.interp(phase, [0., .5, 1.], [1., 1., 0.])
    w = (w*w*(3.-2.*w))[:, None, None]
    arm = kind == 'arm crossing'
    origin, end = (3, 7) if arm else (9, 15)
    shift = (saved[:, origin:origin+2]-prior[:, origin:origin+2]).mean(1)
    seed[:, origin:end] = prior[:, origin:end]+shift[:, None]
    order = []
    if arm:
        # Separate the elbows towards their own wrists. Never swap hands.
        seed[:, 5+side, 2] += .09*scale
        seed[:, 6-side, 2] -= .09*scale
    else:
        lateral = unit(prior[:, 9]-prior[:, 10])
        if kind in ('flight crossing', 'landing crossing', 'stride crossing'):
            releasing = kind == 'landing crossing'
            signed = signed or releasing
            width = (.16 if signed else .112)*scale
            seed[:, 17:21] = prior[:, 17:21]
            front = (1-2*side)*unit(np.cross(lateral, UP))
            for j in (11, 13):
                gap = dot(seed[:, j]-seed[:, j+1], front)
                correction = .5*front*np.maximum(width-gap, 0.)[:, None]
                if releasing:
                    correction[area > k+1] = 0.
                seed[:, j] += correction
                seed[:, j+1] -= correction
            if signed:
                # At very high rotation rates the mid-exposure calf gap
                # is shorter than either endpoint. Use the bisector of
                # the two rotating forward axes for each swept interval.
                half = max(1, round(.15*rate))
                for t in range(k-half, k+(1 if releasing else half)):
                    j = t-area[0]
                    order.append((t, 10, 11, .056, unit(front[j]+front[j+1])))
        else:
            # Keep the loaded ankle and both of its boot axes. Only the
            # unweighted leg needs to pass on the other side of the shin.
            seed[:, 14-side] = saved[:, 14-side]
            seed[:, 17+side::2] = prior[:, 17+side::2]
            for j in (11, 13):
                gap = dot(seed[:, j]-seed[:, j+1], lateral)
                seed[:, j+side] += (1-2*side)*lateral*np.maximum(.10*scale-gap, 0.)[:, None]
            half = max(1, round(.13*rate))
            for t in range(k-half, k+half+1):
                j = t-area[0]
                order.append((t, 10, 11, .047, unit(lateral[j]+lateral[j+1])))
    return saved+w*(seed-saved), order
