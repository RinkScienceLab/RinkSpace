"""Local constrained re-fit when the final swept shapes still overlap.

The differentiable global model uses soft capsule penalties. In particular a
crossing can put a shin in the space between a boot and its rail. Those two
surfaces belong to a single skate. Reconcile the offending intervals against
the original camera and motion losses, using separating planes for the whole
swept object. No detector, image crop or model inference is repeated.
"""
import sys
import numpy as np
import torch
from .balance import Clearance, relative_endpoints, segment_gap
from .depth import (crossing_order, crossing_seed, double_holds, folded_seed, landing_seed,
                    landing_windows, leg_restart, pelvis_restart, settled_anchors, settled_seed,
                    spin_depth, spin_leg_restart, spin_sections, swapped_limbs)
from .fit import Problem
from .rig import dot, length, normalize
from .skeleton import LENGTHS
from .separation import _capsules, _constraints, _pairs


def _group(segment):
    return segment-2 if segment >= 14 else segment


def _key(i, j, chain=False):
    # If another shin is trapped between ankle and instep, the shin and
    # its skate must leave the crossing on the same side of one plane.
    if chain and min(i, j) >= 10:
        return (10, 11, 1. if i % 2 == 0 else -1.)
    left, right = _group(i), _group(j)
    return (left, right, 1.) if left < right else (right, left, -1.)


def _hull(a, b, k, group, pairs, load, chain=False):
    """Find a signed common plane for both ends of both finite segments.

    The worst margin of a direction over a swept line segment occurs at a
    vertex. Maximize it on the sphere with a small penalty for lifting two
    loaded skates at once.
    """
    m = np.arange(4096)
    z = (m+.5)/len(m)*2.-1.
    theta = np.pi*(3.-np.sqrt(5.))*m
    r = np.sqrt(1.-z*z)
    axes = np.stack([r*np.cos(theta), r*np.sin(theta), z], 1)
    scores = np.full(len(axes), np.inf)
    surfaces = []
    for x, y, radius in zip(*pairs):
        left, right, sign = _key(x, y, chain)
        if (left, right) != group:
            continue
        p = np.stack([a[k:k+2, x], b[k:k+2, x]], 1)
        q = np.stack([a[k:k+2, y], b[k:k+2, y]], 1)
        cloud = sign*(p[:, :, None]-q[:, None]).reshape(-1, 3)
        scores = np.minimum(scores, (cloud @ axes.T).min(0)-radius)
        surfaces.append((x,y,radius,sign))
    if group[0] >= 10:
        scores -= .070*load[k:k+2].mean(0).min()*abs(z)
    axis = axes[scores.argmax()]
    return [(k, i, j, radius, sign*axis) for i, j, radius, sign in surfaces]


def planes(x, f, up, scale, good, load, signed=False, *, chain=False):
    pairs = _pairs(scale)
    a, b = _capsules(x, f, up, scale)
    intervals = np.flatnonzero(good[1:] & good[:-1])
    rows = list(_constraints(a, b, pairs, intervals))
    result = {}
    for k, i, j, t, u, v, normal, distance in rows:
        group = _key(i, j, chain)[:2]
        if not signed:
            r = pairs[2][(pairs[0]==i) & (pairs[1]==j)].item()
            result[k, i, j] = [(k, i, j, r, np.zeros(3))]
        elif (k, group) not in result:
            result[k, group] = _hull(a, b, k, group, pairs, load, chain)
    return [item for values in result.values() for item in values]


def directional_windows(image, projected, reliable, eligible, shots, rate):
    """Find pivot timing disagreements bracketed by two clear directions.

    Require distinct, persistent toe evidence on *both* sides of a single
    sign change. An isolated reversed detection during a backward glide is
    insufficient. Work within a single shot and outside flights and spins.
    """
    half = max(3, round(.16*rate))
    for side in range(2):
        actual, model = image[:, side], projected[:, side]
        ok = reliable[:, side]
        wrong = ok & (actual*model < 0.) & (abs(model) > .052) & eligible[:,side]
        bad = np.flatnonzero(wrong)
        for jj in np.split(bad, np.flatnonzero(np.diff(bad) > max(1, round(.05*rate)))+1):
            if len(jj) < max(3, round(.078*rate)):
                continue
            a, b = int(jj[0]), int(jj[-1])+1
            if a < 2*half or b+2*half >= len(ok) or b-a > .45*rate:
                continue
            span = np.arange(a-2*half, b+2*half)
            if np.any(shots[span] != shots[a]) or not eligible[a:b,side].all():
                continue
            before, after = span[:half], span[-half:]
            direction = np.sign(np.median(actual[before]))
            def stable(ii, sign):
                return (ok[ii] & (actual[ii]*sign > .076) & (model[ii]*sign > .045)).mean() >= .70
            if not (stable(before, direction) and stable(after, -direction)):
                continue
            locked = span[ok[span]]
            # Search for a single confirmed change, allowing a brief
            # foreshortened (unresolved) interval at the turn.
            agree = actual[locked]*direction > 0
            if (np.count_nonzero(np.diff(agree)) != 1
                    or len(locked) < .66*len(span)):
                continue
            l, r = locked[agree][-1], locked[~agree][0]
            if r-l > max(3, round(.15*rate)):
                continue
            cross = np.flatnonzero((model[span[:-1]]*direction >= 0)
                                    & (model[span[1:]]*direction < 0))
            if len(cross) != 1:
                continue
            earlier, later = span[cross[0]]+.5, .5*(l+r)
            if abs(earlier-later) < .07*rate:
                continue
            yield side, earlier, later, locked


def glide_switches(image, projected, reliable, eligible, shots, rate, rails, forward, screen):
    """Find the timing of a forward/backward glide switch.

    When the camera sees the steel end-on again after a turn, its image
    sign may change twice. Require sustained, oppositely directed glides
    on either side of one velocity reversal relative to the toe. Look for
    a second, independent timing estimate from the heel and toe views.
    """
    from scipy.ndimage import gaussian_filter1d
    from .skeleton import dot, norm, unit
    p = rails[..., :2].mean(2)
    v = rate*np.gradient(gaussian_filter1d(p, .025*rate, axis=0), axis=0)
    speed = norm(v)
    travel = unit(v)
    alignment = dot(unit(forward[..., :2]), travel)
    image_flow = dot(travel, screen[:, None, :2])
    flank = max(3, round(.14*rate))
    for side in range(2):
        cos = alignment[:, side]
        ok = reliable[:, side] & eligible[:, side] & (speed[:, side] > 1.)
        # Near a head-on view the image alone cannot tell forward and
        # backward motion apart. Do not rely on perspective in that case.
        dx, model, flow = image[:, side], projected[:, side], image_flow[:, side]
        seen = ok & (abs(flow) > .28)
        agree = dx*flow
        bad = np.flatnonzero(seen & (model*dx < 0) & (abs(model) > .052)
                             & (cos*agree < 0) & (abs(cos) > .79))
        for indices in np.split(bad, np.flatnonzero(np.diff(bad) > max(1, round(.04*rate)))+1):
            if len(indices) < max(4, round(.12*rate)):
                continue
            a, b = int(indices[0]), int(indices[-1])
            if (a < 3*flank or b+3*flank >= len(ok) or b-a > .45*rate
                    or len(indices) < .76*(b-a+1)):
                continue
            span = np.arange(a-2*flank, b+2*flank+1)
            if not eligible[span, side].all() or np.any(shots[span] != shots[a]):
                continue
            reversal = span[np.flatnonzero(cos[span[1:]]*cos[span[:-1]] <= 0)]
            if len(reversal) != 1:
                continue
            j = int(reversal[0])
            if (j < 2*flank or j+2*flank >= len(ok)
                    or min(abs(j-a), abs(j-b)) > .16*rate):
                continue
            pre, post = np.arange(j-2*flank, j-flank+1), np.arange(j+flank, j+2*flank+1)
            sense = np.sign(cos[j+1])
            if (np.mean(cos[pre]*sense < -.78) < .75 or np.mean(cos[post]*sense > .78) < .75
                    or (speed[np.r_[pre, post], side] < 1.).any()):
                continue
            # Require a second reliable run immediately on the other side
            # of the exposure. A detector flipping on a single backward
            # glide can never supply the velocity reversal above.
            late = j >= b
            if not late and j >= a:
                continue
            near = np.arange(a-2*flank, a) if late else np.arange(b+1, b+1+2*flank)
            ref = near[seen[near] & (dx[near]*model[near] > 0.)
                       & (agree[near]*sense*(-1. if late else 1.) > 0.)]
            if len(ref) < flank or np.sign(np.median(dx[ref])) == np.sign(np.median(dx[indices])):
                continue
            l, r = (ref[-1], a) if late else (b, ref[0])
            if r-l > max(3, round(.14*rate)):
                continue
            exposure = .5*(l+r)
            if not .08*rate < abs(j+.5-exposure) <= .42*rate:
                continue
            locked = np.sort(np.r_[ref, indices])
            yield side, j+.5, exposure, locked, travel[:, side], sense


def seed_switch(old, sel, side, model_time, exposure, travel, sense, rate):
    """Re-time the knee poles and hip line without moving either ankle.

    Use the short arc between the two signed tangents through the pivot.
    This only initializes the turn. The final boot is free to lean and
    rotate with all image, anatomical and contact losses enabled.
    """
    from .skeleton import turn
    first, last = sel[0], sel[-1]
    # A support may slow to a pivot between the two glides.
    start, end = round(exposure-.088*rate), round(exposure+.088*rate)
    def yaw(v):
        return np.arctan2(v[..., 1], v[..., 0])
    def short(a):
        return np.angle(np.exp(1j*a))
    before, after = yaw(-sense*travel), yaw(sense*travel)
    original = yaw(old[sel, 17+side])
    target = np.where(sel < end, before[sel], after[sel])
    ramp = np.interp(sel, [first, min(start, model_time-.10*rate),
                           max(end, model_time+.10*rate), last], [0., 1., 1., 0.])
    target = original+ramp*short(target-original)
    angle = short(after[end]-before[start])
    target[start-first:end+1-first] = before[start]+np.linspace(0., 1., end-start+1)*angle
    axes = [17+side, 19+side]
    index = sel[:, None], axes
    old[index] = turn(old[index], short(target-original))
    t = np.interp(sel, [first, exposure, last], [first, model_time, last])
    i = t.astype(int)
    j = np.minimum(i+1, last)
    legs = old[i, 9:13]+(t-i)[:, None, None]*(old[j, 9:13]-old[i, 9:13])
    legs[:, :2] += old[sel, 9:11].mean(1, keepdims=True)-legs[:, :2].mean(1, keepdims=True)
    old[sel, 9:13] = legs


def blade_cues(p):
    """Compare both assignments to the same physical boot, in local metres."""
    from .skeleton import norm
    with np.load('work/observations.npz', allow_pickle=False) as source:
        raw, q = source['blade'], source['bladeq']
    refined = p.np(p.view.E['blade'])
    gain = p.np(p.view.E['bladeq'])
    fitted = p.np(p.view.rails)
    k = p.np(p.view.px_m)[:, None]
    dx = (raw[:, :, 1, 0]-raw[:, :, 0, 0])/k
    model = (fitted[:, :, 1, 0]-fitted[:, :, 0, 0])/k
    consistent = norm(raw-refined).mean(2) < .045*k
    centre = norm(raw.mean(2)-fitted.mean(2)) < .11*k
    valid = p.C.valid & ~p.C.dissolve & (p.M.flight == 0) & (p.M.spin == 0)
    reliable = consistent & centre & (q > .52) & (gain > .13) & (abs(dx) > .072) & valid[:, None]
    eligible = valid[:, None] & (p.np(p.q) > .58)
    return dx, model, reliable, eligible


@torch.no_grad()
def pivot_seed(p):
    """Retain continuous heel-to-pick runs suppressed by the first association.

    Use the image sequence before any pose-conditioned discount, confirmed
    by the second assignment to the same physical boot. Re-time the lower
    body only as a starting pose. The continuous objective retains all
    anatomical, contact, trajectory and short-window constraints.
    """
    dx, model, reliable, eligible = blade_cues(p)
    rows, affected = [], []
    for side, model_time, exposure, indices in directional_windows(dx, model, reliable, eligible,
                                                                  p.C.shot, p.rate):
        first = int(min(model_time, exposure)-.22*p.rate)
        last = int(max(model_time, exposure)+.22*p.rate)
        sel = np.arange(first, last+1)
        if (first < 0 or last >= len(p.ids) or np.any(np.diff(p.clock.take[sel]) != 1)
                or np.any(p.C.shot[sel] != p.C.shot[first])):
            continue
        # Shift the pivot towards its observed exposure. Keep both ends and
        # the upper body fixed. Move hip axes about the pelvis, not the root.
        t = np.interp(sel, [first, exposure, last], [first, model_time, last])
        old = p.np(p.raw)
        start = np.floor(t).astype(int)
        nxt = np.minimum(start+1, last)
        x = old[start]+(t-start)[:,None,None]*(old[nxt]-old[start])
        x[:,9:11] += old[sel,9:11].mean(1,keepdims=True)-x[:,9:11].mean(1,keepdims=True)
        fields = [9,10,11+side,13+side,17+side,19+side]
        old[sel[:,None],fields] = x[:,fields]
        p.raw.copy_(p.tensor(old))
        rows.extend((int(i), side) for i in indices)
        affected.extend(p.clock.take[sel])
    switches = glide_switches(dx, model, reliable, eligible, p.C.shot, p.rate,
                               p.np(p.rig.rails), p.np(p.rig.F), p.C.rotation_matrices(safe=True)[:, 0])
    for side, estimated, exposure, indices, travel, sense in switches:
        first = int(min(estimated, exposure)-.27*p.rate)
        last = int(max(estimated, exposure)+.27*p.rate)
        sel = np.arange(first, last+1)
        if (first < 0 or last >= len(p.ids) or np.any(np.diff(p.clock.take[sel]) != 1)
                or np.any(p.C.shot[sel] != p.C.shot[first])
                or np.isin(p.clock.take[sel], affected).any()):
            continue
        old = p.np(p.raw).copy()
        seed_switch(old, sel, side, estimated, exposure, travel, sense, p.rate)
        p.raw.copy_(p.tensor(old))
        rows.extend((int(i), side) for i in indices)
        affected.extend(p.clock.take[sel])
        print('glide switch', 'LR'[side], estimated, exposure, flush=True)
    if rows:
        p.forward(3, True)
        i, j = np.array(sorted(set(rows))).T
        pair = p.tensor(i).long(), p.tensor(j).long()
        return (pair, p.tensor(dx[i,j])), affected
    return None, []


def grip_samples(p):
    """One knuckle-to-steel measurement per reviewed physical instant."""
    intervals = []
    if p.wrap_grip:
        for views, hand, foot, kind, _ in p.relations:
            if kind == 'skate':
                u = p.clock.take[p.np(views)]
                intervals.extend((i, hand, foot) for i in range(u.min(), u.max()+1))
    if intervals:
        return tuple(p.tensor(a).long() for a in zip(*intervals))
    return None


def reach(p, grips):
    when, hand, foot = grips
    palm = p.sequence(p.rig.x)[when, 23+hand]
    start, end = p.sequence(p.rig.rails)[when, foot].unbind(1)
    axis = end-start
    t = (dot(palm-start, axis)/dot(axis, axis).clamp_min(1.e-6)).clamp(0., 1.)
    return length(palm-start-t[:, None]*axis)/p.s


@torch.no_grad()
def seed_grips(p, grips, missed):
    """Bridge an impossible grip across a short occlusion in the spin frame.

    Do not interpolate in world coordinates through the spin axis. Both
    surrounding anchors must belong to the same reviewed grip, have fingers
    within reach, and agree on the moving ankle position. Use this only as a
    starting hypothesis for the image-constrained solve.
    """
    from .skeleton import norm, turn
    if not len(missed):
        return
    samples = tuple(map(p.np, grips))
    gaps = p.np(reach(p, grips))
    clock = p.clock
    angle = p.np(p.sequence(p.refangle+p.share(p.delta)))
    local = turn(p.np(p.sequence(p.raw)), -angle)
    spin = clock.pack(p.M.spin)
    margin = max(3, round(.21*p.rate))
    changed = np.zeros(len(angle), bool)
    for (i, hand, foot), gap in zip(zip(*samples), gaps):
        if gap <= .090 or changed[i] or not spin[i]:
            continue
        valid = (samples[1] == hand) & (samples[2] == foot)
        held = samples[0][valid]
        reliable = samples[0][valid & (gaps < .070)]
        left = reliable[(reliable <= i-.10*p.rate) & (reliable >= i-margin)]
        right = reliable[(reliable >= i+.10*p.rate) & (reliable <= i+margin)]
        if not len(left) or not len(right):
            continue
        a, b = int(left.min()), int(right.max())
        if (not np.isin(clock.grid[a:b+1], held).all() or not (spin[a:b+1] == spin[i]).all()
                or norm(local[a,13+foot]-local[b,13+foot]) > .34*p.s):
            continue
        fields = [5+hand, 7+hand, 15+hand, 11+foot, 13+foot, 17+foot, 19+foot]
        t = np.arange(1, b-a)[:,None,None]/(b-a)
        local[a+1:b, fields] = (1.-t)*local[a, fields]+t*local[b, fields]
        changed[a+1:b] = True
    if changed.any():
        print('spin-frame grip restart', int(changed.sum()), flush=True)
        proposed = turn(local, angle)
        use = p.tensor(clock.expand(changed)).bool()
        p.raw[use] = p.tensor(clock.expand(proposed))[use]
        p.forward(3, True)


def recover_spinning_leg(p, state, load, valid, grips, pivots, before):
    """Keep a spin correction only if it improves the images and clears space."""
    from .ptz import ray
    from .validation import axial_check
    c, clock = p.C, p.clock
    observed = clock.labels(c.valid & ~c.dissolve)
    weight = clock.pack(p.np(p.view.E['weight'][:, 13:17]))
    shots, spin = clock.labels(c.shot), clock.labels(p.M.spin)
    error = clock.pack(leg_errors(p))
    sections = list(spin_sections(observed, shots, spin, load, before[:, 2:],
                                  error[:, 2:], weight[:, 2:], p.rate, p.s))
    if not sections:
        return
    held = np.zeros_like(load, bool)
    if grips is not None:
        held[p.np(grips[0]), p.np(grips[2])] = True
    angle = p.np(p.sequence(p.refangle+p.share(p.delta)))
    raw = p.np(p.sequence(p.raw))
    rays = clock.pack(c.ray_directions(p.np(p.view.E['uv'][:, 13:17]), unit=False, safe=True))
    eye = clock.pack(c.optical_centers(safe=True))
    x = state()[0]
    def predict(ids, leg):
        target = spin_depth(x, angle, rays, eye, weight, observed, shots, spin, ids, leg, p.rate)
        return target-x[ids[:, None], [13+leg, 15+leg]]
    initial, ids = spin_leg_restart(raw, angle, held, sections, predict)
    saved = [a.detach().clone() for a in (p.raw, p.tr)]
    with torch.no_grad():
        use = p.tensor(clock.expand(np.isin(clock.grid, ids))).bool()
        p.raw[use] = p.tensor(clock.expand(initial))[use]
        p.forward(3, True)
    terms = []
    for iteration in range(4):
        adjust(p, terms, 82 if iteration else 133, grips, ids, pivots, track_legs=True)
        x, f, up = state()
        terms = planes(x, f, up, p.s, valid, load, signed=iteration > 0)
        if terms:
            continue
        final = clock.pack(leg_errors(p))
        selected = weight[ids, 2:] > .53
        trusted = (weight > .53) & observed[:, None]
        if (np.mean(final[ids, 2:][selected]**2) < .7*np.mean(error[ids, 2:][selected]**2)
                and np.sum(final[trusted]**2) < np.sum(error[trusted]**2)
                and axial_check(x, f, observed, p.rate, contact=load > .5)['passed']):
            print('recovered spinning leg', len(ids), 'captures', flush=True)
            return
        break
    restore(p, saved)


def recover_axes(p, grips):
    """Re-fit only the affected neighbourhood before swept-volume checks."""
    clock = p.clock
    angle = p.np(p.sequence(p.refangle+p.share(p.delta)))
    proposed, ids = pelvis_restart(p.np(p.sequence(p.raw)), angle,
        clock.labels(p.C.valid & ~p.C.dissolve), clock.labels(p.C.shot),
        clock.labels(p.M.spin), p.rate)
    if not ids:
        return
    print('pelvis restart', len(ids), 'captures', flush=True)
    dx, _, reliable, eligible = blade_cues(p)
    selected = np.isin(clock.take, ids)
    # Preserve the timing of a push into a free-leg extension. A single
    # wrong sign or an end-on view cannot impose a direction on this fit.
    rows = []
    for side in range(2):
        keep = np.flatnonzero(reliable[:, side] & eligible[:, side] & (abs(dx[:, side]) > .082))
        split = ((np.diff(keep) > 1) | (np.diff(p.C.shot[keep]) != 0)
                 | (np.diff(np.sign(dx[keep, side])) != 0))
        for run in np.split(keep, np.flatnonzero(split)+1):
            if len(run) >= max(3, round(.08*p.rate)):
                rows.extend((j, side) for j in run if selected[j])
    cues = None
    if rows:
        i,j = np.array(rows).T
        cues = ((p.tensor(i).long(), p.tensor(j).long()), p.tensor(dx[i, j]))
    with torch.no_grad():
        use = p.tensor(selected).bool()
        p.raw[use] = p.tensor(clock.expand(proposed))[use]
    adjust(p, [], 168, grips, ids, cues, recover=True)


def seated_gap(x, seat, scale):
    """Allow soft tissue compression and pelvis roll at a reviewed seat.

    The global objective already targets a 93 mm cushion. During a rapid
    rise the temporal prior can lift both hips off the support early. Keep
    a broad tolerance about that target and constrain only the lower hip.
    """
    height = x[seat, 11:13, 2].amin(1)
    return torch.relu(abs(height-.093*scale)-.032*scale)


def twist_excess(yaw):
    """Tighter outer margin for a residual twist after contact reconciliation."""
    from .axial import DEG
    return torch.relu(-54.*DEG-yaw)+torch.relu(yaw-112.*DEG)


def upright_region(rig):
    """Include near-upright transitions, regardless of which blade is loaded."""
    trunk = normalize(rig.chest-rig.pelvis)
    extended = dot(rig.calf, rig.femur).amax(1)
    return (trunk[:, 2] > np.cos(np.deg2rad(17.))) & (extended > np.cos(np.deg2rad(24.)))


def fold_distance(rig):
    """Chord from the inverted pelvic vertical to each proximal thigh."""
    hip = normalize(rig.x[:, 11]-rig.x[:, 12])
    vertical = rig.chest-rig.pelvis
    up = normalize(vertical-hip*dot(vertical, hip)[:, None])
    return length(rig.femur+up[:, None])


def folded_knee(x, f, measured):
    """Choose the anatomical half-turn for an unresolved hip swing.

    In a tightly folded spin the lean can pass through 180 degrees while
    the free skate remains in both hands. Within two degrees the shortest
    swing axis is dominated by millimetres of keypoint noise. Try the
    transverse half-turn at the same femur length before pushing on the
    hip line or rotating the boot. Leave clear swings alone.
    """
    from .axial import DEG, orthogonal, outward
    from .skeleton import center, norm, unit, dot
    hip = x[:, 11:13]
    upper = hip-x[:, 13:15]
    up = orthogonal(center(x, 5)-center(x, 11), unit(hip[:, 0]-hip[:, 1]))
    close = dot(unit(upper), up[:, None]) < -np.cos(2.*DEG)
    ids, leg = np.nonzero(measured[:, None] & close)
    if not len(ids):
        return ids, leg, np.empty((0, 3))
    trial = x[ids].copy()
    row = np.arange(len(ids))
    knee = hip[ids, leg]+up[ids]*norm(upper[ids, leg])[:, None]
    trial[row, 13+leg] = knee
    old = outward(x[ids], f[ids])[row, leg]
    new = outward(trial, f[ids])[row, leg]
    take = ((old < -60.*DEG) | (old > 115.*DEG)) & (new > -54.*DEG) & (new < 112.*DEG)
    return ids[take], leg[take], (knee-x[ids, 13+leg])[take]


@torch.no_grad()
def resolve_pole(p, state, observed, load, valid):
    from .validation import axial_check
    x, f, _ = state()
    ids, leg, shift = folded_knee(x, f, observed)
    if not len(ids):
        return False
    before = sum(p.forward(3, True).values()).item()
    saved = [a.detach().clone() for a in (p.raw, p.tr)]
    delta = np.zeros_like(x[:, 13:15])
    delta[ids, leg] = shift
    p.raw[:, 11:13] += p.tensor(p.clock.expand(delta))
    after = sum(p.forward(3, True).values()).item()
    x, f, up = state()
    if (after < before and not planes(x, f, up, p.s, valid, load)
            and axial_check(x, f, observed, p.rate, contact=load > .5)['passed']):
        print('resolved folded hip swing', len(ids), 'captures', flush=True)
        return True
    restore(p, saved)
    return False


def settle_posture(p, state, load, valid, grips, pivots):
    """Recover residual twist or trunk stretch without introducing intersections."""
    from .axial import DEG
    from .validation import axial_check
    observed = p.clock.labels(p.C.valid & ~p.C.dissolve)
    def outside():
        angle = p.clock.pack(p.np(p.rig.axial))
        twist = ((angle < -60.*DEG) | (angle > 115.*DEG)).any(1)
        r = p.rig
        long = length(r.chest-r.pelvis) > r.trunk+.014
        stretch = p.clock.pack(p.np(upright_region(r) & long))
        return np.flatnonzero(observed & (twist | stretch))
    ids = outside()
    if not len(ids):
        return
    if resolve_pole(p, state, observed, load, valid):
        ids = outside()
        if not len(ids):
            return
    # Reserve space on both sides of the instant, including for a lifted
    # blade passing close to the body between exposures.
    pad = max(2, round(.08*p.rate))
    near = sorted({t for k in ids for t in range(max(0, k-pad), min(len(valid)-1, k+pad+1))
                   if valid[t] and valid[t+1]})
    terms = [(t, i, j, radius, np.zeros(3)) for t in near
             for i, j, radius in zip(*_pairs(p.s)) if max(i, j) >= 12]
    saved = [a.detach().clone() for a in (p.raw, p.tr)]
    for iteration in range(4):
        adjust(p, terms, 55 if iteration else 97, grips, ids, pivots,
               strict_twist=True, upright=upright_region(p.rig))
        x, f, up = state()
        terms = planes(x, f, up, p.s, valid, load, signed=iteration > 0)
        if terms:
            continue
        if (not len(outside())
                and axial_check(x, f, observed, p.rate, contact=load > .5)['passed']):
            print('resolved residual twist or upright extension', len(ids), 'captures', flush=True)
            return
        break
    restore(p, saved)


@torch.no_grad()
def restore(p, saved):
    for a, prior in zip((p.raw, p.tr), saved):
        a.copy_(prior)
    p.forward(3, True)


def log_solve(region, label, opt, start):
    """Record actual optimizer work and unique exposure intervals, including rejected proposals."""
    import json
    import time
    state = opt.state[opt.param_groups[0]['params'][0]]
    boundaries = np.flatnonzero(np.diff(np.r_[False,region,False])).reshape(-1,2)
    print('solve_stats', json.dumps(dict(label=label, n=len(region), runs=boundaries.tolist(),
          steps=int(state.get('n_iter',0)), evaluations=int(state.get('func_evals',0)),
          seconds=round(time.perf_counter()-start,3))), flush=True)


def adjust(p, surfaces, iterations, grips=None, missed=(), pivots=None, *,
           track_legs=False, recover=False, strict_twist=False, upright=None, tracking=False, contact_region=None,
           stage=3, px_gain=.85, tracking_region=None, boot_sigma=.004, protect_support=False,
           trust=None):
    """Keep the surrounding pose fixed. Allow local spline motion only for contact refits."""
    clock = p.clock
    k, i, j, radius, directions = zip(*surfaces) if surfaces else ([],)*5
    ids = np.union1d(np.asarray(k, int), np.asarray(missed, int))
    frames = np.stack([k, np.add(k, 1)], 1)
    pair = tuple(p.tensor(x).long() for x in (frames, i, j))
    target = p.tensor(radius)[:, None]+(.0035 if strict_twist else .002)
    normal = p.tensor(np.asarray(directions).reshape(-1, 3))[:, None, None]
    signed = dot(normal, normal)[:, :, 0] > .5
    phase = p.tensor(np.linspace(0., 1., 25))[None, :, None]
    region = np.zeros(len(clock.grid), bool)
    m = round(.24*p.rate)
    for t in ids:
        region[max(0,t-m):t+m+2] = True
    lunge = contact_region is not None
    if lunge:
        region = contact_region
    if tracking:
        region = clock.labels(p.C.valid & ~p.C.dissolve)
        if tracking_region is not None:
            region &= tracking_region
    active = p.tensor(clock.expand(region))
    params = [p.raw, p.tr]
    if lunge:
        # Camera range and elevation are coupled. Permit the shortest
        # horizontal trajectory spline to change, but freeze every knot
        # whose support extends outside this local solve.
        shift, knots, _ = p.controls[0]
        keep = torch.ones_like(shift[:, 0])
        keep[knots[~active.bool()]] = 0.
        params.append(shift)
        reference = p.sequence(p.root_xyz()).detach()[:, :2]
        # The alternative support must not abandon a resolved skate in
        # the image just because the robust endpoint loss has saturated.
        clear = torch.where((p.plant > 1.) & (p.view.E['bladeq'] > .50))
        target_px = p.view.E['blade'][clear]
        scale_px = p.view.px_m[clear[0], None]
        limit = length(p.view.rails[clear].detach()-target_px)/scale_px
        limit = limit.clamp_min(.009)+.007
    for q in p.params:
        q.requires_grad_(any(q is v for v in params))
    origin = [q.detach().clone() for q in params]
    raw_origin, tr_origin = origin[:2]
    raw_sigma, tr_sigma = (.011*p.s, .008) if tracking else (.026, .033)
    if trust is not None:
        raw_origin, raw_sigma, tr_origin, tr_sigma = trust.bounds(raw_origin, protect_support)
    with torch.no_grad():
        p.forward(stage, True)
    if tracking:
        boots = p.rig.x[:, 15:23].detach().clone()
        # Leave room for round-off when the pose is serialized and the
        # half-turn is reconstructed in double precision. Without this
        # margin the image term can park the solution *on* the cap seam.
        distance = fold_distance(p.rig).detach()
        folded = (distance < .060) & active[:, None].bool()
        protect_fold = bool(folded.any())
        hemisphere = torch.sign(distance[folded] - np.sqrt(.0002))
    if track_legs:
        use = torch.nonzero(active.bool() & p.view.valid & ~p.tensor(p.C.dissolve).bool()).flatten()
        trusted = p.view.E['weight'][use, 13:17] > .51
    tolerances = (.002, .00050) if strict_twist else (.003, .00085)
    if tracking:
        tolerances = (.00083,)
    for sigma in tolerances:
        opt = torch.optim.LBFGS(params, lr=.85, max_iter=iterations, history_size=32,
                                line_search_fn='strong_wolfe', tolerance_change=1.e-9)
        def closure():
            opt.zero_grad(set_to_none=True)
            terms = p.forward(stage, False)
            a, b = Clearance.segments(p.rig)
            a,b = p.sequence(a),p.sequence(b)
            diff = relative_endpoints(a, b, *pair)
            margin = dot(diff, normal).amin(-1)
            def swept(ends, side):
                vertices = ends[pair[0], side[:, None]]
                return torch.lerp(vertices[:, :1], vertices[:, 1:], phase)
            dist = segment_gap(swept(a, pair[1]), swept(b, pair[1]),
                               swept(a, pair[2]), swept(b, pair[2]))
            gap = torch.where(signed, margin.amin(1, keepdim=True), dist.amin(1, keepdim=True))
            clearance_sigma = .00018 if protect_support else sigma
            exclusion = torch.relu((target-gap)/clearance_sigma).square().sum()
            if protect_support:
                # A shared vertical settlement can increase the gap on the
                # higher of two skates. Bound the relative height as well.
                lift = torch.relu(-p.minh.amin(1, keepdim=True))
                excess = torch.relu(p.minh+lift-.009)
                exclusion += (p.manual*(excess/.00022).square()).sum()
            if strict_twist:
                exclusion += (twist_excess(p.rig.axial)/(sigma*4.)).square().sum()
            if tracking and protect_fold:
                distance_to_cap = (fold_distance(p.rig)[folded]-np.sqrt(.0002))*hemisphere
                exclusion += (torch.relu(.003-distance_to_cap)/.0012).square().sum()
            if upright is not None:
                # Hold the active set fixed during line search. Tilting the
                # body or bending the knee must not deactivate this term.
                r = p.rig
                excess = length(r.chest-r.pelvis)[upright]-r.trunk-.013
                exclusion += (torch.relu(excess)/(.67*sigma)).square().sum()
            if p.seat is not None:
                exclusion += (seated_gap(p.rig.x, p.seat, p.s)/sigma).square().sum()
            if recover:
                x = p.rig.x
                lateral = normalize(x[:, 11]-x[:, 12])
                body = normalize(x[:, 5]+x[:, 6]-x[:, 11]-x[:, 12])
                shoulders = normalize(x[:, 5]-x[:, 6])
                exclusion += (torch.relu(abs(dot(lateral, body))-.55)/.012).square().sum()
                exclusion += (torch.relu(.1-dot(lateral, shoulders))/.024).square().sum()
            if track_legs:
                # A robust image penalty alone can abandon the clearly
                # visible ankle when the seed changes its depth branch.
                error = (p.view.p[use, 13:17]-p.view.E['uv'][use, 13:17])/p.view.px_m[use, None, None]
                exclusion += (error.square()*trusted[..., None]).sum()/(.010 if sigma > .002 else .008)**2
            if pivots is not None:
                pair_index, cue = pivots
                ends = p.view.rails[pair_index]
                dx = (ends[:,1,0]-ends[:,0,0])/p.view.px_m[pair_index[0]]
                exclusion += (torch.relu(.66*abs(cue)-dx*cue.sign())/.013).square().sum()
            if grips is not None:
                # The palm must remain within reach even when the forearm
                # or boot is displaced by a separating plane. The subsequent
                # finger solve still chooses its own grasp on the chord.
                exclusion += (torch.relu(reach(p, grips)-.059)/sigma).square().sum()
            # Keep the same augmented camera evidence and full-sequence
            # smoothness while limiting changes in the surrounding frames.
            delta = ((p.raw-raw_origin)/raw_sigma).square().sum()
            delta += ((p.tr-tr_origin)/tr_sigma).square().sum()
            if tracking:
                delta += px_gain*terms['px']+((p.rig.x[:, 15:23]-boots)/boot_sigma).square().sum()
            if lunge:
                travel = p.sequence(p.root_xyz())[:, :2]-reference
                delta += (torch.relu(length(travel)-.17*p.s)/.012).square().sum()
                dv = length(travel[1:]-travel[:-1])*p.rate
                delta += (torch.relu(dv-.65)/.075).square().sum()
                rail = length(p.view.rails[clear]-target_px)/scale_px
                delta += (torch.relu(rail-limit)/.004).square().sum()
                delta += terms['px']+2.*terms['gear']
            loss = (sum(terms.values())+exclusion+delta)/p.n
            loss.backward()
            if lunge:
                shift.grad.mul_(keep[:, None])
            p.raw.grad.mul_(active[:, None, None])
            p.tr.grad.mul_(active[:, None])
            return loss
        import time
        start = time.perf_counter()
        opt.step(closure)
        log_solve(region, sys._getframe(1).f_code.co_name, opt, start)
    with torch.no_grad():
        p.forward(3, True)


def displaced(before, after, weight, observed):
    """A separating plane must not push a visible knee or ankle off its ray.

    These are image-plane distances divided by the *local* pixel scale.
    Require both a large residual and a material deterioration. Weak or
    already inconsistent detections cannot by themselves trigger a restart.
    """
    return ((after > .085) & (after > before+.025) & (weight > .58)
            & observed[:, None])


def leg_errors(p):
    diff = p.view.p[:, 13:17]-p.view.E['uv'][:, 13:17]
    return p.np(length(diff)/p.view.px_m[:, None])


def untangle_shins(p, state, load, valid, grips, pivots):
    """Use the hip order only if it produces a clear, anatomically valid fit."""
    from .validation import axial_check
    c, clock = p.C, p.clock
    x, f, up = state()
    rows = planes(x, f, up, p.s, valid, load)
    if not rows:
        return
    observed = clock.labels(c.valid & ~c.dissolve)
    order = crossing_order(x, c.optical_centers(safe=True)[clock.primary], load, observed, clock.labels(c.shot), rows)
    if not order:
        return
    saved = [a.detach().clone() for a in (p.raw, p.tr)]
    extra = {}
    for attempt in range(4):
        adjust(p, list(extra.values())+order, 76 if attempt else 115, grips,
               pivots=pivots, track_legs=True)
        x, f, up = state()
        contacts = planes(x, f, up, p.s, valid, load, signed=True)
        if not contacts:
            if axial_check(x, f, observed, p.rate, contact=load > .5)['passed']:
                print('resolved occluded shins', len(order), 'intervals', flush=True)
                return
            break
        for row in contacts:
            extra[row[:3]] = row
    restore(p, saved)


def settle_crossings(p, before, load, valid, state, grips, pivots):
    """Relax the temporary hull once the two boots have exchanged places.

    The signed hull is useful to escape a penetration, but a single plane
    can be too restrictive as the knee passes the opposite boot. Refit
    with finite segments and all neighbouring leg clearances. Reject a
    candidate that loses the original image match or any hard constraint.
    """
    observed = p.C.valid & ~p.C.dissolve
    weight = p.np(p.view.E['weight'][:, 13:17])
    error = leg_errors(p)
    bad = displaced(before, error, weight, observed)
    if not bad.any():
        return
    ids = np.unique(p.clock.take[bad.any(1)])
    pad = round(.075*p.rate)
    near = {t for u in ids for t in range(max(0, u-pad), min(u+pad+1, len(valid)-1))
            if valid[t] and valid[t+1]}
    if not near:
        return
    surfaces = [(t,i,j,radius,np.zeros(3)) for t in sorted(near)
                for i,j,radius in zip(*_pairs(p.s)) if min(i,j) >= 8]
    saved = [a.detach().clone() for a in (p.raw, p.tr)]
    adjust(p, surfaces, 100, grips, ids, pivots, track_legs=True)
    x, f, up = state()
    final = leg_errors(p)
    trusted = (weight > .58) & observed[:, None]
    from .validation import axial_check
    accept = (np.mean(final[bad]**2) < np.mean(error[bad]**2)
              and np.sum(final[trusted]**2) < np.sum(error[trusted]**2)
              and not planes(x, f, up, p.s, valid, load)
              and axial_check(x, f, p.clock.labels(observed), p.rate)['passed'])
    print('crossing refit', len(ids), 'accepted', bool(accept), flush=True)
    if not accept:
        restore(p, saved)


def paired_windows(dx, projected, reliable, steel, valid, shots, take, rate, forward, velocity):
    """Test a delayed two-foot pivot without forbidding genuine spread eagles.

    Two blades can permissibly point in opposite directions. Only propose a
    different timing if they travel together, change glide sense together
    across the interval, and independent toe/heel landmarks on *both* boots
    repeatedly disagree with the split timing. Original steel evidence can
    veto the proposal even if a subsequent association downweighted it.
    """
    from .skeleton import dot, norm, unit
    travel = unit(velocity)
    glide = dot(unit(forward[..., :2]), travel)
    fast = (norm(velocity) > 1.2) & (abs(glide) > .72)
    alignment = dot(forward[:, 0], forward[:, 1])
    apart = (alignment < -.82) & (dot(travel[:, 0], travel[:, 1]) > .75)
    flank = max(3, round(.22*rate))
    for j in range(2):
        wrong = reliable[:, j] & (dx[:, j]*projected[:, j] < 0) & (abs(projected[:, j]) > .052)
        bad = np.flatnonzero(valid & apart & fast.all(1) & wrong & (steel[:, j] < .24))
        for ids in np.split(bad, np.flatnonzero(np.diff(bad) > round(.15*rate))+1):
            if len(ids) < .44*rate or len(ids) < .66*(ids[-1]-ids[0]+1):
                continue
            a, b = ids[0], ids[-1]
            if a < 2*flank or b+2*flank >= len(valid):
                continue
            span = np.arange(a-2*flank, b+2*flank+1)
            if (not valid[span].all() or np.any(shots[span] != shots[a])
                    or np.any(np.diff(take[span]) != 1) or np.max(steel[a:b+1, j]) >= .42):
                continue
            corroborated = (reliable[ids, 1-j] & (dx[ids, j]*dx[ids, 1-j] > 0)
                            & (dx[ids, 1-j]*projected[ids, 1-j] > 0))
            if corroborated.mean() < .78:
                continue
            sense = np.sign(np.median(glide[ids, j]))
            def together(k, sign):
                return ((alignment[k] > .60) & (sign*glide[k] > .72).all(1) & fast[k].all(1)).mean()
            if (together(span[:flank], sense) >= .65 and together(span[-flank:], -sense) >= .65
                    and np.mean(glide[ids, j]*sense > .72) >= .90):
                yield j, ids, span


def paired_refit(p, state, valid, load, grips):
    """Try a common pivot time, keeping the measured velocities and pixel objective."""
    from scipy.ndimage import gaussian_filter1d
    from .axial import outward
    from .skeleton import norm, turn, unit
    from .validation import axial_check
    c, clock = p.C, p.clock
    uv, weight = (p.np(p.view.E[key])[:, 17:23] for key in ('uv', 'weight'))
    landmarks = uv.reshape(-1, 2, 3, 2)
    k = np.maximum(p.np(p.view.px_m)[:, None], 1.)
    dx = (landmarks[:, :, :2, 0].mean(2)-landmarks[:, :, 2, 0])/k
    centre = norm(landmarks.mean(2)-p.np(p.view.p)[:, 15:17])/k
    reliable = ((weight.reshape(-1, 2, 3).mean(2) > .30) & (centre < .18)
                & (abs(dx) > .054) & (abs(dx) < .27) & (p.np(p.q) > .65))
    f = p.np(p.rig.F)
    reliable &= abs(f[..., 2]) < .34
    rails = p.np(p.rig.rails).mean(2)[..., :2]
    velocity = p.rate*np.gradient(gaussian_filter1d(rails, .032*p.rate, axis=0), axis=0)
    observed = c.valid & ~c.dissolve
    usable = observed & (p.M.spin == 0) & (p.M.flight == 0)
    projected = np.diff(p.np(p.view.rails)[..., 0], axis=2)[..., 0]/k
    with np.load('work/observations.npz', allow_pickle=False) as evidence:
        steel = np.maximum(evidence['bladeq'], p.np(p.view.E['bladeq']))
    occupied = np.zeros(len(usable), bool)
    for j, ids, span in paired_windows(dx, projected, reliable, steel, usable, c.shot,
                                        clock.take, p.rate, f, velocity):
        if occupied[span].any():
            continue
        saved = [v.detach().clone() for v in (p.raw, p.tr)]
        raw = p.np(p.raw).copy()
        first, second = raw[span, 17+j], raw[span, 18-j]
        yaw = np.unwrap(np.arctan2(second[:, 1], second[:, 0])-np.arctan2(first[:, 1], first[:, 0]))
        yaw -= np.rint(yaw[0]/(2*np.pi))*2*np.pi
        ramp = np.interp(span, [span[0], ids[0], ids[-1], span[-1]], [0., 1., 1., 0.])
        for axis in (17+j, 19+j):
            raw[span, axis] = turn(raw[span, axis], yaw*ramp)
        # A change of skate direction also changes the preferred hip yaw.
        # Pivot about the pelvis, preserving the positions of both ankles.
        twist = outward(p.np(p.rig.x), unit(raw[:, 17:19]))[span, j]
        angle = gaussian_filter1d((1-2*j)*(twist-np.clip(twist, -.65, 1.45)), .065*p.rate)
        mid = raw[span, 9:11].mean(1, keepdims=True)
        raw[span, 9:11] = turn(raw[span, 9:11]-mid, angle)+mid
        with torch.no_grad():
            before = sum(p.forward(3, True).values()).item()
            p.raw.copy_(p.tensor(raw))
        index = p.tensor(ids).long()
        pair = index, torch.full_like(index, j)
        cues = pair, p.tensor(dx[ids, j])
        adjust(p, [], 112, grips, clock.take[span], cues, recover=True, strict_twist=True)
        rows = planes(*state(), p.s, valid, load)
        if rows:
            adjust(p, rows, 75, grips, clock.take[span], cues, recover=True, strict_twist=True)
        with torch.no_grad():
            after = sum(p.forward(3, True).values()).item()
        x, new, up = state()
        match = np.diff(p.np(p.view.rails)[ids, j, :, 0], axis=1)[:, 0]*dx[ids, j]
        accept = (after < before and (match > 0.).mean() >= .90
                  and not planes(x, new, up, p.s, valid, load)
                  and axial_check(x, new, clock.labels(observed), p.rate, contact=load > .5)['passed'])
        print('paired pivot', 'LR'[j], len(ids), 'observations, objective change',
              round(after-before, 2), 'accepted', bool(accept), flush=True)
        if accept:
            occupied[span] = True
        else:
            restore(p, saved)


def recover_depth(p, state, load, valid, grips):
    """Test alternative depth orders before a local plane can lock the wrong one."""
    from .skeleton import unit
    from .validation import axial_check
    clock, c = p.clock, p.C
    seen = clock.labels(c.valid & ~c.dissolve)
    shots = clock.labels(c.shot)
    x, f, up = state()
    rows = planes(x, f, up, p.s, valid, load)
    if not any(min(i, j) >= 8 or 2 <= min(i, j) and max(i, j) <= 5
               for k, i, j, *_ in rows):
        return

    def attempt(name, area, seed, samples, order=(), *, swap=False, arms=False):
        # The candidate and original are evaluated under the very same
        # objective, without the temporary depth or tracking terms.
        saved = [q.detach().clone() for q in (p.raw, p.tr)]
        with torch.no_grad():
            before = sum(p.forward(3, True).values()).item()
            index = (clock.take >= area[0]) & (clock.take <= area[-1])
            p.raw[p.tensor(index).bool()] = p.tensor(seed[clock.take[index]-area[0]])
        surfaces = [(t, i, j, radius, np.zeros(3))
                    for t in samples if t+1 < len(valid) and valid[t] and valid[t+1]
                    for i, j, radius in zip(*_pairs(p.s)) if (min(i, j) < 8) == arms]
        iterations = 112 if swap else (120 if order else 106)
        adjust(p, surfaces+list(order), iterations, grips, area,
               track_legs=not swap, recover=swap, strict_twist=True)
        with torch.no_grad():
            after = sum(p.forward(3, True).values()).item()
        body, forward, up = state()
        pad = round(.26*p.rate)
        local = np.arange(len(valid))
        local = (local >= area[0]-pad) & (local <= area[-1]+pad)
        accept = (after < before and not planes(body, forward, up, p.s, valid & local, load)
                  and axial_check(body, forward, seen & local, p.rate, contact=load > .5)['passed'])
        print(name, len(area), 'captures, objective change', round(after-before, 2),
              'accepted', bool(accept), flush=True)
        if not accept:
            restore(p, saved)
        return bool(accept)

    if p.settled is not None and p.slide is not None:
        holds = settled_anchors(clock.labels(c.ids, missing=-1), seen, shots,
                                p.M.info['settled_kneel'], clock.labels(p.np(p.slide) > .5),
                                rows, clock.pack(leg_errors(p)), clock.pack(p.np(p.view.E['weight'])[:, 13:17]),
                                p.rate, p.s)
        for k, hold, measured in holds:
            area, seed = settled_seed(clock.pack(p.np(p.raw)), k, hold, p.rate)
            attempt('settled knee', area, seed, np.arange(area[0], measured[-1]+1))

    prior = clock.pack(p.B.xyz)
    flight = clock.labels(p.M.flight)
    with np.load('work/initial.npz', allow_pickle=False) as init:
        initial, f0, u0 = (clock.pack(init[key]) for key in ('xyz', 'F', 'U'))
    for area, k, leg, forward in landing_windows(x, prior, seen, shots, flight, load, rows,
                                                 p.rate, p.s):
        seed = landing_seed(clock.pack(p.np(p.raw)), x, initial, f0, u0,
                            area, k, leg, forward, p.rate, p.s)
        order = [(t, 10+leg, 11-leg, .048, unit(forward[t]+forward[t+1]))
                 for t in range(k-round(.27*p.rate), k+round(.06*p.rate)+1)]
        attempt('landing release', area, seed, area, order)

    from .rig import encode
    x, f, up = state()
    rows = planes(x, f, up, p.s, valid, load)
    reference = encode(initial, f0, u0, p.s)
    for area, k, kind, side in swapped_limbs(x, initial, seen, shots, flight, clock.labels(p.M.spin),
                                             load, rows, p.rate, p.s, missing=clock.count == 0):
        raw = clock.pack(p.np(p.raw))
        # First try the lower-displacement wrap. A second pass enforces
        # the direction throughout each interval of a tightly wound jump.
        for signed in ((False, True) if kind == 'flight crossing' else (False,)):
            seed, order = crossing_seed(raw, reference, area, k, kind, side, p.rate, p.s,
                                        signed=signed)
            if attempt(kind, area, seed, area, order, swap=True, arms=kind == 'arm crossing'):
                break


def recover_double_hold(p, state, load, valid, grips):
    """Select a consistent depth branch when the folded skate crosses the support shin."""
    if grips is None:
        return
    from .posture import held_pairs
    clock = p.clock
    angle = clock.pack(p.np(p.refangle+p.share(p.delta)))
    seen = clock.labels(p.C.valid & ~p.C.dissolve)
    gripped = np.zeros_like(load, dtype=bool)
    when, _, foot = map(p.np, grips)
    gripped[when, foot] = True
    for ids, leg in double_holds(gripped, seen, clock.labels(p.M.spin), load, angle, p.rate):
        pad = round(.27*p.rate)
        first = max(ids[0]-pad, 0)
        last = min(ids[-1]+pad, len(valid)-1)
        area = np.arange(first, last+1)
        if not valid[area].all():
            continue
        def crossings():
            return [row for row in planes(*state(), p.s, valid, load)
                    if first <= row[0] < last and min(row[1:3]) >= 10]
        if not crossings():
            continue
        saved = [q.detach().clone() for q in (p.raw, p.tr)]
        raw = clock.pack(p.np(p.raw))
        seed = folded_seed(raw, angle, area, ids)
        with torch.no_grad():
            before = sum(p.forward(3, True).values()).item()
            index = (clock.take >= first) & (clock.take <= last)
            p.raw[p.tensor(index).bool()] = p.tensor(seed[clock.take[index]-first])
        # Preserve pre-existing holds elsewhere. Stronger local relative
        # velocities apply only during this re-fit, never in the assessment.
        prior = p.held, p.spans
        steps = ids[:-1]
        a, b = np.vstack([np.c_[steps, steps+1], held_pairs(steps, p.rate)]).T
        dt = (b-a)/p.rate
        left, right = p.tensor(a).long(), p.tensor(b).long()
        p.boot_pairs.append((leg, left, right, p.tensor(np.where(b-a == 1, .004, .009+.02*dt)),
                             p.tensor(np.where(b-a == 1, .034, .061+.08*dt))))
        p.held = p.tensor(steps).long()
        p.spans = left, right, p.tensor(.013+.044*dt)
        surfaces = [(t, i, j, radius, np.zeros(3))
                    for t in area[:-1] for i, j, radius in zip(*_pairs(p.s)) if min(i, j) >= 10]
        try:
            adjust(p, surfaces, 119, grips, area, strict_twist=True)
        finally:
            p.held, p.spans = prior
            p.boot_pairs.pop()
        with torch.no_grad():
            after = sum(p.forward(3, True).values()).item()
        accept = after < before and not crossings()
        print('folded leg', 'LR'[leg], len(ids), 'captures, objective change',
              round(after-before, 2), 'accepted', bool(accept), flush=True)
        if not accept:
            restore(p, saved)


def tracking_surfaces(x, f, up, scale, valid, buffer=.004):
    """Activate the swept capsule constraints near their current limits."""
    a, b = _capsules(x, f, up, scale)
    i, j, radius = _pairs(scale)
    near = _constraints(a, b, (i, j, radius+buffer), np.flatnonzero(valid[1:] & valid[:-1]))
    margin = dict(zip(zip(i, j), radius))
    return [(k, u, v, margin[u, v], np.zeros(3)) for k, u, v, *_ in near]


def track_refit(p, state, valid, load, grips, pivots, px_gain=.85):
    """Final reprojection pass with small trust radii and fixed contact assignments.

    The discrete rail associations, camera, root spline and rotation phase
    have settled. Raise only the robust image term, using the same training
    detections as the preceding fits. Neither holdouts nor stature data enter
    the line search or the acceptance check.
    """
    from .validation import axial_check
    from .skeleton import norm
    observed = p.C.valid & ~p.C.dissolve
    mask = observed[:, None] & (p.np(p.view.E['weight'])[:, :17] > .64)
    if not mask.any():
        return
    target = p.np(p.view.E['uv'])[:, :17][mask]
    def errors():
        return np.percentile(norm(p.np(p.view.p)[:, :17][mask]-target), (50, 90))
    with torch.no_grad():
        p.forward(3, True)
        before = errors()
        upright = upright_region(p.rig)
    x, f, up = state()
    surfaces = tracking_surfaces(x, f, up, p.s, valid)
    saved = [q.detach().clone() for q in (p.raw, p.tr)]
    adjust(p, surfaces, 78, grips, pivots=pivots,
           strict_twist=True, upright=upright, tracking=True, px_gain=px_gain)
    proposal = [q.detach().clone() for q in (p.raw, p.tr)]
    measured = p.clock.labels(observed)
    for fraction in (1., .5, .25):
        with torch.no_grad():
            if fraction != 1.:
                for q, start, end in zip((p.raw, p.tr), saved, proposal):
                    q.copy_(torch.lerp(start, end, fraction))
                p.forward(3, True)
            current = errors()
            stretch = length(p.rig.chest-p.rig.pelvis)-p.rig.trunk
            stretched = p.np(upright_region(p.rig) & (stretch > .0148)) & observed
        if stretched.any() or not np.all(current <= before):
            continue
        body, forward, up = state()
        if (not planes(body, forward, up, p.s, valid, load)
                and axial_check(body, forward, measured, p.rate, contact=load > .5)['passed']):
            print('tracking', fraction, 'pixels', before.round(3), 'to', current.round(3), flush=True)
            return
    restore(p, saved)
    print('tracking retained initial solution', before.round(3), flush=True)


def spread_refit(p, state, valid, load, grips):
    """Test a continuous outward glide through two apparent half-turns."""
    from .depth import spread_breaks
    from .skeleton import dot as inner, norm, normals, unit
    from .validation import axial_check
    c, k = p.C, p.clock
    measured = k.labels(c.valid & ~c.dissolve)
    live = measured & k.labels((p.M.flight == 0) & (p.M.spin == 0))
    x, f, _ = state()
    occupied = np.zeros(len(x), bool)
    for j, span, axis in spread_breaks(x, f, load, live, p.rate, p.s):
        if occupied[span].any():
            continue
        # A registered cut may have two views of one capture. The pose lives
        # on the primary rows, but evaluate the evidence in both cameras.
        views = np.flatnonzero(np.isin(k.take, span) & c.valid & ~c.dissolve)
        mask = p.np(p.view.E['weight'])[views, :17] > .64
        target = p.np(p.view.E['uv'])[views, :17]
        def error():
            return np.percentile(norm(p.np(p.view.p)[views, :17]-target)[mask], (50, 90))
        if mask.sum() < 3*len(span):
            continue
        original = error()
        saved = p.raw.detach().clone(), p.tr.detach().clone()
        # Resolve the reflected knee depth together with the boot. Keep
        # the hip and ankle fixed in the seed, then refit both chains.
        hip, mid, ankle = (x[span, i+j] for i in (11, 13, 15))
        pole = unit(hip-ankle)
        aim = unit(np.c_[axis, np.full(len(span), -.045)])
        up = normals(.7*unit(mid-ankle)+[0., 0., .30], aim)
        bend = mid-.5*(hip+ankle)
        forward = normals(aim, pole)*np.maximum(.072*p.s, norm(bend))[:, None]
        shift = forward+pole*inner(bend, pole)[:, None]-bend
        rows = p.tensor(k.primary[span]).long()
        with torch.no_grad():
            before = sum(p.forward(3, True).values()).item()
            p.raw[rows, 11+j] += p.tensor(shift)
            for t, unit_axis in ((17+j, aim), (19+j, up)):
                p.raw[rows, t] = p.tensor(unit_axis)*length(p.raw[rows, t])[:, None]
        # The wrong orientation can also make a rolling blade appear lifted.
        # A weak support prior is local to this proposal. Respect any reviewed
        # free foot, keep the original support labels, and compare both
        # candidates under the same, unmodified objective.
        plant = p.plant
        p.plant = plant.clone()
        try:
            obs = p.tensor(views).long()
            p.plant[obs, j] = p.plant[obs, j].clamp_min(.60)
            p.plant[p.free_margin] = plant[p.free_margin]
            adjust(p, [], 95, grips, span, recover=True, strict_twist=True)
        finally:
            p.plant = plant
        with torch.no_grad():
            after = sum(p.forward(3, True).values()).item()
        updated, new, up = state()
        cosine = inner(unit(new[span, j, :2]), axis)
        current = error()
        accept = (after < before and (current <= original+.25).all() and cosine.min() > .72
                  and not planes(updated, new, up, p.s, valid, load)
                  and axial_check(updated, new, measured, p.rate, contact=load > .5)['passed'])
        print('spread glide', 'LR'[j], len(span), 'objective change', round(after-before, 2),
              'pixels', original.round(3), 'to', current.round(3), 'accepted', accept, flush=True)
        if accept:
            occupied[span] = True
        else:
            restore(p, saved)


def heel_refit(p, state, valid, load):
    """Open a steep heel-contact branch missed by the generic flat prior."""
    from .depth import heel_evidence
    from .skeleton import norm
    from .validation import axial_check
    if p.slide is None or not p.rail_order:
        return
    c, k, view = p.C, p.clock, p.view
    above = np.zeros((p.n, 2), bool)
    for idx, leg, dim, sign in p.rail_order:
        if dim == 1 and sign > 0:
            above[p.np(idx), leg] = True
    for leg in range(2):
        if not above[:, leg].any():
            continue
        support = ((p.np(p.manual)[:, leg] > .5) & (p.np(p.slide)[:, 1-leg] > .5)
                   & (p.np(p.form.knee)[:, 1-leg] > .5) & c.valid & ~c.dissolve
                   & (p.M.flight == 0) & (p.M.spin == 0))
        cues = heel_evidence(p.np(view.E['blade'])[:, leg], p.np(view.E['uv'])[:, 15+leg],
                             p.np(view.px_m), support, above[:, leg],
                             p.np(p.form.extend)[:, leg] > .5, p.rate)
        for ids, hits, w, line, dx in cues:
            if (np.ptp(c.shot[ids]) or (k.count[k.take[ids]] != 1).any()
                    or (np.diff(k.take[ids]) != 1).any()):
                continue
            keep = p.raw.detach().clone(), p.tr.detach().clone()
            mask = p.np(view.E['weight'])[ids, :17] > .64
            target = p.np(view.E['uv'])[ids, :17]
            def error():
                return np.percentile(norm(p.np(view.p)[ids, :17]-target)[mask], (50, 90))
            if mask.sum() < 3*len(ids):
                continue
            before = error()
            _heel_solve(p, leg, ids, hits, w, line, dx)
            after = error()
            x, f, u = state()
            pitch = np.median(f[k.take[hits], leg, 2])
            ok = ((after <= before+.8).all() and pitch > .78
                  and not planes(x, f, u, p.s, valid, load)
                  and axial_check(x, f, valid, p.rate, contact=load > .5)['passed'])
            print('heel contact', 'LR'[leg], len(hits), 'detections, median pitch deg',
                  round(float(np.degrees(np.arcsin(np.clip(pitch, -1., 1.)))), 2),
                  'pixels', before.round(3), 'to', after.round(3), 'accepted', ok, flush=True)
            if not ok:
                with torch.no_grad():
                    p.raw.copy_(keep[0])
                    p.tr.copy_(keep[1])
                    p.forward(3, True)


def _heel_solve(p, leg, ids, hits, weight, midline, dx):
    """Re-estimate a supported leg against the same image and clock losses.

    Unregistered samples just beyond a cut can bias a raised toe back to
    the flat initialization. Allow their local pose to move through one
    temporal stencil too. They supply no additional measured constraints.
    """
    c, r, view = p.C, p.rig, p.view
    pad = ids[-1]+np.arange(1, round(.22*p.rate)+1)
    pad = pad[pad < p.n]
    pad = pad[np.cumprod(~c.valid[pad]).astype(bool)]
    rows, track, extra = (p.tensor(v).long() for v in (ids, hits, pad))
    w, line = p.tensor(weight), p.tensor(midline)
    rail = view.E['blade'][track, leg]
    high = rail[:, :, 1].sort(descending=True).values
    centre = rail[:, :, 0].mean(1)
    fixed = r.x[rows].detach().clone()
    origin = p.root_xyz()[rows, :2].detach().clone()
    with torch.no_grad():
        calf = r.calf[rows, leg]
        face = normalize(calf[:, 2:]*p.up-calf)
        front = normalize(p.up-calf[:, 2:]*calf+.22*face)
        up = normalize(calf-dot(front, calf)[:, None]*front)
        for t, base, goal in ((17+leg, r.F, front), (19+leg, r.U, up)):
            magnitude = length(p.raw[rows, t])[:, None]
            p.raw[rows, t] = magnitude*normalize(torch.lerp(base[rows, leg], goal, w[:, None]))
        p.forward(3, True)
        dz = -p.minh[rows, leg]
        p.raw[rows, 13+leg, 2] += dz
        # Cancel the barycentre change from moving one ankle.
        p.tr[rows, 2] += dz*.055/p.normalizer[2]
        if len(pad):
            blend = np.clip(1.-(pad-ids[-1])/(.20*p.rate), 0., 1.)
            factor = p.tensor(blend*blend*(3.-2.*blend))[:, None]
            for t in (11+leg, 13+leg, 17+leg, 19+leg):
                seed = torch.lerp(p.raw[extra, t], p.raw[rows[-1], t], factor)
                if t >= 17:
                    seed = length(p.raw[extra, t])[:, None]*normalize(seed)
                p.raw[extra, t] = seed
        p.forward(3, True)
    params = [p.raw, p.tr]
    for param in p.params:
        param.requires_grad_(any(param is z for z in params))
    active = torch.zeros_like(p.q[:, 0])
    active[rows] = active[extra] = 1.
    opt = torch.optim.LBFGS(params, lr=.9, max_iter=140, history_size=32,
                            line_search_fn='strong_wolfe', tolerance_change=1.e-9)
    def closure():
        opt.zero_grad(set_to_none=True)
        terms = p.forward(3, False)
        x, f, u, calf = (a[rows] for a in (r.x, r.F[:, leg], r.U[:, leg], r.calf[:, leg]))
        def cost(a, sigma):
            return (a/sigma).square().sum()
        loss = cost(w*torch.relu(.95-f[:, 2]), .009)
        loss += cost(w*torch.relu(.06-u[:, 2]), .029)
        loss += cost(w.sqrt()*torch.relu(.87-dot(calf, u)), .03)
        loss += cost(w.sqrt()*dot(calf, r.L[rows, leg]), .07)
        loss += cost(w.sqrt()*p.minh[rows, leg], .0017)
        loss += cost((r.femur[rows, leg]-calf)*p.form.extend[rows, leg, None], .066)
        # Match the unordered rail segment, including its apparent length.
        size, ends = view.px_m[track], view.rails[track, leg]
        loss += cost((ends[:, :, 1]-high)/size[:, None], .025)
        loss += cost((ends[:, :, 0].mean(1)-centre)/size, .006)
        size, ends = view.px_m[rows], view.rails[rows, leg]
        loss += cost(w.sqrt()*(ends[:, :, 0].mean(1)-line)/size, .010)
        loss += cost(w.sqrt()*((ends[:, 0, 0]-ends[:, 1, 0])/size-float(dx)), .012)
        conf = view.E['weight'][rows, :17] > .64
        pixels = (view.p[rows, :17]-view.E['uv'][rows, :17])/size[:, None, None]
        loss += cost(w.sqrt()*pixels[:, 15+leg, 0], .018)
        loss += cost(pixels[:, :13]*conf[:, :13, None], .008)
        loss += cost(pixels[:, 13:]*conf[:, 13:, None], .018)
        # Keep the incoming slide and already observed upper body stable.
        loss += cost(x[:, :13]-fixed[:, :13], .006)
        loss += cost(x[:, 14-leg]-fixed[:, 14-leg], .012)
        shift = p.root_xyz()[rows, :2]-origin
        loss += cost(shift, .0025)+cost(torch.diff(shift, dim=0), .00052)
        loss += cost(torch.diff(f, dim=0), .037)+cost(torch.diff(u, dim=0), .037)
        loss = (loss+sum(terms.values()))/p.n
        loss.backward()
        p.raw.grad.mul_(active[:, None, None])
        p.tr.grad.mul_(active[:, None])
        return loss
    import time
    start = time.perf_counter()
    opt.step(closure)
    log_solve(p.clock.labels(p.np(active) > .5), 'heel_refit', opt, start)
    with torch.no_grad():
        p.forward(3, True)


def slide_refit(p, state):
    """Allow only subpixel rigid corrections at a sliding endpoint."""
    from .depth import slide_depth
    from .skeleton import norm
    if p.slide is None:
        return
    k, c = p.clock, p.C
    good = c.valid & ~c.dissolve
    supported = ((p.np(p.slide) > .5) & (p.np(p.form.knee) > .5)).any(1)
    supported &= (p.M.flight == 0) & (p.M.spin == 0)
    x = state()[0]
    proposal = slide_depth(x, k.pack(c.optical_centers(safe=True)), k.labels(good), k.labels(c.shot),
                           k.labels(supported), p.rate, p.s)
    if proposal is None:
        return
    idx, shift = proposal
    if (k.count[idx] != 1).any():
        return
    views = k.primary[idx]
    xyz = x[idx, :17]
    image = p.np(p.view.E['uv'])[views, :17]
    mask = p.np(p.view.E['weight'])[views, :17] > .64
    if (mask.sum(1) < 4).any():
        return
    vel_views = None
    if c.model.has_rolling_shutter and len(x) > 1:
        vel_views = (np.gradient(x[:, :17], axis=0) * p.rate)[idx]
    def pixels(y):
        return c.project(y, j=views, velocity=vel_views)
    before = pixels(xyz)
    after = pixels(xyz+np.pad(shift, ((0, 0), (0, 1)))[:, None])
    def error(v):
        return np.percentile(norm(v-image)[mask], (50, 90))
    if norm(after-before).max() >= 1. or (error(after) > error(before)+.25).any():
        return
    with torch.no_grad():
        rows = p.tensor(views).long()
        p.tr[rows, :2] += p.tensor(shift)/p.normalizer[:2]
        p.forward(3, True)
    print('low slide depth mm', round(norm(shift).max()*1000, 2),
          'pixels', error(before).round(3), 'to', error(after).round(3), flush=True)


def lunge_support(p, leg, span, closed):
    """A contact proposal must survive the normal full-chain decoder.

    The first frames of an approaching blade may still be lifted. Do not
    move a different contact transition or change support on the other leg.
    """
    from .contact import classify
    c, k = p.C, p.clock
    base = p.np(p.q)
    rows = k.primary[span]
    score = p.details['touch_score'].copy()
    score[rows, leg] = np.minimum(3., score[rows, leg]+2.5)
    q, strength = classify(score, p.np(p.form.knee), c, k, p.M)
    changed = (base > .5) != (q > .5)
    selected = changed[rows, leg]
    first = np.argmax(selected)
    if (changed.sum() != selected.sum() or not selected[first:].all()
            or first > (0 if closed else round(.06*p.rate))):
        return None
    q = np.where(p.np(p.manual) > .5, base, q)
    return q, score, strength, span[first:]


def lunge_refit(p, state, valid, load, grips):
    """Test the double-support branch of low, flat glides against the cameras."""
    from .axial import glide_evidence
    from .balance import glide_weight
    from .depth import lunge_gaps
    from .skeleton import norm
    from .validation import axial_check
    if p.release or 'free_height' not in p.details or 'touch_score' not in p.details:
        return
    c, k = p.C, p.clock
    seen = c.valid & ~c.dissolve
    measured = k.labels(seen)
    quiet = (p.M.flight == 0) & (p.M.spin == 0)
    eligible = (seen & quiet & (p.M.support < 0) & (p.np(p.form.knee).max(1) < .5)
                & (p.np(p.manual).max(1) < .5))
    if p.toes is not None:
        eligible &= ~p.np(p.toes).any(1)
    for key in ('visible_free', 'boot_slide', 'hand_ice', 'knee_slide', 'seated',
                'low_lunge', 'boot_occluded', 'hand_support'):
        for a, b, *_ in p.M.info.get(key, []):
            eligible &= (c.ids < a) | (c.ids > b)
    p.details['lunge_contact'] = np.zeros_like(p.np(p.q), dtype=bool)
    x, f, _ = state()
    rails = k.pack(p.np(p.rig.rails))
    def centroid():
        return k.pack(p.np(p.share(p.root_xyz())))
    root = centroid()
    candidates = lunge_gaps(x, f, rails, root, load.copy(), k.pack(p.np(p.minh)),
                            k.pack(p.details['free_height']), k.labels(eligible) & (k.count == 1),
                            k.labels(c.shot), k.count == 0, p.rate, p.s)
    for leg, span, closed in candidates:
        views = k.primary[span]
        reliable = p.np(p.view.E['weight'])[views, :17] > .64
        if reliable[:, (13+leg, 15+leg)].mean() < .65:
            continue
        proposed = lunge_support(p, leg, span, closed)
        if proposed is None:
            continue
        q, score, strength, use = proposed
        target = p.np(p.view.E['uv'])[views, :17]
        rail = p.np(p.view.E['blade'])[views, leg]
        visible = p.np(p.view.E['bladeq'])[views, leg] > .5
        px_m = p.np(p.view.px_m)[views, None]
        def errors():
            body = norm(p.np(p.view.p)[views, :17]-target)[reliable]
            steel = norm(p.np(p.view.rails)[views, leg]-rail)/px_m
            return np.r_[np.percentile(body, (50, 90)),
                         np.percentile(steel[visible], (50, 90)) if visible.any() else [0., 0.]]
        before = errors()
        start = centroid()
        saved = [v.detach().clone() for v in (p.raw, p.tr, p.controls[0][0])]
        weights = p.q, p.form.glide, p.glide_weight
        # Keep the rest of the fit and any reviewed contacts unchanged.
        # The two gliding losses have different clocks.
        local = (k.grid >= use[0]-.24*p.rate) & (k.grid <= use[-1]+.24*p.rate)
        active = p.tensor(k.expand(local)).bool()
        p.q = p.plant = p.tensor(q)
        glide = glide_weight(p.np(p.rig.rails), q, c.valid & quiet, k)
        _, tangent = glide_evidence(p.np(p.rig.x), p.np(p.rig.F), p.np(p.rig.U),
                                    q, seen, p.M, k, p.s)
        p.form.glide = torch.where(active[:, None], p.tensor(glide), p.form.glide)
        p.glide_weight = torch.where(p.tensor(local[:, None]).bool(), p.tensor(tangent), p.glide_weight)
        if p.toes is not None:
            p.form.glide *= 1.-p.toes
            p.glide_weight *= 1.-p.sequence(p.toes)
        with torch.no_grad():
            cost = sum(p.forward(3, True).values()).item()
            upright = upright_region(p.rig)
        rows = p.tensor(k.primary[use]).long()
        p.plant = p.q.clone()
        p.plant[rows, leg] *= 2.25
        allowed = (k.labels(eligible) & (k.count == 1) & (k.labels(c.shot) == c.shot[views[0]]))
        stop = np.flatnonzero(~allowed & (k.count > 0))
        left = max(use[0]-round(.56*p.rate), stop[stop < use[0]].max(initial=-1)+1)
        right = min(use[-1]+round(.56*p.rate)+1, stop[stop > use[-1]].min(initial=len(allowed)))
        adjust(p, [], 112, grips, track_legs=True, strict_twist=True, upright=upright,
               contact_region=(k.grid >= left) & (k.grid < right))
        p.plant = p.q
        with torch.no_grad():
            delta = sum(p.forward(3, True).values()).item()-cost
            stretch = length(p.rig.chest-p.rig.pelvis)-p.rig.trunk
            extended = p.np(upright_region(p.rig) & (stretch > .0148)) & seen
        change = errors()-before
        gap = abs(p.np(p.minh[rows, leg])).max()
        shift = centroid()-start
        body, forward, up = state()
        accepted = (delta < 0 and gap < .005 and not extended.any()
                    and (change <= [.50, 1., .012, .020]).all()
                    and norm(shift).max() < .30*p.s
                    and norm(np.diff(shift, axis=0)).max()*p.rate < 1.2
                    and not planes(body, forward, up, p.s, valid, k.pack(q))
                    and axial_check(body, forward, measured, p.rate, contact=k.pack(q) > .5)['passed'])
        print('lunge support', 'LR'[leg], c.ids[k.primary[use[[0, -1]]]].tolist(), len(use),
              'gap mm', round(float(gap*1000), 2), 'shift m', round(float(norm(shift).max()), 3),
              'change px and m', change.round(4), 'accepted', accepted, flush=True)
        if accepted:
            p.details.update(touch_score=score, touch_conf=strength)
            p.details['lunge_contact'][k.primary[use], leg] = True
            load[:] = k.pack(q)
        else:
            p.q, p.form.glide, p.glide_weight = weights
            p.plant = p.q
            with torch.no_grad():
                p.controls[0][0].copy_(saved[2])
            restore(p, saved)


def airborne_spans(flight, load, visible, shots, blocked):
    """Entire unbroken flights with a crossing between two leg segments.

    A fixed world plane may oppose the intended rotation through an angle
    exceeding a quarter turn in just one or two exposures. A jump then needs
    one joint clearance problem on the capture clock, not successive planes
    propagating a crossing to one adjacent interval after another.
    """
    free = visible & (flight > 0) & (load.max(1) < .5)
    ids = sorted({k for k, i, j, *_ in blocked if min(i, j) >= 8})
    spans = []
    for k in ids:
        if k < 0 or k+1 >= len(free) or not free[k:k+2].all():
            continue
        if (spans and k < spans[-1][1]) or shots[k] != shots[k+1] or flight[k] != flight[k+1]:
            continue
        left, right = k, k+1
        while left and free[left-1] and shots[left-1] == shots[k] and flight[left-1] == flight[k]:
            left -= 1
        while (right+1 < len(free) and free[right+1] and shots[right+1] == shots[k]
               and flight[right+1] == flight[k]):
            right += 1
        spans.append((int(left), int(right)))
    return spans


def airborne_refit(p, state, load, valid, grips, pivots, reference, attempted, prior_error):
    """Reopen a trapped jump from its pre-separation pose. Keep all reviews."""
    from .validation import axial_check
    clock, c = p.clock, p.C
    visible = clock.labels(c.valid & ~c.dissolve)
    blocked = planes(*state(), p.s, valid, load)
    prior = {(t, i, j) for t, i, j, *_ in blocked}
    shots = clock.labels(c.shot)
    spans = airborne_spans(clock.labels(p.M.flight), load, visible, shots, prior | attempted)
    if not spans:
        return
    # Include a cleared flight only if a temporary hull pushed a trusted
    # knee or ankle materially away from its image ray.
    weight = p.np(p.view.E['weight'][:, 13:17])
    error = leg_errors(p)
    moved = displaced(prior_error, error, weight, c.valid & ~c.dissolve)
    lost = set(clock.take[moved.any(1)])
    stuck = {t for t, i, j in prior if min(i, j) >= 8}
    spans = [(a, b) for a, b in spans if any(t in stuck or t in lost for t in range(a, b+1))]
    if not spans:
        return
    restore_mask = np.zeros(len(valid), bool)
    intervals = set()
    for a, b in spans:
        restore_mask[a:b+1] = True
        margin = round(.12*p.rate)
        lo, hi = a, b
        while lo > max(0, a-margin) and visible[lo-1] and shots[lo-1] == shots[a]:
            lo -= 1
        while hi < min(b+margin, len(valid)-1) and visible[hi+1] and shots[hi+1] == shots[b]:
            hi += 1
        intervals.update(range(lo, hi))
    # Preserve earlier repairs outside these flights. Across the takeoff and
    # landing boundary continue to use measured contacts and absolute images.
    legs = [(i, j, r) for i, j, r in zip(*_pairs(p.s)) if min(i, j) >= 8]
    pairs = [(t, i, j, r, np.zeros(3)) for t in sorted(intervals) for i, j, r in legs]
    saved = [q.detach().clone() for q in (p.raw, p.tr)]
    idx = p.tensor(clock.expand(restore_mask)).bool()
    with torch.no_grad():
        before = sum(p.forward(3, True).values()).item()
        p.raw[idx] = reference[0][idx]
        p.tr[idx] = reference[1][idx]
    adjust(p, pairs, 132, grips, pivots=pivots, track_legs=True, strict_twist=True)
    with torch.no_grad():
        change = sum(p.forward(3, True).values()).item()-before
    x, f, u = state()
    remaining = planes(x, f, u, p.s, valid, load)
    # A conservative reserve may still be active on a distant landing.
    # No new violations, including at the edge of the window, are allowed.
    clean = all(t not in intervals and (t, i, j) in prior for t, i, j, *_ in remaining)
    trusted = (weight > .58) & (c.valid & ~c.dissolve)[:, None] & clock.expand(restore_mask)[:, None]
    retained = np.sum(leg_errors(p)[trusted]**2) <= np.sum(error[trusted]**2)
    keep = (change < 0 and clean and retained and
            axial_check(x, f, visible, p.rate, contact=load > .5)['passed'])
    print('airborne clearance', spans, 'objective change', round(change, 2),
          'remaining', len(remaining), 'accepted', keep, flush=True)
    if not keep:
        restore(p, saved)


def run(start='fit9_s3', output='fit9', calibrated=False):
    torch.set_num_threads(5)
    p = Problem('cuda' if torch.cuda.is_available() else 'cpu', start, True, 'ev8')
    if calibrated:
        p.view.calibrate_legs()
    c, clock = p.C, p.clock
    if p.form is None or p.form.clearance is None:
        return
    valid = clock.labels(c.valid & ~c.dissolve, bridge=True)
    with torch.no_grad():
        p.forward(3, True)
    def state():
        return [clock.pack(p.np(t).astype(float)) for t in (p.rig.x, p.rig.F, p.rig.U)]
    initial = state()[0]
    before = clock.pack(leg_errors(p))
    load = clock.pack(p.np(p.q))
    grips = grip_samples(p)
    recover_axes(p, grips)
    recover_double_hold(p, state, load, valid, grips)
    recover_depth(p, state, load, valid, grips)
    errors = leg_errors(p)
    missed = [] if grips is None else p.np(grips[0])[p.np(reach(p, grips)) > .079]
    if len(missed):
        print('out of finger reach', len(missed), flush=True)
        seed_grips(p, grips, missed)
    if p.seat is not None:
        lifting = p.np(p.seat[seated_gap(p.rig.x, p.seat, p.s) > 0])
        missed = np.union1d(missed, clock.take[lifting])
    pivots, area = pivot_seed(p)
    if area:
        print('image-confirmed pivot samples', len(area), flush=True)
        missed = np.union1d(missed, area)
    flight_seed = (p.raw.detach().clone(), p.tr.detach().clone())
    planes_by_pair = {}
    attempted = set()
    for n in range(5):
        blocked = planes(*state(), p.s, valid, load)
        print('sweep', n, 'active constraints', len(blocked), 'captures',
              sorted({int(row[0]) for row in blocked})[:30], flush=True)
        if not blocked and (n or not len(missed)):
            break
        # First keep the exact finite-segment distance. A rigid separating
        # plane is only necessary for a persistent interlock.
        stalled = {(k,_key(i,j)[:2]) for k,i,j,_,_ in blocked if (k,i,j) in attempted}
        for row in blocked:
            planes_by_pair.setdefault(row[:3], row)
            attempted.add(row[:3])
        if stalled:
            for row in planes(*state(), p.s, valid, load, signed=True):
                if (row[0],_key(*row[1:3])[:2]) in stalled:
                    planes_by_pair[row[:3]] = row
        adjust(p, list(planes_by_pair.values()), 88 if stalled else 55, grips, missed, pivots)
    else:
        # Resolve persistent crossings as a connected distal limb. Include
        # all earlier constraints so neighboring solved intervals stay clear.
        for _ in range(3):
            blocks = planes(*state(), p.s, valid, load, signed=True, chain=True)
            if not blocks:
                break
            print('joint hull', sorted({int(r[0]) for r in blocks}), flush=True)
            for row in blocks:
                planes_by_pair[row[:3]] = row
            adjust(p, list(planes_by_pair.values()), 96, grips, missed, pivots)
    remaining = planes(*state(), p.s, valid, load)
    if remaining:
        raw = p.np(p.sequence(p.raw))
        proposed, restarts = leg_restart(raw, load, clock.labels(c.valid & ~c.dissolve),
                                         clock.labels(c.shot), remaining, p.rate, p.s)
        if restarts:
            # Recompute the local solve around the new depth branch. Do
            # not retain incompatible separating planes from the old one.
            print('single-support leg restart', list(map(int, restarts)), flush=True)
            with torch.no_grad():
                affected = np.zeros(len(raw), bool)
                m = max(3, round(.14*p.rate))
                for k in restarts:
                    affected[k-m+1:k+m+1] = True
                use = p.tensor(clock.expand(affected)).bool()
                p.raw[use, 11:15] = p.tensor(clock.expand(proposed))[use, 11:15]
                p.forward(3, True)
            memo = {}
            for iteration in range(7):
                current = planes(*state(), p.s, valid, load)
                if iteration and not current:
                    break
                if iteration >= 2:
                    # An unsigned distance can have opposing gradients for
                    # the sole and rail. Enforce their common hull again,
                    # now on the *new* branch. Retain these planes when
                    # another crossing is uncovered in an adjacent sweep.
                    for row in planes(*state(), p.s, valid, load, signed=True):
                        memo[row[:3]] = row
                    print('leg hull', iteration, 'constraints', len(memo), flush=True)
                    adjust(p, list(memo.values()), 75, grips, pivots=pivots, track_legs=True)
                    continue
                if iteration:
                    # Include the neighboring sweeps so a crossing cannot
                    # simply slip across the next exposure during refit.
                    neighbors = {t for k, i, j, *_ in current if min(i, j) >= 8
                                 for t in range(max(0, k-2), min(k+3, len(valid)-1))
                                 if valid[t] and valid[t+1]}
                    current = [row for row in current if min(row[1:3]) < 8]
                    current.extend((t, i, j, radius, np.zeros(3))
                                   for t in sorted(neighbors) for i,j,radius in zip(*_pairs(p.s))
                                   if min(i, j) >= 8)
                print('leg sweep', iteration, 'constraints', len(current), flush=True)
                adjust(p, current, 108, grips, restarts, pivots, track_legs=True)
    airborne_refit(p, state, load, valid, grips, pivots, flight_seed, attempted, errors)
    untangle_shins(p, state, load, valid, grips, pivots)
    settle_crossings(p, errors, load, valid, state, grips, pivots)
    recover_spinning_leg(p, state, load, valid, grips, pivots, before)
    paired_refit(p, state, valid, load, grips)
    spread_refit(p, state, valid, load, grips)
    settle_posture(p, state, load, valid, grips, pivots)
    track_refit(p, state, valid, load, grips, pivots, px_gain=0. if calibrated else .85)
    slide_refit(p, state)
    heel_refit(p, state, valid, load)
    lunge_refit(p, state, valid, load, grips)
    final = state()[0]
    displacement = np.linalg.norm(final-initial, axis=-1)
    print('changed instants > 1 mm', int((displacement.max(1)>.001).sum()),
          'maximum marker adjustment mm', round(float(displacement.max()*1000), 2), flush=True)
    p.capture(output, 3)


if __name__ == '__main__':
    run(*(arg for arg in sys.argv[1:] if arg != '--calibrated'), calibrated='--calibrated' in sys.argv)
