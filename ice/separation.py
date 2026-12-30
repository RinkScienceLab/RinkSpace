"""Resolve residual swept capsule contacts with a local, length-preserving IK step.

The soft fitting loss samples five interior times. A rapid crossing can still
occur in between. Compute a time-local correction on the capture clock, before
floor settlement and reprojection. Never rotate or exchange the two blades.
"""
import numpy as np
from .skeleton import UP, center, dot, foot_shape, length, norm, unit


def _capsules(x, f, up, scale):
    _, rail, rocker = foot_shape(x[:, 15:17], f, up, scale)
    boot = rocker[:, :, 2]+.075*scale*up
    head = center(x, 3)
    top = unit(np.cross(x[:, 0]-head, x[:, 3]-x[:, 4]))
    a = np.concatenate([center(x, 11)[:, None], (head-.021*scale*top)[:, None],
                        x[:, 5:11], x[:, 11:15], boot-.055*scale*f, rail[:, :, 0]], 1)
    b = np.concatenate([center(x, 5)[:, None], (head+.026*scale*top)[:, None],
                        x[:, 7:11], x[:, 23:25], x[:, 13:17], boot+.101*scale*f, rail[:, :, 1]], 1)
    return a, b


def _pairs(scale):
    trunk, head, arm, fore, hand, thigh, shin, boot, rail = 0, 1, 2, 4, 6, 8, 10, 12, 14
    # A small clearance reserve absorbs re-projection to rigid links and
    # floating point rounding. Leave reviewed hand-to-boot contact free.
    pairs = [(arm, arm+1, .042*scale), (fore, fore+1, .035), (thigh, thigh+1, .056),
             (shin, shin+1, .046), (boot, boot+1, .050), (rail, rail+1, .007)]
    for i in range(2):
        j = 1-i
        pairs += [(fore+i, arm+j, .040*scale), (hand+i, fore+j, .031*scale),
                  (thigh+i, shin+j, .053), (shin+i, rail+j, .0365),
                  (thigh+i, boot+j, .060*scale), (shin+i, boot+j, .051*scale),
                  (thigh+i, rail+j, .044*scale), (boot+i, rail+j, .032*scale)]
        for k, radius in ((fore, .027), (hand, .018), (rail, .008), (boot, .038)):
            pairs += [(k+i, trunk, (.094+radius)*.67*scale), (k+i, head, (.074+radius)*.67*scale)]
    first, second, distance = np.array(pairs).T
    return first.astype(int), second.astype(int), distance


def _closest(a, b, c, d):
    """Closest segment parameters and directed normal, including parallel pairs."""
    u, v, w = b-a, d-c, a-c
    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    uw, vw = dot(u, w), dot(v, w)
    den = uu*vv-uv*uv
    s = np.where(den > 1.e-10*uu*vv, (uv*vw-vv*uw)/den.clip(1.e-18), 0.).clip(0., 1.)
    t = ((uv*s+vw)/vv.clip(1.e-12)).clip(0., 1.)
    s = ((uv*t-uw)/uu.clip(1.e-12)).clip(0., 1.)
    return w+u*s[..., None]-v*t[..., None], s, t


def _constraints(a, b, pairs, intervals):
    """Conservative broad phase followed by sub-frame distance minimization."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    lo, hi = np.minimum(lo[1:], lo[:-1]), np.maximum(hi[1:], hi[:-1])
    first, second, radius = pairs
    low = np.maximum(lo[intervals][:, first], lo[intervals][:, second])
    high = np.minimum(hi[intervals][:, first], hi[intervals][:, second])
    i, k = np.nonzero(norm(np.maximum(0., low-high)) < radius)
    if not len(i):
        return
    frame = intervals[i]
    left, right = first[k], second[k]
    p0 = np.stack((a[frame, left], b[frame, left], a[frame, right], b[frame, right]), 1)
    p1 = np.stack((a[frame+1, left], b[frame+1, left], a[frame+1, right], b[frame+1, right]), 1)
    # Work in a translating frame. Relative endpoint speed bounds how far
    # a separation can decrease between probes.
    delta = p1-p0
    speed = norm(delta[:, :2, None]-delta[:, None, 2:]).max((1, 2))
    t = np.linspace(0., 1., 9)[:, None]
    def at(t):
        x = p0+t[..., None, None]*delta
        return _closest(*np.moveaxis(x, -2, 0))
    gaps = norm(at(t)[0])
    j = np.flatnonzero(gaps.min(0) < radius[k]+speed/16.)
    if not len(j):
        return
    p0, delta = p0[j], delta[j]
    mid = gaps[:, j].argmin(0)/8.
    lo, hi = (mid-.125).clip(0.), (mid+.125).clip(max=1.)
    for _ in range(9):
        l, r = (2*lo+hi)/3., (lo+2*hi)/3.
        advance = norm(at(l)[0]) > norm(at(r)[0])
        lo, hi = np.where(advance, l, lo), np.where(advance, hi, r)
    t = np.stack([mid, (lo+hi)*.5])
    t = t[norm(at(t)[0]).argmin(0), np.arange(len(mid))]
    diff, s, z = at(t)
    dist = norm(diff)
    for row in np.flatnonzero(dist < radius[k[j]]):
        v = j[row]
        normal = unit(diff[row])
        if dist[row] < .002:
            # The unsigned minimum is non-differentiable at a crossing.
            # A plane separating both endpoints of the swept capsules gives
            # a consistent direction on both sides of the intersection.
            p = np.stack([p0[row], p0[row]+delta[row]])
            cloud = (p[:, :2, None]-p[:, None, 2:]).reshape(-1, 3)
            edges = (cloud[:, None]-cloud[None]).reshape(-1, 3)
            axes = unit(np.cross(edges[:, None], edges[None]).reshape(-1, 3))
            scores = (axes @ cloud.T).min(1)
            scores[norm(axes)<.9] = -np.inf
            if np.isfinite(scores).any():
                normal = axes[scores.argmax()]
        margin = float(radius[k[v]]+.0025-dot(normal, diff[row]))
        yield frame[v], left[v], right[v], t[row], s[row], z[row], normal, margin


def _untrap(rows, a, b, pairs, planes, contact):
    """A shin cannot pass through the void between plate and blade.

    Opposing unsigned normals can trap another limb between the two
    capsules of a single boot. Select the shortest way out of their joint
    swept hull. Keep the plane fixed for subsequent projection iterations.
    """
    def group(i):
        return i-2 if i >= 14 else i
    def key(i, j):
        x, y = group(i), group(j)
        return min(x, y), max(x, y)
    def sign(i, j):
        return 1. if group(i) < group(j) else -1.
    seen = {}
    for k, i, j, t, u, v, normal, depth in rows:
        if i < 12 and j < 12:
            continue
        pair = key(i, j)
        direction = sign(i, j)*normal
        neighbors = [(l, pair) for l in range(k-1, k+2)]
        if any(q in planes for q in neighbors):
            continue
        opposed = any(dot(direction, prior)<-.78 for q in neighbors for prior in seen.get(q, []))
        seen.setdefault((k, pair), []).append(direction)
        if not opposed:
            continue
        m = np.arange(1536)
        z = (m+.5)/len(m)*2.-1.
        theta = np.pi*(3.-np.sqrt(5.))*m
        r = np.sqrt(1.-z*z)
        axes = np.stack([r*np.cos(theta), r*np.sin(theta), z], 1)
        scores = np.full(len(axes), np.inf)
        for x, y, radius in zip(*pairs):
            if key(x,y) != pair:
                continue
            d = np.stack([a[k:k+2, x], b[k:k+2, x]], 1)
            e = np.stack([a[k:k+2, y], b[k:k+2, y]], 1)
            cloud = sign(x,y)*(d[:, :, None]-e[:, None]).reshape(-1, 3)
            scores = np.minimum(scores, (cloud @ axes.T).min(0)-radius)
        if contact[k:k+2, 2:].all():
            scores -= .10*abs(z)
        axis = axes[scores.argmax()]
        for l in range(k-2, k+3):
            planes[l, pair] = axis
    for k, i, j, t, u, v, normal, depth in rows:
        axis = planes.get((k,key(i, j)))
        if axis is not None:
            normal = sign(i, j)*axis
            depth = max(.008, depth)
        yield k,i,j,t,u,v,normal,depth


def _levers(segment, t):
    """Arm/leg index and influence of proximal and distal link rotations."""
    if segment < 2:
        return None, 0., 0.
    base = 2 if segment < 8 else 8
    limb = segment % 2 + (2 if base == 8 else 0)
    link = (segment-base)//2
    return limb, (t if link == 0 else 1.), (0. if not link else t if link == 1 else 1.)


def _offsets(bones, settled, limb, w1, w2, normal):
    """Project a force onto link tangents and the loaded endpoint's ice plane."""
    axes = bones[:, limb]
    def tangent(v):
        return v-dot(v, axes)[..., None]*axes
    response = tangent(np.array([w1, w2])[:, None]*normal)
    support = tangent(UP)
    denom = dot(support, support).sum(1)
    cross = dot(response, support).sum(1)
    weight = np.where(settled[:, limb], cross/denom.clip(1.e-9), 0.)
    return response-support*weight[:, None, None]


def separate(x, hands, f, up, scale, hz, movable, *, active=None, holds=None):
    """Resolve contacts in place. Optical anchors can be kept exactly fixed.

    A Gaussian time covariance spreads each minimum-norm correction over
    nearby samples. Recompute the linearization after every pass. Linked
    fingers move with their wrist. A held endpoint uses a single IK state.
    """
    n = len(x)
    if n < 2 or not np.any(movable):
        return dict(iterations=0, maximum_m=0.)
    first = np.array([5, 6, 11, 12])
    second, third = first+2, first+4
    initial = x[:, third].copy()
    wrist_offset = hands-x[:, 9:11, None]
    ids = np.arange(n) if holds is None else np.asarray(holds)
    mask = movable[:-1] | movable[1:]
    if active is not None:
        mask &= active[:-1] & active[1:]
    intervals = np.flatnonzero(mask)
    pairs = _pairs(scale)
    seg = np.stack([x[:, second]-x[:, first], x[:, third]-x[:, second]], axis=2)
    size = length(seg)
    _, _, profile = foot_shape(x[:, 15:17], f, up, scale)
    contact = np.c_[hands[..., 2].min(2) < .035*scale, profile[..., 2].min(2) < .025*scale]
    sigma = .040*hz
    planes = {}
    for iteration in range(36):
        a, b = _capsules(x, f, up, scale)
        rows = list(_constraints(a, b, pairs, intervals))
        if not rows:
            break
        # Keep the strongest constraint per pair and time neighbourhood.
        axes = unit(seg)
        dq = np.zeros_like(seg)
        used = set()
        contacts = _untrap(rows, a, b, pairs, planes, contact)
        for k, i, j, t, u, v, normal, depth in sorted(contacts, key=lambda r: -r[-1]):
            state = int(ids[k] if t < .5 else ids[k+1])
            if (state, i, j) in used:
                continue
            used.add((state, i, j))
            weight = np.exp(-.5*((ids-((1.-t)*ids[k]+t*ids[k+1]))/sigma)**2)
            subset = np.flatnonzero(movable & (weight>.001))
            changes = []
            response = 0.
            for segment, frac, axis in ((i, u, normal), (j, v, -normal)):
                limb, w1, w2 = _levers(segment, frac)
                if limb is None:
                    continue
                direction = _offsets(axes[subset], contact[subset], limb, w1, w2, axis)
                mobility = np.where(contact[subset, limb], .30, 1.)
                weighted = (weight[subset]*mobility)[:, None, None]*direction
                changes.append((limb, weighted))
                strength = (dot(weighted[:, 0], axis)*w1+dot(weighted[:, 1], axis)*w2)
                response += np.sum(strength*((subset==k)*(1.-t)+(subset==k+1)*t))
            if response > 1.e-6:
                for limb, direction in changes:
                    dq[subset, limb] += direction*(depth/response)
        # Restrict the step of any one joint to avoid overshoot from close
        # adjacent constraints, then retract both links to their spheres.
        limit = length(dq).max(axis=(1, 2), keepdims=True).clip(.007)
        moved = np.flatnonzero(movable & (abs(dq).max((1, 2, 3))>0.))
        if not len(moved):
            break
        q = seg[moved]+dq[moved]*(.007/limit[moved])
        seg[moved] = unit(q)*size[moved]
        x[moved[:, None], second] = x[moved[:, None], first]+seg[moved, :, 0]
        x[moved[:, None], third] = x[moved[:, None], second]+seg[moved, :, 1]
        hands[moved] = x[moved, 9:11, None]+wrist_offset[moved]
        x[moved, 23:25] = hands[moved, :, 9]
        # An update well outside the contact zone is identically zero.
        zone = np.flatnonzero(np.isin(ids, ids[moved]))
        intervals = np.intersect1d(np.flatnonzero(mask), np.r_[zone-1, zone])
    return dict(iterations=int(iteration), maximum_m=float(norm(x[:, third]-initial).max()))
