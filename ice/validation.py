"""Read-only, capture-clock tests. All distances are in metres."""
import numpy as np
from .axial import BACK, DEG, EXCURSION, TURN, WINDOW, outward, relative_motion
from .skeleton import LENGTHS, center, dot, norm, unit


def release_turns(f, measured, contact, rate, frames, clearance=None):
    """Test opposed steel just before release in rink coordinates.

    The subsequent pitch only selects the transition. It cannot mask the
    heading at the preceding, still-loaded endpoints. A stable supporting
    blade distinguishes a one-sided reversal from a whole-body turn.
    """
    loaded = np.asarray(contact, bool)
    if clearance is not None:
        loaded = loaded | (clearance < .006)
    look = max(1, round(.18*rate))
    window = max(1, round(WINDOW*rate))
    heading = unit(f[..., :2])
    result = []
    for leg in range(2):
        other = 1-leg
        for edge in np.flatnonzero(loaded[:-1,leg] & ~loaded[1:,leg]):
            after = np.arange(edge+1, min(len(f),edge+1+look))
            steep = after[abs(f[after,leg,2]) > .78]
            if not len(steep):
                continue
            start = max(0,edge-window)
            if not measured[start:steep[0]+1].all():
                continue
            ix = np.arange(start,edge+1)
            ix = ix[loaded[ix,leg] & (abs(f[ix,leg,2]) <= .60)]
            if len(ix) < 2:
                continue
            end = ix[-1]
            if not loaded[end,other] or abs(f[end,other,2]) > .60:
                continue
            def angle(a,b):
                return np.arccos(np.clip(dot(a,b), -1., 1.))/DEG
            split = angle(heading[end,leg], heading[end,other])
            turn = angle(heading[ix,leg], heading[end,leg])
            mate = angle(heading[ix,other], heading[end,other])
            suspect = (turn >= 110.) & (split >= 120.) & (mate < 35.)
            if not suspect.any():
                continue
            i = np.argmax(np.where(suspect,turn,-1.))
            result.append(dict(side='LR'[leg], angle_deg=float(turn[i]), split_deg=float(split),
                               source_frames=[int(frames[j]) for j in (ix[i],end,steep[0])]))
    return result


def axial_check(x, f, measured, rate, frames=None, contact=None, *, failed_frames=None):
    """Check every contiguous measured window, including windows shorter than 280 ms.

    A projected heading is tested in addition to the spatial direction if
    both endpoint directions are within asin(0.6) of level or the skate
    is loaded at both ends. The spatial test always runs, including at
    a vertical blade. No exemption by phase or by camera.
    """
    measured = np.asarray(measured, bool)
    n = len(measured)
    if (not measured.any() or not np.isfinite(x[measured]).all()
            or not np.isfinite(f[measured]).all() or rate <= 0):
        raise ValueError('Missing or non-finite measured poses')
    if frames is None:
        frames = np.arange(n)
    ankle, direction = relative_motion(x, f)
    horizontal = unit(direction[..., :2])
    twist = outward(x[measured], f[measured])
    if not np.isfinite(twist).all():
        raise ValueError('Non-finite axial angle')
    violations = int((abs(twist) > BACK+1.e-10).sum())
    if failed_frames is not None:
        # Optional diagnostic output. Include every offending sample and
        # interval, even those hidden by a larger overlapping peak.
        failed_frames[:] = False
        failed_frames[measured] = (abs(twist) > BACK+1.e-10).any(axis=1)
    holes = np.r_[0, np.cumsum(~measured)]
    worst = np.zeros((n, 2))
    end = np.zeros((n, 2), int)
    count = total = 0
    projected_only = 0
    min_pitch, max_spatial = np.pi/2, 0.
    least_steep = largest_spatial = limiting = None
    def example(i, side, j, spatial, heading):
        return dict(side='LR'[side], start_u=int(i), end_u=int(j),
                    source_frames=[int(frames[i]), int(frames[j])],
                    ankle_m=float(norm(ankle[j, side]-ankle[i, side])),
                    pitch_deg=(np.arcsin(np.clip(f[[i, j], side, 2], -1., 1.))/DEG).tolist(),
                    loaded=contact[[i, j], side].astype(bool).tolist() if contact is not None else None,
                    spatial_deg=float(np.arccos(np.clip(spatial, -1., 1.))/DEG),
                    horizontal_deg=float(np.arccos(np.clip(heading, -1., 1.))/DEG))
    far = int(np.floor(rate*WINDOW+1.e-8))
    for step in range(1, min(n, far+1)):
        ok = holes[step+1:] == holes[:-step-1]
        moved = norm(ankle[step:]-ankle[:-step])
        test = ok[:, None] & (moved < EXCURSION)
        if not test.any():
            continue
        spatial = dot(direction[step:], direction[:-step])
        heading = dot(horizontal[step:], horizontal[:-step])
        elevation = np.maximum(abs(f[step:, :, 2]), abs(f[:-step, :, 2]))
        resolved = elevation <= .60
        if contact is not None:
            resolved |= contact[step:] & contact[:-step]
        # The horizontal projection of a lifted toe can turn through pi
        # while the blade itself turns only a few degrees. Document every
        # such threshold crossing, including the least steep case.
        steep = test & ~resolved & (heading <= np.cos(TURN)) & (spatial > np.cos(TURN))
        if steep.any():
            projected_only += int(steep.sum())
            i, j = np.nonzero(steep)
            k = np.argmin(elevation[i, j])
            peak = float(np.arcsin(np.clip(elevation[i[k], j[k]], 0., 1.)))
            if least_steep is None or peak < min_pitch:
                min_pitch = peak
                a = i[k], j[k]
                least_steep = example(*a, a[0]+step, spatial[a], heading[a])
            k = np.argmin(spatial[i, j])
            angle = float(np.arccos(np.clip(spatial[i[k], j[k]], -1., 1.)))
            if largest_spatial is None or angle > max_spatial:
                max_spatial = angle
                a = i[k], j[k]
                largest_spatial = example(*a, a[0]+step, spatial[a], heading[a])
        cosine = np.where(resolved, np.minimum(spatial, heading), spatial)
        angle = np.arccos(np.clip(cosine, -1., 1.))
        total += int(test.sum())
        count += int((test & (angle >= TURN)).sum())
        if failed_frames is not None:
            for start in np.flatnonzero((test & (angle >= TURN)).any(axis=1)):
                failed_frames[start:start+step+1] = True
        if limiting is None or angle[test].max() > worst.max():
            a = np.unravel_index(np.argmax(np.where(test, angle, -1.)), angle.shape)
            limiting = example(*a, a[0]+step, spatial[a], heading[a])
        update = test & (worst[:-step] < angle)
        worst[:-step][update] = angle[update]
        end[:-step][update] = np.nonzero(update)[0]+step

    episodes = []
    for side in range(2):
        # Group overlapping peak windows for this foot, one peak per start.
        # Using every possible end here could merge entry and exit reversals
        # across an intervening hold. All failed windows count toward the gate.
        last = -1
        for i in np.flatnonzero(worst[:, side] >= TURN):
            j = end[i, side]
            a = float(worst[i, side]/DEG)
            record = dict(side='LR'[side], start_u=int(i), end_u=int(j),
                          source_frames=[int(frames[i]), int(frames[j])],
                          angle_deg=a, ankle_m=float(norm(ankle[j, side]-ankle[i, side])))
            if i > last:
                episodes.append(record)
            elif a > episodes[-1]['angle_deg']:
                episodes[-1] = record
            last = max(last, j)
    return dict(passed=(not count and not violations), observations=int(measured.sum()),
                outward_range_deg=[float(twist.min()/DEG), float(twist.max()/DEG)],
                back_limit_deg=round(BACK/DEG), back_samples=violations,
                window_s=WINDOW, ankle_limit_m=EXCURSION, turn_limit_deg=round(TURN/DEG),
                tested_windows=total, maximum_turn_deg=float(worst.max()/DEG),
                limiting_window=limiting,
                projected_only=dict(windows=projected_only,
                    minimum_peak_pitch_deg=min_pitch/DEG if projected_only else None,
                    maximum_spatial_deg=max_spatial/DEG if projected_only else None,
                    least_steep=least_steep, largest_spatial=largest_spatial,
                    loaded_endpoints_checked=contact is not None),
                anomalous_windows=count, anomalous_turns=len(episodes), episodes=episodes)


def upright_sides(d):
    """Eligible sides of each measured upright stance, including double support."""
    flat = ((d['clearance'] < .005) & (np.abs(d['pitch']) < 10)
            & (np.abs(d['roll']) < 18) & (d['knee'] < 18))
    measured = d['capture_ok'] & (d['camera_count'] > 0) & (d['trunk_tilt'] < 12)
    return measured[:, None] & flat


def upright_glide(d):
    return upright_sides(d).any(1)


def _intersection(a, b, offset, confidence):
    """Signed height discrepancy above the plan intersection of two rays."""
    det = np.cross(a, b)[:, 2]
    # Nearly parallel rays amplify a small image error without bound.
    keep = (confidence > .64) & (abs(det) > .4)
    det = np.where(keep, det, 1.)
    s = np.cross(offset, b)[:, 2]/det
    t = np.cross(offset, a)[:, 2]/det
    good = keep & (s > 0) & (t > 0)
    if good.any():
        error = s*a[:, 2]-t*b[:, 2]-offset[2]
        return dict(joints=np.flatnonzero(good).tolist(), height_delta_m=error[good].tolist())


def _adjacent(idx, u, names, eye, rays, weight):
    """Extrapolate angular motion by half a capture across a fixed-camera cut."""
    records = []
    for i in np.flatnonzero(names[1:] != names[:-1]):
        if i < 2 or i+3 >= len(u):
            continue
        span = slice(i-2, i+4)
        if not (np.all(np.diff(idx[span]) == 1) and np.all(np.diff(u[span]) == 1)):
            continue
        steps = np.arange(3)
        samples = np.stack([i-steps, i+1+steps])
        if (np.any(names[samples] != names[samples[:, :1]])
                or np.max(abs(eye[samples]-eye[samples[:, :1]])) > 1.e-4):
            continue
        # Linear least-squares estimate at t=0 from t=.5,1.5,2.5.
        near, middle, far = rays[samples].transpose(1, 0, 2, 3)
        a, b = unit(13.*near+4.*middle-5.*far)
        result = _intersection(a, b, eye[i+1]-eye[i], weight[span].min(axis=0))
        if result:
            records.append(dict(u=[int(u[i]), int(u[i+1])],
                                cameras=[str(names[i]), str(names[i+1])], **result))
    return records


def view_heights(d, principal):
    """Post-fit diagnostics, in metres. Never used as calibration objectives.

    Single-view height needs horizontal depth, here taken from the fitted
    ear midpoint. The simultaneous check instead intersects two *observed*
    rays in plan without using any body or trajectory estimate.
    """
    take = d['view_to_capture']
    idx = np.flatnonzero(d['camera_ok'] & d['capture_ok'][take] & (d['camera_count'][take] > 0))
    names, u = d['camera_name'][idx], take[idx]
    xy = d['image_observation'][idx, :17].astype(float)
    weight = d['image_weight'][idx, :17]
    eye = d['camera_centre'][idx]
    delta = xy-principal
    radial = 1.+d['camera_distortion'][idx, None]*dot(delta, delta)*1.e-6
    xy_unit = delta/(radial*d['camera_focal'][idx, None])[..., None]
    rays = np.concatenate([xy_unit, np.ones_like(xy_unit[..., :1])], axis=-1)
    rays = unit(np.einsum('nji,nkj->nki', d['camera_R'][idx], rays))
    ear = center(d['body'], 3)[u]
    v = rays[:, 3:5]
    planar = dot(v[..., :2], v[..., :2])
    depth = dot(ear[:, None, :2]-eye[:, None, :2], v[..., :2])/np.maximum(planar, 1.e-9)
    height = eye[:, 2]+(depth*v[..., 2]).mean(1)
    valid = (upright_glide(d)[u] & (weight[:, 3:5] > 0).all(1)
             & (planar > .01).all(1) & (depth > 0).all(1) & np.isfinite(height))
    single = {}
    for name in np.unique(names[valid]):
        keep = valid & (names == name)
        single[str(name)] = dict(n=int(keep.sum()),
            ray_ear_p90_m=float(np.percentile(height[keep], 90)),
            fit_ear_p90_m=float(np.percentile(ear[keep, 2], 90)))

    pairs = []
    for t in np.flatnonzero(np.bincount(u) == 2):
        i, j = np.flatnonzero(u == t)
        result = _intersection(rays[i], rays[j], eye[j]-eye[i], np.minimum(weight[i], weight[j]))
        if result:
            pairs.append(dict(u=int(t), cameras=[str(names[i]), str(names[j])], **result))
    return dict(views=single, simultaneous=pairs,
                adjacent=_adjacent(idx, u, names, eye, rays, weight))


def proportions(d, scale, *, trunk_m=None):
    """Report an upright ear-height proxy under a constant boot correction.

    The vertex above the ear midpoint and the added standing height of the
    skate are model assumptions. Neither is fitted to a published biography.
    """
    good = d['capture_ok'] & (d['camera_count'] > 0)
    upright = upright_glide(d)
    x = d['body']
    neck = norm(center(x, 3)-center(x, 5))[good]
    trunk = norm(center(x, 5)-center(x, 11))[upright]
    ear = center(x, 3)[upright, 2]
    spread = np.diff(np.percentile(neck, [2, 98]))[0]
    trunk_ref = float(trunk_m) if trunk_m is not None else LENGTHS['trunk']*scale
    def cm(x, q):
        return float(100*np.percentile(x, q)) if len(x) else None
    return dict(neck_p98_p2_cm=float(spread*100.), upright_frames=int(upright.sum()),
                upright_barefoot_proxy_cm=cm(ear+(.120-.065)*scale, 90),
                trunk_stretch_p50_cm=cm(trunk-trunk_ref, 50),
                trunk_stretch_p90_cm=cm(trunk-trunk_ref, 90),
                trunk_stretch_max_cm=cm(trunk-trunk_ref, 100))


def motion_diagnostics(d, rate):
    """Read-only, fixed-time comparisons independent of the fitting masks.

    In the rotating shoulder frame a constant lateral offset or uniform
    movement makes no contribution to the neck midpoint discrepancy. The
    glide mask uses published support and velocity, never the angle being
    scored. Keep forward and backward travel equivalent.
    """
    from scipy.ndimage import minimum_filter1d
    def percentile(v, q):
        return float(np.percentile(v, q)) if len(v) else None
    good = d['capture_ok'] & (d['camera_count'] > 0)
    x = d['body'].astype(float)
    up = unit(center(x, 5)-center(x, 11))
    lateral = x[:, 5]-x[:, 6]
    lateral = unit(lateral-dot(lateral, up)[:, None]*up)
    offset = dot(center(x, 3)-center(x, 5), lateral)
    k = max(1, round(.04*rate))
    measured = minimum_filter1d(good, 2*k+1, mode='constant')[k:-k]
    shift = offset[k:-k]-.5*(offset[:-2*k]+offset[2*k:])
    shear = abs(shift[measured])*1000.
    f = d['forward'].astype(float)
    twist = outward(x, f)
    delta = np.diff(twist, axis=0)[good[1:] & good[:-1]]
    spin = abs(np.angle(np.exp(1j*delta)))*rate/DEG
    velocity = d['blade_velocity'][..., :2].astype(float)
    speed = norm(velocity)
    moving = good & np.isin(d['phase'], [1, 5]) & (abs(d['rps']) < .75)
    eligible = (moving[:, None] & d['contact'] & (abs(d['pitch']) < 12.)
                & (abs(d['roll']) < 55.) & (speed > 1.2))
    stable = minimum_filter1d(eligible, 2*k+1, axis=0, mode='constant')[k:-k]
    stable &= abs(speed[2*k:]-speed[:-2*k]) < 2*k/rate*6.
    aligned = abs(dot(unit(velocity), unit(f[..., :2])))[k:-k][stable]
    error = np.arccos(aligned.clip(0., 1.))/DEG
    return dict(half_window_s=round(k/rate, 6), neck_samples=len(shear),
                neck_lateral_p98_mm=percentile(shear, 98),
                axial_rate_p98_dps=percentile(spin, 98), glide_samples=len(error),
                glide_median_deg=percentile(error, 50), glide_p90_deg=percentile(error, 90))


def pelvis_check(x, measured, frames):
    """The hip line must span a plane with the trunk, even in a deep spiral."""
    sel = np.flatnonzero(measured)
    if not len(sel):
        raise ValueError('No calibrated pelvis samples')
    body = x[sel]
    lateral = body[:, 11]-body[:, 12]
    trunk = center(body, 5)-center(body, 11)
    magnitude = norm(trunk)*norm(lateral)
    if not np.isfinite(magnitude).all() or (magnitude < 1.e-8).any():
        raise ValueError('Degenerate pelvis or trunk')
    alignment = abs(dot(lateral, trunk))/magnitude
    # Use the same shoulder-to-hip skew criterion as the initial restart.
    # A separating constraint applied later must not reintroduce the fault.
    worst = int(sel[np.argmax(alignment)])
    count = int((alignment > .74).sum())
    return dict(passed=not count, collapsed=count, limit=.74,
                maximum_abs_cosine=float(alignment.max()),
                u=worst, source_frame=int(frames[worst]))


def exported_axial(d, rate, scale):
    """Check both short turns and a longer collapse of opposed glides."""
    from .depth import spread_breaks
    good = d['capture_ok'] & (d['camera_count'] > 0)
    x, f = d['body'].astype(float), d['forward'].astype(float)
    src, support = d['primary_source'], d['contact']
    result = axial_check(x, f, good, rate, src, support)
    result['release_turns'] = release_turns(f, good, support, rate, src, d.get('clearance'))
    result['passed'] = result['passed'] and not result['release_turns']
    result['pelvis'] = pelvis_check(x, good, src)
    result['motion'] = motion_diagnostics(d, rate)
    if 'lunge_contact' in d:
        restored = d['lunge_contact']
        if (restored.dtype.kind != 'b' or restored.shape != support.shape
                or (restored & ~(support & good[:, None])).any()):
            raise ValueError('Refitted contact outside a measured supporting interval')
        gap = d['clearance'][restored]
        if not np.isfinite(gap).all() or np.any(gap > .006):
            raise ValueError('Refitted contact has lost the ice')
        result['lunge_contact'] = dict(samples=int(restored.sum()), maximum_gap_m=float(gap.max(initial=0.)))
    travel = good & np.isin(d['phase'], [1, 5])
    repeats = []
    for j, rows, _ in spread_breaks(x, f, support, travel, rate, scale):
        ends = rows[[0, -1]]
        repeats.append(dict(side='LR'[j], u=ends.tolist(), source_frames=src[ends].tolist(),
                            observed=int(len(rows))))
    result['spread_breaks'] = repeats
    result['passed'] = result['passed'] and result['pelvis']['passed'] and not repeats
    return result


def check_pose(path, scale):
    with np.load(path, allow_pickle=False) as d:
        rate = 1./np.median(np.diff(d['time']))
        axial = exported_axial(d, rate, scale)
        size = proportions(d, scale)
    return axial, size


def continuation_geometry(x, forward, contact, frames, rate, a, b, hands=None):
    """Check playback only, with one measured anchor on each available side.

    Every time window here contains a continuation sample. These counts
    never enter the measured axial or stature statistics.
    """
    n = len(x)
    if not 0 <= a <= b < n or (a == 0 and b+1 == n):
        raise ValueError('Expected an anchored continuation')
    start, stop = max(0, a-1), min(n, b+2)
    section = slice(start, stop)
    body = x[section]
    anchors = [i-start for i in (a-1, b+1) if 0 <= i < n]
    links = np.c_[norm(center(body, 3)-center(body, 5)),
                  norm(center(body, 5)-center(body, 11)),
                  norm(body[:, 5:9]-body[:, 7:11]),
                  norm(body[:, 11:15]-body[:, 13:17])]
    if hands is not None:
        h = hands[section]
        child = np.arange(1, 21)
        parent = np.where(child % 4 == 1, 0, child-1)
        fingers = norm(h[:, :, child]-h[:, :, parent])
        links = np.c_[links, fingers.reshape(len(h), -1)]
    low, high = links[anchors].min(0), links[anchors].max(0)
    deviation = float(np.max(np.maximum(low-links, links-high)))
    check = axial_check(body, forward[section], np.ones(len(body), bool), rate,
                        frames[section], contact[section])
    pelvis = pelvis_check(body, np.ones(len(body), bool), frames[section])
    return dict(link_range_excess_m=deviation, anomalous_turns=check['anomalous_turns'],
                back_samples=check['back_samples'], maximum_turn_deg=check['maximum_turn_deg'],
                pelvis=pelvis, passed=check['passed'] and pelvis['passed'] and deviation < .001)


def braking_check(root, velocity, good, knees, rate, scale, anchor, rest, opening):
    """A decreasing speed alone cannot detect a slide in the wrong direction.

    Inspect the end of the measured run separately from the illustrative
    trajectory. A sustained low knee slide can be nearly end-on to a camera.
    Compare its incoming displacement with the outgoing glide as well as
    checking each continued step against the actual boundary velocity.
    """
    sign = -1 if opening else 1
    body = root[anchor::sign, :2]
    travel = sign*(body[-1]-body[0])
    v = velocity[anchor, :2]
    speed = norm(v)
    steps = sign*np.diff(body, axis=0)*rate
    backwards = max(0., -float((steps @ unit(v)).min()))
    hold = bool((rest-anchor)*sign <= 0 or (opening and speed < .4))
    advance = float(norm(body-body[0]).max())
    incoming, alignment = None, None
    sustained = False
    if not opening and not hold:
        n = round(.4*rate)
        if anchor >= n and good[anchor-n:anchor+1].all():
            approach = root[anchor, :2]-root[anchor-n, :2]
            incoming = float(norm(approach))
            if incoming > .01 and norm(travel) > .001:
                alignment = float(dot(unit(approach), unit(travel)))
                sustained = bool(incoming > .09*scale and knees[anchor-n:anchor+1].all(0).any())
    return dict(fixed_anchor=hold, maximum_travel_m=advance, backward_speed_mps=backwards,
                measured_approach_m=incoming, approach_cosine=alignment, knee_slide=sustained,
                passed=bool(backwards < .002 and (not hold or advance < 1.e-5)
                            and (not sustained or alignment >= 0.)))


def board_hold_check(hands, measured, hold, stop, dimensions, top):
    """A reviewed support stays close to the rim and outside the measurement mask."""
    first = hold['start_u']
    if (hold['hand'] not in ('L', 'R') or not 0 <= first <= stop < len(hands)
            or measured[first:stop+1].any() or hold.get('inferred') is not True):
        raise ValueError('Board hold lies outside the unmeasured finish')
    hand = hands[first:stop+1, 'LR'.index(hold['hand'])].astype(float)
    r = dimensions[2]
    box = .5*np.asarray(dimensions[:2])-r
    inside = r-norm(np.maximum(abs(hand[..., :2])-box, 0.))
    gap = float(np.hypot(inside, hand[..., 2]-top).min(1).max())
    drift = float(norm(hand[:, 0]-hand[:1, 0]).max())
    return dict(maximum_edge_gap_m=gap, wrist_drift_m=drift,
                passed=bool(gap <= .02 and drift <= .005 and inside.min() >= -1.e-5))


def rink_check(d, shown, dimensions, height):
    """Separate hands reaching above the rail from passage through a board."""
    from .continuation import outside
    if height is None or not np.isfinite(height) or height <= 0.:
        raise ValueError('Missing vertical reference for the boards')
    below = above = 0.
    count = 0
    low = np.inf
    for name in ('body', 'hand', 'rocker', 'centre'):
        points = d[name][shown]
        z = points[..., 2]
        excess = outside(points[..., :2], dimensions)
        low = min(low, float(z.min()))
        below = max(below, float(excess[z <= height].max(initial=0.)))
        high = excess[z > height]
        above = max(above, float(high.max(initial=0.)))
        count += int((high >= 1.e-5).sum())
    return dict(wall_top_m=height, minimum_z_m=low, outside_below_rim_m=below,
                overhang_m=above, overhang_markers=count, passed=(below < 1.e-5 and low >= -1.e-5))


def delivery(folder):
    """Independently tie the display range, clocks and hard gates to disk."""
    import json
    from .continuation import CLOSEUP, INFERRED_LEGS, outside
    read = lambda name: json.loads((folder/name).read_text(encoding='utf-8-sig'))
    meta, summary = read('meta.json'), read('results/summary.json')
    schema = read('results/schema.json')
    w = summary['display_window']
    cut = meta['cut_review']
    if (schema['version'] != 2 or w != schema['display_window'] or not w
            or not meta['clip_sha256'] == w['clip_sha256'] == cut['sha256'] == schema['source_sha256']):
        raise ValueError('Missing or stale display window')
    first, last = meta['source_slice_s']
    times = [max(first, cut['first_motion_source_s']-1.), min(last, cut['finish_source_s']+1.)]
    if w['source_s'] != times or not np.allclose(np.asarray(times)-first, w['clip_s'], atol=1.e-7, rtol=0.):
        raise ValueError('Incorrect padding or clip bounds')
    with np.load(folder/'results/pose.npz', allow_pickle=False) as d:
        u = d['view_to_capture']
        good = d['capture_ok']
        n = len(good)
        cameras = np.bincount(u[d['camera_ok']], minlength=n)
        closeup = (d['capture_flags'] & CLOSEUP) != 0
        if (not np.array_equal(d['camera_count'], cameras)
                or not np.array_equal(good, cameras > 0)
                or good[closeup].any() or not closeup[u[~d['camera_ok']]].all()):
            raise ValueError('Measured and illustrative samples were mixed')
        pts = d['pts']
        source = first+pts-pts[0]
        frames = np.flatnonzero((source >= times[0]-.001) & (source <= times[1]+.001))
        ends = frames[[0, -1]]
        if (w['clip_frames'] != ends.tolist()
                or w['source_frames'] != (ends+meta['source_frame_interval'][0]).tolist()
                or w['u'] != u[d['source_to_view'][ends]].tolist()):
            raise ValueError('Source and capture clocks disagree')
        for key in ('first_motion', 'finish'):
            f = int(np.argmin(abs(source-cut[key+'_source_s'])))
            if (cut[key+'_source_s'] != w[key+'_source_s']
                    or w[key+'_u'] != u[d['source_to_view'][f]]):
                raise ValueError('Wrong capture for reviewed '+key)
        rate = float(schema['uniform_hz'])
        x, f = d['body'].astype(float), d['forward'].astype(float)
        axial = exported_axial(d, rate, summary['body_scale'])
        bound_trunk = ((schema.get('entity_binding') or {}).get('segments_m') or {}).get('trunk')
        size = proportions(d, summary['body_scale'], trunk_m=bound_trunk)
        size.update(view_heights(d, schema['camera_principal_px']))
        size['passed'] = bool(size['neck_p98_p2_cm'] <= 1.5 and size['upright_frames']
                              and size['trunk_stretch_max_cm'] <= 1.5)
        start, end = w['u']
        shown = slice(start, end+1)
        if (w['u'] != [w['u_display_start'], w['u_display_end']]
                or not d['pose_available'][shown].all()):
            raise ValueError('Incomplete display clock')
        fields = ('body', 'hand', 'forward', 'up', 'rocker', 'centre', 'blade', 'clearance')
        missing = sum(int((~np.isfinite(d[k][shown])).sum()) for k in fields)
        root, velocity = d['centre'].astype(float), d['velocity'].astype(float)
        regions = []
        dims = schema['rink_length_width_radius_m']
        height = schema['wall_top_m']
        if dims != summary['rink_length_width_radius_m'] or height != summary['wall_top_m']:
            raise ValueError('Published rink geometry differs')
        if meta.get('links', {}).get('venue'):
            venue = read(meta['links']['venue'])
            if (venue['venue_id'] != meta['venue_id'] or venue['wall_top_m'] != height
                    or not np.allclose(dims, venue['dimensions_m'], atol=1.e-5, rtol=0.)):
                raise ValueError('Published rink does not match the venue')
        rink = rink_check(d, shown, dims, height)
        claimed = np.zeros(n, bool)
        contact, frames, knees = d['contact'], d['primary_source'], d['knee_ice']
        for span in w['continuations']:
            a, b = span['u']
            rows = np.arange(a, b+1)
            anchors = [i for i in (a-1, b+1) if 0 <= i < n]
            kind = 'opening' if a == 0 else ('ending' if b == n-1 else 'interior')
            count = max(0, min(b, end)-max(a, start)+1)
            if (not 0 <= a <= b < n or kind != span['kind']
                    or anchors != span['anchors_u'] or not good[anchors].all()
                    or claimed[rows].any() or count != span['display_samples']
                    or not np.isclose(count/rate, span['display_s'])):
                raise ValueError('Incorrect continuation bounds or anchors')
            claimed[rows] = True
            pose = continuation_geometry(x, f, contact, frames, rate, a, b, d['hand'])
            low = min(float(d[k][rows, ..., 2].min()) for k in ('body', 'hand', 'rocker'))
            excess = max(float(outside(d[k][rows, ..., :2], dims).max())
                         for k in ('body', 'hand', 'rocker', 'centre'))
            stationary = ((rows <= w['first_motion_u']) if span['kind'] == 'opening'
                          else (rows >= w['finish_u']) if span['kind'] == 'ending'
                          else np.zeros(len(rows), bool))
            if (span['kind'] == 'interior' and a <= w['first_motion_u'] <= b
                    and norm(velocity[a-1]) < .4):
                stationary = rows <= w['first_motion_u']
            drift = max((float(np.ptp(d[k][rows[stationary]], axis=0).max())
                         for k in ('body', 'hand', 'rocker', 'centre') if stationary.any()), default=0.)
            errors = []
            marker_steps = []
            for i in span['anchors_u']:
                side = 1 if i < a else -1
                step = (root[i+side, :2]-root[i, :2])*rate*side
                errors.append(float(norm(step-velocity[i])))
                marker_steps.append(max(float(norm(d[k][i+side]-d[k][i]).max())
                                        for k in ('body', 'hand', 'rocker')))
            # A rigid, vertically translated whole body could pass both
            # the horizontal-velocity and segment-length checks. In a
            # cropped bridge between low supports check the support class.
            hip = center(x, 11)[:, 2]
            low_hip = .53*summary['body_scale']
            hidden_low = (kind == 'interior' and np.all(hip[anchors] < low_hip)
                          and np.all(d['capture_flags'][rows] & INFERRED_LEGS))
            pose.update(low_support_bridge=bool(hidden_low),
                        hip_range_m=[float(hip[rows].min()), float(hip[rows].max())],
                        boundary_max_marker_step_m=marker_steps)
            if hidden_low and hip[rows].max() >= low_hip:
                pose['passed'] = False
            # Include the boundary chord. Inspect an opening in reverse,
            # moving from the first measurement toward the stationary hold.
            seq = root[max(a-1, 0):b+2, :2]
            if span['kind'] == 'opening':
                seq = seq[::-1]
            v = np.diff(seq, axis=0)*rate
            peak = float(norm(np.diff(v, axis=0)).max(initial=0.)*rate)
            # The two measured tangents of an interior bridge need not
            # represent a stop. Float32 positions allow sub-mm/s jitter.
            gain = (float(np.diff(norm(v)).max(initial=0.))
                    if span['kind'] != 'interior' else None)
            braking = None
            if kind != 'interior':
                opening = kind == 'opening'
                rest = w['first_motion_u' if opening else 'finish_u']
                braking = braking_check(root, velocity, good, knees, rate, summary['body_scale'],
                                         anchors[0], rest, opening)
            regions.append(dict(**span, playback=pose, braking=braking, minimum_z_m=low, outside_m=excess,
                                maximum_acceleration_mps2=peak, slide_speed_increase_mps=gain,
                                stationary_drift_m=drift, boundary_velocity_error_mps=errors))
        if not np.array_equal(claimed, closeup):
            raise ValueError('Continuation flags differ from the display manifest')
        display = dict(u=w['u'], samples=end-start+1, nonfinite=missing, regions=regions, rink=rink)
        if ('board_hold' in w) != ('board_hold' in cut):
            raise ValueError('Board hold differs from review')
        if 'board_hold' in cut:
            hold = w['board_hold']
            expected = cut['board_hold']
            exposure = int(np.argmin(abs(source-expected['start_source_s'])))
            if (hold['hand'] != expected['hand'] or hold['start_source_s'] != expected['start_source_s']
                    or hold['start_u'] != u[d['source_to_view'][exposure]]):
                raise ValueError('Incorrect board hold source or capture')
            check = board_hold_check(d['hand'], good, hold, w['finish_u'], dims, height)
            if not check['passed']:
                raise ValueError('Hand leaves the board during reviewed support')
            display['board_hold'] = check
        display['passed'] = not missing and rink['passed'] and all(r['playback']['passed']
            and r['minimum_z_m'] >= -1.e-5 and r['outside_m'] < 1.e-5
            and r['stationary_drift_m'] < 1.e-5 and max(r['boundary_velocity_error_mps']) < .41
            and (r['braking'] is None or r['braking']['passed'])
            and (r['slide_speed_increase_mps'] is None or r['slide_speed_increase_mps'] < .002)
            for r in regions)
    return dict(axial=axial, proportions=size, display=display)
