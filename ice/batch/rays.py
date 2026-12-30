"""Repeat the camera-only comparison from the two exchanged poses.

Use the reviewed capture clock for both geometries and freeze all image
measurements, stance offsets and depth proxies to the original solve.
Nothing in this module is an input to either fit.
"""
import numpy as np

from . import load
from ..skeleton import center, dot, norm, unit
from ..validation import _adjacent


def _rays(camera, pixels, ix):
    """Backproject a point or a set of points per view, including radial distortion."""
    delta = pixels - camera['principal']
    radial = dot(delta, delta)*1.e-6
    k = camera['camera_distortion'][ix].reshape(-1, 1)
    f = camera['camera_focal'][ix].reshape(-1, 1)
    z = ((1.+k*radial.reshape(len(ix), -1))*f).reshape(radial.shape)
    image = np.concatenate([delta/z[..., None], np.ones_like(z[..., None])], axis=-1)
    return np.einsum('nji,n...j->n...i', camera['camera_R'][ix], image)


def _ear_height(camera, ix, ear, foot_px, foot, offset):
    eye = camera['camera_centre'][ix]
    a = _rays(camera, foot_px, ix)
    b = _rays(camera, ear, ix)
    point = a*((foot[:, 2]-eye[:, 2])/a[:, 2])[:, None]+offset
    depth = dot(point[:, :2], b[:, :2])/dot(b[:, :2], b[:, :2])
    return 100.*(eye[:, 2]+b[:, 2]*depth)


def _upright(old, new, good, flat):
    ix = np.flatnonzero(good & flat.any(1) & (old['trunk_tilt'][old['view_to_capture']] < 12.))
    if not len(ix):
        return {}
    u = old['view_to_capture'][ix]
    # Project the same baseline rocker midpoint into the original image.
    foot = old['rocker'][u, flat[ix].argmax(1), 2].astype(float)
    delta = center(old['body'][u], 3)-foot
    ear = center(old['image_observation'][ix], 3)
    point = np.einsum('nij,nj->ni', old['camera_R'][ix], foot-old['camera_centre'][ix])
    xy = point[:, :2]*old['camera_focal'][ix, None]/point[:, 2:]
    k = old['camera_distortion'][ix]
    factor = 2./(1.+np.sqrt((1.-4.*k*dot(xy, xy)*1.e-6).clip(.01)))
    pixels = old['principal']+xy*factor[:, None]
    a, b = [_ear_height(c, ix, ear, pixels, foot, delta) for c in (old, new)]
    names = new['camera_name'][ix]
    result = {}
    for name in np.unique(names):
        use = names == name
        result[str(name)] = dict(n=int(use.sum()), p90_before=np.percentile(a[use], 90),
                                 p90_after=np.percentile(b[use], 90),
                                 median_change=np.median(b[use]-a[use]))
    return result


def _foot_cuts(old, new, good, loaded):
    """Independent foot and ear detections, extrapolated to the half-frame cut."""
    leg = (old['blade_weight']*loaded).argmax(1)
    row = np.arange(len(good))
    ix = np.flatnonzero(good & (old['image_weight'][:, 3:5].min(1) > .4)
                        & (old['blade_weight'][row, leg] > .48) & loaded[row, leg])
    if not len(ix):
        return
    u = old['view_to_capture'][ix]
    foot = old['rocker'][u, leg[ix]][:, [0, 4]].mean(1).astype(float)
    delta = center(old['body'][u].astype(float), 3)-foot
    ear = center(old['image_observation'][ix].astype(float), 3)
    pixels = old['blade_observation'][ix, leg[ix]].mean(1).astype(float)
    heights = np.stack([_ear_height(c, ix, ear, pixels, foot, delta) for c in (old, new)], axis=-1)
    names, take = new['camera_name'], new['view_to_capture']
    cuts = (names[1:] != names[:-1]) & good[1:] & good[:-1] & (np.diff(take) == 1)
    for i in np.flatnonzero(cuts):
        t = take[ix]-(take[i]+.5)
        estimates = []
        for label in names[i:i+2]:
            keep = (names[ix] == label) & (abs(t) < 5)
            if keep.sum() < 3 or min(abs(t[keep])) > 1.5:
                break
            values = np.column_stack([np.ones(keep.sum()), t[keep]])
            estimates.append(np.linalg.lstsq(values, heights[keep], rcond=None)[0][0])
        if len(estimates) == 2:
            yield dict(cut=int(new['view_to_source'][i+1]), pair='-'.join(names[i:i+2]),
                       ear_change_cm=(estimates[1]-estimates[0]).tolist())


def _simultaneous(a, b, offset):
    cross = np.cross(a, b)
    distance = abs(dot(offset, cross))/np.maximum(norm(cross), 1.e-9)
    det = cross[:, 2]
    stable = abs(det) > .4
    divisor = np.where(stable, det, 1.)
    s = np.cross(offset, b)[:, 2]/divisor
    t = np.cross(offset, a)[:, 2]/divisor
    dz = abs(s*a[:, 2]-t*b[:, 2]-offset[2])
    return distance, dz, stable & (s > 0) & (t > 0)


def _score(rows):
    # Fix the plan-intersection selection to the original cameras.
    def stats(x):
        return np.percentile(100.*x, [50, 90], axis=0).round(3).tolist() if len(x) else None
    stable = np.array([r[3] for r in rows], bool)
    return dict(frames=len({r[0] for r in rows}), n=len(rows), all_cm=stats(np.array([r[4] for r in rows])),
                valid_z=int(stable.sum()), z_cm=stats(np.array([r[5] for r in rows])[stable]))


def _joint_cuts(name, old, new, valid):
    ix = np.flatnonzero(valid)
    u = new['view_to_capture'][ix]
    labels = new['camera_name'][ix]
    xy = old['image_observation'][ix, :17].astype(float)
    w = old['image_weight'][ix, :17]
    eyes = [d['camera_centre'][ix] for d in (old, new)]
    rays = [unit(_rays(d, xy, ix)) for d in (old, new)]

    def adjacent(eye, ray):
        cuts = _adjacent(ix, u, labels, eye, ray, w)
        return {(c['u'][1], '-'.join(c['cameras']), k): 100.*z for c in cuts
                for k, z in zip(c['joints'], c['height_delta_m'])}
    a, b = [adjacent(*args) for args in zip(eyes, rays)]
    frames = dict(zip(u, new['view_to_source'][ix]))
    matched = [dict(program=name, frame=int(frames[t]), pair=pair, marker=k,
                    z=[a[t, pair, k], b[t, pair, k]])
               for t, pair, k in a if (t, pair, k) in b]

    shared = []
    for t in np.flatnonzero(np.bincount(u) == 2):
        i, j = np.flatnonzero(u == t)
        first, last = [_simultaneous(r[i], r[j], eye[j]-eye[i]) for r, eye in zip(rays, eyes)]
        for k in np.flatnonzero(np.minimum(w[i], w[j]) > .64):
            shared.append(((name, t), '/'.join(labels[[i, j]]), k, first[2][k],
                           (first[0][k], last[0][k]), (first[1][k], last[1][k])))
    return matched, shared


def _read(folder, original=False):
    keys = ('camera_ok', 'camera_focal', 'camera_centre', 'camera_R', 'camera_distortion',
            'camera_name', 'view_to_capture', 'view_to_source', 'camera_count', 'capture_ok')
    if original:
        keys += ('image_observation', 'image_weight', 'blade_observation', 'blade_weight',
                 'clearance', 'pitch', 'roll', 'knee', 'trunk_tilt', 'rocker', 'body')
    with np.load(folder/'results/pose.npz', allow_pickle=False) as pose:
        data = {k: pose[k] for k in keys}
    data['principal'] = np.asarray(load(folder/'results/schema.json')['camera_principal_px'])
    return data


def frozen_cameras(pairs):
    """Re-evaluate the same rays under both sets of extrinsics and intrinsics."""
    joints, feet, repeats, upright = [], [], [], {}
    for previous, current in pairs:
        name = current.name
        old, new = _read(previous, True), _read(current)
        if not np.array_equal(old['view_to_source'], new['view_to_source']) or name in upright:
            raise ValueError('Unpaired program or camera views for '+name)
        good = old['camera_ok'] & new['camera_ok']
        for d in (old, new):
            good &= (d['capture_ok'] & (d['camera_count'] > 0))[d['view_to_capture']]
        u = old['view_to_capture']
        z, pitch, roll = old['clearance'][u], abs(old['pitch'][u]), abs(old['roll'][u])
        flat = (z < .005) & (pitch < 10.) & (roll < 18.) & (old['knee'][u] < 18.)
        upright[name] = _upright(old, new, good, flat)
        loaded = (z < .007) & (pitch < 17.) & (roll < 35.)
        feet.extend(dict(program=name, **c) for c in _foot_cuts(old, new, good, loaded))
        matched, shared = _joint_cuts(name, old, new, good)
        joints.extend(matched)
        repeats.extend(shared)
    scores = dict(shared=_score(repeats), ears=_score([r for r in repeats if r[2] in (3, 4)]))
    for pair in sorted({r[1] for r in repeats}):
        scores[pair] = _score([r for r in repeats if r[1] == pair])
    return dict(cut_joint_rays_signed_cm=joints, cut_ear_foot_signed_cm=feet,
                first_difference='first_camera_minus_second_at_cut', foot_difference='after_cut_minus_before_cut',
                columns=['baseline', 'new'], upright_locked_offsets=upright, simultaneous=scores)
