"""Read-only repeatability checks on exported same-athlete poses.

A pool identifies the participating films and calibrated cameras. Report
measured lengths from the exchanged landmarks, independently of the common
fitting targets. No recorded stature or prescribed body height is needed.
"""
import argparse
import numpy as np

from . import LIBRARY, load, sha, slug
from .segments import FILE
from ..skeleton import norm
from ..validation import proportions, upright_sides


def export_scale(folder):
    """A new pose can reach disk several stages before its summary."""
    progress = folder/'work/run_export.json'
    if progress.is_file():
        run = load(progress)
        if len(run['completed']) != len(run['params']['commands']):
            raise ValueError('Incomplete export in '+folder.name)
    fit = load(folder/'work/body_scale.json')
    summary = load(folder/'results/summary.json')
    schema = load(folder/'results/schema.json')
    if (fit['scale'] != summary['body_scale']
            or fit['skate'] != schema['boot_dimensions_m']
            or summary['display_window'] != schema['display_window']):
        raise ValueError('Inconsistent export in '+folder.name)
    return summary['body_scale']


def support_sensitivity(d, scale, ankle_up):
    """Separate hip hike and boot inclination on the original upright sample.

    Both feet get equal weight when they both qualify. Recompute the
    percentile after each change. Only the original height enters the gate.
    """
    sides = upright_sides(d)
    keep = sides.any(1)
    if not keep.any():
        return None
    weight = sides[keep] / sides[keep].sum(1, keepdims=True)
    z = d['body'][keep, :, 2].astype(float)
    hips = z[:, 11:13]
    offset = hips.mean(1) - (hips*weight).sum(1)
    rise = (z[:, 15:17]*weight).sum(1) - ankle_up
    height = z[:, 3:5].mean(1) + (.120-.065)*scale
    top = height >= np.percentile(height, 90)
    return dict(upright_frames=len(height), upper_decile=int(top.sum()),
                upper_single_side=int((sides[keep][top].sum(1) == 1).sum()),
                upper_hip_offset_mean_cm=float(100*offset[top].mean()),
                upper_ankle_rise_mean_cm=float(100*rise[top].mean()),
                level_hip_p90_cm=float(100*np.percentile(height-offset, 90)),
                level_hip_and_boot_p90_cm=float(100*np.percentile(height-offset-rise, 90)))


def size(folder):
    scale = export_scale(folder)
    with np.load(folder/'results/pose.npz', allow_pickle=False) as d:
        good = d['capture_ok'] & (d['camera_count'] > 0)
        stats = proportions(d, scale)
        x = d['body'][good].astype(float)
        femur = norm(x[:, 11:13]-x[:, 13:15])
        tibia = norm(x[:, 13:15]-x[:, 15:17])
        ankle_up = load(folder/'results/schema.json')['boot_dimensions_m']['ankle_up']
        return dict(program=folder.relative_to(LIBRARY/'events').as_posix(),
                    sensitivity=support_sensitivity(d, scale, ankle_up),
                    upright_frames=stats['upright_frames'],
                    height_cm=stats['upright_barefoot_proxy_cm'],
                    thigh_cm=float(100*np.median(femur)),
                    shin_cm=float(100*np.median(tibia)),
                    leg_cm=float(100*np.median(femur+tibia)))


def differences(rows):
    if len(rows)<2 or any(not r['upright_frames'] for r in rows):
        raise ValueError('Need repeat observations in upright glide')
    spread = {k:float(np.ptp([r[k] for r in rows]))
              for k in ('height_cm', 'thigh_cm', 'shin_cm', 'leg_cm')}
    if not all(np.isfinite(v) for v in spread.values()):
        raise ValueError('Non-finite pooled measurements')
    return dict(programs=rows, spread=spread, limit_cm=1.5,
                passed=max(spread['height_cm'], spread['leg_cm']) <= 1.5)


def compare(folders):
    if len({p.name.rsplit('_', 1)[0] for p in folders}) != 1:
        raise ValueError('Compare one athlete at a time')
    if len({sha(p/FILE) for p in folders}) != 1:
        raise ValueError('Different segment ledgers')
    ledger = load(folders[0]/FILE)
    members = {m['clip_sha256']: m['camera_sha256'] for m in ledger['members']}
    clips = {}
    for p in folders:
        if load(p/'work/body_scale.json').get('segment_pool_sha256') != sha(p/FILE):
            raise ValueError('Pose uses a different segment pool in '+p.name)
        clips[load(p/'meta.json')['clip_sha256']] = sha(p/'work/cameras.npz')
    if clips != members or len(clips) != len(folders):
        raise ValueError('Incomplete or stale shared calibration')
    return differences([size(p) for p in folders])


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('members', nargs='+', metavar='event/segment/program')
    args = parser.parse_args()
    folders = []
    for key in args.members:
        event, segment, name = map(slug, key.split('/'))
        folders.append(LIBRARY/'events'/event/segment/name)
    result = compare(folders)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(0 if result['passed'] else 1)
