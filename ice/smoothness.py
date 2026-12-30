"""Paired, five-capture prediction tests on exported poses. No trajectory writes.

python -m ice.smoothness PRIOR BASELINE CANDIDATE [--frames 7058 7102]
Each argument is a project folder or results/pose.npz. Distances in mm,
angular distances in degrees. The historical exclusion is for comparison
only. Run the independent full-program geometric checks on every delivery.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .axial import WINDOW
from .validation import axial_check

ANGLES = ('forward', 'up')
FIELDS = ('time', 'primary_source', 'view_to_capture', 'source_to_view', 'capture_ok',
          'camera_count', 'phase', 'camera_ok', 'shot', 'contact', 'body', 'blade',
          'forward', 'up', 'body_uv', 'image_observation', 'image_weight', 'blade_weight', 'box')


def read_pose(path):
    path = Path(path)
    with np.load(path/'results/pose.npz' if path.is_dir() else path) as data:
        d = {k: data[k] for k in FIELDS}
        if not np.array_equal(d['blade'][:, :, 1], data['rocker'][:, :, -1], equal_nan=True):
            raise ValueError('Steel endpoint and forward rocker sample disagree')
    return d


def coordinates(d, local=True):
    """Gravity is vertical. The horizontal left axis follows the actual hip pair."""
    x = d['body'].astype(float)
    pelvis = x[:, 11:13].mean(axis=1, keepdims=True)
    points = dict(tip=d['blade'][:, :, 1].astype(float), ankle=x[:, 15:17],
                  knee=x[:, 13:15], wrist=x[:, 9:11], shoulder=x[:, 5:7],
                  trunk=x[:, 5:7].mean(axis=1, keepdims=True),
                  forward=d['forward'].astype(float), up=d['up'].astype(float))
    if local:
        hip = x[:, 11, :2]-x[:, 12, :2]
        size = np.linalg.norm(hip, axis=1, keepdims=True)
        l, m = (hip/np.where(size > 1.e-8, size, np.nan)).T
        for key, point in points.items():
            a, b, z = np.moveaxis(point if key in ANGLES else point-pelvis, -1, 0)
            points[key] = np.stack((a*m[:, None]-b*l[:, None],
                                    a*l[:, None]+b*m[:, None], z), -1)
    return points


def residual(y, angular=False):
    """Leave out the centre. A cubic through the four neighbours predicts it."""
    pred = (4.*(y[1:-3]+y[3:-1])-y[:-4]-y[4:])/6.
    actual = y[2:-2]
    if angular:
        sine = np.linalg.norm(np.cross(pred, actual), axis=-1)
        cosine = np.sum(pred*actual, axis=-1)
        return np.where(np.hypot(sine, cosine) > 1.e-10,
                        np.rad2deg(np.arctan2(sine, cosine)), np.nan)
    return 1000.*np.linalg.norm(pred-actual, axis=-1)


def windows(mask, shot):
    """All five taps have to be real observations from the same camera shot."""
    taps = np.lib.stride_tricks.sliding_window_view(mask, 5)
    shots = np.lib.stride_tricks.sliding_window_view(shot, 5)
    return taps.all(-1) & (np.ptp(shots, axis=-1) == 0)


def eligible(d):
    src = d['primary_source']
    view = d['source_to_view'][src.clip(min=0)]
    unique = np.bincount(d['view_to_capture'], minlength=len(src)) == 1
    ok = ((src >= 0) & (view >= 0) & unique & d['capture_ok'] & (d['camera_count'] == 1)
          & d['camera_ok'][view] & np.isin(d['phase'], [1, 5]))
    return ok, d['shot'][view]


def cohort(wave, base, *, common_sources=False):
    """Optionally drop unmatched exposures on an otherwise identical time grid."""
    keys = ('time', 'source_to_view', 'shot')
    if not common_sources:
        keys += ('primary_source', 'view_to_capture')
    for key in keys:
        if not np.array_equal(wave[key], base[key]):
            raise ValueError('Clock or camera mismatch: '+key)
    dt = np.diff(base['time'])
    rate = 1./np.median(dt)
    if rate <= 0 or not np.allclose(dt*rate, 1.):
        raise ValueError('Expected uniform capture clock')
    ok, shot = eligible(base)
    ok &= eligible(wave)[0]
    unmatched = wave['primary_source'] != base['primary_source']
    ok &= ~unmatched
    raw = windows(ok, shot)
    bad = np.zeros(len(ok), bool)
    axial = axial_check(wave['body'].astype(float), wave['forward'].astype(float),
                        wave['capture_ok'] & (wave['camera_count'] > 0), rate,
                        wave['primary_source'], wave['contact'], failed_frames=bad)
    pad = round(WINDOW*rate)
    invalid = np.convolve(bad.astype(int), np.ones(2*pad+1, int), 'same') > 0
    mask = windows(ok & ~invalid, shot)
    if not mask.any():
        raise ValueError('Empty comparison')
    info = dict(hz=float(round(rate, 6)), centers=int(mask.sum()), eligible=int(raw.sum()),
                unmatched_captures=int(unmatched.sum()),
                excluded=int((raw & ~mask).sum()), padding=pad,
                back_samples=axial['back_samples'], turns=axial['anomalous_turns'],
                turn_windows=axial['anomalous_windows'])
    return mask, info


def episodes(error, mask, threshold, gap):
    """Count each side separately. Never join across an excluded window."""
    run = (~mask).cumsum()
    count = 0
    for side in error.T:
        idx = np.flatnonzero((side > threshold) & mask)
        if idx.size:
            count += 1+int(((np.diff(idx) > gap) | (np.diff(run[idx]) != 0)).sum())
    return count


def evaluate(d, mask, rate, frames=(), local=True):
    out, examples = {}, {}
    for key, y in coordinates(d, local).items():
        angular = key in ANGLES
        error = residual(y, angular)
        selected = error[mask]
        if not np.isfinite(selected).all():
            raise ValueError('Non-finite residual: '+key)
        q = np.percentile(selected, (50, 90, 99))
        threshold = .5 if angular else 5.
        out[key] = dict(p50=q[0], p90=q[1], p99=q[2], maximum=float(selected.max()),
                        threshold=threshold, exceedances=int((selected > threshold).sum()),
                        episodes=episodes(error, mask, threshold, round(.10*rate)),
                        severe=episodes(error, mask, 2.*threshold, round(.10*rate)))
        if not angular:
            chord = np.linalg.norm(y[4:]-y[:-4], axis=-1)*rate/4.
            out[key]['speed_p95_m_s'] = float(np.percentile(chord[mask], 95))
            out[key]['speed_p99_m_s'] = float(np.percentile(chord[mask], 99))
        for frame in frames:
            indices = np.flatnonzero(d['primary_source'] == frame)
            if len(indices) != 1 or not 2 <= indices[0] < len(mask)+2:
                raise ValueError(f'No unique five-capture window at source {frame}')
            i = indices[0]-2
            record = examples.setdefault(str(frame), dict(in_cohort=bool(mask[i])))
            record[key] = error[i].tolist()
    return dict(metrics=out, frames=examples)


def difficult_windows(base, mask):
    """Subgroups determined once from the baseline pose. They may overlap."""
    v = base['source_to_view'][base['primary_source'].clip(min=0)]
    ankles = base['image_observation'][v, 15:17]
    delta = ankles[:, 0]-ankles[:, 1]
    close = np.linalg.norm(delta, axis=1) < .14*base['box'][v, 3]
    def taps(x):
        return np.lib.stride_tricks.sliding_window_view(x, 5, axis=0)
    def changed(q, threshold):
        return (abs(np.diff(taps(q), axis=-1)) > threshold).any(axis=(1, 2))
    return dict(transition=mask & changed(base['contact'].astype(int), 0),
                crossover=mask & (taps(close).any(1) |
                                  (np.ptp(taps(np.sign(delta[:, 0])), axis=1) > 1)),
                confidence=mask & (changed(base['blade_weight'][v], .3) |
                                   changed(base['image_weight'][v, 13:17], .2)))


def diagnostics(base, candidate, mask):
    groups = difficult_windows(base, mask)
    selected = base['camera_ok'][:, None] & (base['image_weight'][:, :17] > .64)
    reports = {}
    for name, d in (('baseline', base), ('candidate', candidate)):
        error = np.linalg.norm(d['body_uv'][:, :17]-base['image_observation'][:, :17], axis=-1)
        tip = residual(coordinates(d)['tip'])
        reports[name] = dict(joint_px=np.percentile(error[selected], (50, 90)).tolist(),
                             subsets={k: dict(centers=int(use.sum()), tip_p90_mm=float(np.percentile(tip[use], 90)))
                                      for k, use in groups.items() if use.any()})
    return reports


def compare(wave, base, candidate, frames=()):
    mask, info = cohort(wave, base)
    # A candidate may never shrink the cohort to hide difficult samples.
    for key in ('time', 'primary_source', 'view_to_capture', 'source_to_view', 'shot'):
        if not np.array_equal(candidate[key], base[key]):
            raise ValueError('Candidate changed '+key)
    if (mask & ~windows(*eligible(candidate))).any():
        raise ValueError('Lost eligible windows')
    result = dict(cohort=info, diagnostics=diagnostics(base, candidate, mask))
    for space in ('pelvis', 'world'):
        result[space] = {name: evaluate(d, mask, info['hz'], frames, space == 'pelvis')
                         for name, d in zip(('prior', 'baseline', 'candidate'), (wave, base, candidate))}
    checks = {}
    for space in ('pelvis', 'world'):
        before, after = (result[space][v]['metrics'] for v in ('baseline', 'candidate'))
        for key in before:
            # Predefined pilot criteria. Include both magnitude and event frequency.
            ratio = .80 if key in ('tip', 'ankle', 'wrist') else 1.
            checks[space+'_'+key] = bool(after[key]['p90'] <= ratio*before[key]['p90'])
        for key in ('tip', 'wrist'):
            checks[space+'_'+key+'_episodes'] = after[key]['episodes'] <= .8*before[key]['episodes']
        if space == 'world':
            for key in ('tip', 'ankle', 'wrist'):
                v = before[key]['speed_p95_m_s']
                checks[key+'_speed'] = bool(abs(after[key]['speed_p95_m_s']-v) <= .05*v)
    result.update(checks=checks, passed=all(checks.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('poses', nargs=3, type=Path)
    parser.add_argument('--frames', nargs='*', type=int, default=[])
    args = parser.parse_args()
    wave, base, candidate = map(read_pose, args.poses)
    report = compare(wave, base, candidate, frames=args.frames)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
