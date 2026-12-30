"""Reproject frozen board columns and ice marks on registered, observed frames.

These checks are run after the cameras have been estimated. They do not
modify any camera, exposure map, training pixel or held-out measurement.
"""
from contextlib import chdir
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import load
from .tripod import board_residual, flow_errors, reproj, view_inputs
from ..cameras import summarize
from ..ptz import project


def capture(folder, report=None):
    """Read the registered camera and probe identities, ignoring saved scores."""
    work = folder/'work'
    fields = ('ids', 'shot', 'valid', 'dissolve', 'cam', 'center', 'dim')
    with np.load(work/'cameras.npz', allow_pickle=False) as cam:
        data = {key: cam[key] for key in fields}
    boards, floor = [], []
    if report is None:
        report = load(work/'camera_test.json')
    for row in report['views']:
        first = row['range'][0]
        moving = 'heldout_floor_px' in row
        prefix = 'moving' if moving else 'fixed'
        stem = f'{prefix}_{first}'
        with np.load(work/(stem+'.npz'), allow_pickle=False) as shot:
            ids = data['ids'][data['shot'] == row['shot']]
            if not np.array_equal(ids, shot['ids']):
                raise ValueError('Probe clock differs from registered shot')
            values = np.column_stack([shot['probe_ids'], shot['probe_uv']])
            if not np.isin(values[:, 0], ids).all():
                raise ValueError('Probe outside the shot')
        if moving:
            rows = np.load(work/(stem+'_matches.npy'), allow_pickle=False)
            test = rows[rows[:, 9].astype(int) % 4 == 1]
            if not np.array_equal(values, test[:, [0, 4, 5]]):
                raise ValueError('Floor probe identity changed')
            floor.append(np.column_stack([values, test[:, 9], test[:, 1:4]]))
        else:
            if np.any(values[:, 1] % 140 != 16):
                raise ValueError('Training column in board holdout')
            boards.append(values)
    data['board'] = np.vstack(boards) if boards else np.empty((0, 3))
    data['floor'] = np.vstack(floor) if floor else np.empty((0, 7))
    return data


def score(data):
    """Return observed residuals and their shot IDs. Both versions use the same mask."""
    frames = data['ids']
    valid = data['valid'] & ~data['dissolve']
    result, per_shot = {}, {}
    if np.any(np.diff(frames) <= 0):
        raise ValueError('Non-increasing camera clock')
    for name in ('board', 'floor'):
        rows = data[name]
        if not len(rows):
            result[name+'_px'] = None
            continue
        indices = np.searchsorted(frames, rows[:, 0])
        if (indices >= len(frames)).any() or not np.array_equal(frames[indices], rows[:, 0]):
            raise ValueError('Invalid camera probe frame')
        keep = valid[indices]
        i = indices[keep]
        if name == 'board':
            residual = abs(board_residual(data['cam'], i, rows[keep], data['center'][i].T, data['dim']))
        else:
            uv = project(rows[keep, 4:7], data['cam'][i], data['center'][i])
            residual = np.linalg.norm(uv-rows[keep, 1:3], axis=1)
        if not np.isfinite(residual).all():
            raise ValueError('Non-finite camera residual')
        result[name+'_px'] = summarize(residual)
        shot = data['shot'][indices]
        for j in np.unique(shot):
            take = shot == j
            per_shot[int(j)] = dict(excluded_probes=int((take & ~keep).sum()),
                                    **{('board_px' if name == 'board' else 'heldout_floor_px'):
                                       summarize(residual[take[keep]])})
    return result, per_shot


def compare(before, after):
    """The two calibrations must be evaluated on exactly the same image observations."""
    for field in ('ids', 'shot', 'valid', 'dissolve', 'board'):
        if not np.array_equal(before[field], after[field]):
            raise ValueError('Changed camera holdout field '+field)
    if not np.array_equal(before['floor'][:, :4], after['floor'][:, :4]):
        raise ValueError('Changed floor probe pixels or track identities')
    return score(before)[0], score(after)[0]


def observed_report(folder, report=None):
    """Refresh only the diagnostics. Retain all original shot files for reproducibility."""
    folder = Path(folder)
    work = folder/'work'
    report = deepcopy(report) if report is not None else load(work/'camera_test.json')
    data = capture(folder, report)
    stats, parts = score(data)
    measured = data['valid'] & ~data['dissolve']
    report.update(stats, observed_samples=int(measured.sum()),
                  probe_scope='Registered non-dissolve views only. Excluded counts are per shot.')
    for row in report['views']:
        at = data['shot'] == row['shot']
        if not data['valid'][at].all():
            raise ValueError('Unregistered shot in camera report')
        row.update(parts.get(row['shot'], dict(excluded_probes=0)))
        select = measured[at]
        row['observed_samples'] = int(select.sum())
        if select.all():
            continue
        # Dissolves on these PTZ cameras can also coincide with an atlas test fold.
        key = row['id']
        if 'heldout_consistent_atlas_px' not in row:
            raise ValueError('Only fixed atlas shots support partial dissolve diagnostics')
        ids, cam = data['ids'][at], data['cam'][at]
        with np.load(work/f'atlas_{key}.npz', allow_pickle=False) as atlas:
            raw = atlas['observations'].astype(float)
        raw = raw[np.isin(raw[:, 0], ids[select])]
        j = np.searchsorted(ids, raw[:, 0])
        test = (j//5) % 5 == 2
        clean = test & ~np.isin(raw[:, 0], row['rejected_frames'])
        row['heldout_total_matches'] = int(test.sum())
        row['heldout_consistent_atlas_px'] = summarize(reproj(cam, j[clean], raw[clean, 1:3], raw[clean, 3:5]))
        row['focal_px'] = np.exp(np.percentile(cam[select, 3], [0, 50, 100])).tolist()
        with chdir(folder):
            view = load('program.json')['views'][row['shot']]
            obs = view_inputs(view)[2]
        both = np.isin(obs[:, :2], ids[select]).all(axis=1)
        row['flow_px'] = summarize(flow_errors(ids, cam, obs[both]))
    return report
