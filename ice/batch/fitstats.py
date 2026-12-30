"""Summarize completed fits without estimating unavailable historical counters."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import load


def coverage(records, measured):
    mask = np.zeros(len(measured),bool)
    attempted = 0
    for event in records:
        if event['n'] != len(mask):
            raise ValueError('Mismatched acquisition grid in solver statistics')
        touched = np.zeros_like(mask)
        for first,last in event['runs']:
            if not 0 <= first < last <= len(mask):
                raise ValueError('Invalid solve interval')
            touched[first:last] = True
        mask |= touched
        attempted += int(touched.sum())
    return dict(calls=len(records), with_repetitions=attempted, unique=int(mask.sum()),
                unique_measured=int((mask & measured).sum()), denominator=int(measured.sum()),
                percent=float(100*(mask & measured).sum()/measured.sum()),
                iterations=sum(row['steps'] for row in records),
                evaluations=sum(row['evaluations'] for row in records),
                seconds=round(sum(row['seconds'] for row in records),3),
                callers=dict(Counter(row['label'] for row in records)))


def report(project, pose=None):
    fit = load(project/'work/run_fit.json')
    steps = fit['completed']
    if [row['step'] for row in steps] != fit['params']['commands']:
        raise ValueError('Incomplete fit log')
    with np.load(pose or project/'results/pose.npz') as d:
        measured = d['capture_ok'] & (d['camera_count'] > 0)
    out = dict(commands=steps, total_seconds=round(sum(row['seconds'] for row in steps),3),
               launches=len(steps), modules=dict(Counter(s['step'].split()[0] for s in steps)),
               captures=len(measured), measured=int(measured.sum()))
    if not any('--calibrated' in s['step'] for s in steps):
        return out
    fit_calls, events, adam = [], [], {}
    for i,item in enumerate(steps):
        cmd = item['step']
        key = cmd.split()[0]
        if key not in ('ice.fit','ice.reconcile','ice.articulate'):
            continue
        text = (project/f'logs/fit_{i:02d}_{key}.txt').read_text(encoding='utf8')
        guard = False
        for line in text.splitlines():
            if key == 'ice.fit' and line.startswith('A') and line.split()[0][1:].isdigit():
                adam[cmd] = int(line.split()[0][1:])+1
            if line.startswith('stage ') and ' guard ' in line:
                guard = ' guard True ' in line
            if line.startswith('fit_stats '):
                _, tag, stage, steps_done, calls = line.split()
                fit_calls.append(dict(tag=tag, stage=int(stage), iterations=int(steps_done),
                                      evaluations=int(calls)))
            if line.startswith('solve_stats '):
                row = json.loads(line.split(' ',1)[1])
                row['command'] = cmd
                row['sensitivity'] = '--without-steel' in cmd
                row['global_fit'] = row['label'] == 'track_refit' or (key == 'ice.articulate' and not guard)
                events.append(row)
    if not events or not fit_calls:
        raise ValueError('Missing optimization statistics')
    local = [e for e in events if not e['global_fit'] and not e['sensitivity']]
    out.update(adam_steps=sum(adam.values()),
               fit_lbfgs=fit_calls, attempts=events, local=coverage(local,measured),
               tracking=coverage([e for e in events if e['global_fit'] and not e['sensitivity']],measured),
               sensitivity=coverage([e for e in events if e['sensitivity']],measured))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    print(json.dumps(report(parser.parse_args().project),indent=2,allow_nan=False))
