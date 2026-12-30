"""Estimate one set of limb lengths from several films of a single skater.

Inputs are the calibrated cameras, motion masks and pre-fit pose observations.
No reconstructed trajectory, venue parameter update or biography is involved.
Only explicitly named projects in the local library can participate.
"""
import argparse
from types import SimpleNamespace
import numpy as np
from . import LIBRARY, load, save, sha, slug
from ..skeleton import LENGTHS

FILE = 'annotations/segment_pool.json'


def measure(folder):
    from ..body import segment_proportions
    work = folder/'work'
    clip = sha(folder/'input.mp4')
    project = load(folder/'ice-project.json')
    if project['recipe'] != 'venue' or project['source_sha256'] != clip:
        raise ValueError('Expected a registered venue clip')
    def arrays(name, keys):
        with np.load(work/(name+'.npz'), allow_pickle=False) as d:
            return SimpleNamespace(**{k:d[k] for k in keys.split()})
    c = arrays('cameras', 'ids cam center label valid dissolve')
    m = arrays('motion', 'spin flight')
    b = arrays('body', 'ids xyz points score k blade blade_conf')
    if not np.array_equal(c.ids, b.ids) or len(m.spin) != len(c.ids):
        raise ValueError('Observation clock changed')
    with np.load(work/'body.npz', allow_pickle=False) as d:
        s = float(d['view_scale'] if 'view_scale' in d else d['scale'])
    r = dict(scale=s, reference={k:v*s for k,v in LENGTHS.items()})
    segment_proportions(c, m, b.xyz, b.points, b.score, b.k, b.blade, b.blade_conf, r)
    return dict(clip_sha256=clip, camera_sha256=sha(work/'cameras.npz'),
                scale=r['scale'], lengths=r['reference'], stance_legs=r['stance_legs'],
                extended_samples=r['extended_samples'])


def pool(members):
    """A bounded robust mean with one vote per film, independent of frame rate."""
    if len(members) < 2 or len({m['clip_sha256'] for m in members}) != len(members):
        raise ValueError('Expected at least two different clips')
    names = list(LENGTHS)
    rows = np.array([[m['scale'], *(m['lengths'][k] for k in names)] for m in members])
    samples = np.array([m['stance_legs'] for m in members])
    if (not np.isfinite(rows).all() or np.min(rows) <= 0 or np.min(samples) < 25
            or np.ptp(rows[:,0]) > .10*np.median(rows[:,0])):
        raise ValueError('Insufficient or inconsistent segment observations')
    # A median centre followed by one Huber reweighting step. Limit the
    # influence of any individual segment outside a 3% relative residual.
    delta = np.abs(rows/np.median(rows, axis=0)-1.)
    w = .03/np.maximum(delta, .03)
    estimate = np.average(rows, axis=0, weights=w)
    s = float(estimate[0])
    lengths = dict(zip(names, map(float, estimate[1:]), strict=True))
    total = lengths['femur']+lengths['tibia']
    ratio = total/((LENGTHS['femur']+LENGTHS['tibia'])*s)
    if not .96-1.e-8 <= ratio <= 1.10+1.e-8:
        raise ValueError('Leg length outside physiological limits')
    return s, lengths, ratio


def shared(folder):
    path = folder/FILE
    if not path.is_file():
        return None
    data = load(path)
    clip = load(folder/'ice-project.json')['source_sha256']
    if (data['version'] != 1 or not any(m['clip_sha256'] == clip
            and m['camera_sha256'] == sha(folder/'work/cameras.npz') for m in data['members'])):
        raise ValueError('Segment observations belong to a different clip or camera')
    return (*pool(data['members']), sha(path))


def combine(keys, targets=None):
    """Freeze a common observation ledger before starting the first fit."""
    folders = {}
    for key in sorted(set(keys)):
        event, segment, name = map(slug, key.split('/'))
        folders[key] = LIBRARY/'events'/event/segment/name
    if len({p.name.rsplit('_', 1)[0] for p in folders.values()}) != 1:
        raise ValueError('Use one skater at a time')
    targets = set(folders if targets is None else targets)
    if not targets or not targets <= folders.keys():
        raise ValueError('An output must be a member of the group')
    data = dict(version=1, members=[measure(p) for p in folders.values()])
    s, lengths, ratio = pool(data['members'])
    for key in sorted(targets):
        save(folders[key]/FILE, data)
    print('Clips', len(folders), 'scale', round(s, 5), 'leg ratio', round(ratio, 5),
          'thigh and shin (m)', round(lengths['femur'], 5), round(lengths['tibia'], 5))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('members', nargs='+', metavar='event/segment/program')
    parser.add_argument('--target', action='append', help='write only this member (repeatable)')
    args = parser.parse_args()
    combine(args.members, args.target)
