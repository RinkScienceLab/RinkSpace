"""Estimate segment proportions and shared pools from pinned library observations."""
import argparse
from pathlib import Path

from . import LIBRARY, load, save
from .segments import FILE, measure, pool


def estimate():
    folders = sorted(f.parents[1] for f in LIBRARY.glob('events/*/*/*/work/body_scale.json'))
    own = {p:measure(p) for p in folders}
    clips = {o['clip_sha256']:o for o in own.values()}
    result = {}
    for p in folders:
        old = load(p/'work/body_scale.json')
        item = own[p]
        members = [item]
        if (p/FILE).is_file():
            members = [clips[m['clip_sha256']] for m in load(p/FILE)['members']]
            if item not in members:
                raise ValueError('Missing segment pool member')
        if len(members) > 1:
            scale, lengths, _ = pool(members)
        else:
            scale, lengths = item['scale'], item['lengths']
        result[p.relative_to(LIBRARY).as_posix()] = dict(
            old=old['reference'], old_scale=old['scale'], scale=scale,
            lengths=lengths, members=members)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    save(parser.parse_args().ledger, estimate())
