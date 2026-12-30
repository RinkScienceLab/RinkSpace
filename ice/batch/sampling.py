"""Stratified checks for differing view and event sets, using source frames only."""
import numpy as np


def blocks(values,n,rng):
    if len(values)<n:
        raise ValueError('Insufficient views for sampling')
    return [int(rng.choice(chunk)) for chunk in np.array_split(values,n)] if n else []


def stratify(c,eligible,n,rng):
    # Give even a very brief shot representation, then sample in proportion
    # to the square root of duration to preserve diversity across lenses.
    keys = np.unique(c.label[eligible])
    counts = np.array([np.count_nonzero(eligible&(c.label==k)) for k in keys])
    if counts.sum()<n:
        raise ValueError('Insufficient eligible frames')
    take = np.zeros(len(keys),dtype=int)
    for _ in range(n):
        idx = np.argmax(np.where(take<counts,np.sqrt(counts)/(take+.12),-1))
        take[idx] += 1
    rows = []
    for key,num in zip(keys,take):
        rows.extend((f,str(key)) for f in blocks(c.ids[eligible&(c.label==key)],num,rng))
    return rows


def body_sample(c,events,n=64):
    rng = np.random.default_rng(31415)
    valid = c.valid & ~c.dissolve
    used = np.zeros(len(c.ids),dtype=bool)
    rows = []
    hops = np.zeros(len(c.ids),dtype=bool)
    for flight in events['flights']:
        here = (c.ids>=flight['start']) & (c.ids<=flight['end']) & valid
        used |= here
        if flight['type']=='rotational':
            rows.extend((f,'air') for f in blocks(c.ids[here],3,rng))
        else:
            hops |= here
    if hops.any():
        rows.extend((f,'hop') for f in blocks(c.ids[hops],min(int(hops.sum()),6),rng))
    for spin in events['spins']:
        here = (c.ids>=spin['start']) & (c.ids<=spin['end']) & valid & ~used
        rows.extend((f,'spin') for f in blocks(c.ids[here],5,rng))
        used |= here
    rows.extend(stratify(c,valid&~used,n-len(rows),rng))
    if len(rows)!=n or len(set(v[0] for v in rows))!=n:
        raise ValueError('Repeated sampled frame or excessive event count')
    return rows
