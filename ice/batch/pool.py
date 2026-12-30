"""Fine-tune skate heatmaps from time-separated, same-venue clips only.

Run from the repository with python -m ice.batch.pool EVENT SEGMENT PROFILE.
The model comparison is recorded before a separate test or production run.
"""
import argparse
import hashlib
import json
import numpy as np
import torch
from . import ROOT, load, save, series, sha, slug, venue_dir
from .adapt import b, labelled, train_one
from .cli import programs


def validate_split(folder, guard=.32):
    rows = load(folder/'annotations/blades.json')
    test = {k:r for k,r in rows.items() if r['subset']=='test'}
    protocol = load(folder/'annotations/blade_protocol.json')
    locked = folder/'annotations/blades_test.json'
    if not test or protocol['test_annotation_sha256']!=sha(locked) or test!=load(locked):
        raise ValueError('Held-out labels changed')
    with np.load(folder/'work/time.npz') as t:
        def seconds(subset):
            frames = [r['frame'] for r in rows.values() if r['subset']==subset]
            if not frames or min(frames)<0 or max(frames)>=len(t['idx']):
                raise ValueError('Missing or invalid '+subset+' frames')
            return np.sort(t['t'][t['idx'][frames]])
        parts = [seconds(name) for name in ['train','validation','test']]
        gaps = {}
        for left,right,key in [(0,1,'train_val'),(0,2,'train_test'),(1,2,'val_test')]:
            a,c = parts[left],parts[right]
            gaps[key] = float(np.min(np.abs(a[:,None]-c[None,:])))
            if gaps[key]+1.e-6<guard:
                raise ValueError('Missing time buffer between '+key)
    return gaps


def assess(paths, data):
    nets = [b.load_net(f) for f in paths]
    report = {}
    for name,group in data.items():
        out = b.ensemble(nets,group[0],6)
        good = group[2]>=.5
        high = out[:,4]>.45
        if not good.any():raise ValueError('No usable validation points')
        error = b.errors(out,group)[0][good].cpu().numpy()
        report[name] = dict(score=b.score(out,group),usable=int(good.sum()),
                            confident=int((high&good).sum()),crops=len(out),
                            unresolved_high=int((high&(group[2]==0)).sum()),
                            endpoint_px=b.summarize(error))
    return report


def train(folders, profile, epochs=14):
    slug(profile)
    if not folders or profile=='frozen':raise ValueError('Name a new venue profile')
    records = [load(p/'ice-project.json') for p in folders]
    site = records[0]['venue_id']
    if any(r['venue_id']!=site or r.get('mirror') for r in records):
        raise ValueError('Need independently reviewed projects from one venue')
    dst = venue_dir(site)/'weights'
    dst.mkdir(exist_ok=True)
    sources,train_sets,val = {},[],{}
    for p,r in zip(folders,records):
        gaps = validate_split(p)
        if sha(p/'input.mp4')!=r['source_sha256']:raise ValueError('Clip changed')
        m = load(p/'meta.json')
        source = m['source_broadcast']['sha256']
        if any(a['source_sha256']==source for a in sources.values()):
            raise ValueError('Use distinct source films to prevent cross-clip leakage')
        group = labelled(p,True)
        train_sets.append(group)
        val[p.name] = labelled(p,True,'validation')
        sources[p.name] = dict(clip_sha256=r['source_sha256'],source_sha256=source,
                               protocol_sha256=sha(p/'annotations/blade_protocol.json'),
                               gaps_s=gaps,usable=int((group[2]>=.5).sum()))
    digest = hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    full = tuple(torch.cat(z) for z in zip(*train_sets))
    usable = tuple(a[full[2]>=.5] for a in full)
    clear = tuple(a[full[2]==1] for a in full)
    if len(usable[0])<48 or len(clear[0])<12:raise ValueError('Too few annotations')
    paths = sorted((ROOT/'weights').glob('blade_full_*.pt'))
    if not paths:raise FileNotFoundError('No base heads')
    targets = [dst/p.name.replace('_full_',f'_{profile}_') for p in paths]
    if any(p.exists() for p in targets):
        raise FileExistsError('Choose a new venue profile')
    baseline = assess(paths,val)
    models = []
    for src,target in zip(paths,targets):
        train_one(src,target,usable,clear,epochs,digest,venue_only=True)
        models.append(dict(name=target.name,sha256=sha(target),
                           base_name=src.name,base_sha256=sha(src)))
    candidate = assess(targets,val)
    def mean(stats):
        return float(np.mean([r['score'] for r in stats.values()]))
    # Pre-existing detector score. Reject a gain at the expense of one film.
    wins = mean(candidate)<.99*mean(baseline) and all(
        candidate[k]['score']<=1.20*row['score'] for k,row in baseline.items())
    record = dict(profile=profile,venue_id=site,models=models,epochs=epochs,
                  sources=sources,source_set_sha256=digest,usable=len(usable[0]),clear=len(clear[0]),
                  method='Local labels only. AdamW one-cycle peak 0.00012, EMA, 24 usable + 24 clear. '
                         'No gradients on the first two blocks or visibility head.',
                  criterion='ice.blade.score per film. Mean improvement > 1%, no film > 20% worse.',
                  validation=dict(frozen=baseline,candidate=candidate),
                  recommended=profile if wins else 'frozen')
    save(dst/f'{profile}.json',record)
    print('validation',record['validation'],'recommended',record['recommended'])
    return record


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['event','segment','profile']:parser.add_argument(field)
    parser.add_argument('--program',action='append',default=[])
    args = parser.parse_args()
    train(list(programs(series(args.event,args.segment),args.program)),args.profile)
