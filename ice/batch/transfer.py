"""Test frozen and optionally adapted blade heads on unseen broadcast crops.

Crop proposals have no reliable anatomical side in a spinning pose. For a
comparison with the solved motion, match a blade to the projected midpoint
of the nearest skate and keep the predicted heel-to-pick ordering intact.
This is a consistency check on evidence used by the optimizer. Hand-labelled
test endpoints serve as a separate, imperfect 2D reference.
"""
from pathlib import Path
import sys
import numpy as np
from ice.cameras import read, summarize
from ice.timeline import load as timeline
from ice.skate_labels import windows
from . import load, save, sha


def samples(ids):
    d = load('annotations/blade_protocol.json')
    if d['sha256']!=sha('input.mp4') or d['annotation_sha256']!=sha('annotations/blades.json'):
        raise ValueError('Endpoint label binding changed')
    rows = [r for r in load('annotations/blades.json').values() if r['subset']=='test']
    frames = np.array([r['frame'] for r in rows],dtype='i')
    ix = np.searchsorted(ids,frames)
    leg = np.array([r['proposal'] for r in rows],dtype='i')
    assert np.array_equal(ids[ix],frames) and np.all(windows(timeline())[ix]==2)
    truth = np.array([[r.get('heel',[0,0]),r.get('pick',[0,0])] for r in rows])
    weight = np.array([r['weight'] for r in rows])
    roi = np.array([r['roi'] for r in rows])
    return ix,leg,truth,weight,roi


def compare(px,target,sc):
    ordered = np.linalg.norm(px-target,axis=-1)
    e = ordered.mean(-1)
    alt = np.linalg.norm(px[...,::-1,:]-target,axis=-1).mean(-1)
    return dict(endpoint_px=summarize(ordered),unordered_px=summarize(np.minimum(alt,e)),
                normalized=summarize(e/sc),reversals=int((alt+.04*sc<e).sum()))


def evaluate_one(name, pts, conf, extent, sample, valid, projected, labels):
    ix,leg,truth,weight,roi = sample
    good = weight>=.5
    undecided = weight==0
    high = conf>.45
    usable = good&high[ix,leg]
    result = dict(model=name,confidence=summarize(conf[valid]),
                  one_confident=float(high[valid].any(1).mean()),fraction=float(high[valid].mean()),
                  coverage_by_view={str(v):float(high[valid&(labels==v)].any(1).mean())
                                    for v in np.unique(labels[valid])},
                  test_usable=int(good.sum()),test_confident=int(usable.sum()),
                  test_unresolved=int(undecided.sum()),
                  unresolved_high=int((undecided&high[ix,leg]).sum()))
    crop = pts[ix,leg]
    for key,keep in [('test_clear',weight==1),('test',good),('test_high_confidence',usable)]:
        result[key] = compare(crop[keep],truth[keep],roi[keep,2])
    if projected is not None:
        i,j = np.where(valid[:,None]&high)
        mid = pts[i,j].mean(1)
        fitted = projected[i]
        delta = np.linalg.norm(mid[:,None]-fitted.mean(2),axis=-1)
        k = delta.argmin(1)
        result['reprojection'] = compare(pts[i,j],fitted[np.arange(len(i)),k],extent[i])
    return result


def contrast_span(image,roi):
    """P95 minus P05 of the unenhanced proposal, without black edge padding."""
    h,w=image.shape[:2]
    x,y,size=roi
    d=size*.5
    if not np.isfinite(roi).all() or size<=0:
        raise ValueError('Invalid test region')
    x0,y0=max(0,int(np.floor(x-d))),max(0,int(np.floor(y-d)))
    x1,y1=min(w,int(np.ceil(x+d))),min(h,int(np.ceil(y+d)))
    if x1<=x0 or y1<=y0:
        raise ValueError('Test proposal outside the picture')
    patch=image[y0:y1,x0:x1]
    if patch.ndim!=2:
        raise ValueError('Contrast requires an unenhanced grey image')
    lo,hi=np.percentile(patch,[5,95])
    return float(hi-lo)


def visibility_audit(frames,sample,predictions):
    """Post-selection stratification, with no new annotations or model decisions."""
    from ice.util import get,read_many
    ix,_,truth,weight,roi=sample
    def measure(job):
        f,box=job
        return contrast_span(get(f,gray=True),box)
    spans=np.asarray(list(read_many(zip(frames[ix],roi),measure)))
    result=dict(measure='P95 minus P05 grey level in the clipped, unenhanced cached proposal. '
                'Three equally sized ranks per film. This does not identify fog or its cause.',
                frames=frames[ix].tolist(),p95_minus_p05=spans.tolist(),
                strata={},clarity={})
    def row(j):
        good=weight[j]>=.5
        unknown=weight[j]==0
        d=dict(crops=len(j),usable=int(good.sum()),unresolved=int(unknown.sum()),models={})
        if len(j):
            d.update(low=float(spans[j].min()),high=float(spans[j].max()))
        for name,(uv,confidence) in predictions.items():
            high=confidence[j]>.45
            k=j[good]
            d['models'][name]=dict(confident=int(high.sum()),usable_high=int((high&good).sum()),
                unresolved_high=int((high&unknown).sum()),**compare(uv[k],truth[k],roi[k,2]))
        return d
    chunks=np.array_split(np.argsort(spans,kind='stable'),3)
    for name,j in zip(('low','middle','high'),chunks):
        result['strata'][name]=row(j)
    for name,keep in [('clear',weight==1),('partial',(weight>=.5)&(weight<1))]:
        result['clarity'][name]=row(np.flatnonzero(keep))
    return result


def evaluate(final=False):
    c = read()
    valid = c.valid&~c.dissolve
    labels = c.label
    sample = samples(c.ids)
    projected = None
    if final:
        data = np.load('results/pose.npz')
        assert np.array_equal(data['view_to_source'],c.ids)
        valid &= data['camera_ok']
        projected = data['blade_uv']
    # Hold-outs and their visibility strata must use the same camera mask
    # as the other research metrics, including at unregistered close-ups.
    calibrated = valid[sample[0]]
    sample = tuple(a[calibrated] for a in sample)
    choice = Path('work/blade_choice.json')
    chosen = load(choice)['profile'] if choice.is_file() else 'frozen'
    report = dict(sha256=sha('input.mp4'),valid_views=int(valid.sum()),threshold=.45,selected=chosen,
                  test_crops=len(sample[0]),excluded_unregistered=int((~calibrated).sum()),models={},notes=[
        'Per-view coverage means at least one crop over threshold in a calibrated, non-dissolve view.',
        'Test uses time-disjoint, visually labelled heel and pick endpoints with weight >= 0.5. '
        'A zero weight means unresolved by the reviewer, not necessarily absent.',
        'Endpoint errors at 1920x1080. Normalization uses the detector crop width. Reprojection is '
        'conditional on confidence and matched by nearest projected midpoint. This is not independent ground truth.'])
    predictions={}
    binding=load('ice-project.json').get('blade_proposals_sha256')
    fixed=None
    if binding:
        path=Path('annotations/blade_proposals.npz')
        if sha(path)!=binding:
            raise ValueError('Changed blade regions')
        with np.load(path,allow_pickle=False) as f:
            if str(f['sha256'])!=report['sha256']:
                raise ValueError('Blade regions belong to a different clip')
            fixed={key:f[key] for key in ('ids','proposal','extent')}
        report['proposals_sha256']=binding
    for file in sorted(Path('work').glob('blade*_heads.npz')):
        suffix = file.stem[len('blade'):-len('_heads')]
        group = suffix.lstrip('_') or 'frozen'
        source = Path(f'work/blade{suffix}.npz')
        if group=='frozen' and Path('work/blade_frozen.npz').exists():
            source = Path('work/blade_frozen.npz')
        with np.load(file) as heads,np.load(source) as all_heads:
            if not np.array_equal(heads['ids'],c.ids):
                raise ValueError('Mixed project')
            ix,legs,_,_,roi = sample
            assert np.allclose(roi[:,:2],all_heads['proposal'][ix,legs],atol=.002)
            if fixed is not None:
                if (any(not np.array_equal(value,all_heads[key]) for key,value in fixed.items())
                        or not np.allclose(roi[:,2],all_heads['extent'][ix],atol=.002,rtol=0)):
                    raise ValueError('Detector sampled different blade regions')
            results = []
            ensemble = all_heads['uv'],all_heads['confidence']
            for nm,uv,cf in [*zip(heads['models'],heads['uv'],heads['confidence']),
                             ('ensemble',*ensemble)]:
                r = evaluate_one(str(nm),uv,cf,all_heads['extent'],sample,valid,projected,labels)
                results.append(r)
                print(group,nm,'one/valid %.3f'%r['one_confident'],'usable test',
                      r['test_confident'],'/',r['test_usable'],'px',
                      np.round([r['test']['endpoint_px'].get('median',0.),r['test']['endpoint_px'].get('p90',0.)],2),
                      'unresolved-high',r['unresolved_high'],'/',r['test_unresolved'],
                      'projection',round(r.get('reprojection',{}).get('endpoint_px',{}).get('median',0.),2))
            report['models'][group] = results
            if final and group in ('frozen',chosen):
                predictions[group]=tuple(a[ix,legs] for a in ensemble)
    if chosen not in report['models']:
        raise ValueError('Missing recorded inference')
    if final:
        ix,_,truth,weight,roi = sample
        good = (weight>=.5)&valid[ix]
        mid = truth[good].mean(1)
        fitted = projected[ix[good]]
        k = np.linalg.norm(mid[:,None]-fitted.mean(2),axis=-1).argmin(1)
        report['test_projection'] = compare(fitted[np.arange(len(k)),k],truth[good],roi[good,2])
        if Path('annotations/blades_test.json').is_file() and len(ix)>=3:
            report['visibility']=visibility_audit(c.ids,sample,predictions)
    save('work/blade_transfer.json',report)
    if final:
        save('results/validation/blade_transfer.json',report)
    return report


if __name__=='__main__':
    evaluate('--final' in sys.argv)
