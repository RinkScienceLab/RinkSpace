"""A separate shoe-centre observation for boots partly hidden by gaiters.

The shoe is labelled by its visible instep, including the cover. No heel,
pick, projected 3D, angle, contact or ankle target is used. The two crops
are proposals, not anatomical assignments. Use this only where white-blob
segmentation fails. The original white-boot path is left unchanged.
"""
import copy
import math
from pathlib import Path
import sys
import numpy as np
from ice.skate_labels import windows
from ice.timeline import load as timeline
from ice.cameras import read, summarize
from ice.util import read_many, get
from . import ROOT, load, save, sha, slug, venue_dir


def plan(raised=120):
    rows = load('work/skate_plan.json')
    frames = {r[0] for r in rows}
    t = timeline()
    c = read()
    with np.load('work/blade.npz') as d:
        xy, size = d['proposal'], d['extent']
        assert np.array_equal(d['ids'],t.frames)
    leg = np.argmin(xy[:,:,1],axis=1)
    gap = np.linalg.norm(xy[:,1]-xy[:,0],axis=1)/size
    x,y = xy[np.arange(len(leg)),leg].T
    valid = (windows(t)==0)&c.valid&~c.dissolve&(gap>.38)&(x>20)&(x<1900)&(y>30)&(y<1060)
    ids = np.where(valid&~np.isin(t.frames,list(frames)))[0]
    rng = np.random.default_rng(390015)
    wt = 1+gap[ids].clip(0,2)
    for j in sorted(rng.choice(ids,raised,replace=False,p=wt/wt.sum())):
        rows.append([int(t.frames[j]),int(leg[j]),round(float(x[j]),3),round(float(y[j]),3),
                     round(float(size[j]),3),'train'])
    save('work/boot_plan.json',rows)


def annotate(start, labels):
    plan = load('work/boot_plan.json')
    path = Path('annotations/boot_centres.json')
    if path.is_file():
        doc = load(path)
    else:
        doc = dict(sha256=sha('input.mp4'),plan_sha256=sha('work/boot_plan.json'),
                   target='Apparent midfoot centre near instep including cover, original source pixels. '
                          'Weight 1 clear, 0.58 partial, 0.30 blurry, 0 unresolved. '
                          'Test windows and buffer fixed by ice.skate_labels.windows before training.',
                   labels={})
    assert doc['sha256']==sha('input.mp4') and doc['plan_sha256']==sha('work/boot_plan.json')
    for i,word in enumerate(labels.split(),start):
        f,leg,x,y,sc,subset = plan[i]
        r = dict(frame=f,proposal=leg,roi=[x,y,sc],subset=subset,weight=0.)
        if word!='-':
            tok = word.split(',')
            xy = np.array(list(map(float,tok[:2])))
            assert xy.shape==(2,) and (xy>=0).all() and (xy<=100).all()
            r.update(centre=np.round((xy-50)*sc/100+[x,y],2).tolist(),weight={2:1.,3:.58,4:.3}[len(tok)])
        doc['labels'][str(i)] = r
    save(path,doc)
    print('instep crops',len(doc['labels']),'/',len(plan))


def labels(split):
    data = load('annotations/boot_centres.json')
    if data['sha256']!=sha('input.mp4'):
        raise ValueError('Boot observations from another program')
    t = timeline()
    selection = windows(t)
    for row in data['labels'].values():
        if row['subset']!=split:
            continue
        if selection[t.idx[row['frame']]] != {'train':0,'test':2}[split]:
            raise ValueError('Training/test separation failed')
        yield row


def model_dir():
    return venue_dir(load('ice-project.json')['venue_id'])/'weights'


def train(profile='instep',epochs=60):
    """Fine tune replicated heatmaps on directly marked boot centres only."""
    import torch
    from ice import blade as b
    slug(profile)
    home = model_dir()
    home.mkdir(exist_ok=True,parents=True)
    doc = list(labels('train'))
    if len(doc)<60 or sum(v['weight']>=.5 for v in doc)<40:
        raise ValueError('Insufficient visible training data')
    def tile(row):
        x,y,s = row['roi']
        v = (np.array(row.get('centre',[x,y]))-[x,y])/s
        return b.patch(get(row['frame']),x,y,s),[v,v],row['weight']
    samples = list(read_many(doc,tile,threads=4))
    im,xy,w = [torch.as_tensor(np.stack(v),device=b.DEV) for v in zip(*samples)]
    im = im.permute(0,3,1,2)
    xy,w = xy.float(),w.float()
    batch = 32
    gpu = b.DEV=='cuda'
    g,gh = b.grid(b.PATCH),b.grid(b.HEAT)
    desc = dict(profile=profile,task='midfoot',training_clip_sha256=sha('input.mp4'),
                training_records=len(doc),usable=sum(v['weight']>=.5 for v in doc),epochs=epochs,
                annotation_sha256=sha('annotations/boot_centres.json'),
                method='Train windows only. Fixed schedule and original feature initialization. '
                       'Three heatmap channels target one direct label. No blade supervision in fine tuning.',
                models=[])
    for src in sorted((ROOT/'weights').glob('blade_full_*.pt')):
        opts = torch.load(src,map_location='cpu',weights_only=True)
        torch.manual_seed(opts['seed'])
        net = b.load_net(src).train()
        # Remove the old task-specific linear projections, retaining the shared features.
        net.up0[-1].reset_parameters()
        net.known[-1].reset_parameters()
        ema = copy.deepcopy(net).eval()
        average = [p for p in ema.state_dict().values() if p.is_floating_point()]
        current = [p for p in net.state_dict().values() if p.is_floating_point()]
        opt = torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.013,fused=gpu)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00115,epochs=epochs,
                                                    steps_per_epoch=math.ceil(len(doc)/batch),pct_start=.12)
        scaler = torch.amp.GradScaler('cuda',enabled=gpu)
        for epoch in range(epochs):
            losses = []
            for ids in torch.randperm(len(doc),device=b.DEV).split(batch):
                mat,t = b.transforms(len(ids))
                x = b.prepare(im[ids],mat,t,g,True).contiguous(memory_format=torch.channels_last)
                y = xy[ids]@mat.transpose(1,2)+t[:,None]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=b.DEV,enabled=gpu):
                    pred = net(x)
                loss = b.loss(pred,y,w[ids],gh)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                with torch.no_grad():
                    torch._foreach_lerp_(average,current,.09 if epoch<9 else .032)
                losses.append(loss.detach())
            if not epoch or (epoch+1)%10==0:
                print(src.name,epoch+1,float(torch.stack(losses).mean()),flush=True)
        dst = home/f"boot_{profile}_{opts['seed']}.pt"
        tmp = dst.with_suffix('.new')
        torch.save(dict(state=ema.state_dict(),epoch=epochs,width=opts['width'],seed=opts['seed'],
                        task='midfoot',source_sha256=desc['training_clip_sha256'],base_sha256=sha(src)),tmp)
        tmp.replace(dst)
        desc['models'].append(dict(name=dst.name,sha256=sha(dst),base_name=src.name,base_sha256=sha(src)))
    if not desc['models']:
        raise ValueError('Missing pretrained features')
    save(home/(profile+'.json'),desc)


def infer(profile='instep',use=False):
    import torch
    from ice import blade as b
    home = model_dir()
    info = home/(slug(profile)+'.json')
    spec = load(info)
    if spec['task']!='midfoot':
        raise ValueError('Cannot use blade annotations as midfoot locations')
    files = [home/r['name'] for r in spec['models']]
    if not files or any(sha(p)!=item['sha256'] for p,item in zip(files,spec['models'])):
        raise ValueError('Missing or different instep weights')
    t,c = timeline(),read()
    src = Path('work/blade.npz')
    with np.load(src) as d:
        assert np.array_equal(d['ids'],t.frames)
        xy,size = d['proposal'],d['extent']
    path = Path('work')/('boot_'+profile+'.npz')
    binding = dict(clip=sha('input.mp4'),weights=sha(info),proposals=sha(src))
    if not (path.is_file() and path.with_suffix('.json').is_file() and
            load(path.with_suffix('.json'))['binding']==binding and
            load(path.with_suffix('.json'))['npz_sha256']==sha(path)):
        models = [b.load_net(p) for p in files]
        def pair(i):
            im = get(t.frames[i])
            return np.stack([b.patch(im,x,y,size[i]) for x,y in xy[i]])
        all_out = []
        for start in range(0,len(xy),128):
            frames = range(start,min(start+128,len(xy)))
            tiles = np.stack(list(read_many(frames,pair,5)))
            images = torch.as_tensor(tiles,device=b.DEV).flatten(0,1).permute(0,3,1,2)
            out = b.ensemble(models,images,6).cpu().numpy().reshape(-1,2,7)
            all_out.append(out)
            if start%1024==0:
                print('instep predictions',start,len(xy),flush=True)
        pred = np.concatenate(all_out)
        centres = pred[:,:,:4].reshape(-1,2,2,2).mean(2)*size[:,None,None]+xy
        conf = pred[:,:,4].copy()
        conf[~c.valid | c.dissolve] = 0.
        np.savez(path,ids=t.frames,centres=centres,conf=conf)
        save(path.with_suffix('.json'),dict(binding=binding,npz_sha256=sha(path)))
    with np.load(path) as d:
        centres,confidence = d['centres'],d['conf']
        assert np.array_equal(d['ids'],t.frames)
    # Collapse two views of the same boot. Suppress near-equal unresolved pairs.
    weights = confidence.copy()
    duplicate = np.linalg.norm(centres[:,0]-centres[:,1],axis=-1)<.135*size
    j = np.where(duplicate)[0]
    weights[j,weights[j].argmin(1)] = 0.
    weights[weights<.31] = 0.
    weights[~c.valid | c.dissolve] = 0.
    if use:
        # Never inject any extra blade measurements from a shoe-centre heatmap.
        boots = np.zeros((len(xy),2,7))
        boots[:,:,:2] = centres
        boots[:,:,-1] = weights
        np.savez('work/bootviews.npz',ids=t.frames,boots=boots,uv=np.zeros((*weights.shape,2,2)),
                 conf=np.zeros_like(weights))
    valid = c.valid & ~c.dissolve
    report = dict(sha256=binding['clip'],weights_sha256=binding['weights'],threshold=.5,
                  profile=profile,valid_views=int(valid.sum()),applied=use,
                  one_confident=float((weights[valid]>=.5).any(1).mean()),
                  coverage_by_view={str(v):float((weights[valid&(c.label==v)]>=.5).any(1).mean())
                                    for v in np.unique(c.label[valid])},
                  confidence=summarize(confidence[valid]),
                  method='Two proposals per image. Marked instep centres in held-out windows. '
                         'Duplicate suppression for assignment, raw proposals for the test. '
                         'The centre is a visual proxy and may not match the anatomical model point.')
    if Path('annotations/boot_centres.json').is_file():
        test = list(labels('test'))
        frame = np.array([r['frame'] for r in test])
        i,leg = t.idx[frame],np.array([r['proposal'] for r in test])
        ok = np.array([r['weight']>=.5 for r in test])
        unknown = np.array([r['weight']==0 for r in test])
        good = confidence[i,leg]>=.5
        truth = np.array([r.get('centre',[0.,0.]) for r in test])
        assert np.allclose(xy[i,leg],np.array([r['roi'][:2] for r in test]),atol=.002)
        err = np.linalg.norm(truth-centres[i,leg],axis=-1)
        report.update(test_count=len(test),test_usable=int(ok.sum()),test_confident=int((good&ok).sum()),
                      test_unresolved=int(unknown.sum()),unresolved_high=int((unknown&good).sum()),
                      error_px=summarize(err[ok]),confident_error_px=summarize(err[good&ok]),
                      relative_error=summarize(err[ok]/size[i[ok]]),
                      raw_crop_centre_error_px=summarize(np.linalg.norm(truth[ok]-xy[i[ok],leg[ok]],axis=-1)),
                      annotation_sha256=sha('annotations/boot_centres.json'))
    save('work/instep_test.json',report)
    print(report,flush=True)
    return report


if __name__=='__main__':
    action = sys.argv[1]
    profile = sys.argv[2] if len(sys.argv)>2 else 'instep'
    if action=='train':
        train(profile)
    elif action in ('infer','views'):
        infer(profile,use=action=='views')
    else:
        raise ValueError('Choose train, infer or views')
