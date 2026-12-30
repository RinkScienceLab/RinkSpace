"""Venue-scoped skate transfer. A source replay buffer is optional.

The single-film recipe replays reference training crops. The pooled recipe
uses only named projects at the new venue. The base weights stay immutable.
"""
import copy
import math
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
from ice import blade as b
from ice.skate_labels import windows
from ice.timeline import load as timeline
from ice.util import project_frames, read_many
from . import ROOT, load, save, sha, slug, venue_dir


def home():
    return venue_dir(load('ice-project.json')['venue_id'])/'weights'


def labelled(folder, local=False, subset='train'):
    if subset not in ('train','validation'):raise ValueError('Invalid adaptation set')
    labels = folder/'annotations/blades.json'
    binding = load(folder/'annotations/blade_protocol.json') if local else {}
    if local and (binding['sha256']!=sha(folder/'input.mp4') or binding['annotation_sha256']!=sha(labels)):
        raise ValueError('Changed blade annotations or source')
    timeline_data = np.load(folder/'work/time.npz')
    types = windows(type('Time',(),dict(t=timeline_data['t']))())
    examples = []
    for r in load(labels).values():
        if r['subset']!=subset:
            continue
        if types[timeline_data['idx'][r['frame']]]!=0:
            raise ValueError('Attempted use of a test or buffer frame')
        examples.append(r)
    def tile(row):
        x,y,sc = row['roi']
        im = read(row['frame'])
        xy = ((np.array([row['heel'],row['pick']])-[x,y])/sc
              if row['weight']>0 else np.zeros((2,2)))
        return b.patch(im,x,y,sc),xy,row['weight'],sc,row['frame']
    with project_frames(folder) as read:
        items = list(zip(*read_many(examples,tile,threads=5)))
    arrays = [torch.as_tensor(np.stack(a),device=b.DEV) for a in items]
    arrays[0] = arrays[0].permute(0,3,1,2)
    return arrays[0],arrays[1].float(),arrays[2].float(),arrays[3].float(),arrays[4]


def train_one(src, target, original, other, epochs, local_hash, venue_only=False):
    info = torch.load(src,map_location='cpu',weights_only=True)
    torch.manual_seed(info['seed'])
    net = b.load_net(src).train()
    if venue_only:
        # Few labelled exposures and no source replay. Preserve the generic
        # early filters and the visibility classifier, including BN statistics.
        for layer in (net.s0,net.s1,net.known):
            layer.eval().requires_grad_(False)
    ema = copy.deepcopy(net).eval()
    device = b.DEV
    gpu = device=='cuda'
    # The local recipe uses clear plus soft labels and resamples the clear ones.
    src_batch,dst_batch = 24,24
    steps = math.ceil(len(original[0])/src_batch)
    opt = torch.optim.AdamW(net.parameters(),lr=.00026,weight_decay=.012,fused=gpu)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00012 if venue_only else .00032,epochs=epochs,
                                                  steps_per_epoch=steps,pct_start=.14,div_factor=6)
    scaler = torch.amp.GradScaler('cuda',enabled=gpu)
    g,gh = b.grid(b.PATCH),b.grid(b.HEAT)
    average = [p for p in ema.state_dict().values() if p.dtype.is_floating_point]
    current = [p for p in net.state_dict().values() if p.dtype.is_floating_point]
    start = time.perf_counter()
    for epoch in range(epochs):
        losses = []
        ids = torch.randperm(len(original[0]),device=device)
        for ix in ids.split(src_batch):
            l = torch.randint(len(other[0]),(dst_batch,),device=device)
            ims,lab,weight = (torch.cat([a[ix],d[l]]) for a,d in zip(original[:3],other[:3]))
            M,t = b.transforms(len(ims))
            X = b.prepare(ims,M,t,g,True).contiguous(memory_format=torch.channels_last)
            xy = lab@M.transpose(1,2)+t[:,None]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,enabled=gpu):
                pred = net(X)
            loss = b.loss(pred,xy,weight,gh)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                torch._foreach_lerp_(average,current,.052 if epoch<6 else .026)
            losses.append(loss.detach())
        if epoch%5==0 or epoch+1==epochs:
            print(src.name,'epoch',epoch+1,'loss',round(torch.stack(losses).mean().item(),4),
                  'seconds',round(time.perf_counter()-start,2),flush=True)
    out = target.with_suffix('.new')
    torch.save(dict(state=ema.state_dict(),epoch=epochs,seed=info['seed'],width=info['width'],
                    split='venue_only' if venue_only else 'covered_boots_train',
                    base_sha256=sha(src),source_sha256=local_hash),out)
    out.replace(target)


def train(profile='covered',epochs=22):
    slug(profile)
    dst = home()
    dst.mkdir(exist_ok=True)
    ref = load(dst.parent/'venue.json')
    if ref['source_sha256']!=load(ROOT/'program.json')['sha256']:
        raise ValueError('The contributing source must match the venue')
    original = labelled(ROOT)
    other = labelled(Path('.'),True)
    if len(other[0])<50 or (other[2]>.4).sum().item()<20:
        raise ValueError('Too few usable examples to adapt')
    clip = sha('input.mp4')
    print('source',len(original[0]),'local',len(other[0]),'nonzero',int((other[2]>0).sum()),flush=True)
    paths = sorted((ROOT/'weights').glob('blade_full_*.pt'))
    models = []
    for src in paths:
        dest = dst/src.name.replace('_full_',f'_{profile}_')
        train_one(src,dest,original,other,epochs,clip)
        models.append(dict(name=dest.name,sha256=sha(dest),base_name=src.name,base_sha256=sha(src)))
    save(dst/f'{profile}.json',dict(profile=profile,training_clip_sha256=clip,epochs=epochs,
         venue_base_sha256=ref['source_sha256'],baseline_training=len(original[0]),
         reviewed_training=len(other[0]),usable=int((other[2]>0).sum()),
         seed_source='base checkpoint',windows='ice.skate_labels.windows==0',
         method='Fixed training length. AdamW, one-cycle 0.00032, EMA, equal batch parts.',
         models=models))


def model_paths(profile):
    data = load(home()/f'{slug(profile)}.json')
    files = [home()/d['name'] for d in data['models']]
    if any(sha(p)!=d['sha256'] for p,d in zip(files,data['models'])):
        raise ValueError('Venue weights changed')
    return files


def infer(profile='covered'):
    b.run(6,True,model_paths(profile),'_'+profile)


def freeze():
    """Snapshot the fresh base estimates before switching to any venue model."""
    active = Path('work/blade.npz')
    with np.load(active) as d:
        if not np.array_equal(d['ids'],timeline().frames):
            raise ValueError('Different source timeline')
    shutil.copyfile(active,'work/blade_frozen.npz')
    save('work/blade_choice.json',dict(profile='frozen',selected_sha256=sha(active),
                                       original_sha256=sha(active)))


def select(profile='covered'):
    slug(profile)
    frozen = Path('work/blade_frozen.npz')
    active = Path('work/blade.npz')
    if not frozen.exists():
        shutil.copyfile(active,frozen)
    chosen = frozen if profile=='frozen' else Path(f'work/blade_{profile}.npz')
    if not np.array_equal(np.load(chosen)['ids'],timeline().frames):
        raise ValueError('Blade measurements belong to another clip')
    shutil.copyfile(chosen,active)
    save('work/blade_choice.json',dict(profile=profile,selected_sha256=sha(active),
                                       original_sha256=sha(frozen)))


if __name__=='__main__':
    {'train':train,'infer':infer,'select':select,'freeze':freeze}[sys.argv[1]](*sys.argv[2:])
