"""Four independent monocular reconstructions at cuts with putative paired exposures.

Only this recording, its original camera calibrations and generic priors are used.
Training discards both entire pairs of clips plus one second either side. No event,
body, support, other-view motion or paired point annotation is passed to a solve.
The comparison is conditional on the common calibration and clock hypothesis.
"""
import argparse, json, shutil, subprocess
from pathlib import Path
import numpy as np
from run import FILM,ROOT,init,read,write,sha,launch,sequence,check_models
from ice.cameras import read as cameras
from ice.timeline import load
from ice.util import write_json

CUTS=(2261,4911)
N=120
PAD=180
TRAIN={124:(165,24),647:(175,32),329:(180,24)}

def clips(t):
    for k,cut in enumerate(CUTS):
        for side in (0,1):
            a=t.idx[cut]-N*(1-side)
            source=t.frames[a:a+N]
            assert len(source)==N and np.max(abs(source-cut))<=PAD-30
            yield f'cut{k+1}{"BA"[side]}',source

def prep_training(folder):
    # Rebuild the frame cache in an isolated folder for reproducibility from
    # the release archives. The trainer reads only explicitly selected frames.
    train=folder/'train'
    train.mkdir(exist_ok=True,parents=True)
    if not (train/'input.mp4').is_file():shutil.copy2('input.mp4',train/'input.mp4')
    assert sha(train/'input.mp4')==FILM
    if not (train/'work/scan.npz').exists():
        launch(train,'ice.scan',train/'logs/scan.txt')
    shutil.copy2('work/time.npz',train/'work/time.npz')
    marks=read('annotations/blades.json')
    keep={k:v for k,v in marks.items() if v['subset']=='train' and min(abs(v['frame']-c) for c in CUTS)>PAD}
    write(train/'annotations/blades.json',keep)
    print('Retained',len(keep),'training patches',flush=True)
    return train

def steps(where,commands,settings):
    status=where/'trial.json'
    info=dict(commands=commands,settings=settings)
    job=read(status) if status.exists() else dict(info=info,completed=[])
    if job['info']!=info:raise ValueError(f'Changed trial in {where}. Choose a new destination.')
    write(status,job)
    for i,cmd in enumerate(commands):
        if i<len(job['completed']):continue
        sec=launch(where,cmd,where/'logs'/f'{i:02d}_{cmd.split()[0]}.txt',cpu=True)
        job['completed'].append(dict(step=cmd,seconds=sec))
        write(status,job)

def train_model(train):
    steps(train,[f'ice.blade train {k} {epochs} full {width}' for k,(epochs,width) in TRAIN.items()],
        dict(input=FILM,patches=sha(train/'annotations/blades.json')))
    for k in TRAIN:assert (train/f'weights/blade_full_{k}.pt').is_file()

def prep_clip(folder,name,frames,t,c):
    root=folder/name
    if not (root/'ice-project.json').is_file():
        film=folder/(name+'.mp4')
        # The original has a specific pattern of duplicated frames. Check
        # exact image equality against a new full scan after resampling.
        a,b=map(int,frames[[0,-1]])
        vf=f"select='between(n,{a},{b})*not(eq(mod(n,6),4))',setpts=N/(25*TB)"
        subprocess.run(['ffmpeg','-v','error','-nostdin','-i','input.mp4','-an','-vf',vf,'-frames:v',str(N),
             '-pix_fmt','yuv420p','-c:v','libx264','-qp','0','-threads','6','-preset','ultrafast','-r','25',
             '-movflags','+faststart','-y',str(film)],check=True)
        init(root,film)
    assert read(root/'work/cadence.json')['effective']==N
    cfg=read(root/'program.json')
    actual=sha(root/'input.mp4')
    assert actual==cfg['sha256']==read(root/'work/probe.json')['sha256']
    assert not list((root/'annotations').glob('*.json'))
    eq=[]
    anchors=[]
    for i,f in enumerate(frames):
        original=folder/'train/work/frames'/f'{f:05d}.jpg'
        saved=root/'work/frames'/f'{i:05d}.jpg'
        eq.append(sha(original)==sha(saved))
        j=t.idx[f]
        cm=c.cam[j]
        anchors.append(dict(frame=i,center=c.center[j].tolist(),angles_deg=np.degrees(cm[:3]).tolist(),
                      focal_px=float(np.exp(cm[3])),k=float(cm[4])))
    print(name,'identical images',sum(eq),'of',N,flush=True)
    assert all(eq)
    cfg.update(dimensions=c.dim.tolist(),appearance=dict(white_boots=True,dark_hair=True),
               views=[dict(id='camera',range=[0,N],type='moving',anchors=anchors)])
    write(root/'program.json',cfg)
    write(root/'source.json',dict(source=FILM,clip=actual,frames=frames.tolist(),exact_images=sum(eq)))
    return root

def run_mono(folder,key,bs):
    root=folder/key
    weights=root/'weights'
    weights.mkdir(exist_ok=True)
    hashes={}
    for k in TRAIN:
        path=f'blade_full_{k}.pt'
        shutil.copy2(folder/'train/weights'/path,weights/path)
        hashes[path]=sha(weights/path)
    assert set(hashes)=={p.name for p in weights.glob('*.pt')}
    assert not list((root/'annotations').glob('*.json'))
    cmds=list(sequence(False,False,bs,False))
    cmds=cmds[:cmds.index('ice.export')+1]+['tests.dataset --require-c3d']
    steps(root,cmds,dict(images=sha(root/'input.mp4'),program=sha(root/'program.json'),weights=hashes))
    assert read(root/'results/validation/invariants.json')['ok']

def run(folder,mode,bs):
    assert Path.cwd().resolve()==ROOT and sha('input.mp4')==FILM
    folder=folder.resolve()
    flag=folder/'design.json'
    cfg=dict(input=FILM,cuts=list(CUTS),padding_each_side=PAD,per_clip=N)
    if flag.is_file():
        assert read(flag)==cfg
    else:
        if folder.exists() and any(folder.iterdir()):raise ValueError('Choose an empty crossview trial folder')
        write(flag,cfg)
    t,c=load(),cameras()
    if mode in ('all','prepare'):
        prep_training(folder)
        for name,frames in clips(t):prep_clip(folder,name,frames,t,c)
    if mode in ('all','solve'):
        check_models()
        train_model(folder/'train')
        for name,frames in clips(t):run_mono(folder,name,bs)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('--batch',type=int,default=6)
    cli.add_argument('--mode',choices=['all','prepare','solve'],default='all')
    args=cli.parse_args()
    run(args.folder,args.mode,args.batch)
