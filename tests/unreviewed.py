"""Remove the entire performance review, keep previously obtained image evidence.

Requires a full 'run.py film' cache. The compact deliverable does not store all
raw network predictions. The separate folder receives no body annotations.
"""
import shutil,argparse
from pathlib import Path
from run import read,write,sha,launch,sequence,FILM

def solve(src,folder,batch,publish=False):
    folder=folder.resolve()
    src=src.resolve()
    if folder==src or folder.is_relative_to(src/'work/frames'):raise ValueError('Choose a fresh project folder')
    key=folder/'work/auto_job.json'
    if folder.exists() and any(folder.iterdir()) and not key.is_file():raise ValueError('Choose an empty destination')
    if sha(src/'input.mp4')!=FILM:raise ValueError('Test designed for example project')
    if (folder/'annotations/review.json').exists():raise ValueError('Automatic evaluation cannot include post-processing labels')
    todo=list(sequence(False,False,batch,False))
    start=todo.index('ice.events')
    todo=[k for k in todo[start:todo.index('ice.export')+1] if not k.startswith('ice.mask ')]
    todo.append('tests.dataset --require-c3d')
    base=['cameras.npz','time.npz','boxes.npy','measure.npz','blade.npz','seg.npz','contours.npz',
          'phase.npz','probe.json','camera_stats.json','cadence.json','clock_report.json']
    for model in ('rtm','vit','hmr'):
        for variation in ('','_flip','_rot','_rot2'):
            if variation=='_rot2' and model=='hmr':continue
            base.append(model+variation+'.npz')
    files=['input.mp4','program.json']+['work/'+k for k in base]+['weights/blade_full_%d.pt'%i for i in (124,329,647)]
    spec=dict(steps=todo,hashes={f:sha(src/f) for f in files})
    if not key.exists():
        write(key,dict(config=spec,completed=[],cached=False))
    state=read(key)
    if state['config']!=spec:raise ValueError('Input change in cache')
    if not state['cached']:
        for rel in files:
            dest=folder/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src/rel,dest)
        shutil.copytree(src/'work/frames',folder/'work/frames',dirs_exist_ok=True)
        state['cached']=True
        write(key,state)
    for i,k in enumerate(todo):
        if i<len(state['completed']):continue
        seconds=launch(folder,k,folder/'logs'/(f'{i:02d}_'+k.split()[0]+'.txt'),cpu=True)
        state['completed'].append(dict(command=k,seconds=seconds))
        write(key,state)
    print('Done',folder)
    if publish:
        if not read(folder/'results/validation/invariants.json')['ok']:raise ValueError('Incomplete solution')
        dst=src/'results/automatic'
        dst.mkdir(exist_ok=True,parents=True)
        for name in ('events.json','pose.npz','schema.json','summary.json'):
            shutil.copy2(folder/'results'/name,dst/name)
        if (src/'annotations/checks.json').exists():
            (folder/'annotations').mkdir(exist_ok=True)
            for name in ('blades.json','checks.json'):
                shutil.copy2(src/'annotations'/name,folder/'annotations'/name)
            launch(folder,'ice.spotcheck eval solution',folder/'logs/postfit.txt')
            shutil.copy2(folder/'work/spot_report.json',dst/'spot_report.json')
        launch(src,'ice.comparison')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('src',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--batch',type=int,default=8)
    cli.add_argument('--publish',action='store_true',help='add ablation records to source project results after validation')
    solve(**vars(cli.parse_args()))
