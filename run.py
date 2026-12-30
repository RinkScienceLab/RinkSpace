"""Local project and offline library runner. See README.md for model licenses and limitations."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FILM='252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4'
def read(file):return json.loads(Path(file).read_text(encoding='utf-8-sig'))
def write(file,data):
    Path(file).parent.mkdir(exist_ok=True,parents=True)
    tmp=Path(str(file)+'.new')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(file)
def sha(file):
    with open(file,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

_LOCAL_ROOTS = sorted({str(root) for root in (ROOT, Path(sys.prefix), Path(sys.base_prefix), Path.home())},
                      key=len, reverse=True)
_LOCAL_PREFIX = re.compile('(?:' + '|'.join(re.escape(root.replace('\\', '/')).replace('/', r'[\\/]+')
                                            for root in _LOCAL_ROOTS) + r')(?=[\\/]|$|["\'])', re.IGNORECASE)
_EXTERNAL_PATH = re.compile(
    r'''(?i)(?:\b[a-z]:[\\/]+|\\\\[^\\/\s]+[\\/]+|/(?:home|users)/)(?:[^"'\r\n]*[\\/])?([^"'\r\n\\/]*)''')


def portable_log(line):
    """Keep relative package names and remove local prefixes from tracebacks."""
    line = _LOCAL_PREFIX.sub('.', line)
    return _EXTERNAL_PATH.sub(r'\1', line)

def launch(folder,command,save=None,cpu=False):
    env=os.environ.copy()
    asset_home=env.get('ICE_ASSET_HOME') or str(ROOT)
    py_path=str(ROOT)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.update(ICE_ASSET_HOME=asset_home,PYTHONPATH=py_path,PYTHONSAFEPATH='1',
               PYTHONUTF8='1',HF_HUB_OFFLINE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='4')
    if cpu:env['CPU']='1'
    args=[sys.executable,'-P','-u','-m',*command.split()]
    start=time.monotonic()
    print(f'[{time.strftime("%H:%M:%S")}] {command}',flush=True)
    if save:
        save.parent.mkdir(parents=True,exist_ok=True)
        with save.open('w',encoding='utf8') as stream, subprocess.Popen(
                args,cwd=folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf8',errors='replace') as job:
            for line in job.stdout:
                stream.write(portable_log(line))
                stream.flush()
        if job.returncode:
            print('\n'.join(save.read_text('utf8',errors='replace').splitlines()[-24:]),flush=True)
            raise SystemExit(f'Failed: {command} ({job.returncode}). Log: {save.name}')
    else:subprocess.run(args,cwd=folder,env=env,check=True)
    return round(time.monotonic()-start,2)

def viewer(folder):
    dest=folder/'replay';dest.mkdir(exist_ok=True)
    for src in (ROOT/'replay').iterdir():
        if src.name!='data.js' and src.suffix in ('.html','.js','.css','.txt','.svg'):
            if (dest/src.name).resolve()!=src.resolve():shutil.copy2(src,dest/src.name)

def init(folder,source,film=False):
    if folder==ROOT or (folder.is_dir() and any(folder.iterdir())):raise ValueError('Choose a new, empty project directory')
    if source.suffix.lower()!='.mp4':raise ValueError('Supply a browser-decodable MP4 file.')
    if film and sha(source)!=FILM:raise ValueError('The example registration is for the supplied film only. For another movie, use init.')
    folder.mkdir(exist_ok=True,parents=True)
    shutil.copy2(source,folder/'input.mp4')
    for mod in ['scan','timeline']:launch(folder,'ice.'+mod,folder/f'logs/{mod}.txt')
    meta=read(folder/'work/probe.json')
    write(folder/'ice-project.json',dict(schema=1,source_sha256=meta['sha256'],recipe='film' if film else 'anchors'))
    viewer(folder)
    (folder/'annotations').mkdir(exist_ok=True)
    if film:
        for name in ['program.json','control.json','annotations/blades.json','annotations/review.json','annotations/checks.json','annotations/pairs.json','annotations/support_checks.json']:
            shutil.copy2(ROOT/name,folder/name)
    else:
        launch(folder,'ice.template')
    print(folder,meta['frames'],meta['duration'],read(folder/'work/cadence.json'))

def validate(folder,preview=False):
    rec=read(folder/'ice-project.json')
    if rec.get('mirror'):raise ValueError('A published mirror has no solver cache. Use verify.')
    digest=sha(folder/'input.mp4')
    if digest!=rec['source_sha256'] or digest!=read(folder/'work/probe.json')['sha256'] or digest!=read(folder/'program.json')['sha256']:
        raise ValueError('Video/profile mismatch. Choose a fresh directory.')
    if rec['recipe']=='film':
        if digest!=FILM:raise ValueError('Wrong source')
    elif rec['recipe']=='anchors':
        launch(folder,'ice.preflight' if preview else 'ice.template --check')
    elif rec['recipe']=='venue':
        from ice.batch import project
        project(folder)
    else:raise ValueError('Unknown recipe')
    return rec
def check_models():
    lock=read(ROOT/'model-lock.json')
    for rel,spec in lock.items():
        path=ROOT/rel
        if not path.is_file():raise FileNotFoundError(f'{path}  Run python run.py fetch after reviewing model licenses.')
        if sha(path)!=spec['sha256']:raise ValueError('File differs from model lock: '+rel)
    for path in ('models/multi-hmr2-main/src/multihmr2','models/dinov3-main/dinov3'):
        if not (ROOT/path).is_dir():raise ValueError('Run python run.py fetch to extract pinned sources')
    print('Model checksums verified:',len(lock),flush=True)
def sequence(film,train,bs,stress):
    yield 'ice.detect'
    if film:
        for name in ['features','board','bg','loops main low wide overhead','camera_solve low main wide overhead',
                    'rink main low','recipe close','calibrate refine','mapref','survey','moving --survey','floor',
                    'moving --survey --floor','recipe register']:yield 'ice.'+name
    else:yield 'ice.anchors'
    for name in ['rtm','rtm flip','rtm extra',f'vit all {4*bs}','measure',
                 f'hmr base {bs}',f'hmr flip {bs}',f'hmr rot {bs}','clocking','phase']:yield 'ice.'+name
    if train:
        for variant in ('124 165 full 24','647 175 full 32','329 180 full 24'):
            yield 'ice.blade train '+variant
    if film:yield 'ice.blade eval test'
    for name in ['blade infer 6','events',f'hardviews {bs}',f'mask full {min(6,bs)}',
                 'body','track','appearance','bootviews 6','orbit','observations','initialize',
                 'fit --tag fit6','refine fit6 start7 ev7','fit --init start7 --evidence ev7 --tag fit7 --adam 0 --lbfgs 135 220 260',
                 'correct fit7 start8 ev8','fit --init start8 --evidence ev8 --tag fit8 --adam 0 --lbfgs 120 200 310',
                 'fit --init fit8 --evidence ev8 --tag release --adam 0 --lbfgs 0 165 285 --release','contact',
                 'fit --init start9 --evidence ev8 --tag fit9 --adam 0 --lbfgs 82 155 244',
                 'ablate fit9 ev8 no_steel','hands fit9 hands','finalize']:
        yield 'ice.'+name
    if film:yield 'ice.spotcheck eval solution'
    yield 'ice.consistency'
    yield 'ice.export'
    if stress:
        yield 'ice.stress'
        yield 'ice.robustness'
        yield 'ice.boundary --fit'
    yield 'ice.selection'
    yield 'ice.arcs'
    yield 'ice.curvature'
    yield 'ice.supportstudy'
    if film:yield 'ice.supportcheck eval'
    yield 'ice.player'
    yield 'tests.dataset --require-c3d'
    yield 'ice.report'

def solve(folder,args):
    rec=validate(folder)
    if rec['recipe']=='venue':
        from ice.batch.cli import solve as solve_program
        if args.stress or args.retrain:raise ValueError('Venue projects use the reviewed, shared models and the core pipeline.')
        return solve_program(folder,args.batch)
    film=rec['recipe']=='film'
    train=args.retrain
    if train and not film:raise ValueError('Retraining requires the reviewed blade labels for the example film')
    if not 1<=args.batch<=32:raise ValueError('Expected batch size 1..32')
    check_models()
    viewer(folder)
    (folder/'weights').mkdir(exist_ok=True)
    if not train:
        for key in (124,329,647):
            src=ROOT/f'weights/blade_full_{key}.pt'
            shutil.copy2(src,folder/'weights'/src.name)
    pipeline=list(sequence(film,train,args.batch,args.stress))
    state=folder/'work/progress.json'
    profiles=[folder/'program.json',*(folder/'annotations').glob('*.json')]
    if film:profiles.append(folder/'control.json')
    if not train:profiles.extend((folder/'weights').glob('blade_full_*.pt'))
    settings=dict(sha=rec['source_sha256'],pipeline=pipeline,onnx_gpu=args.onnx_gpu,
                  inputs={f.relative_to(folder).as_posix():sha(f) for f in sorted(profiles)})
    job=read(state) if state.exists() else dict(settings=settings,completed=[])
    if job['settings']['pipeline']!=settings['pipeline']:
        # Recipe revisions may add stages. Recompute from the first changed
        # command provided no inputs changed. Cached raw frames stay intact.
        joint=0
        for done,want in zip(job['completed'],pipeline):
            if done['step']!=want:break
            joint+=1
        job['completed']=job['completed'][:joint]
        job['settings']['pipeline']=pipeline
    if job['settings']!=settings:
        raise ValueError('Changed settings or labels after solving began. Start a new job folder to avoid stale measurements.')
    write(state,job)
    for i,cmd in enumerate(pipeline):
        if i<len(job['completed']):continue
        save=folder/f'logs/{i:02d}_{cmd.split()[0]}.txt'
        sec=launch(folder,cmd,save,cpu=not args.onnx_gpu)
        job['completed'].append(dict(step=cmd,seconds=sec))
        write(state,job)
    print('Ready:',folder/'replay/index.html')

def refresh(folder):
    if (folder/'ice-project.json').exists():
        item=read(folder/'ice-project.json')
        if item.get('mirror'):raise ValueError('A published mirror has no solver cache. Use verify.')
        if item['recipe']=='venue':
            from ice.batch.cli import solve as solve_program
            return solve_program(folder,force=True,refresh=True)
    meta=read(folder/'work/probe.json')
    if sha(folder/'input.mp4')!=meta['sha256'] or read(folder/'program.json')['sha256']!=meta['sha256']:
        raise ValueError('Recording does not match the solved states')
    viewer(folder)
    audit=['ice.supportcheck eval'] if (folder/'annotations/support_checks.json').is_file() else []
    ablation=['ice.comparison'] if (folder/'results/automatic/pose.npz').is_file() else []
    if (folder/'work/boundary_fits.npz').is_file():ablation.append('ice.boundary')
    if (folder/'results/variants.npz').is_file():ablation.append('ice.replication')
    if (folder/'work/crossview_fits.json').is_file():ablation.append('ice.crossview')
    if (folder/'results/refits.npz').is_file():ablation.append('ice.landmarks')
    for cmd in ('ice.export','ice.selection','ice.arcs','ice.curvature','ice.supportstudy',*audit,*ablation,'ice.player','tests.dataset --require-c3d','ice.report'):
        launch(folder,cmd)
    print('Rebuilt:',folder/'replay/index.html')

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest='mode',required=True)
    modes.add_parser('fetch',help='download and check only the generic public dependencies')
    modes.add_parser('check',help='check public model hashes without network access')
    from ice.batch import cli as batch_cli
    batch_cli.add_parser(modes)
    for key,desc in [
        ('init','decode another film and create an editable local camera profile'),
        ('calibrate','review camera anchors, conditioning and projected rink overlay before fitting'),
        ('solve','fit an initialized project, automatically resume completed stages'),
        ('film','recompute the original input with supplied source-specific annotations'),
        ('refresh','re-export frozen solver states without neural networks'),
        ('verify','independently read and check exported trajectories')]:
        ap=modes.add_parser(key,help=desc)
        if key in ('init','film'):ap.add_argument('source',type=Path)
        ap.add_argument('project',type=Path,**({'nargs':'?','default':ROOT} if key in ('verify','refresh') else {}))
        if key in ('solve','film'):
            ap.add_argument('--batch',type=int,default=8,help='8 tested on a 16 GB CUDA card, reduce for smaller devices')
            ap.add_argument('--stress',action='store_true',help='also repeat optimization with alternative priors')
            ap.add_argument('--onnx-gpu',action='store_true',help='use CUDA for ONNX models if available')
            ap.add_argument('--retrain',action='store_true',help='relearn the three blade heads for the film recipe')
    args=cli.parse_args()
    if args.mode=='batch':return batch_cli.run(args)
    if args.mode=='fetch':
        subprocess.run([sys.executable,'-u','-m','ice.fetch'],cwd=ROOT,check=True)
        return check_models()
    if args.mode=='check':return check_models()
    folder=args.project.resolve()
    if args.mode=='calibrate':
        if validate(folder,True)['recipe']!='anchors':raise ValueError('Use calibrate with a generic init project only.')
        return
    if args.mode=='refresh':return refresh(folder)
    if args.mode=='verify':return launch(folder,'tests.dataset --require-c3d')
    if args.mode in ('init','film'):init(folder,args.source.resolve(),args.mode=='film')
    if args.mode in ('solve','film'):solve(folder,args)
if __name__=='__main__':main()
