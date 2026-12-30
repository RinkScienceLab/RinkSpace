"""Library commands for run.py. Only the venue builder writes shared assets.

The segment registry is event.json. A program joins a segment by adding its
own meta.json and clip-specific profile, without modifying any Python lists.
"""
from pathlib import Path
from contextlib import redirect_stdout
from . import ROOT, project, series, slug, load, save, sha, venue_dir
from .pipeline import run_stage, commands, OUTPUTS
from run import launch, check_models


def add_parser(modes):
    cli = modes.add_parser('batch',help='isolated venue projects, publication and offline verification')
    cli.add_argument('action',choices=['status','media','decode','prepare','venue','register','stage',
                    'solve','refresh','viewer','review','verify','browser','present','index','links','journey','report','baseline','mirror','accept','slim'])
    cli.add_argument('--event',help='target event (index refreshes only this event, links is always library-wide)')
    cli.add_argument('--segment',default=None,help='target segment (defaults to junior_women_sp, or all segments for slim)')
    cli.add_argument('--program',action='append',default=[],metavar='SLUG',
                     help='repeatable, defaults to all applicable projects')
    cli.add_argument('--media-root',type=Path,help='original video and audio folder, never stored')
    cli.add_argument('--media-file',type=Path,help='one original file, interleaved or video only')
    cli.add_argument('--check-decode',action='store_true',help='media only, compare decoded frames and audio timing (automatic for data projects)')
    cli.add_argument('--baseline',type=Path,default=ROOT,help='source of a mirror or base camera survey')
    cli.add_argument('--enroll-right',action='store_true',help='jointly survey a new right camera from the full set')
    cli.add_argument('--stage',choices=list(commands()),action='append',default=[])
    cli.add_argument('--batch',type=int,default=8)
    cli.add_argument('--cpu-onnx',action='store_true')
    cli.add_argument('--reuse-perception',action='store_true',
                     help='stage --stage fit only, require cached inference and recompute geometry')
    cli.add_argument('--force',action='store_true',help='ignore stage checkpoints for this invocation')
    cli.add_argument('--calibrated',action='store_true',help='use the calibrated cache-to-pose fit')
    cli.add_argument('--channel',choices=['chrome','msedge'],default='chrome')
    cli.add_argument('--relocated',action='store_true',
                     help='journey, browser (with full overlay readback), present: test a cache-free copy')
    cli.add_argument('--note',action='append',default=[],
                     help='review only, repeat for each finding from the final visual plates')
    cli.add_argument('--dry-run',action='store_true',
                     help='slim only, report candidate deletions and retained whitelist without removing files')
    slim_mode = cli.add_mutually_exclusive_group()
    slim_mode.add_argument('--keep-perception',action='store_true',
                           help='slim mode (default): retain neural perception and camera registration caches')
    slim_mode.add_argument('--frozen-only',action='store_true',
                           help='slim mode: retain only minimal frozen caches for refresh re-export')
    return cli


def programs(base,selected=(),including_mirrors=False,only_mirrors=False,*,read_only=False):
    """An unqualified write targets only new projects in a locked segment."""
    registry = base.parent/'event.json'
    segments = load(registry)['segments'] if registry.is_file() else []
    info = next((s for s in segments if s['id']==base.name),{})
    locked = info.get('locked_metadata',{})
    folders = [f.parent for f in base.glob('*/meta.json')]
    if selected:
        names = {slug(n) for n in selected}
        missing = names-{f.name for f in folders}
        if missing:
            raise KeyError(f'Unknown projects {missing}')
        folders = [f for f in folders if f.name in names]
    if not read_only:
        if selected and any(f.name in locked for f in folders):
            raise ValueError('Selected a locked program in '+base.name)
        folders = [f for f in folders if f.name not in locked]
    def order(p):
        m = load(p/'meta.json')
        return m.get('order',m['source_slice_s'][0]),p.name
    for f in sorted(folders,key=order):
        m = load(f/'meta.json')
        if [m['event_id'],m['segment_id'],m['slug']]!=[base.parent.name,base.name,f.name]:
            raise ValueError('Invalid program directory '+str(f))
        rec = f/'ice-project.json'
        mirror = (rec.exists() and load(rec).get('mirror')) or m['status']=='mirror'
        if (only_mirrors and mirror) or (not only_mirrors and (including_mirrors or not mirror)):
            yield f if read_only else project(f)


def media(folders,home,source=None,check_decode=False):
    from .media import cut,decoded_pictures,audio_alignment,no_audio
    if (home is None)==(source is None) or (source is not None and len(folders)!=1):
        raise ValueError('Supply --media-root or select one program and --media-file')
    digests = {}
    for p in folders:
        m = load(p/'meta.json')
        args = []
        for k in ('source_broadcast','source_audio'):
            ref = m.setdefault(k,m['source_broadcast'])
            if k=='source_audio' and ref is None:
                args.append(None)
                continue
            if (not ref or not ref.get('name') or any(c in ref['name'] for c in '/\\:')
                    or Path(ref['name']).name!=ref['name']):
                raise ValueError('Store only the source filename in metadata')
            path = source if source is not None else home/ref['name']
            if path.name!=ref['name']:
                raise ValueError('Media filename does not match the selected program')
            if path not in digests:
                digests[path] = sha(path)
            if digests[path]!=ref['sha256']:
                raise ValueError('Unexpected source digest for '+path.name)
            args.append(path)
        start,end = [round(v*1000) for v in m['source_slice_s']]
        info = cut(p,*args,start,end)
        if m.get('clip_sha256') and m['clip_sha256']!=info['sha256']:
            raise ValueError('Clip hash mismatch, review your source and muxer versions')
        m.update(clip_sha256=info['sha256'],source_frame_interval=info['video']['source_frame_interval'],
                 source_fps=info['video']['fps'])
        if check_decode or m.get('validation_scope')=='data':
            clip = p/'input.mp4'
            video = decoded_pictures(clip,args[0],start,end)
            proof = dict(sha256=info['sha256'],source_sha256=digests[args[0]])
            if video['source_frame_interval']!=m['source_frame_interval']:
                raise ValueError('Decoded source frame numbers differ from the packet audit')
            save(p/'logs/decoded.json',dict(proof,video=video,method='From frame zero, compare decoded planes and PTS.'))
            if args[1] is None:
                comparison = dict(proof,**no_audio())
            else:
                sound = audio_alignment(clip,args[1],start,end)
                comparison = dict(sha256=info['sha256'],source_sha256=digests[args[1]],**sound,
                    method='Full interval PCM plus normalized cross-correlation within 100 ms of each window.')
            save(p/'logs/audio_comparison.json',comparison)
        save(p/'meta.json',m)
        if not (p/'ice-project.json').exists():
            save(p/'ice-project.json',dict(schema=1,source_sha256=info['sha256'],recipe='venue',venue_id=m['venue_id']))
        print(p.name,info['video']['packets'],'original video packets')


def survey(folders,enroll=False,force=False):
    from .side import fit_projects
    from .enroll import enroll as bundle
    locations = {load(p/'ice-project.json')['venue_id'] for p in folders}
    if len(locations)!=1:
        raise ValueError('Survey a single venue at a time')
    home = venue_dir(locations.pop())
    if load(home/'venue.json').get('registration')=='surveyed_ptz':
        for p in folders:
            for cmd in ['background','rail','survey']:
                launch(p,'ice.batch.'+cmd,p/f'logs/register_{cmd}.txt')
            run_stage(p,'camera',force=force)
        return
    for p in folders:
        for cmd in ['background','retrieve','tripod','aerial']:
            launch(p,'ice.batch.'+cmd,p/f'logs/register_{cmd}.txt')
    if any(v['id']=='right' for p in folders for v in load(p/'program.json')['views']):
        if enroll:
            with (home/'survey.log').open('w',encoding='utf8') as stream,redirect_stdout(stream):
                fit_projects(folders,update=True,renew=True)
            with (home/'bundle.log').open('w',encoding='utf8') as stream,redirect_stdout(stream):
                bundle(folders)
        else:
            for p in folders:
                with (p/'logs/register_side.txt').open('w',encoding='utf8') as stream,redirect_stdout(stream):
                    fit_projects([p],renew=True)
    for p in folders:
        run_stage(p,'camera',force=force)


def verify(p):
    from .integrity import finite_data, replay_data
    digest = sha(p/'input.mp4')
    if digest!=load(p/'meta.json')['clip_sha256'] or digest!=load(p/'annotations/review.json')['sha256']:
        raise ValueError('Wrong source or review for '+p.name)
    checks = {}
    for tag,command in [('dataset','tests.dataset --require-c3d'),('scene','tests.scene')]:
        log = p/f'logs/verify_{tag}.txt'
        seconds = launch(p,command,log)
        checks[tag] = dict(passed=True,command=command,log=log.name,log_sha256=sha(log),seconds=seconds)
        if tag=='scene':
            checks[tag]['footwear'] = load(log)['footwear']
    outputs = {key:sha(p/'results'/key) for key in ('pose.npz','motion.glb','motion.c3d','motion.trc')}
    stats = finite_data(p)
    tables = {key:sha(p/'results'/key) for key in stats['table_rows']}
    result = dict(sha256=digest,outputs=outputs,csv_sha256=tables,checks=checks,finite=stats,replay=replay_data(p))
    meta = load(p/'meta.json')
    if meta.get('validation_scope')=='data':
        from .integrity import data_evidence
        result['evidence'] = data_evidence(p,meta,result['replay']['source_frames'])
    if not meta.get('mirror'):
        from .integrity import geometry_data
        from ..validation import delivery
        result.update(delivery(p),geometry=geometry_data(p))
        if meta.get('cut_review'):
            from .integrity import check_footwear, registration_evidence
            check_footwear(result,load(p/'logs/verify_scene.txt'))
            result['camera_probes'] = registration_evidence(p)
    save(p/'logs/verification.json',result)
    failed = [k for k in ('geometry','axial','proportions','display') if k in result and not result[k]['passed']]
    if failed:
        raise ValueError('Failed delivery checks for '+p.name+': '+', '.join(failed))
    print('PASS',p.name,flush=True)
    return result


def playback(p,channel):
    from .illustration import assets
    before_files=assets(p)
    record=p/f'logs/intervals_{channel}.json'
    launch(p,f'tests.intervals --channel {channel} --out logs/{record.name}',record.with_suffix('.txt'))
    intervals=load(record)
    if (not intervals['loop'] or intervals['source']!=sha(p/'input.mp4')
        or intervals['channel']!=channel or assets(p)!=before_files):
        raise ValueError('Interval test mismatch in '+p.name)
    save(record,dict(intervals,viewer_files=before_files,pose_sha256=sha(p/'results/pose.npz')))
    log = p/f'logs/browser_{channel}.txt'
    before = sha(p/'replay/data.js')
    launch(p,f'tests.playback --full --channel {channel} --result logs/browser_{channel}.json',log)
    row = load(p/f'logs/browser_{channel}.json')
    if (not row['complete'] or not row['all_frames'] or row['errors'] or row['tested']!=row['exact_pts']
            or before!=sha(p/'replay/data.js') or row['video_sha256']!=sha(p/'input.mp4')
            or row['tested']!=load(p/'results/summary.json')['metrics']['source_frames']):
        raise ValueError('Playback mismatch in '+p.name)
    if before_files!=assets(p) or row['max_pts_error_s']>=row['tolerance_s']:
        raise ValueError('Viewer changed or excessive video seek error')
    row['viewer_files'] = before_files
    row['replay_sha256'] = before
    save(p/f'logs/browser_{channel}.json',row)
    print(p.name,channel,row['tested'],'exact frames',flush=True)


def live_checks(p):
    """Test playback in motion, the arc export and its interactive page."""
    jobs = {'view_sync':'tests.view_sync --channel chrome --out logs/view_sync.json',
            'arc_numeric':'tests.arc_numeric','arcs_ui':'tests.arcs_ui --smoke'}
    for name,cmd in jobs.items():
        launch(p,cmd,p/f'logs/{name}.txt')
    live = load(p/'logs/view_sync.json')
    if live['sha256']!=sha(p/'input.mp4') or live['mismatches'] or live['callback_count']<=0:
        raise ValueError('Incorrect playback in motion for '+p.name)
    print(p.name,live['callback_count'],'presentations,',live['skips'],'frames skipped',flush=True)


def solve(p,bs=8,cpu=False,force=False,refresh=False):
    p = project(p)
    if not refresh:
        check_models()
    targets = ['export','audit'] if refresh else [
        'pose2d','pose3d','masks','inspect','difficult','fit','export','audit']
    for stage in targets:
        run_stage(p,stage,batch=bs,force=force,cpu_onnx=cpu)
    verify(p)


def run(args):
    action = args.action
    if getattr(args,'calibrated',False) and not args.reuse_perception:
        raise ValueError('--calibrated requires --reuse-perception')
    if getattr(args,'reuse_perception',False) and (action!='stage' or args.stage!=['fit']):
        raise ValueError('--reuse-perception requires stage --stage fit')
    if action=='slim':
        from .slim import slim
        mode = 'frozen-only' if getattr(args,'frozen_only',False) else 'keep-perception'
        return slim(args.event,args.segment,args.program,mode=mode,
                    dry_run=getattr(args,'dry_run',False),force=args.force)
    segment = args.segment or 'junior_women_sp'
    base = series(args.event or 'chongqing_gpf_2026',segment)
    if action=='venue':
        from .venue import extract
        return extract(args.baseline,load(base.parent/'event.json')['venue_id'])
    if action=='index':
        from .catalog import rebuild
        return rebuild(args.event)
    if action=='links':
        from .links import check
        result = check()
        if args.event:
            home = next(programs(base,including_mirrors=True),None)
            if home is not None:
                save(home/'logs/links.json',result)
        return result
    if action in ('journey','browser','present'):
        if any(load(p).get('validation_scope')=='data' for p in base.glob('*/meta.json')):
            raise ValueError('Data-only segment. Use verify, index, links and accept.')
    if action=='journey':
        from .browser import journey, relocated
        test = relocated if args.relocated else journey
        return test(base,args.channel,args.program)
    if action=='report':
        from .report import write_report
        return write_report(base)
    if action=='accept':
        from .integrity import accept
        return accept(base)
    programs_all = action in ('status','verify','browser','present')
    mirror = action in ('baseline','mirror')
    folders = list(programs(base,args.program,programs_all,mirror,read_only=action in ('status','verify')))
    if not folders:
        raise ValueError('No applicable projects')
    if action in ('browser','present') and args.relocated:
        from .browser import relocated_video
        return relocated_video(base,folders,args.channel,action)
    if action=='register':
        if args.enroll_right and args.program:
            raise ValueError('Enroll jointly from the full camera set, not a subset')
        return survey(folders,args.enroll_right,args.force)
    if action=='media':
        return media(folders,args.media_root,args.media_file,args.check_decode)
    if action=='review':
        from .integrity import record_review
        if len(folders)!=1:
            raise ValueError('Select one inspected program with --program')
        return record_review(folders[0],args.note)
    for p in folders:
        if action=='status':
            m = load(p/'meta.json')
            done = [key for key,files in OUTPUTS.items() if all((p/f).is_file() for f in files)]
            print(p.name,m['status'],', '.join(done),flush=True)
        if action in ('baseline','mirror'):
            from .integrity import baseline, mirror
            baseline(p) if action=='baseline' else mirror(p,args.baseline)
        if action in ('decode','prepare','stage'):
            stages = dict(decode=['decode'],prepare=['decode','detect','boxes'],stage=args.stage)[action]
            if not stages:
                raise ValueError('Specify at least one --stage')
            for stage in stages:
                run_stage(p,stage,batch=args.batch,force=args.force,cpu_onnx=args.cpu_onnx,
                          reuse_perception=args.reuse_perception, calibrated=getattr(args,'calibrated',False))
        if action in ('solve','refresh'):
            solve(p,args.batch,args.cpu_onnx,args.force or action=='refresh',action=='refresh')
        if action=='viewer':
            from .pipeline import venue_viewer
            original = sha(p/'replay/data.js')
            venue_viewer(p)
            if sha(p/'replay/data.js')!=original:
                raise ValueError('Viewer data changed unexpectedly')
            print(p.name,'viewer templates refreshed')
        if action=='verify':
            verify(p)
        if action=='browser':
            if args.channel=='chrome':
                live_checks(p)
            playback(p,args.channel)
        if action=='present':
            from .present import present
            present(p,args.channel)
