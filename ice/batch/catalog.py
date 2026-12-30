"""Build a relocatable, fully static event library from per-program metadata."""
from collections import Counter
import cv2
import numpy as np
from . import LIBRARY, load, save, sha, slug, venue_dir

CORE = ('analysis.html','arcs.html','pose.npz','schema.json','summary.json','events.json',
        'motion.trc','motion.c3d','motion.glb','source_frames.csv','cameras.csv','capture.csv',
        'body.csv','hands.csv','skates.csv','jumps.csv','spins.csv','steps.csv','glides.csv',
        'spin_feet.csv','spin_phases.csv','research_selection.csv','edge_observability.csv',
        'blade_arcs.csv','validation/invariants.json')


def snapshot(p,m):
    """One logged frame per program, shared by both HTML views. Never edit the movie."""
    dest = p/'logs/catalog_frame.jpg'
    ref = p/'logs/catalog_frame.json'
    if (p/'work/boxes.npy').exists():
        box = np.load(p/'work/boxes.npy')
        idx = int(m.get('catalog_frame',len(box)//2))
        rect = box[idx,:4]
    elif (p/'results/pose.npz').exists():
        with np.load(p/'results/pose.npz') as d:
            lookup = d['source_to_view']
            idx = int(m.get('catalog_frame',len(lookup)//2))
            rect = d['box'][lookup[idx]]
    else:
        return None
    if dest.is_file() and ref.is_file():
        r = load(ref)
        if (r['frame']==idx and r['clip_sha256']==m['clip_sha256'] and sha(dest)==r['image_sha256']):
            return 'logs/catalog_frame.jpg'
    from ..util import project_frames
    with project_frames(p) as source:
        frame = source(idx)
    x,y,w,h = map(float,rect)
    width = min(1728,round(max(1.35*w,1.85*h)))
    height = round(width/1.6)
    a,b = int(np.clip(x-width/2,0,1920-width)),int(np.clip(y-height/2,0,1080-height))
    image = cv2.resize(frame[b:b+height,a:a+width],(768,480),interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(dest),image,[cv2.IMWRITE_JPEG_QUALITY,94]):
        raise IOError(dest)
    save(ref,dict(clip_sha256=m['clip_sha256'],image_sha256=sha(dest),frame=idx,
                  region_px=[a,b,width,height],image=dest.name))
    return 'logs/catalog_frame.jpg'


def is_verified(p,m):
    path = p/'logs/verification.json'
    if not path.is_file():
        return False
    data = load(path)
    if not m.get('mirror') and m.get('cut_review'):
        if any(not data.get(k,{}).get('passed') for k in ('geometry','axial','proportions','display','camera_probes')):
            return False
        audit = p/'results/validation/camera_test.json'
        if not audit.is_file() or data['camera_probes'].get('report_sha256') != sha(audit):
            return False
    if m.get('validation_scope')=='data':
        from .integrity import data_evidence
        if (not data.get('geometry',{}).get('passed') or not data.get('evidence')
                or not data['geometry'].get('contacts',{}).get('passed')
                or data['evidence']!=data_evidence(p,m,data['replay']['source_frames'])):
            return False
    return (data['sha256']==m['clip_sha256'] and data.get('finite',{}).get('passed')
            and data.get('replay',{}).get('passed') and data['replay']['replay_sha256']==sha(p/'replay/data.js')
            and set(data['outputs'])=={'pose.npz','motion.glb','motion.c3d','motion.trc'}
            and data.get('csv_sha256')=={f.name:sha(f) for f in (p/'results').glob('*.csv')}
            and all(data['checks'].get(s,{}).get('passed') for s in ['dataset','scene'])
            and all((p/'results'/key).is_file() and sha(p/'results'/key)==value
                    for key,value in data['outputs'].items())
            and all((p/'logs'/v['log']).is_file() and sha(p/'logs'/v['log'])==v['log_sha256']
                    for v in data['checks'].values()))


def browser_checks(p,m):
    checks = {}
    for browser in ['chrome','msedge']:
        path = p/f'logs/browser_{browser}.json'
        if not path.is_file():
            continue
        rec = load(path)
        if rec['video_sha256']!=m['clip_sha256']:
            raise ValueError(f'Stale playback results in {p.name}')
        if rec.get('viewer_files'):
            from .illustration import assets
            if rec['viewer_files']!=assets(p):
                continue
        if rec.get('replay_sha256')!=sha(p/'replay/data.js'):
            continue
        if (rec['complete'] and rec['all_frames'] and not rec['errors']
                and rec['tested']==rec['exact_pts']==m['metrics_summary']['source_frames']):
            checks[browser] = rec['exact_pts']
    return checks


def summary(p,m,profile,review,mirror):
    r = p/'results'
    stats = load(r/'summary.json')
    d = stats['metrics']
    events = load(r/'events.json')
    valid = load(r/'validation/invariants.json')
    if not (valid['ok'] and stats['source']['sha256']==m['clip_sha256']==valid['sha256']):
        raise ValueError('Inconsistent export '+p.name)
    item = {k:d[k] for k in ('source_frames','source_duration_s','effective_samples','capture_instants',
            'metric_observed','rate_hz','duration_metric_s','horizontal_path_m','peak_speed_mps',
            'speed_mean_mps','peak_frame','missing_capture_instants','source_view_errors_px')}
    for k in ('rotational_jumps','other_flights','glide_intervals','body_scale'):
        item[k] = stats[k]
    if stats.get('display_window'):
        window = stats['display_window']
        schema = load(r/'schema.json')
        if window != schema.get('display_window') or window['clip_sha256']!=m['clip_sha256']:
            raise ValueError('Stale display window for '+p.name)
        for key in ('rink_length_width_radius_m','wall_top_m'):
            if schema.get(key)!=stats.get(key):
                raise ValueError('Stale rink geometry for '+p.name)
            if key in stats:
                item[key] = stats[key]
        item['display_window'] = window
    item.update(shot_count=len(profile['views']),spin_intervals=len(events['spins']),
                spin_elements=len(events['spins'])-sum(len(v['codes'])-1 for v in review.get('spin_groups',[])),
                jumps=[{k:j[k] for k in ('code','duration_s','start_frame','end_frame','focus_frame',
                        'rise_above_chord_m','air_horizontal_m','rotation_turns')}
                       for j in events['flights'] if j['category']=='jump'],
                spins=[{k:v[k] for k in ('code','start_frame','end_frame','turns','direction','peak_rpm')}
                       for v in events['spins']],
                rink_boundary_m=valid['rink_boundary_m'],
                screened=load(r/'validation/selection.json')['summary'])
    if (r/'validation/camera_test.json').is_file():
        calibration = load(r/'validation/camera_test.json')
        item.update(board_px=calibration['board_px'],floor_px=calibration['floor_px'])
        for key in ('heldout_ice_normal_px','heldout_rays_px'):
            if key in calibration:item[key]=calibration[key]
    if not mirror and (r/'validation/blade_transfer.json').is_file():
        report = load(r/'validation/blade_transfer.json')
        pick = report['models'][report['selected']][-1]
        item.update(blade_profile=report['selected'],blade_coverage=pick['one_confident'],
                    blade_median_px=pick['reprojection']['endpoint_px']['median'])
    return item


def update(p):
    m = load(p/'meta.json')
    rec = load(p/'ice-project.json')
    profile = load(p/'program.json')
    baseline = bool(rec.get('mirror'))
    if not (m['clip_sha256']==rec['source_sha256']==profile['sha256']==sha(p/'input.mp4')):
        raise ValueError('Video changed at '+p.name)
    if [slug(m['slug']),m['segment_id'],m['event_id']]!=[p.name,p.parent.name,p.parent.parent.name]:
        raise ValueError('Wrong path for '+m['slug'])
    if m['venue_id']!=rec['venue_id'] or m['venue_id']!=profile.get('venue_id',m['venue_id']):
        raise ValueError('Inconsistent venue for '+p.name)
    if m['appearance']!=profile['appearance']:
        raise ValueError('Check appearance settings: '+p.name)
    review = load(p/'annotations/review.json') if (p/'annotations/review.json').is_file() else {}
    if review and review['sha256']!=m['clip_sha256']:
        raise ValueError('Unexpected review digest')
    m['review_summary'] = dict(
        score_graphics=[s['tag'] for s in review.get('score_graphics',[])],
        flight_boundaries=len(review.get('flights',[])),spins=[s['code'] for s in review.get('spins',[])],
        knee_contacts=len(review.get('knee_slide',[])),hand_contacts=len(review.get('hand_ice',[])),
        pose_relations=len(review.get('pose_relations',[])),legs_occluded=review.get('legs_occluded',[]),
        notes=review.get('review_notes',[]),image_order=len(review.get('image_order',[])),
        low_lunge=review.get('low_lunge',[]))
    if 'forearm_ice' in review:
        m['review_summary']['forearm_contacts'] = len(review['forearm_ice'])
    m['mirror'] = baseline
    m['links'] = dict(input='input.mp4',profile='program.json',project='ice-project.json',
                      venue='../../../../venues/'+slug(m['venue_id'])+'/venue.json',segment='../index.html')
    links = m['links']
    if review:
        links['review'] = 'annotations/review.json'
    poster = snapshot(p,m)
    if poster:
        links['poster'] = poster
    present = all((p/'results'/key).is_file() for key in CORE) and all(
        (p/'replay'/key).is_file() for key in ['index.html','data.js','app.js'])
    m['metrics_summary'] = {}
    m['checks'] = {}
    if present:
        m['metrics_summary'] = summary(p,m,profile,review,baseline)
        links.update(replay='replay/index.html',analysis='results/analysis.html',arcs='results/arcs.html',
                     summary='results/summary.json',media_audit='logs/media.json',
                     pose='results/pose.npz',schema='results/schema.json',events='results/events.json',
                     scene='results/motion.glb',c3d='results/motion.c3d',trc='results/motion.trc',
                     jumps_csv='results/jumps.csv',spins_csv='results/spins.csv',
                     validation='results/validation/invariants.json')
        for path in sorted((p/'results').glob('*.csv')):
            links[path.stem+'_csv'] = 'results/'+path.name
        for key,filename in [('camera_audit','camera_test.json'),('blade_audit','blade_transfer.json')]:
            target = 'results/validation/'+filename
            if (p/target).is_file():
                links[key] = target
        verified = is_verified(p,m)
        data_only = m.get('validation_scope')=='data'
        browser = {} if data_only else browser_checks(p,m)
        visual = p/'results/validation/visual/manifest.json'
        done = p/'logs/visual_review.json'
        inspected = False
        if visual.is_file():
            manifest = load(visual)
            links['visual'] = 'results/validation/visual/index.html'
            m['review_summary'].update(positions=manifest['positions'],distinct_frames=manifest['distinct_frames'])
            if done.is_file():
                review_log = load(done)
                inspected = (review_log.get('manifest_sha256')==sha(visual)
                             and manifest['pose_sha256']==sha(p/'results/pose.npz')
                             and manifest['review_sha256']==sha(p/'annotations/review.json')
                             and review_log.get('checked')==manifest['positions'])
                if inspected:
                    from .integrity import visual_evidence
                    evidence = visual_evidence(p)
                    if any(review_log.get(k)!=v for k,v in evidence.items()):
                        raise ValueError('Incorrect visual review inventory for '+p.name)
                    links['visual_review'] = 'logs/visual_review.json'
        if verified:
            links['verification'] = 'logs/verification.json'
        m['checks'] = dict(dataset_c3d_and_scene=verified,exact_seek_frames=browser,
                           visual_review=inspected if not baseline else None)
        if data_only:
            m['checks']['replay_arrays'] = verified
        complete = verified and (data_only or len(browser)==2) and (baseline or inspected)
        m['status'] = 'mirror' if baseline else ('complete' if complete else 'reviewing')
    else:
        if baseline:
            raise ValueError('Incomplete baseline mirror')
        m['status'] = 'processing'
    save(p/'meta.json',m)
    return m


def relative(m, *, per_program=False):
    row = {k:m[k] for k in ('slug','skater_name','status','mirror','source_slice_s',
                             'source_frame_interval','clip_sha256','appearance','metrics_summary',
                             'review_summary','checks')}
    if m.get('aliases'):
        row['aliases'] = m['aliases']
    if 'validation_scope' in m:
        row['validation_scope'] = m['validation_scope']
    row['links'] = {k:m['slug']+'/'+v for k,v in m['links'].items() if k not in ('segment','venue')}
    row['links']['meta'] = m['slug']+'/meta.json'
    if per_program:
        row.update(source_broadcast=m['source_broadcast'],source_audio=m['source_audio'],
                   source_fps=m.get('source_fps'))
    return row


def segment_programs(base,info):
    """Keep accepted programs immutable when appending to an existing segment."""
    locked = info.get('locked_metadata',{})
    paths = {p.parent.name:p for p in sorted(base.glob('*/meta.json'))}
    if locked.keys()-paths.keys():
        raise ValueError('Missing locked program in '+base.name)
    rows = []
    for name,digest in locked.items():
        path = paths[name]
        if sha(path)!=digest:
            raise ValueError('Locked metadata changed for '+name)
        m = load(path)
        if ((m['event_id'],m['segment_id'],m['slug'])!=(base.parent.name,base.name,name)
                or m['status'] not in ('complete','mirror')
                or m['clip_sha256']!=sha(path.parent/'input.mp4')):
            raise ValueError('Wrong locked program '+name)
        rows.append(m)
    rows.extend(update(path.parent) for name,path in paths.items() if name not in locked)
    return rows


def segment(base,event,info):
    from .web import segment_page
    rows = segment_programs(base,info)
    if not rows:
        raise ValueError('Missing program metadata in '+base.name)
    rows.sort(key=lambda v:(v.get('order',v['source_slice_s'][0]),v['slug']))
    if any(m['venue_id']!=event['venue_id'] for m in rows):
        raise ValueError('Segmentation crosses venues')
    if len({m['clip_sha256'] for m in rows})!=len(rows):
        raise ValueError('Duplicate clip within one segment')
    shared = all(m['source_broadcast']==rows[0]['source_broadcast'] and
                 m['source_audio']==rows[0]['source_audio'] for m in rows)
    profiles = [relative(v,per_program=not shared) for v in rows]
    data = dict(schema=1,segment_id=base.name,name=info['name'],event_id=event['event_id'],
                event_name=event['name'],venue_id=event['venue_id'],
                venue='../../../venues/'+event['venue_id']+'/venue.json',event='../event.json',
                interval='[start,end)',
                program_count=len(rows),new_programs=sum(not m['mirror'] for m in rows),
                status_counts=dict(Counter(v['status'] for v in rows)),programs=profiles,index='index.html')
    incoming = [m for m in rows if m['slug'] not in info.get('locked_metadata',{})]
    if incoming and all(m.get('validation_scope')=='data' for m in incoming):
        data['validation_scope'] = 'data'
        data['new_programs'] = sum(not m['mirror'] for m in incoming)
        data['locked_metadata'] = info.get('locked_metadata',{})
    if shared:
        data.update(source_broadcast=rows[0]['source_broadcast'],source_audio=rows[0]['source_audio'])
    else:
        data['source_scope']='program'
    if (base/'BATCH_REPORT.md').is_file():
        data['report'] = 'BATCH_REPORT.md'
    save(base/'segment.json',data)
    segment_page(base,data)
    return data


def rebuild(target=None):
    """Rebuild a selected event and merge published segments elsewhere read-only."""
    from .web import library_page
    events = []
    for path in sorted((LIBRARY/'events').glob('*/event.json'),reverse=True):
        event = load(path)
        name = slug(event['event_id'])
        if path.parent.name!=name or not (venue_dir(event['venue_id'])/'venue.json').is_file():
            raise ValueError('Invalid event or venue reference '+path.parent.name)
        prefix = 'events/'+name+'/'
        result = dict(event_id=name,name=event['name'],venue_id=event['venue_id'],
                      venue='venues/'+event['venue_id']+'/venue.json',event=prefix+'event.json',segments=[])
        for info in event['segments']:
            key = slug(info['id'])
            base = path.parent/key
            # A scoped build never creates files in an unrelated event.
            missing = not (base/'segment.json').exists() or not (base/'index.html').exists()
            if target==name or (target is None and missing):
                data = segment(base,event,info)
            else:
                if missing:
                    raise ValueError('Publish the missing segment with --event '+name)
                data = load(base/'segment.json')
                if (data['event_id'],data['segment_id'],data['venue_id'])!=(name,key,event['venue_id']):
                    raise ValueError('Invalid published segment reference')
            programs = []
            for row in data['programs']:
                dest = {k:row[k] for k in ('slug','skater_name','mirror','status','clip_sha256')}
                if row.get('aliases'):
                    dest['aliases'] = row['aliases']
                for field in ('rate_hz','display_window','rink_length_width_radius_m','wall_top_m'):
                    if row['metrics_summary'].get(field) is not None:
                        dest[field] = row['metrics_summary'][field]
                dest['links'] = {k:prefix+key+'/'+v for k,v in row['links'].items()
                                 if k in ('poster','meta','replay','analysis','visual','summary','schema',
                                          'pose','scene','trc','c3d','verification')}
                programs.append(dest)
            rates = {row['metrics_summary']['rate_hz'] for row in data['programs'] if row.get('metrics_summary')}
            result['segments'].append(dict(segment_id=key,name=info['name'],index=prefix+key+'/index.html',
                  data=prefix+key+'/segment.json',program_count=len(programs),programs=programs,
                  source_scope=data.get('source_scope','segment'),rates_hz=sorted(rates)))
        events.append(result)
    if target and not any(e['event_id']==target for e in events):
        raise ValueError('Unknown event '+target)
    items = [s for e in events for s in e['segments']]
    catalog = dict(schema=1,index='index.html',event_count=len(events),segment_count=len(items),
                   program_count=sum(item['program_count'] for item in items),events=events)
    save(LIBRARY/'catalog.json',catalog)
    library_page(LIBRARY,catalog)
    print('published',len(events),'events',len(items),'segments',catalog['program_count'],'programs')
    return catalog
