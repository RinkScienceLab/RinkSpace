"""Read-only integrity checks for the original project and its light mirror."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
from . import ROOT, load, project, save, sha

PROTECTED = ('program.json','control.json','input.mp4','annotations','results',
             'work','output','start.html','replay')
MIRROR = ('input.mp4','program.json','annotations','results','replay')


def boundary_samples(window, take):
    """Source frames to inspect around the reviewed edit, including unregistered shots."""
    import numpy as np
    samples = set(window['clip_frames'])
    targets = {window['first_motion_u'], window['finish_u']}
    if window.get('board_hold'):
        targets.add(window['board_hold']['start_u'])
    for span in window['continuations']:
        a, b = span['u']
        targets.update((a-1, a, (a+b)//2, b, b+1, *span['anchors_u']))
    take = np.asarray(take, dtype=np.int64)
    last = take.max()
    for u in targets:
        if 0 <= u <= last:
            # First matching frame, or the nearest exposure if this capture was missed.
            samples.add(int(np.argmin(abs(take-u))))
    return samples


def visual_evidence(folder):
    """Validate the exact review material, without recording that it was viewed."""
    path = folder/'results/validation/visual/manifest.json'
    d = load(path)
    if (d['sha256']!=sha(folder/'input.mp4') or not (path.parent/'index.html').is_file()
            or d['pose_sha256']!=sha(folder/'results/pose.npz')
            or d['review_sha256']!=sha(folder/'annotations/review.json')):
        raise ValueError('Visual review no longer matches the film, annotations or export')
    pages = [row for section in d['pages'].values() for row in section]
    images = {row['file'] for row in pages}
    actual = {p.name for p in path.parent.glob('*.jpg')}
    if not pages or len(images)!=len(pages) or images!=actual:
        raise ValueError('Review sheet inventory differs from the manifest')
    if any(sha(path.parent/row['file'])!=row['sha256'] for row in pages):
        raise ValueError('Review image changed')
    ids = [f for row in pages for f in row['frames']]
    if len(ids)!=d['positions'] or len(set(ids))!=d['distinct_frames']:
        raise ValueError('Inconsistent review sample count')
    return dict(sha256=d['sha256'],manifest_sha256=sha(path),checked=len(ids),
                distinct_frames=len(set(ids)),sheets=len(pages),
                by_group={k:sum(len(r['frames']) for r in items) for k,items in d['pages'].items()})


def record_review(folder,notes):
    """Only call after looking at the final plates. Never inferred from solver status."""
    if not notes or any(not item.strip() for item in notes):
        raise ValueError('Supply observations from inspecting the review sheets')
    data = visual_evidence(folder)
    save(folder/'logs/visual_review.json',dict(data,notes=notes))
    print(folder.name,data['checked'],'review positions,',data['distinct_frames'],'frames')


def files(source,parts):
    for key in parts:
        path = source/key
        if path.is_file():
            yield key
        elif path.is_dir():
            for p in path.rglob('*'):
                if p.is_file():
                    yield p.relative_to(source).as_posix()
        else:
            raise FileNotFoundError(path)


def baseline(folder, initialize=False):
    """Compare path sets, lengths, nanosecond mtimes and complete SHA-256 digests."""
    folder = project(folder)
    if not load(folder/'ice-project.json').get('mirror'):
        raise ValueError('Select the baseline mirror')
    logs = folder/'logs'
    manifest = logs/'baseline_files.json'
    if initialize and manifest.exists():
        raise FileExistsError('The original inventory must remain immutable')
    previous = {} if initialize else load(manifest)
    def record(key):
        p = ROOT/key
        stat = p.stat()
        if not initialize and key in previous and stat.st_size!=previous[key][0]:
            return key,[stat.st_size,stat.st_mtime_ns,None]
        return key,[stat.st_size,stat.st_mtime_ns,sha(p)]
    inventory = {}
    with ThreadPoolExecutor(5) as pool:
        for key,v in pool.map(record,files(ROOT,PROTECTED)):
            inventory[key] = v
            if len(inventory)%10000==0:
                print('read',len(inventory),'files',flush=True)
    if initialize:
        save(manifest,inventory)
        return
    missing = sorted(set(previous)-set(inventory))
    added = sorted(set(inventory)-set(previous))
    changed = sorted(key for key in inventory.keys()&previous.keys() if previous[key]!=inventory[key])
    stats = dict(utc=datetime.now(timezone.utc).isoformat(),inventory_sha256=sha(manifest),
                 protected=list(PROTECTED),files=len(inventory),bytes=sum(row[0] for row in inventory.values()),
                 input_sha256=inventory['input.mp4'][2],method='file set, bytes, mtime_ns and SHA-256 for every file',
                 missing=missing,added=added,changed=changed,ok=not (missing or added or changed))
    save(logs/'baseline_check.json',stats)
    if not stats['ok']:
        raise ValueError(f'Baseline changes: missing={missing[:4]}, added={added[:4]}, changed={changed[:4]}')
    print('baseline verified',stats['files'],stats['bytes'])
    return stats


def portable_html(path,source):
    if path=='results/arcs.html':
        source = re.sub(r'<a href="../examples/blade_arcs\.py"[^>]*>[^<]*</a>','',source)
    if path=='results/crossview.html':
        source = source.replace('href="../start.html"','href="../../index.html"')
        source = source.replace('href="../docs/REUSE.md">复算说明','href="schema.json">数据字段说明')
    return source


def mirror(folder,source=ROOT):
    """Copy a published program without its work tree. Never modify the source.

    A second invocation compares every file and can adapt only the two original
    HTML documents whose links point outside the portable project.
    """
    folder = project(folder)
    meta = load(folder/'meta.json')
    source = Path(source).resolve()
    digest = sha(source/'input.mp4')
    if (folder==source or digest!=meta['clip_sha256'] or digest!=load(source/'program.json')['sha256']
            or digest!=load(source/'results/schema.json')['source_sha256']):
        raise ValueError('Mirror source and metadata do not match')
    rec = folder/'ice-project.json'
    if rec.exists() and not load(rec).get('mirror'):
        raise ValueError('Refusing to replace a reconstruction project')
    save(rec,dict(schema=1,source_sha256=digest,recipe='film',mirror=True,venue_id=meta['venue_id']))
    checked,adapted,total = 0,[],0
    for key in files(source,MIRROR):
        src,dst = source/key,folder/key
        dst.parent.mkdir(exist_ok=True,parents=True)
        if key in ('results/arcs.html','results/crossview.html'):
            html = src.read_text('utf8')
            portable = portable_html(key,html)
            if dst.exists() and dst.read_text('utf8') not in (html,portable):
                raise ValueError(f'Modified mirror file {key}')
            if html!=portable:
                adapted.append(key)
            if not dst.exists() or dst.read_text('utf8')!=portable:
                dst.write_text(portable,encoding='utf8',newline='\n')
            assert dst.read_text('utf8')==portable
        else:
            if not dst.exists():
                shutil.copy2(src,dst)
            if sha(src)!=sha(dst):
                raise ValueError(f'Mirror byte mismatch: {key}')
            checked+=1
        total+=dst.stat().st_size
    stats = dict(sha256=digest,identical=checked,link_changes_only=adapted,bytes=total,work_copied=False)
    save(folder/'logs/mirror_check.json',stats)
    print('mirror',stats)
    return stats


def finite_data(folder):
    """Check every float field, including observation weights and velocities.

    The original exchange schema requires NaN for uncalibrated views and
    non-metric instants. Camera evidence is also undefined when the acquisition
    clock has no image. Never silently fill either mask with invented values.
    """
    import csv
    import numpy as np
    base = folder/'results'
    schema = load(base/'schema.json')
    measurements = load(base/'validation/invariants.json')
    bounds = measurements['rink_boundary_m']
    if max(bounds.values())>0:
        raise ValueError('A centre or blade endpoint left the rink')
    fields,masked,checked = 0,{},0
    with np.load(base/'pose.npz',allow_pickle=False) as source:
        views = source['camera_ok']
        motion = source['capture_ok']
        seen = motion & (source['camera_count']>0)
        masks = dict(f=views[source['source_to_view']],j=views,u=motion)
        for k in source:
            a = source[k]
            if a.dtype.kind!='f':
                continue
            axis = schema['arrays'][k]['axes'].split()[0]
            mask = schema['arrays'][k].get('mask')
            ok = source[mask] if mask else (seen if k in ('contact_index','edge_index') else masks[axis])
            count = int(np.isnan(a).sum())
            if np.isinf(a).any() or not np.isfinite(a[ok]).all():
                raise ValueError(f'{k} contains a non-finite value at a measured position')
            if count:
                if not np.isnan(a[~ok]).all():
                    raise ValueError(f'{k} mixes missing and present data on a masked row')
                masked[k] = int((~ok).sum())
            fields += 1
            checked += a[ok].size
    counts = {}
    invalid = {'nan','-nan','+nan','inf','-inf','+inf','infinity','-infinity','+infinity'}
    for path in sorted(base.glob('*.csv')):
        with path.open('r',newline='',encoding='utf-8-sig') as stream:
            table = csv.reader(stream)
            header = next(table)
            n = 0
            for row in table:
                if len(row)!=len(header) or any(v.strip().lower() in invalid for v in row):
                    raise ValueError(f'{path.name} row {n+2} has invalid values or column count')
                n += 1
        counts[path.name] = n
    return dict(passed=True,fields=fields,checked_scalars=checked,invalid_in_valid=0,
                infinite=0,masked_rows=masked,table_rows=counts,rink_boundary_m=bounds)


def acquisition_map(profile, frames, shot, take):
    """Rebuild the view clock independently from the reviewed shot starts and exceptional spacings."""
    import numpy as np
    expected = np.empty(len(frames),dtype=np.int64)
    end = 0
    counts = dict(long=0,holds=0)
    for i,view in enumerate(profile['views']):
        a,b = np.searchsorted(frames,view['range'])
        if a!=end or b<=a or not (shot[a:b]==i).all():
            raise ValueError('Shot assignment disagrees with profile')
        end = b
        steps = np.ones(b-a,dtype=np.int64)
        steps[0] = a+view.get('acquisition_offset',0)
        previous = a
        for f,span in view.get('acquisition_steps',[]):
            j = np.searchsorted(frames,f)
            if not previous<j<b or frames[j]!=f or span<0 or span==1 or int(span)!=span:
                raise ValueError('Invalid reviewed spacing')
            previous = j
            steps[j-a] = span
            counts['long' if span else 'holds'] += 1
        expected[a:b] = steps.cumsum()
    if end!=len(frames) or not np.array_equal(take,expected-expected.min()):
        raise ValueError('Motion clock disagrees with the reviewed shot spacings')
    for cue in profile.get('clock_evidence',[]):
        j = np.searchsorted(frames,cue['frame'])
        if (not 0<j<len(frames) or frames[j]!=cue['frame'] or shot[j]==shot[j-1]
                or take[j]-take[j-1]!=cue['reviewed_gap']):
            raise ValueError('Cut disagrees with timing review')
    return dict(views=len(frames),cuts=len(profile['views'])-1,**counts)


def camera_evidence(profile, camera, data):
    """Check which frames carry calibration and how many held-out probes survived.

    A shot may have no detectable paint or boards. Such a shot contributes
    no samples to that distribution and must not appear as a zero error.
    """
    import numpy as np
    shot, valid = data['shot'], data['camera_ok']
    registered = [j for j,v in enumerate(profile['views']) if v['type']!='closeup']
    rows = camera['views']
    calibrated = np.isin(shot,registered)
    dissolve = (data['view_flags']&2)!=0
    if (not registered or camera['samples']!=len(shot)
            or camera['valid_samples']!=calibrated.sum()
            or camera['dissolve_samples']!=dissolve.sum()
            or not np.array_equal(valid,calibrated & ~dissolve)
            or [r['shot'] for r in rows]!=registered):
        raise ValueError('Camera coverage differs from the reviewed shots')
    counts = np.bincount(shot)
    if camera.get('probe_scope') and camera.get('observed_samples') != int(valid.sum()):
        raise ValueError('Camera report includes unobserved exposures')
    for r in rows:
        v = profile['views'][r['shot']]
        if r['id']!=v['id'] or r['range']!=v['range'] or r['samples']!=counts[r['shot']]:
            raise ValueError('Camera holdouts refer to a different shot')
        if camera.get('probe_scope'):
            n = int(valid[shot == r['shot']].sum())
            if (r.get('observed_samples') != n or r.get('excluded_probes', -1) < 0
                    or (r['samples'] == n and r['excluded_probes'])):
                raise ValueError('Invalid measured camera probe coverage')
    totals = {}
    for field in ('board_px','floor_px','heldout_rays_px','heldout_ice_normal_px'):
        aggregate = camera.get(field)
        # Floor views reserve tracks, whereas fixed cameras reserve board columns.
        source = 'heldout_floor_px' if field=='floor_px' else field
        parts = [r[source] for r in rows if r.get(source) is not None
                 and not (field=='board_px' and profile['views'][r['shot']]['type'] in ('floor','moving'))]
        if aggregate is None and not parts:
            continue
        if aggregate is None or aggregate['n']!=sum(a['n'] for a in parts):
            raise ValueError('Inconsistent camera measurement count in '+field)
        for a in [aggregate,*parts]:
            q = [a.get(k) for k in ('median','p90','p95','p99')]
            if (type(a['n']) is not int or a['n']<0
                    or (not a['n'] and any(x is not None for x in q))
                    or (a['n'] and (None in q or not np.isfinite(q).all()
                                    or q[0]<0 or q!=sorted(q)))):
                raise ValueError('Invalid camera measurement distribution in '+field)
        totals[field] = aggregate['n']
    return dict(shots=len(rows),registered=int(calibrated.sum()),observed=int(valid.sum()),probes=totals)


def registration_evidence(folder):
    """Bind calibration statistics to the published view mask, even after slimming."""
    import numpy as np
    profile = load(folder/'program.json')
    path = folder/'results/validation/camera_test.json'
    report = load(path)
    with np.load(folder/'results/pose.npz', allow_pickle=False) as d:
        coverage = camera_evidence(profile, report, d)
        good = d['camera_ok']
        if (report['sha256'] != profile['sha256']
                or not np.all(d['camera_count'][d['view_to_capture'][good]] > 0)
                or (coverage['registered'] != coverage['observed'] and not report.get('probe_scope'))):
            raise ValueError('Unmeasured views in camera evidence for '+folder.name)
        if report.get('probe_scope') and any((folder/'work').glob('fixed_*.npz')):
            from .probes import observed_report
            with np.load(folder/'work/cameras.npz', allow_pickle=False) as cameras:
                if (not np.array_equal(d['view_to_source'], cameras['ids'])
                        or not np.array_equal(good, cameras['valid'] & ~cameras['dissolve'])):
                    raise ValueError('Camera probe clock or mask changed in '+folder.name)
            if observed_report(folder) != report or load(folder/'work/camera_test.json') != report:
                raise ValueError('Camera probe residuals changed in '+folder.name)
    return dict(passed=True, report_sha256=sha(path), **coverage)


def packet_evidence(meta, audit, frames):
    """Validate a stream-copy audit from the original packet-only workflow."""
    from fractions import Fraction
    video = audit['video']
    start, end = meta['source_slice_s']
    i, j = meta['source_frame_interval']
    fps = meta['source_fps']
    if (not meta['source_audio'] or audit['sha256']!=meta['clip_sha256']
            or audit['interval']!='[start,end)' or audit['source_slice_s']!=[start,end]
            or not j-i==frames==video['packets'] or not (fps>0 and start<end)
            or [round(start*fps),round(end*fps)]!=[i,j]
            or abs(video['first_source_pts']*float(Fraction(video['source_time_base']))-start)>.00051
            or abs(video['source_end_s']-end)>.00051):
        raise ValueError('Inconsistent source cut or video packet count')
    for stream in (video,audit['audio']):
        if (not stream['identical_payload'] or stream['packets']<=0
                or not 0<=stream['max_abs_pts_error_s']<=.51*float(Fraction(stream['clip_time_base']))):
            raise ValueError('Stream copy changed payloads or timestamps')


def data_evidence(folder, meta, frames):
    """Tie the delivery to the audited input, review, clock and exports."""
    import numpy as np
    from .media import evidence
    profile = load(folder/'program.json')
    camera = load(folder/'results/validation/camera_test.json')
    with np.load(folder/'results/pose.npz',allow_pickle=False) as data:
        mapping = acquisition_map(profile,data['view_to_source'],data['shot'],data['view_to_capture'])
        calibration = camera_evidence(profile,camera,data)
    audit = load(folder/'logs/media.json')
    packets = meta.get('media_check')=='packets'
    if packets:
        packet_evidence(meta,audit,frames)
        lag = None
    else:
        decoded, sound = [load(folder/f'logs/{key}.json') for key in ('decoded','audio_comparison')]
        lag = evidence(meta, audit, decoded, sound, frames)
    validation = folder/'results/validation'
    clock = load(validation/'cadence.json')
    inv = load(validation/'invariants.json')
    if (not inv['ok'] or not camera['sha256']==inv['sha256']==meta['clip_sha256']
            or not clock['source_frames']==inv['source_frames']==frames
            or not inv['view_samples']==camera['samples']==clock['effective']
            or (not packets and clock['source_fps']!=meta['source_fps'])
            or (packets and abs(clock.get('source_fps',meta['source_fps'])-meta['source_fps'])>.001)
            or clock['sample_rate']!=load(folder/'results/summary.json')['metrics']['rate_hz']):
        raise ValueError('Inconsistent timing, camera or invariants in '+folder.name)
    paths = ('program.json','annotations/review.json','logs/media.json',
             'results/validation/cadence.json','results/validation/camera_test.json',
             'results/validation/invariants.json','results/summary.json','results/events.json','results/schema.json')
    if not packets:
        paths += ('logs/decoded.json','logs/audio_comparison.json')
    result = dict(sha256={k:sha(folder/k) for k in paths}, audio=audit['audio'],
                  max_delay_samples=lag, sample_rate=clock['sample_rate'], acquisition=mapping, camera=calibration)
    result['video_packets' if packets else 'decoded'] = frames
    return result


def reviewed_contacts(d, review, flights):
    """Check calibrated support cues on the view clock and jump endpoints on the motion clock."""
    import numpy as np
    f, u = d['view_to_source'], d['view_to_capture']
    ok, touch, side = d['camera_ok'], d['contact'], d['review_support']
    from ..posture import extra_contacts
    required = extra_contacts(f,review)
    anchors = np.flatnonzero(ok & (side>=0))
    required[anchors,side[anchors]] = True
    j,k = np.where(required & ok[:,None])
    gaps = d['rocker'][u[j],k,:,2].min(-1)
    missed = ~touch[u[j],k] | ~(gaps<=.014001)
    mismatches = {}
    for key,values,expected in [('observed_support',touch,True),('pick_contact',touch,True),
                                ('visible_free',touch,False),
                                ('knee_slide',d['knee_ice'],True),('low_lunge',d['knee_ice'],False)]:
        bad = []
        for a,b,foot,*_ in review.get(key,[]):
            use = ok & (f>=a) & (f<=b)
            k = 'LR'.index(foot)
            wrong = values[u,k]!=expected
            if key=='pick_contact':
                # The rocker runs from heel to toe. A low heel alone
                # cannot witness a pick, even if the blade has contact.
                z = d['rocker'][u,k,:,2]
                wrong |= ~(z[:,-1]<=.014001) | (z.argmin(-1)!=z.shape[1]-1)
            elif key=='observed_support':
                wrong |= ~(d['rocker'][u,k,:,2].min(-1)<=.014001)
            bad.extend(f[use & wrong].tolist())
        mismatches[key] = bad
    # Deduplicate on the acquisition clock. Two views across a cut can
    # describe one supported instant, even if only one carries a cue.
    for key,code in [('hand_support',8),('seated',9)]:
        actual = d['support']==code
        if not (review.get(key) or actual.any()):
            continue
        expected = np.zeros_like(actual)
        for a,b in review.get(key,[]):
            expected[u[ok & (f>=a) & (f<=b)]] = True
        invalid = (actual!=expected) | (actual & touch.any(1))
        if key=='hand_support':
            invalid |= actual & d['knee_ice'].any(1)
        # Report capture indices, since an erroneous support label can
        # also lie in an exposure gap with no source frame.
        mismatches[key+'_captures'] = np.flatnonzero(invalid).tolist()
    bounds, wrong = 0, []
    cues = review.get('flights',[])
    for cue,event in zip(cues,flights if cues else [],strict=True):
        for key,role,position in [('off','launch','u0'),('on','landing','u1')]:
            foot = cue.get(key+'_side')
            if not foot:
                continue
            bounds += 1
            sample = event[position]
            views = u[ok & (f==cue[key])]
            if (not len(views) or not np.all(views==sample) or not touch[sample,'LR'.index(foot)]
                    or event[role]['dominant']!=foot):
                wrong.append(cue[key])
    return dict(passed=not (missed.any() or any(mismatches.values()) or wrong),
                support_views=len(j), missed=f[j[missed]].tolist(), cue_errors=mismatches,
                reviewed_endpoints=bounds, endpoint_errors=wrong)


def torso_twist(body):
    """Unsigned angle between leftward shoulder and hip axes around the trunk, in degrees."""
    import numpy as np
    x = body.astype(float)
    spine = x[:,5]+x[:,6]-x[:,11]-x[:,12]
    # Cross products project out the axial component and rotate both axes equally.
    a = np.cross(spine,x[:,5]-x[:,6])
    b = np.cross(spine,x[:,11]-x[:,12])
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),(a*b).sum(-1)))


def geometry_data(folder):
    """Recompute clearances from the exchanged tracks, including gap samples.

    Frame numbers can be -1 at a gap. Capture indices remain defined.
    This checks the documented pairs of segments, not a closed surface mesh.
    """
    import numpy as np
    from .qa import finger_rail_gap, separation_check, swept_check
    review = load(folder/'annotations/review.json')
    extra = {}
    with np.load(folder/'results/pose.npz', allow_pickle=False) as data:
        d = {k:data[k] for k in ('body','hand','blade','forward','up','rocker','camera_count',
                                 'capture_ok','primary_source','view_to_source','view_to_capture')}
        if 'pose_available' in data:
            d['pose_available'] = data['pose_available']
        if 'pose_available' in data or load(folder/'meta.json').get('validation_scope')=='data':
            d.update({k:data[k] for k in ('camera_ok','contact','review_support','knee_ice','support')})
            events = load(folder/'results/events.json')
            extra['contacts'] = reviewed_contacts(d,review,events['flights'])
            twist = torso_twist(d['body'][d['capture_ok']])
            extra['trunk_twist_deg'] = dict(peak=float(twist.max()),over_90=int((twist>90).sum()))
    good = d['capture_ok']
    shown = d.get('pose_available',good)
    static = separation_check(d, include_gaps=True)
    extended = 'contacts' in extra
    swept = swept_check(d, include_gaps=True, include_limbs=True, include_body=extended, certify=True)
    if len(static)!=4 or len(swept)!=(22 if extended else 7):
        raise ValueError('Incomplete separation check')
    violations = sum(row['below'] for table in (static,swept) for row in table.values())
    unresolved = sum(row['unresolved'] for row in swept.values())
    grips = []
    ids = d['view_to_source']
    for a,b,hand,target,_ in review.get('pose_relations',[]):
        if not target.endswith('_skate'):
            continue
        captures = d['view_to_capture'][(ids>=a)&(ids<=b)]
        samples = np.arange(captures.min(),captures.max()+1)
        if not shown[samples].all():
            raise ValueError('Missing position during skate hold')
        gap = 1000.*finger_rail_gap(d['hand'][samples,'LR'.index(hand[0])],
                                   d['blade'][samples,'LR'.index(target[0])])
        if not np.isfinite(gap).all():
            raise ValueError('Invalid finger distance')
        grips.append(dict(frames=[a,b],hand=hand,target=target,n=len(gap),
                          maximum_mm=float(gap.max()),capture=int(samples[gap.argmax()]),
                          above_25mm=int((gap>25.).sum())))
    misses = sum(row['above_25mm'] for row in grips)
    minimum = float(d['rocker'][shown,...,2].min())
    support_ok = not extra or extra['contacts']['passed']
    return dict(passed=support_ok and not (violations or unresolved or misses) and minimum>=-1.e-5,
                unresolved=unresolved,**extra,
                metric_instants=int(good.sum()),interpolated=int((shown&(d['camera_count']==0)).sum()),
                minimum_rocker_m=minimum,separation=static,interframe=swept,
                below=violations,grips=grips,above_25mm=misses)


def _motion_blocks(payload, d, decode):
    """Check acquisition metrics, per-view evidence and variable-length contours."""
    import numpy as np
    take = d['view_to_capture']
    views,instants = len(take),len(d['time'])
    if (payload['version'] not in (1,2) or not np.isfinite(payload['fps'])
            or not np.allclose(np.diff(d['time'])*payload['fps'],1.,rtol=0.,atol=1.e-7)):
        raise ValueError('Inconsistent acquisition rate')
    result = {}
    def compare(name, target, mul, eps=0.):
        actual = decode(name).reshape(target.shape)
        if payload['blocks'][name][1]!=mul:
            raise ValueError('Wrong scale in '+name)
        ok = np.isfinite(target)
        if not ok.any():
            raise ValueError('No matching measurements for '+name)
        error = abs(actual[ok]-target[ok].astype(float))
        if target.dtype.kind in 'iub':
            limit = 0.
        else:
            limit = eps+2*np.finfo('f').eps*abs(target[ok])
            if payload['blocks'][name][0]!='float32':
                limit += .5/mul
        if not np.all(error<=limit):
            raise ValueError(f'Replay mismatch in {name}, maximum difference {error.max()}')
        result[name] = dict(shape=list(target.shape),compared=int(error.size),maximum=float(error.max()))
    for name,field,mul in (
            ('frames','primary_source',1),('phase','phase',1),('contact','support',1),
            ('touch','contact',1),('edge','edge',1),('root','centre',1000),('center','trajectory',1000),
            ('roll','roll',100),('pitch','pitch',100),('knee','knee',100),('elbow','elbow',100),
            ('height','clearance',1000),('conf','edge_index',250),('touchQ','contact_index',250),
            ('trunk','trunk_tilt',100),('speed','speed',1000),('dist','distance',1000),
            ('vz','v_z',1000),('velocity','velocity',1000),('yaw','yaw_unwrapped',1),
            ('box','box',4),('points','image_observation',4),('weights','image_weight',250),
            ('blades','blade_observation',4),('bladeQ','blade_weight',250)):
        compare(name,d[field],mul)
    compare('quality',np.column_stack([d['body_index'],d['foot_index'],d['hand_index']]),250)
    compare('range',d['row_sensitivity'].clip(0.,9999.),1)
    compare('cameras',np.column_stack([d['camera_centre'],d['camera_R'].reshape(views,9),
                                      d['camera_focal'],d['camera_distortion']]),1)
    compare('spin',d['rps'].astype(float)*60.,10)
    compare('tip',d['blade'].astype(float).mean(axis=2),1000,3.e-6)
    velocity = d['blade_velocity'].astype(float)
    compare('bspd',np.linalg.norm(velocity[...,:2],axis=-1),1000)
    compare('blade3',np.linalg.norm(velocity,axis=-1),1000)
    # Per-view unit axes are re-normalized when packed into the exchange file.
    scale = 1 if payload.get('display_window') else 30000
    compare('fwd',d['forward'][take],scale,5.e-7)
    compare('up',d['up'][take],scale,5.e-7)
    for key,count in [('cue',2*views),('travel',2*instants),('delta',2*instants),
                      ('rollDelta',2*instants),('footPath',2*instants),('shift',instants),
                      ('follow',3*instants),('facing',instants)]:
        if len(decode(key))!=count:
            raise ValueError('Wrong replay block length in '+key)
    if {'mirrored','leverage','shoeUV'} & payload['blocks'].keys():
        if (len(decode('mirrored')),len(decode('leverage')),len(decode('shoeUV')))!=(16*views,6*views,4*views):
            raise ValueError('Wrong edge observation count')
    if {'isoline','isostart','isomap'} & payload['blocks'].keys():
        stops = decode('isostart')
        if (len(stops)!=views+1 or stops[0]!=0 or np.any(np.diff(stops)<0)
                or np.any(stops!=np.floor(stops)) or 2*stops[-1]!=len(decode('isoline'))
                or len(decode('isomap'))!=3*views):
            raise ValueError('Invalid contour offsets')
    return result


def replay_footwear(payload, take, decode):
    """Bound the rigid hull and articulated shaft from decoded data.js values."""
    import numpy as np
    from ..footwear import viewer_shell, ANKLE, CUFF_HEIGHT, CUFF_RADIUS, EDGE
    from ..skeleton import boot_clearance, unit, norm
    shell = payload.get('bootShell', {})
    expected = viewer_shell()
    if shell.keys()!=expected.keys() or any(not np.array_equal(shell[k],v) for k,v in expected.items()):
        raise ValueError('Unknown replay boot geometry')
    if any(payload['blocks'][name][:2]!=['float32',1] for name in ('fwd','up','steel')):
        raise ValueError('Quantized shoe transform')
    start,end = payload['display_window']['u']
    visible = (take>=start) & (take<=end)
    size = payload['scale']
    if not visible.any() or not size==payload['report']['body_scale'] or size<=0.:
        raise ValueError('Missing footwear samples or incorrect scale')
    def read(name,*shape):
        return decode(name).reshape(len(take),*shape)[visible]
    up = unit(read('up',2,3))
    right = unit(np.cross(read('fwd',2,3),up))
    fwd = unit(np.cross(up,right))
    steel = read('steel',2,5,3)
    mid = steel[:,:,2]
    predicted = mid[:,:,None]+size*(EDGE[:,1:2]*fwd[:,:,None]+EDGE[:,2:3]*up[:,:,None])
    if np.max(abs(steel-predicted))>5.e-6:
        raise ValueError('Viewer rocker detached from the steel')
    # Every rigid vertex is a convex combination of the contact edge,
    # elliptical sections and the ankle rim. A blended upper vertex lies
    # between this hull and the union of the ankle ball and shank cylinder.
    ankle = mid+size*(ANKLE[1]*fwd+ANKLE[2]*up)
    body = read('xyz',-1,3)
    shin = unit(body[:,13:15]-body[:,15:17])
    z = shin[...,2]
    if np.min(norm(shin))<.99 or np.min(norm(right))<.99:
        raise ValueError('Degenerate boot or shin axis')
    bottom = ankle[...,2]-size*CUFF_RADIUS
    top = ankle[...,2]+size*(CUFF_HEIGHT*z-CUFF_RADIUS*np.sqrt(np.maximum(0.,1.-z*z)))
    low = np.minimum.reduce([steel[...,2].min(2),boot_clearance(mid,fwd,up,size),bottom,top])
    if not np.isfinite(low).all() or low.min() < -1.e-5:
        raise ValueError('Replay shoe hull crosses the ice')
    return dict(views=int(visible.sum()), minimum_m=float(low.min()),
                minimum_cuff_m=float(np.minimum(bottom,top).min()), passed=True)


def replay_data(folder):
    """Compare decoded viewer blocks with the exchange arrays, on their own clocks."""
    import base64
    import json
    import numpy as np
    from . import read
    path = folder/'replay/data.js'
    text = read(path).strip()
    prefix = 'window.ICE_DATA='
    if not text.startswith(prefix):
        raise ValueError('Unknown replay schema')
    payload = json.loads(text[len(prefix):].removesuffix(';'))
    schema = load(folder/'results/schema.json')
    if (payload['events']!=load(folder/'results/events.json')
            or payload['report']!=load(folder/'results/summary.json')
            or payload['dim']!=schema['rink_length_width_radius_m']
            or payload['fps']!=schema['uniform_hz']):
        raise ValueError('Stale replay events, metrics or rink parameters')
    sizes = {}
    def decode(key):
        kind,mul,blob = payload['blocks'][key]
        if kind not in ('uint8','int16','int32','float32') or not np.isfinite(mul) or mul<=0:
            raise ValueError('Invalid replay encoding in '+key)
        raw = np.frombuffer(base64.b64decode(blob,validate=True),dtype=kind)
        value = raw.astype(float)/mul
        if not np.isfinite(value).all():
            raise ValueError('Non-finite replay data in '+key)
        sizes[key] = int(value.size)
        return value
    fields = {}
    with np.load(folder/'results/pose.npz',allow_pickle=False) as d:
        view = d['camera_ok']
        u = d['view_to_capture']
        n,j,m = len(d['pts']),len(view),len(d['time'])
        if (payload['profile']['frames']!=n or payload['profile']['sha256']!=sha(folder/'input.mp4')
                or u.shape!=(j,) or u.min()<0 or u.max()>=m):
            raise ValueError('Replay source or sample count mismatch')
        for key,field in [('valid','camera_ok'),('flags','view_flags'),('idx','source_to_view'),
                          ('ids','view_to_source'),('shot','shot'),('take','view_to_capture'),
                          ('good','capture_ok'),('approx','camera_count')]:
            if not np.array_equal(decode(key),d[field]):
                raise ValueError('Replay mismatch in '+key)
        extra = {}
        if schema['version'] >= 2:
            window = schema['display_window']
            if (payload['version']!=2 or payload['display_window']!=window
                    or payload['start']!=window['clip_frames'][0]
                    or not np.array_equal(decode('viewCount'),d['view_count'])
                    or not np.array_equal(decode('captureFlags'),d['capture_flags'])
                    or not np.array_equal(decode('visible'),d['pose_available'])):
                raise ValueError('Stale display window, flags or pose visibility')
            extra['footwear'] = replay_footwear(payload,u,decode)
        if 'localBody' in payload['blocks'] and 'local_body' not in d:
            raise ValueError('Unexpected uncalibrated replay views')
        if 'local_body' in d:
            if (np.any(view & d['local_body']) or
                    (d['local_body'].any() or 'localBody' in payload['blocks'])
                    and not np.array_equal(decode('localBody'),d['local_body'])):
                raise ValueError('Inconsistent local-only visibility in the replay')
        pts = decode('ts')
        if pts.shape!=(n,) or payload['blocks']['ts'][1]!=1000000:
            raise ValueError('Replay timestamp count mismatch')
        dt = float(np.max(np.abs(pts-d['pts'])))
        if not dt<=.00000051:
            raise ValueError('Replay timestamps do not match the film array')
        for key,field in [('xyz','body'),('hands','hand'),('steel','rocker'),
                          ('projected','body_uv'),('handuv','hand_uv'),('steeluv','blade_uv')]:
            is_pixel = field.endswith('_uv')
            target = d[field] if is_pixel else d[field][u]
            value = decode(key).reshape(target.shape)
            # Compare every available display pose, including unregistered views.
            mask = np.isfinite(target).reshape(j,-1).all(axis=1)
            if not mask[view].all():
                raise ValueError('Missing measured data in '+field)
            delta = np.abs(value-target)[mask]
            raw = key=='steel' and schema['version']>=2
            step = 0. if raw else 1./payload['blocks'][key][1]
            # The data writer scales float32 values before rounding to integers.
            if (step!=(0. if raw else 1./8 if is_pixel else 1./1000) or not np.isfinite(delta).all()
                    or np.max(delta)>.5*step+np.finfo('f').eps*np.abs(target[mask]).max()):
                raise ValueError('Replay quantization exceeded in '+key)
            fields[key] = dict(source=field,shape=list(target.shape),compared_rows=int(mask.sum()),
                               scalars=delta.size,unit='px' if is_pixel else 'm',
                               step=step,max_component_difference=float(delta.max()))
        motion = _motion_blocks(payload,d,decode)
        for key in payload['blocks'].keys()-sizes.keys():
            decode(key)
    return dict(passed=True,replay_sha256=sha(path),max_pts_difference_s=dt,fields=fields,**extra,
                source_frames=n,views=j,captures=m,motion=motion,finite_blocks=len(sizes),finite_scalars=sum(sizes.values()))


def check_footwear(result, scene):
    """Require complete clearance proof for both shoes, cuffs and replay data."""
    glb = result['checks']['scene'].get('footwear',{})
    replay = result['replay'].get('footwear',{})
    if (set(glb)!={'L_shoe','R_shoe','L_cuff','R_cuff'} or glb!=scene.get('footwear')
            or not all(v['vertices']>0 and v['minimum_m']>=-1.e-5
                       and v.get('sweep',{}).get('passed')
                       and v['sweep']['intervals']==scene.get('samples',0)-1
                       and v['sweep']['minimum_probe_m']>=-1.e-5 for v in glb.values())
            or not replay.get('passed') or replay['views']<=0 or not replay['minimum_m']>=-1.e-5):
        raise ValueError('Missing or invalid exported boot clearances')


def accept(base):
    """Read-only publication check, including evidence from the final HTML."""
    from . import LIBRARY, read
    from .catalog import CORE, browser_checks, is_verified, relative
    from .illustration import assets
    from .links import check
    from .report import report
    catalog = load(LIBRARY/'catalog.json')
    group = load(base/'segment.json')
    section, = [s for item in catalog['events'] if item['event_id']==base.parent.name
                for s in item['segments'] if s['segment_id']==base.name]
    rows = group['programs']
    names = [d['slug'] for d in rows]
    if (not rows or len(rows)!=group['program_count'] or len(rows)!=section['program_count']
            or len(set(names))!=len(names) or set(names)!={f.parent.name for f in base.glob('*/meta.json')}
            or names!=[p['slug'] for p in section['programs']]):
        raise ValueError('Catalog, segment and program directories disagree')
    html = read(base/'index.html')
    digest = dict(library_sha256=sha(LIBRARY/'index.html'),segment_sha256=sha(base/'index.html'))
    data_only = group.get('validation_scope')=='data'
    frames,visual_frames,sheets = 0,0,0
    for row,entry in zip(rows,section['programs']):
        p = base/row['slug']
        meta = load(p/'meta.json')
        mirror = load(p/'ice-project.json').get('mirror',False)
        clip = sha(p/'input.mp4')
        if (relative(meta,per_program=group.get('source_scope')=='program')!=row
                or any(entry.get(k)!=row.get(k) for k in ('aliases','skater_name','mirror','status'))
                or entry.get('rate_hz',row['metrics_summary']['rate_hz'])!=row['metrics_summary']['rate_hz']
                or entry['clip_sha256']!=clip
                or row['status']!=('mirror' if mirror else 'complete')
                or not all((p/'results'/name).is_file() for name in CORE)
                or not is_verified(p,meta)
                or any(d!=clip for d in [meta['clip_sha256'],load(p/'ice-project.json')['source_sha256'],
                       load(p/'program.json')['sha256'],load(p/'annotations/review.json')['sha256']])):
            raise ValueError('Unverified program or stale index in '+p.name)
        if not mirror:
            from ..validation import delivery
            verified = load(p/'logs/verification.json')
            expected = delivery(p)
            window = load(p/'results/summary.json')['display_window']
            if (entry.get('display_window')!=window or row['metrics_summary'].get('display_window')!=window):
                raise ValueError('Stale catalog display window in '+p.name)
            if meta.get('cut_review') and verified.get('camera_probes') != registration_evidence(p):
                raise ValueError('Stale measured camera evidence in '+p.name)
            if (any(not item['passed'] or item!=verified.get(k) for k,item in expected.items())
                    or not verified.get('geometry',{}).get('passed')
                    or verified['geometry']!=geometry_data(p)):
                raise ValueError('Recompute v2 geometry and capture gates for '+p.name)
            evidence = visual_evidence(p)
            record = load(p/'logs/visual_review.json')
            if not record.get('notes') or any(record.get(k)!=v for k,v in evidence.items()):
                raise ValueError('Review evidence changed in '+p.name)
            visual_frames += evidence['distinct_frames']
            sheets += evidence['sheets']
        count = meta['metrics_summary']['source_frames']
        frames += count
        if data_only:
            if not mirror and meta.get('cut_review'):
                check_footwear(verified,load(p/'logs/verify_scene.txt'))
                if verified['replay']!=replay_data(p):
                    raise ValueError('Stale numerical replay in '+p.name)
            locked = group['locked_metadata'].get(p.name)
            if locked:
                if sha(p/'meta.json')!=locked:
                    raise ValueError('Changed locked metadata in '+p.name)
            elif meta.get('validation_scope')!='data' or not meta['checks'].get('replay_arrays'):
                raise ValueError('Missing data verification for '+p.name)
            continue
        templates = assets(p)
        channels = ('chrome','msedge')
        if browser_checks(p,meta)!={name:count for name in channels}:
            raise ValueError('Missing full playback checks for '+p.name)
        if group.get('source_scope')=='program':
            from .present import proof
            for channel in channels:
                proof(load(p/f'logs/present_{channel}.json'),clip,templates,count,channel)
        for mode in ('journey','relocated'):
            for channel in channels:
                rec = load(p/f'logs/{mode}_{channel}.json')
                if (any(rec[k]!=v for k,v in digest.items()) or rec['channel']!=channel
                        or rec.get('viewer_files')!=templates or not rec.get('mesh_projections')
                        or not rec.get('viewer_downloads')
                        or any(q['webgl_error'] or not q['joints_near_mesh'] for q in rec['mesh_projections'])
                        or rec['transport']!='file' or rec['relocated_without_work']!=(mode=='relocated')
                        or not rec['passed'] or not rec['playback']['presented']
                        or rec['checked_index_count']!=count or rec['max_pts_error_s']>=.00011
                        or rec['playback']['mismatches'] or rec['remote_requests']
                        or rec['failed_resources'] or rec['js_errors']
                        or ('id="batch-report"' in html and not rec['report_chapters'])):
                    raise ValueError(f'Retest the finished catalog in {channel} ({mode}, {p.name})')
    expected = '\n\n'.join(report(base,group))+'\n'
    if group.get('report')!='BATCH_REPORT.md' or read(base/'BATCH_REPORT.md')!=expected:
        raise ValueError('Regenerate the batch report and catalog')
    links = check()
    print('PASS',len(rows),'programs,',frames,'source frames,',sheets,
          'sheets,',visual_frames,'distinct review frames')
    return dict(programs=len(rows),frames=frames,sheets=sheets,review_frames=visual_frames,
                targets=links['counts']['targets'],**digest)
