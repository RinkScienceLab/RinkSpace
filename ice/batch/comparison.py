"""Audit the optional v2 before/after tables against the exchanged landmarks.

A preserved library with its original metadata, pose, schema and summary files is sufficient
to rerun the earlier measurements. No model, footage decode or fit is used.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import LIBRARY, load, save, sha
from ..axial import BACK, DEG, EXCURSION, TURN, WINDOW, outward, relative_motion
from ..skeleton import center, dot, norm, unit
from ..validation import check_pose, rink_check, upright_glide, view_heights


def common_pixels(old, new, joints=slice(0, 17)):
    """Freeze the original target and confidence. Require both views to be calibrated."""
    _, i, j = np.intersect1d(old['view_to_source'], new['view_to_source'], return_indices=True)
    measured = old['camera_ok'][i] & new['camera_ok'][j]
    valid = measured[:, None] & (old['image_weight'][i, joints] > .64)
    target = old['image_observation'][i, joints][valid]
    if not len(target):
        raise ValueError('No common observed landmarks')
    def errors(d, index):
        px = norm(d['body_uv'][index, joints][valid]-target)
        if not np.isfinite(px).all():
            raise ValueError('Invalid projection on the shared sample')
        return np.percentile(px, [50, 90, 95, 99]).tolist()
    return dict(n=len(target), original=errors(old, i), current=errors(new, j))


def motion_quality(old, new):
    """Paired steel, joint, projection and flexion measurements on exported poses."""
    from ..smoothness import cohort, evaluate
    from ..stancecheck import samples, extension
    mask, info = cohort(old, new, common_sources=True)
    # The grid is shared, but a camera revision can change which source
    # exposure is primary. Do not compare across a changed exposure.
    matched = (old['primary_source'] == new['primary_source']) & (old['primary_source'] >= 0)
    matched &= new['capture_ok'] & (new['camera_count'] == 1)
    masks = {key: m & matched[:, None] for key, m in samples(old).items()}
    result = dict(cohort=info)
    for name, pose in [('before', old), ('after', new)]:
        result[name] = dict(extension=extension(pose, masks))
        for space in ('pelvis', 'world'):
            result[name][space] = evaluate(pose, mask, info['hz'], local=space=='pelvis')['metrics']
    result['pixels'] = {name: common_pixels(old, new, joints) for name, joints in (
        ('head', slice(0, 5)), ('arms', slice(5, 11)), ('wrist', slice(9, 11)), ('legs', slice(11, 17)))}
    return result


def blade_test(d, labels):
    """Compare to held-out heel/pick pixels. Never use the proposal index as a side."""
    rows = [r for r in labels.values() if r['subset'] == 'test' and r['weight'] >= .5]
    if not rows:
        raise ValueError('No labelled test endpoints')
    src = np.array([r['frame'] for r in rows])
    views = d['source_to_view'][src]
    if (views < 0).any() or not np.array_equal(d['view_to_source'][views], src):
        raise ValueError('Blade test source mapping changed')
    valid = d['camera_ok'][views]
    if not valid.any():
        raise ValueError('No calibrated test endpoints')
    target = np.array([[r['heel'], r['pick']] for r in rows])[valid]
    span = np.array([r['roi'][2] for r in rows])[valid]
    blades = d['blade_uv'][views[valid]]
    distance = norm(blades.mean(2)-target.mean(1)[:, None])
    same = blades[np.arange(len(target)), distance.argmin(1)]
    error = norm(same-target)
    if not np.isfinite(error).all():
        raise ValueError('Non-finite blade projection')
    reverse = norm(same[:, ::-1]-target)
    disagree = reverse.mean(1)+.04*span < error.mean(1)
    median, p90 = np.percentile(error, [50, 90])
    return dict(crops=len(target), median=float(median), p90=float(p90),
                order_disagreements=int(disagree.sum()), frames=src[valid][disagree].tolist())


def selected_turn(d, leg, first, last):
    """Recompute one leg's inclusive source-frame interval on its capture clock."""
    views = d['source_to_view']
    if (leg not in ('L', 'R') or type(first) is not int or type(last) is not int
            or not 0 <= first < last < len(views)):
        raise ValueError('Invalid source interval or blade side')
    ends = views[[first, last]]
    if (ends < 0).any():
        raise ValueError('Missing source view')
    start, stop = d['view_to_capture'][ends]
    if start < 0 or stop <= start:
        raise ValueError('Empty or reversed capture interval')
    part = slice(start, stop+1)
    side = 'LR'.index(leg)
    valid = d['capture_ok'][part] & (d['camera_count'][part] > 0)
    # A frame-rate-wide band avoids a quadratic matrix for long extracts.
    rate = 1./np.median(np.diff(d['time']))
    n = len(valid)
    width = min(n-1, int(np.floor(rate*WINDOW+1.e-8)))
    i, offset = np.nonzero(np.arange(n)[:, None]+np.arange(1, width+1) < n)
    j = i+offset+1
    holes = np.r_[0, np.cumsum(~valid)]
    keep = holes[j+1] == holes[i]
    i, j = i[keep], j[keep]
    x = d['body'][part].astype(float)
    f = d['forward'][part].astype(float)
    contact = d['contact'][part, side]
    ankle, axis = relative_motion(x, f)
    motion = norm(ankle[i, side]-ankle[j, side])
    eligible = motion < EXCURSION
    if not eligible.any():
        raise ValueError('No qualifying measured turn windows')
    heading = unit(axis[:, side, :2])
    cosine = dot(axis[i, side], axis[j, side])
    resolved = ((np.maximum(abs(f[i, side, 2]), abs(f[j, side, 2])) <= .6)
                | (contact[i] & contact[j]))
    cosine = np.where(resolved, np.minimum(cosine, dot(heading[i], heading[j])), cosine)
    angle = np.arccos(np.clip(cosine, -1., 1.))
    twist = outward(x[valid], f[valid])[:, side]
    if not np.isfinite(angle).all() or not np.isfinite(twist).all():
        raise ValueError('Non-finite turn samples')
    peak = int(np.argmax(angle))
    return dict(leg=leg, first=first, last=last, count=int(eligible.sum()),
                max_turn_deg=float(angle[eligible].max()/DEG), all_turn_deg=float(angle[peak]/DEG),
                ankle_at_max_m=float(motion[peak]), absolute_twist_deg=float(abs(twist).max()/DEG),
                twist_deg=[float(twist.min()/DEG), float(twist.max()/DEG)],
                bad=int((angle[eligible] >= TURN).sum()), back=int((abs(twist) > BACK+1.e-10).sum()))


def transport_check(x, forward):
    """Check both swing rotations with axis-angle composition, independent of the solver.

    Where the knee plane is unused or fully trusted, also check the signed twist.
    Keep transition and polar-cap counts explicit. Their regularized reference does
    not have an independent closed form here.
    """
    from scipy.spatial.transform import Rotation
    from ..axial import leg_frame
    def normalized(v):
        return v / np.maximum(norm(v)[:, None], 1.e-14)
    def rotate(a, b):
        axis = np.cross(a, b)
        angle = np.arctan2(norm(axis), dot(a, b))
        return Rotation.from_rotvec(normalized(axis)*angle[:, None])
    lateral = normalized(x[:, 11]-x[:, 12])
    torso = normalized(center(x, 5)-center(x, 11))
    face = normalized(np.cross(lateral, torso))
    vertical = normalized(np.cross(face, lateral))
    _, carried, reference = leg_frame(x)
    twist = outward(x, forward)
    legs = 2*len(x)
    tested = straight = bent = 0
    swing_error = twist_error = 0.
    minimum = 1.
    for j in (0, 1):
        a = normalized(x[:, 11+j]-x[:, 13+j])
        b = normalized(x[:, 13+j]-x[:, 15+j])
        f = forward[:, j]
        arm = norm(np.cross(f, b))
        if (not np.isfinite(arm).all() or not np.isfinite(twist[:, j]).all() or np.any(arm < 1.e-6)
                or not np.allclose(norm(reference[:, j]), 1., atol=2.e-6, rtol=0.)
                or np.any(abs(dot(reference[:, j], b)) > 2.e-5)):
            raise ValueError('Degenerate skate or reference axis')
        minimum = min(minimum, float(arm.min()))
        stable = (abs(dot(lateral, torso)) < .84) & (dot(vertical, a) > -.9998) & (dot(a, b) > -.9998)
        expected = (rotate(a, b)*rotate(vertical, a)).apply(face)
        err = norm(expected[stable]-carried[stable, j])
        if not np.isfinite(err).all():
            raise ValueError('Invalid carried direction')
        swing_error = max(swing_error, float(err.max(initial=0.)))
        flex = np.arccos(np.clip(dot(a, b), -1., 1.))/DEG
        shallow = stable & (flex <= 10.)
        deep = (flex >= 62.) & (flex < 164.)
        axis = np.where(shallow[:, None], expected, normalized(np.cross(np.cross(a, b), b)))
        normal = np.cross(b, axis)
        signed = np.arctan2(dot(f, normal), dot(f, axis))*(1-2*j)
        difference = signed[shallow | deep]-twist[shallow | deep, j]
        delta = abs(np.arctan2(np.sin(difference), np.cos(difference)))/DEG
        twist_error = max(twist_error, float(delta.max(initial=0.)))
        tested += int(stable.sum())
        straight += int(shallow.sum())
        bent += int(deep.sum())
    if swing_error > 2.e-6 or twist_error > 1.e-4:
        raise ValueError('Inconsistent leg transport or signed twist')
    return dict(legs=legs, transport=tested, straight=straight, deep=bent,
                other_twist=legs-straight-bent, min_projected_forward=minimum,
                max_swing_error=swing_error, max_twist_error_deg=twist_error)


def measurements(folder):
    """Reproduce one side of a comparison from a published program alone."""
    results = folder/'results'
    config = load(results/'summary.json')
    scale = config['body_scale']
    pose = results/'pose.npz'
    axial, size = check_pose(pose, scale)
    with np.load(pose, allow_pickle=False) as data:
        size.update(view_heights(data, load(results/'schema.json')['camera_principal_px']))
        good = data['capture_ok'] & (data['camera_count'] > 0)
        x = data['body'][good].astype(float)
        transport = transport_check(x, data['forward'][good].astype(float))
        thigh = norm(x[:, 11:13]-x[:, 13:15])
        shin = norm(x[:, 13:15]-x[:, 15:17])
        size.update(thigh_cm=100.*np.median(thigh), shin_cm=100.*np.median(shin),
                    leg_cm=100.*np.median(thigh+shin), scale=scale)
        cameras = {}
        u = data['view_to_capture']
        keep = data['camera_ok'] & upright_glide(data)[u]
        names = data['camera_name']
        height = 100.*(center(data['body'], 3)[:, 2]+.055*scale)
        for name in np.unique(names[keep]):
            captures = np.unique(u[keep & (names == name)])
            cameras[str(name)] = dict(n=len(captures), p90=float(np.percentile(height[captures], 90)))
    return dict(axial=axial, transport=transport, proportions=size, cameras=cameras, pose_sha256=sha(pose),
                residual=config['metrics']['source_view_errors_px'])


def display_columns(display):
    """Boundaries may have one or two anchors, or no continuation at all."""
    spans = display['regions']
    def peak(key):
        return max([0.] + [s[key] or 0. for s in spans])
    return dict(
        nonfinite=display['nonfinite'], outside_m=peak('outside_m'),
        stationary_drift_m=peak('stationary_drift_m'),
        display_boundary_max_marker_step_m=max(
            (v for s in spans for v in s['playback']['boundary_max_marker_step_m']), default=0.),
        display_max_acceleration_mps2=peak('maximum_acceleration_mps2'),
        display_max_gain_mps=peak('slide_speed_increase_mps'),
        display_max_boundary_velocity_error_mps=max(
            (v for s in spans for v in s['boundary_velocity_error_mps']), default=0.))


def columns(item):
    """CSV schema. Read biography fields only from the downstream comparison."""
    bio = item['isu_bio_id']
    row = dict(event=item['event'], program=item['code'], segment=item['segment'], name=item['name'],
               isu_cm=item['isu_height_cm'], isu_profile=f'https://results.isu.org/bios/{bio}.htm',
               isu_bio_id=bio)
    for epoch, key in [('before', 'original'), ('after', 'current')]:
        values = item[epoch]
        axial = values['axial']
        prefix = epoch+'_'
        for field in ('upright_frames', 'upright_barefoot_proxy_cm', 'thigh_cm', 'shin_cm', 'leg_cm',
                      'trunk_stretch_p90_cm', 'trunk_stretch_max_cm', 'neck_p98_p2_cm'):
            row[prefix+field] = values['proportions'][field]
        for field in ('back_samples', 'anomalous_turns', 'anomalous_windows', 'tested_windows',
                      'maximum_turn_deg'):
            row[prefix+field] = axial[field]
        for i, field in enumerate(('median', 'p90')):
            row[prefix+'residual_'+field+'_px'] = values['residual'][field]
            row[prefix+'common_pixels_'+field+'_px'] = item['pixels'][key][i]
        for field, value in item['blade_test'][epoch].items():
            if field != 'frames':
                row[prefix+'blade_test_'+field] = value
        row[prefix+'pose_sha256'] = values['pose_sha256']
        row[prefix+'spread_breaks'] = len(axial['spread_breaks'])
        for field, value in axial['projected_only'].items():
            if field not in ('least_steep', 'largest_spatial'):
                row[prefix+'steep_projection_'+field] = value
        row[prefix+'outward_min_deg'], row[prefix+'outward_max_deg'] = axial['outward_range_deg']
        row.update({prefix+k: v for k, v in axial['motion'].items()})
    row.update(leg_ratio=item['leg_ratio'], **item['metrics'])
    for key in ('first_motion', 'finish'):
        row[key+'_s'] = item['cut_review'][key+'_source_s']
    for key in ('source_s', 'source_frames', 'clip_frames', 'u'):
        row[key+'_display_start'], row[key+'_display_end'] = item['window'][key]
    row['opening_s'], row['interior_s'], row['ending_s'] = item['continuations_s']
    row.update(display_columns(item['display']))
    row.update({'rink_'+k: v for k, v in item['display']['rink'].items() if k != 'passed'})
    row.update(clip_sha256=item['clip_sha256'], **item['geometry'])
    shoes = item['footwear']
    row.update(glb_boot_minimum_m=min(v['minimum_m'] for v in shoes['glb'].values()),
               glb_boot_probe_minimum_m=min(v['sweep']['minimum_probe_m'] for v in shoes['glb'].values()),
               glb_boot_max_arc_m=max(v['sweep']['maximum_arc_m'] for v in shoes['glb'].values()),
               glb_boot_additional_probes=sum(v['sweep']['additional_probes'] for v in shoes['glb'].values()),
               replay_boot_minimum_m=shoes['replay']['minimum_m'],
               replay_boot_views=shoes['replay']['views'])
    if 'motion_quality' in item:
        quality = item['motion_quality']
        row['five_capture_centers'] = quality['cohort']['centers']
        for epoch, field in (('before', 'original'), ('after', 'current')):
            for limb, stats in quality['pixels'].items():
                row[f'{epoch}_{limb}_p90_px'] = stats[field][1]
            for group, sample in quality[epoch]['extension'].items():
                prefix = f'{epoch}_{group}_knee'
                row[prefix+'_n'] = sample['n']
                row[prefix+'_median_deg'] = sample['degrees_p25_p50_p75'][1] if sample['n'] else None
            for joint, stats in quality[epoch]['pelvis'].items():
                prefix = f'{epoch}_pelvis_{joint}'
                unit = 'deg' if joint in ('forward', 'up') else 'mm'
                row[prefix+'_p90_'+unit] = stats['p90']
                row[prefix+'_episodes'] = stats['episodes']
    return row


def _same(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(_same(a[k], v) for k, v in b.items())
    if isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and len(a) == len(b)
                and all(_same(v, w) for v, w in zip(a, b)))
    if isinstance(b, (float, np.floating)):
        return isinstance(a, (int, float, np.number)) and np.isclose(a, b, atol=1.e-6, rtol=1.e-8)
    return a == b


def snapshot(folder, baseline=None):
    """Collect all numerical values before attaching any external comparisons."""
    from .integrity import visual_evidence

    def check(field, reported, actual):
        if not _same(reported, actual):
            raise ValueError(f'{folder.name}: stale {field}')

    meta = load(folder/'meta.json')
    summary = load(folder/'results/summary.json')
    proof = load(folder/'logs/verification.json')
    clip = meta['clip_sha256']
    check('clip', proof['sha256'], clip)
    check('clock', summary['display_window'], load(folder/'results/schema.json')['display_window'])
    after = measurements(folder)
    check('verification', after['pose_sha256'], proof['outputs']['pose.npz'])
    check('axial', after['axial'], proof['axial'])
    for k in ('axial', 'proportions', 'display', 'finite', 'geometry', 'replay', 'camera_probes'):
        check(k+' gate', proof[k]['passed'], True)
    check('measured camera probes', proof['camera_probes']['report_sha256'],
          sha(folder/'results/validation/camera_test.json'))
    body = load(folder/'results/validation/body_scale.json')
    rates = summary['metrics']
    regions = proof['display']['regions']
    continued = [sum(d['display_samples'] for d in regions if d['kind'] == kind)/rates['rate_hz']
                 for kind in ('opening', 'interior', 'ending')]
    labels = folder/'annotations/blades.json'
    protocol = load(folder/'annotations/blade_protocol.json')
    check('blade test clip', protocol['sha256'], clip)
    check('blade annotations', protocol['annotation_sha256'], sha(labels))
    with np.load(folder/'results/pose.npz', allow_pickle=False) as d:
        start, end = summary['display_window']['u']
        rink = rink_check(d, slice(start, end+1), summary['rink_length_width_radius_m'], summary['wall_top_m'])
        check('board geometry', proof['display']['rink'], rink)
        current = blade_test(d, load(labels))
    recorded = load(folder/'results/validation/blade_transfer.json')['test_projection']
    check('ordered blade crops', 2*current['crops'], recorded['endpoint_px']['n'])
    check('blade order', current['order_disagreements'], recorded['reversals'])
    for k in ('median', 'p90'):
        check('blade test '+k, current[k], recorded['endpoint_px'][k])

    review = visual_evidence(folder)
    signed = load(folder/'logs/visual_review.json')
    check('visual review', {k: signed.get(k) for k in review}, review)
    from .integrity import check_footwear
    check_footwear(proof, load(folder/'results/validation/invariants.json')['glb'])
    check('replay boot envelope', proof['replay']['footwear']['passed'], True)
    footwear = dict(glb=proof['checks']['scene']['footwear'], replay=proof['replay']['footwear'])
    item = dict(event=meta['event_id'], name=meta['skater_name'], code=meta['slug'], segment=meta['segment_id'],
                clip_sha256=clip, after=after, blade_test=dict(annotation_sha256=sha(labels), after=current),
                leg_ratio=body['leg_ratio'], window=summary['display_window'], cut_review=meta['cut_review'],
                continuations_s=continued, display=proof['display'], footwear=footwear,
                visual={k: review[k] for k in ('checked', 'distinct_frames', 'sheets')},
                geometry={k: proof['geometry'][k] for k in ('below', 'unresolved', 'above_25mm', 'minimum_rocker_m')},
                metrics={k: rates[k] for k in ('metric_observed', 'capture_instants', 'continued_instants',
                         'speed_mean_mps', 'peak_speed_mps', 'horizontal_path_m', 'rate_hz', 'source_frames')})
    if baseline:
        check('baseline clip', load(baseline/'meta.json')['clip_sha256'], clip)
        with (np.load(baseline/'results/pose.npz', allow_pickle=False) as old,
              np.load(folder/'results/pose.npz', allow_pickle=False) as new):
            item['pixels'] = common_pixels(old, new)
            # Read the zipped arrays once for all five-capture diagnostics.
            from ..smoothness import FIELDS
            keys = FIELDS + ('trunk_tilt', 'camera_centre', 'view_to_source')
            item['motion_quality'] = motion_quality(*({key:d[key] for key in keys} for d in (old, new)))
            item['blade_test']['before'] = blade_test(old, load(labels))
        item['before'] = measurements(baseline)
    return item


def audit_row(folder, item, row, baseline=None):
    actual = snapshot(folder, baseline)
    for key, value in actual.items():
        reported = item[key]
        if key == 'blade_test' and baseline is None:
            reported = {k: reported[k] for k in value}
        if not _same(reported, value):
            raise ValueError(f'{folder.name}: stale {key}')
    if row != {k: '' if v is None else str(v) for k, v in columns(item).items()}:
        raise ValueError(f'{folder.name}: stale CSV columns')


def audit_turns(projects, rows, library=LIBRARY, baseline=None):
    """The two solves can have different clocks. Only their source interval is shared."""
    seen = set()
    for r in rows:
        key = r['event'], r['segment'], r['code']
        interval = tuple(r['after'][field] for field in ('leg', 'first', 'last'))
        if (key not in projects or (key, interval) in seen
                or interval != tuple(r['before'][field] for field in ('leg', 'first', 'last'))):
            raise ValueError('Unknown, duplicated or mismatched turn interval')
        seen.add((key, interval))
        folder = projects[key]
        paths = dict(after=folder)
        if baseline:
            paths['before'] = baseline/folder.relative_to(library)
        for name, path in paths.items():
            with np.load(path/'results/pose.npz', allow_pickle=False) as d:
                values = selected_turn(d, *interval)
            if not _same(r[name], values) or (name == 'after' and (values['bad'] or values['back'])):
                raise ValueError(f'{folder.name}: stale or failed {name} turn {interval}')


def blade_samples(axial, ordered):
    """Inspect both ends of the extremal windows and each disputed crop."""
    steep = axial['projected_only']
    samples = set(ordered['frames'])
    for span in (axial['limiting_window'], steep['least_steep'], steep['largest_spatial']):
        if span is not None:
            samples.update(span['source_frames'])
    return samples


def audit_display(record, expected, required, count, wall_top):
    """Additional manual samples are welcome. Every boundary still needs coverage."""
    samples = record['samples']
    if (not record['passed'] or any(record.get(k) != v for k, v in expected.items())
            or any(type(f) is not int or not 0 <= f < count for f in samples)
            or sorted(set(samples)) != samples or not required.issubset(samples)
            or not 0 <= record['max_component_error_m'] < .00051
            or not abs(record['wall_top_m'] - wall_top) < 1.e-6):
        raise ValueError('Missing, stale or inaccurate WebGL boundary inspection')


def audit_playback(folder, item):
    """Read existing Chrome and Edge evidence, including for data-only segments."""
    from .catalog import browser_checks
    from .illustration import assets
    from .integrity import boundary_samples, visual_evidence
    from .present import proof
    meta = load(folder/'meta.json')
    clip = sha(folder/'input.mp4')
    files = assets(folder)
    logs = folder/'logs'
    actual = visual_evidence(folder)
    notes = load(logs/'visual_review.json')
    if (not notes.get('notes') or any(notes.get(k) != v for k, v in actual.items())
            or item['visual'] != {k: actual[k] for k in ('sheets', 'checked', 'distinct_frames')}):
        raise ValueError('Inconsistent review evidence in '+folder.name)
    window = item['window']
    count = item['metrics']['source_frames']
    channels = ('chrome', 'msedge')
    if clip != item['clip_sha256'] or browser_checks(folder, meta) != dict.fromkeys(channels, count):
        raise ValueError('Incomplete video seek verification in '+folder.name)
    with np.load(folder/'results/pose.npz', allow_pickle=False) as d:
        views = d['source_to_view']
        if len(views) != count or (views < 0).any():
            raise ValueError('Missing source frames in '+folder.name)
        required = boundary_samples(window, d['view_to_capture'][views])
        required.update(blade_samples(item['after']['axial'], item['blade_test']['after']))
        calibrated = int(d['camera_ok'][views].sum())
    wall_top = load(folder/'results/summary.json')['wall_top_m']
    for channel in channels:
        display = load(logs/f'display_{channel}.json')
        seek = load(logs/f'browser_{channel}.json')
        live = load(logs/f'present_{channel}.json')
        loop = load(logs/f'intervals_{channel}.json')
        shared = dict(channel=channel, viewer_files=files, pose_sha256=item['after']['pose_sha256'])
        audit_display(display, dict(**shared, sha256=clip, clip_frames=window['clip_frames']),
                      required, count, wall_top)
        proof(live, clip, files, count, channel)
        if (live['calibrated_frames'] != calibrated or seek['browser'] != live['browser']
                or seek.get('viewer_files') != files or not 0 <= seek['max_pts_error_s'] < .00011
                or not loop['loop'] or loop['source'] != clip or loop['tests'] <= 0
                or any(loop.get(k) != v for k, v in shared.items())):
            raise ValueError(f'Inconsistent {channel} replay checks in {folder.name}')


def _venue_pairs(projects, library, baseline):
    surveyed = {p.parent.name for p in (library/'venues').glob('*/static_inputs.json')}
    paired = {}
    for _, folder in sorted(projects.items()):
        venue = load(folder/'meta.json').get('venue_id')
        if venue in surveyed:
            old = baseline/folder.relative_to(library) if baseline else None
            paired.setdefault(venue, []).append((old, folder))
    return paired


def _attach_references(data, guide):
    """Use the reviewed order and citations only after all measurements are frozen."""
    items = []
    seen = set()
    for original in guide['programs']:
        key = original['event'], original['segment'], original['code']
        if key not in data or key in seen:
            raise ValueError('Unknown or duplicate comparison reference')
        seen.add(key)
        item = data[key]
        if (item['clip_sha256'] != original['clip_sha256']
                or item['before']['pose_sha256'] != original['before']['pose_sha256']):
            raise ValueError('Comparison reference belongs to another baseline')
        items.append(dict(item, isu_bio_id=original['isu_bio_id'], isu_height_cm=original['isu_height_cm']))
    if not items or seen != data.keys():
        raise ValueError('Incomplete comparison references')
    return items


def rebuild(library, baseline, guide, *, playback=False):
    """Regenerate from the previous JSON, ignoring all old numerical results."""
    from .rays import frozen_cameras
    if baseline is None or guide['version'] != 2 or library.resolve() == baseline.resolve():
        raise ValueError('Expected an independent baseline library and v2 comparison references')
    projects = {p.parent.parts[-3:]: p.parent for p in (library/'events').glob('*/*/*/meta.json')}
    data = {}
    for key, folder in projects.items():
        item = snapshot(folder, baseline/folder.relative_to(library))
        if (item['event'], item['segment'], item['code']) != key:
            raise ValueError('Inconsistent program identity for '+folder.name)
        if playback:
            audit_playback(folder, item)
        data[key] = item
    paired = _venue_pairs(projects, library, baseline)
    control = {venue: frozen_cameras(pairs) for venue, pairs in paired.items()}
    turns = []
    for interval in guide['selected_turns']:
        event, segment, code = (interval[k] for k in ('event', 'segment', 'code'))
        folder = projects[event, segment, code]
        row = dict(event=event, segment=segment, code=code)
        args = [interval['before'][k] for k in ('leg', 'first', 'last')]
        for epoch, root in [('before', baseline/folder.relative_to(library)), ('after', folder)]:
            with np.load(root/'results/pose.npz', allow_pickle=False) as d:
                row[epoch] = selected_turn(d, *args)
        turns.append(row)
    audit_turns(projects, turns, library, baseline)
    items = _attach_references(data, guide)
    result = dict(version=2, baseline=guide['baseline'], frozen_camera_checks=control,
                  selected_turns=turns, programs=items)
    out = library/'V2_COMPARISON.csv'
    pending = out.with_suffix('.csv.new')
    with pending.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(columns(items[0])))
        writer.writeheader()
        writer.writerows(map(columns, items))
    save(library/'V2_COMPARISON.json', result)
    pending.replace(out)


def verify(library=LIBRARY, baseline=None, *, playback=False):
    from .rays import frozen_cameras
    comparison = load(library/'V2_COMPARISON.json')
    with (library/'V2_COMPARISON.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    items = comparison['programs']
    indexed = {(r['event'], r['segment'], r['program']): r for r in rows}
    data = {(r['event'], r['segment'], r['code']): r for r in items}
    projects = {p.parent.parts[-3:]: p.parent for p in (library/'events').glob('*/*/*/meta.json')}
    if (comparison['version'] != 2 or not projects or len(projects) != len(rows)
            or len(rows) != len(items) or projects.keys() != data.keys() or data.keys() != indexed.keys()):
        raise ValueError('Missing, duplicated or unexpected comparison rows')
    for key, folder in sorted(projects.items()):
        old = baseline/folder.relative_to(library) if baseline else None
        audit_row(folder, data[key], indexed[key], old)
        if playback:
            audit_playback(folder, data[key])
    audit_turns(projects, comparison['selected_turns'], library, baseline)
    paired = _venue_pairs(projects, library, baseline)
    frozen = comparison.get('frozen_camera_checks', {})
    if frozen.keys() != paired.keys():
        raise ValueError('Unexpected or missing frozen camera comparison')
    if baseline:
        for venue, pairs in paired.items():
            if not _same(frozen[venue], frozen_cameras(pairs)):
                raise ValueError('Stale cross-camera geometry for '+venue)
    return len(projects)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, help='library directory before the refit')
    parser.add_argument('--rebuild-from', type=Path,
                        help='regenerate both tables from the references in an earlier v2 JSON')
    parser.add_argument('--playback', action='store_true',
                        help='also verify both browsers, interval tests and the reviewed plates')
    args = parser.parse_args()
    if args.rebuild_from:
        if not args.baseline:
            parser.error('--rebuild-from requires --baseline')
        rebuild(LIBRARY, args.baseline, load(args.rebuild_from), playback=args.playback)
    print('PASS', verify(baseline=args.baseline, playback=args.playback), 'programs',
          'including baseline replay' if args.baseline else 'current exports and comparison tables',
          'and Chrome/Edge evidence' if args.playback else '')
