"""Stage-wise resumable runner for independently reviewed programs at one venue."""
import os
from pathlib import Path
from . import ROOT, load, save, sha, project, slug, venue_dir
from ..binding import (
    ArtifactIntegrityError,
    load_project_binding,
    verify_npz_provenance,
)
from run import launch, sequence, viewer


def venue_viewer(folder):
    """Extend only the per-program viewer, leaving the shared v1 files intact."""
    _write_viewer(project(folder))


def _write_viewer(folder):
    from .illustration import personalize
    rec = load(folder/'ice-project.json')
    if rec.get('mirror') or rec['recipe']!='venue':
        raise ValueError('Do not modify the published v1 viewer')
    viewer(folder)
    personalize(folder)


# The image-only networks only need the clip and the selected person boxes.
# They can run while the venue registration and gesture review are in progress.
def commands(batch=8):
    raw = list(sequence(False, False, batch, False))
    def section(first, last):
        return raw[raw.index(first):raw.index(last)+1]
    fit = ['ice.events'] + section('ice.body','ice.consistency')
    fit.insert(fit.index('ice.ablate fit9 ev8 no_steel'), 'ice.reconcile')
    return dict(
        decode=['ice.scan', 'ice.timeline'],
        detect=['ice.detect'],
        boxes=['ice.detect choose'],
        pose2d=section('ice.rtm', f'ice.vit all {4*batch}'),
        pose3d=section(f'ice.hmr base {batch}', f'ice.hmr rot {batch}'),
        masks=[f'ice.mask full {min(6,batch)}'],
        camera=['ice.batch.register'],
        inspect=['ice.measure', 'ice.clocking', 'ice.batch.sync', 'ice.phase', 'ice.blade infer 6 --heads', 'ice.events'],
        difficult=[f'ice.hardviews {batch}'],
        fit=fit,
        export=section('ice.export','ice.report') + ['tests.scene'],
        audit=['ice.batch.transfer --final','ice.batch.qa','ice.report']
    )


OUTPUTS = dict(decode=['work/time.npz','work/probe.json'],detect=['work/det.npz'],
               boxes=['work/boxes.npy'],camera=['work/cameras.npz','work/camera_test.json'],
               pose2d=['work/'+name+s+'.npz' for name in ('rtm','vit') for s in ('','_flip','_rot','_rot2')],
               pose3d=['work/hmr'+s+'.npz' for s in ('','_flip','_rot')],
               masks=['work/seg.npz','work/contours.npz'],
               inspect=['work/blade.npz','work/blade_heads.npz','work/motion.npz','work/sync_audit.json'],
               difficult=[f'work/{name}_ax{a}.npz' for name,angles in
                          [('vit',[-70,68,140,-143]),('hmr',[-68,69,169])] for a in angles],
               fit=['work/solution.npz','work/hands.npz'],
               export=['replay/data.js','results/pose.npz','results/analysis.html',
                       'results/motion.c3d','results/motion.trc','results/motion.glb'],
               audit=['results/validation/blade_transfer.json','results/validation/visual/manifest.json',
                      'results/validation/program_review.json','results/analysis.html'])


def reusable_rotations(folder,previous,params):
    """Image-only rotated crops can survive a camera clock revision.

    Recheck the actual selected frame IDs in all views. Never apply this
    exemption to the subsequent fit, which depends on the metric clock.
    """
    from zipfile import BadZipFile
    import numpy as np
    from ..hardviews import selection
    if not previous or len(previous['completed'])!=len(params['commands']):
        return False
    def key(p):
        timing=('program.json','work/cameras.npz','annotations/blade_proposals.npz')
        return p['commands'],p['cpu_onnx'],{k:v for k,v in p['inputs'].items() if k not in timing}
    if key(previous['params'])!=key(params):
        return False
    expected=selection(folder)
    for filename in OUTPUTS['difficult']:
        fields=('pose',) if 'vit_' in filename else ('joints','uv','coco','points','shape')
        try:
            with np.load(folder/filename,allow_pickle=False) as view:
                if not np.array_equal(view['ids'],expected):
                    return False
                if any(len(view[k])!=len(expected) for k in fields):
                    return False
        except (OSError,ValueError,KeyError,BadZipFile,EOFError):
            return False
    return True


def cached_fit(pipeline):
    """Recompute camera-dependent evidence, retaining all image-space inference."""
    return ['ice.measure', 'ice.clocking', 'ice.batch.sync', 'ice.phase'] + [
        cmd for cmd in pipeline
        if cmd.split()[0] not in ('ice.appearance', 'ice.bootviews', 'ice.batch.boots')]


def reconciliation_restart(folder, previous, params):
    """Reuse the last unconstrained checkpoint only for downstream code edits."""
    from copy import deepcopy
    if not previous or 'ice.reconcile' not in params['commands']:
        return None
    prefix = params['commands'].index('ice.reconcile')
    checkpoint = folder/'work/fit9_s3.npz'
    if (not checkpoint.is_file() or len(previous['completed']) < prefix
            or [c['step'] for c in previous['completed'][:prefix]] != params['commands'][:prefix]):
        return None
    old = deepcopy(previous['params'])
    solver = old['inputs'].get('solver', {})
    if not solver.get('reconcile'):
        return None
    changes = {}
    for name in ('reconcile', 'depth', 'hands'):
        current = params['inputs']['solver'].get(name)
        if current and solver.get(name) and solver[name] != current:
            if any(step.split()[0] == 'ice.'+name for step in params['commands'][:prefix]):
                return None
            changes['prior_'+name+'_sha256'] = solver[name]
            solver[name] = current
    if not changes or old != params:
        return None
    digest = sha(checkpoint)
    if previous.get('fit9_s3_sha256') != digest:
        return None
    return dict(params=params, completed=previous['completed'][:prefix],
                fit9_s3_sha256=digest, **changes)


def solver_hashes():
    sources = ('axial', 'balance', 'binding', 'body', 'camera_model', 'cameras', 'clocking',
               'correct', 'fit', 'initialize', 'observations', 'rig', 'skeleton', 'timeline',
               'viewloss', 'contact', 'finalize', 'hands', 'refine', 'reconcile',
               'depth', 'separation', 'batch/segments', 'continuity', 'ablate', 'validation',
               'articulate', 'stance', 'batch/calibrate', 'events')
    return {key: sha(ROOT/'ice'/(key+'.py')) for key in sources}


def _step_output_files(cmd):
    """Map a pipeline command string to the primary `work/` artifacts it produces."""
    parts = cmd.split()
    mod = parts[0]
    table = {
        'ice.scan': ['work/scan.npz', 'work/probe.json'],
        'ice.timeline': ['work/time.npz', 'work/cadence.json'],
        'ice.batch.register': ['work/cameras.npz', 'work/camera_test.json'],
        'ice.measure': ['work/measure.npz'],
        'ice.clocking': ['work/clock_report.json'],
        'ice.batch.sync': ['work/sync_audit.json'],
        'ice.phase': ['work/phase.npz'],
        'ice.flights': ['work/flight_signal.npz'],
        'ice.events': ['work/flight_signal.npz', 'work/events.json', 'work/motion.npz'],
        'ice.body': ['work/body.npz', 'work/body_scale.json'],
        'ice.track': ['work/track.npz'],
        'ice.appearance': ['work/appearance.npz'],
        'ice.orbit': ['work/orbit.npz'],
        'ice.observations': ['work/observations.npz'],
        'ice.initialize': ['work/initial.npz'],
        'ice.contact': ['work/start9.npz'],
        'ice.reconcile': ['work/fit9.npz'],
        'ice.consistency': ['work/event_check.json'],
    }
    if mod in table:
        return table[mod]
    if mod == 'ice.fit' and '--tag' in parts:
        tag = parts[parts.index('--tag') + 1]
        return [f'work/{tag}.npz']
    if mod in ('ice.refine', 'ice.correct') and len(parts) >= 4:
        return [f'work/{parts[2]}.npz', f'work/{parts[3]}.npz']
    if mod == 'ice.ablate' and len(parts) >= 4:
        return [f'work/{parts[3]}.npz']
    if mod == 'ice.articulate' and len(parts) >= 2:
        return [f'work/{parts[1]}.npz']
    if mod == 'ice.hands':
        out = parts[2] if len(parts) >= 3 else 'hands'
        return [f'work/{out}.npz', 'work/hand_report.json']
    if mod == 'ice.finalize':
        out = parts[3] if len(parts) >= 4 else 'solution'
        return [f'work/{out}.npz', 'work/fingers.npz', 'work/ground.json']
    return []


def _step_depends_on(cmd):
    """Return dependency domains (`camera`, `binding`, `clock`, `review`) for earliest-affected-step resumption."""
    mod = cmd.split()[0]
    if mod in ('ice.scan', 'ice.timeline', 'ice.detect', 'ice.rtm', 'ice.vit', 'ice.hmr', 'ice.mask', 'ice.appearance'):
        return frozenset(('media',))
    if mod in ('ice.measure', 'ice.clocking', 'ice.batch.sync', 'ice.phase', 'ice.flights', 'ice.events'):
        return frozenset(('media', 'camera', 'clock', 'review'))
    return frozenset(('media', 'camera', 'clock', 'review', 'binding'))


def _changed_domains(old_inputs, new_inputs):
    changed = set()
    all_keys = set(old_inputs) | set(new_inputs)
    for k in all_keys:
        if old_inputs.get(k) == new_inputs.get(k):
            continue
        if k in ('input.mp4', 'work/boxes.npy', 'work/rtm.npz', 'work/vit.npz', 'work/hmr.npz',
                 'work/seg.npz', 'work/contours.npz', 'work/appearance.npz', 'work/bootviews.npz',
                 'work/blade.npz', 'work/blade_heads.npz') or k.startswith(('work/rtm_', 'work/vit_', 'work/hmr_')):
            changed.add('media')
        elif k in ('work/cameras.npz', 'camera_digest', 'venue'):
            changed.add('camera')
        elif k in ('entity_binding', 'annotations/segment_pool.json'):
            changed.add('binding')
        elif k in ('work/time.npz', 'clock_signature', 'program.json'):
            changed.add('clock')
        elif k == 'annotations/review.json':
            changed.add('review')
        else:
            changed.update(('media', 'camera', 'clock', 'review', 'binding'))
    return changed


def _verify_completed_steps(folder, completed, binding, camera_digest):
    """Return index of first stale/missing/tampered step in `completed` (or `len(completed)` if all valid)."""
    provenance_npz = {
        'work/body.npz', 'work/observations.npz', 'work/initial.npz',
        'work/fit6.npz', 'work/start7.npz', 'work/ev7.npz', 'work/fit7.npz',
        'work/start8.npz', 'work/ev8.npz', 'work/fit8.npz', 'work/release.npz',
        'work/fit9.npz', 'work/stance.npz', 'work/no_steel.npz',
        'work/hands.npz', 'work/fingers.npz', 'work/solution.npz',
    }
    latest_writer = {}
    for idx_w, entry_w in enumerate(completed):
        expected_w = _step_output_files(entry_w['step']) or list((entry_w.get('outputs_sha256') or {}).keys())
        for rel_w in expected_w:
            latest_writer[rel_w] = idx_w
    for idx_s, entry in enumerate(completed):
        recorded = entry.get('outputs_sha256')
        expected_files = _step_output_files(entry['step']) or list((recorded or {}).keys())
        for rel in expected_files:
            if latest_writer.get(rel, idx_s) != idx_s:
                continue
            fpath = folder / rel
            if not fpath.is_file():
                return idx_s
            if recorded is not None and (rel not in recorded or sha(fpath) != recorded[rel]):
                return idx_s
            if rel in provenance_npz and binding is not None:
                try:
                    verify_npz_provenance(
                        fpath,
                        binding=binding,
                        expected_file_sha256=recorded.get(rel),
                        expected_camera_digest=camera_digest,
                        entry_point='ice.batch.pipeline.resume_check',
                    )
                except Exception:
                    return idx_s
    return len(completed)


def publication_hashes(commands):
    """Invalidate the presentation cache independently of camera and fit work."""
    modules = {step.split()[0] for step in commands}
    modules.update(('ice.kinematics', 'ice.continuation', 'ice.exchange', 'ice.scene', 'ice.footwear'))
    return {name: sha(ROOT/(name.replace('.', '/')+'.py')) for name in sorted(modules)}


def matches_fit(fit, inputs):
    """Reject an old pose even if the clip and camera files still match."""
    prior = fit['params']
    saved = prior['inputs']
    pool = 'annotations/segment_pool.json'
    if [c['step'] for c in fit['completed']] != prior['commands']:
        return False
    if saved.get(pool) != inputs.get(pool):
        return False
    if saved.get('entity_binding') != inputs.get('entity_binding'):
        return False
    if saved.get('camera_digest') != inputs.get('camera_digest'):
        return False
    if (inputs.get('cut_review') or 'solver' in saved) and saved.get('solver') != solver_hashes():
        return False
    return all(saved[k] == inputs[k] for k in saved.keys() & inputs.keys())


def calibrated_fit(pipeline):
    """Explicit cache-to-geometry recipe. No prior trajectory or fit journal."""
    result = list(pipeline)
    last = next(i for i, step in enumerate(result) if '--tag fit9' in step)
    result[last] += ' --calibrated'
    result[result.index('ice.reconcile')] = 'ice.reconcile --calibrated'
    i = result.index('ice.ablate fit9 ev8 no_steel')
    result[i:] = ['ice.articulate stance --start fit9 --resolve',
                  'ice.articulate no_steel --start stance --without-steel --steps 160 221',
                  'ice.hands stance hands', 'ice.finalize stance', 'ice.consistency']
    return result


def run_stage(folder, stage, batch=8, force=False, cpu_onnx=False, *, reuse_perception=False,
              calibrated=False, scratch=False):
    if calibrated and (stage != 'fit' or not reuse_perception):
        raise ValueError('The calibrated fit requires the cached fit stage')
    if scratch:
        from . import LIBRARY
        folder = folder.resolve()
        if ((not calibrated and stage not in ('export','audit')) or folder.is_relative_to(LIBRARY.resolve())
                or folder.parents[2].name != 'events'):
            raise ValueError('Expected an isolated calibrated fit or candidate export')
        registered = LIBRARY.joinpath(*folder.parts[-4:])
        for key in ('ice-project.json','program.json','meta.json'):
            if sha(registered/key) != sha(folder/key):
                raise ValueError('Unregistered candidate profile '+key)
    else:
        folder = project(folder)
    if not 1<=batch<=32:
        raise ValueError('Batch size must be 1..32')
    rec = load(folder/'ice-project.json')
    if rec['recipe']!='venue':
        raise ValueError('A venue project is required. Mirrors cannot enter this pipeline.')
    pipeline = commands(batch)[stage]
    heads = slug(rec.get('blade_profile','frozen'))
    shoe = rec.get('boot_profile')
    if stage=='fit' and shoe:
        i = next(i for i,k in enumerate(pipeline) if k.startswith('ice.bootviews '))
        pipeline[i] = 'ice.batch.boots views '+slug(shoe)
    if stage=='fit' and rec.get('use_blades_on_boot_crops') and not shoe and heads!='frozen':
        i = next(i for i,k in enumerate(pipeline) if k.startswith('ice.bootviews '))
        pipeline[i] += ' '+heads
    if stage=='inspect':
        if heads!='frozen':
            pipeline[-1:-1] = ['ice.batch.adapt freeze',f'ice.batch.adapt infer {heads}',
                               f'ice.batch.adapt select {heads}']
        elif (folder/'work/blade_choice.json').is_file():
            pipeline[-1:-1] = ['ice.batch.adapt freeze']
    clip = sha(folder / 'input.mp4') if (folder / 'input.mp4').is_file() else rec['source_sha256']
    profile = folder / 'program.json'
    if stage != 'decode':
        if (load(folder / 'work/probe.json')['sha256'] != clip
            or load(folder / 'ice-project.json')['source_sha256'] != clip
            or load(profile)['sha256'] != clip):
            raise RuntimeError(f'{folder.name}: clip changed')
    binding = load_project_binding(
        folder,
        require=bool(rec.get('require_entity_binding')),
        expected_clip_sha256=clip,
        entry_point=f'ice.batch.pipeline.run_stage:{stage}',
    )
    paths = []
    if (folder / 'input.mp4').is_file():
        paths.append('input.mp4')
    if stage in ('pose2d','pose3d','masks','camera','inspect','difficult','fit','export'):
        paths.append('work/boxes.npy')
    if stage in ('inspect','difficult','fit','export'):
        paths += ['program.json','work/cameras.npz','work/rtm.npz','work/vit.npz','work/hmr.npz']
    if stage in ('inspect','difficult','fit','export','audit') and rec.get('blade_proposals_sha256'):
        regions = 'annotations/blade_proposals.npz'
        if sha(folder/regions)!=rec['blade_proposals_sha256']:
            raise ValueError('Blade sampling regions changed')
        paths.append(regions)
    if stage in ('fit','export','audit') and (folder/'annotations/segment_pool.json').is_file():
        paths.append('annotations/segment_pool.json')
    if stage in ('difficult','fit','export','audit'):
        paths += ['annotations/review.json','work/blade.npz']
        if load(folder / 'annotations/review.json')['sha256'] != clip:
            raise ValueError('Review belongs to another program')
        choice = folder/'work/blade_choice.json'
        if choice.exists():
            picked = load(choice)
            if picked['profile']!=heads or sha(folder/'work/blade.npz')!=picked['selected_sha256']:
                raise ValueError('Blade selection changed. Re-run inspect.')
        elif heads!='frozen':
            raise ValueError('Missing venue inference')
    if stage=='difficult':
        # Reviews can arrive after the initial candidate detection.
        launch(folder,'ice.events',folder/'logs/review_events.txt')
    if stage=='audit':
        if (any(v.get('acquisition_steps') for v in load(profile)['views'])
                or load(folder/'annotations/review.json').get('outline_omissions')):
            paths += ['work/seg.npz']
        paths += ['results/pose.npz','results/events.json','annotations/blades.json',
                  'annotations/blade_protocol.json','work/blade_heads.npz']
        if heads!='frozen':
            paths.append('work/blade_'+heads+'_heads.npz')
        if shoe:
            paths.append('work/instep_test.json')
    if stage == 'fit':
        paths += ['work/contours.npz','work/seg.npz']
        if reuse_perception:
            # Fail before launching a single step if a cache is absent. Include
            # even the augmentations in the restart key, not just the base pose.
            pipeline = cached_fit(pipeline)
            if calibrated:
                pipeline = calibrated_fit(pipeline)
                paths += ['work/time.npz', 'work/probe.json']
            for earlier in ('pose2d','pose3d','difficult'):
                paths += OUTPUTS[earlier]
            paths += ['work/appearance.npz','work/bootviews.npz','work/blade_heads.npz']
    if stage == 'export':
        paths += ['work/solution.npz','work/hands.npz']
        if (folder/'annotations/checks.json').is_file():
            paths.append('annotations/checks.json')
            pipeline.insert(0,'ice.spotcheck eval solution')
        if (folder/'annotations/support_checks.json').is_file():
            paths.append('annotations/support_checks.json')
            pipeline.insert(pipeline.index('ice.player'),'ice.supportcheck eval')
    inputs = {key:clip if key == 'input.mp4' else sha(folder / key) for key in dict.fromkeys(paths)}
    inputs['source_sha256'] = clip
    if binding is not None:
        inputs['entity_binding'] = binding.cache_signature()
    camera_digest = None
    if (folder / 'work/cameras.npz').is_file() and stage in ('inspect', 'difficult', 'fit', 'export', 'audit'):
        from ..cameras import read as read_cameras
        cam_obj = read_cameras(folder / 'work/cameras.npz')
        camera_digest = cam_obj.camera_digest
        inputs['camera_digest'] = camera_digest
    if (folder / 'work/time.npz').is_file() and profile.is_file():
        p_doc = load(profile)
        inputs['clock_signature'] = {
            'time_npz': sha(folder / 'work/time.npz'),
            'views_timing': [
                [v.get('id'), v.get('range'), v.get('acquisition_offset', 0), v.get('acquisition_steps', [])]
                for v in p_doc.get('views', [])
            ],
        }
    # Guard against swapped perception caches carrying a different clip/program provenance!
    if binding is not None and stage in ('inspect', 'difficult', 'fit', 'export', 'audit'):
        import numpy as np
        for p_rel in paths:
            if p_rel.endswith('.npz') and p_rel.startswith('work/') and p_rel != 'work/cameras.npz':
                with np.load(folder / p_rel, allow_pickle=False) as arc:
                    if 'source_sha256' in arc and str(arc['source_sha256'].item()).lower() != clip.lower():
                        raise ArtifactIntegrityError(
                            f'[run_stage:{stage}] Wrong-clip cache {p_rel}: source_sha256 mismatch',
                            program_key=binding.program_key,
                            conflict_field=f'{p_rel}:source_sha256',
                            entry_point=f'ice.batch.pipeline.run_stage:{stage}',
                        )
                    if 'ice_provenance_json' in arc:
                        exp_cam = camera_digest if p_rel not in ('work/rtm.npz', 'work/vit.npz', 'work/hmr.npz') else None
                        verify_npz_provenance(
                            folder / p_rel,
                            binding=binding,
                            expected_camera_digest=exp_cam,
                            entry_point=f'ice.batch.pipeline.run_stage:{stage}',
                        )
    if stage=='fit':
        # The image cache survives solver revisions, the fitted pose does not.
        inputs['solver'] = solver_hashes()
    if stage in ('export','audit'):
        meta = load(folder/'meta.json')
        inputs['cut_review'] = meta.get('cut_review')
        probes = folder/'work/camera_test.json'
        if probes.is_file() and load(probes).get('probe_scope'):
            inputs['work/camera_test.json'] = sha(probes)
        if inputs['cut_review'] and meta.get('links', {}).get('venue'):
            vdir = venue_dir(rec['venue_id'], folder=folder)
            inputs['venue'] = sha(vdir/'venue.json')
            expected = vdir/'venue.json'
            if scratch:
                expected = folder.parents[3]/'venues'/rec['venue_id']/'venue.json'
                if sha(expected) != inputs['venue']:
                    raise ValueError('Candidate venue differs from registered venue')
            if (folder/meta['links']['venue']).resolve() != expected.resolve():
                raise ValueError('Wrong venue for published board geometry')
        # Fail closed BEFORE writing viewer or any results file when fit is missing, stale, or tampered!
        fit_state = folder/'work/run_fit.json'
        if not fit_state.is_file():
            raise ArtifactIntegrityError(
                f'[run_stage:{stage}] Missing work/run_fit.json; run fit before {stage}',
                program_key=binding.program_key if binding is not None else None,
                conflict_field='work/run_fit.json',
                entry_point=f'ice.batch.pipeline.run_stage:{stage}',
            )
        fit = load(fit_state)
        if not matches_fit(fit, inputs):
            raise ArtifactIntegrityError(
                f'[run_stage:{stage}] Fit missing or stale relative to active inputs/binding/camera. Run fit before {stage}.',
                program_key=binding.program_key if binding is not None else None,
                conflict_field='work/run_fit.json:params',
                entry_point=f'ice.batch.pipeline.run_stage:{stage}',
            )
        valid_steps = _verify_completed_steps(folder, fit.get('completed', []), binding, camera_digest)
        if valid_steps != len(fit.get('completed', [])):
            raise ArtifactIntegrityError(
                f'[run_stage:{stage}] Fit step artifact tampered or stale at step index {valid_steps}',
                program_key=binding.program_key if binding is not None else None,
                conflict_field=f'work/run_fit.json:completed[{valid_steps}]',
                entry_point=f'ice.batch.pipeline.run_stage:{stage}',
            )
        if binding is not None:
            for req_npz in ('work/body.npz', 'work/solution.npz', 'work/hands.npz', 'work/fingers.npz'):
                if (folder / req_npz).is_file():
                    verify_npz_provenance(
                        folder / req_npz,
                        binding=binding,
                        expected_camera_digest=camera_digest,
                        entry_point=f'ice.batch.pipeline.run_stage:{stage}',
                    )
        inputs['publication'] = publication_hashes(pipeline)
    if stage == 'export' and not rec.get('skip_viewer'):
        if scratch:
            _write_viewer(folder)
        else:
            venue_viewer(folder)
    if stage=='fit' and shoe:
        inputs['boot_model'] = sha(venue_dir(rec['venue_id'])/'weights'/(slug(shoe)+'.json'))
        if (folder/'annotations/boot_centres.json').is_file():
            inputs['centres'] = sha(folder/'annotations/boot_centres.json')
    if stage in ('boxes','detect'):
        d = load(profile)
        inputs['selection'] = [[v['range'] for v in d['views']],d.get('box_edits',{})]
    if stage=='camera':
        d = load(profile)
        inputs['selection'] = [[v['range'],v['id'],v['type'],v.get('local_body'),
                                v.get('local_angles_deg'),v.get('acquisition_steps')] for v in d['views']]
        for v in d['views']:
            if v['type']=='closeup':
                continue
            stem = 'moving' if v['type'] in ('floor','moving') else 'fixed'
            key = 'work/'+stem+'_'+str(v['range'][0])+'.npz'
            inputs[key] = sha(folder/key)
        inputs['venue'] = sha(venue_dir(rec['venue_id'])/'venue.json')
    if stage=='difficult':
        # The crop set depends on the intervals, never on finger or knee edits.
        d = load(folder/'work/events.json')
        inputs.pop('annotations/review.json')
        inputs['ranges'] = {k:[[e['a'],e['b']] for e in d[k]] for k in ('flights','spins')}
    if stage in ('inspect','fit','difficult'):
        asset_home = Path(os.environ.get('ICE_ASSET_HOME', str(ROOT)))
        w_dir = asset_home / 'weights'
        if not w_dir.is_dir():
            w_dir = folder / 'weights'
        inputs['blades'] = {f.name:sha(f) for f in sorted(w_dir.glob('blade_full_*.pt'))}
        if heads!='frozen' and stage in ('inspect','fit'):
            inputs['local_heads'] = sha(venue_dir(rec['venue_id'], folder=folder)/'weights'/(heads+'.json'))
    state = folder / f'work/run_{stage}.json'
    params = dict(inputs=inputs,commands=pipeline,cpu_onnx=cpu_onnx)
    log = load(state) if state.exists() and not force else {}
    if stage=='fit' and log and log.get('params')!=params:
        reconciled = reconciliation_restart(folder,log,params)
        if reconciled is not None:
            log = reconciled
        else:
            # Earliest-affected-step resumption when commands share a prefix and only downstream domains changed!
            old_p = log.get('params') or {}
            old_cmds = old_p.get('commands') or []
            old_done = log.get('completed') or []
            changed = _changed_domains(old_p.get('inputs') or {}, inputs)
            keep_until = 0
            for idx_c, (done_entry, want_cmd) in enumerate(zip(old_done, pipeline)):
                if idx_c >= len(old_cmds) or old_cmds[idx_c] != want_cmd or done_entry.get('step') != want_cmd:
                    break
                if _step_depends_on(want_cmd) & changed:
                    break
                keep_until = idx_c + 1
            keep_until = _verify_completed_steps(folder, old_done[:keep_until], binding, camera_digest)
            log = dict(params=params, completed=old_done[:keep_until], resumed_from_step=keep_until, changed_domains=sorted(changed))
    elif log.get('params') != params:
        if stage=='difficult' and reusable_rotations(folder,log,params):
            log=dict(params=params,completed=log['completed'],reused_from=log.get('reused_from',log['params']))
            save(state,log)
            print(folder.name,'unchanged rotated crops across camera revisions',flush=True)
        else:
            log = dict(params=params,completed=[])
    else:
        # Parameters match: verify on-disk step outputs & embedded provenance so tampered/deleted files resume from earliest affected step!
        valid_until = _verify_completed_steps(folder, log.get('completed', []), binding, camera_digest)
        if valid_until < len(log.get('completed', [])):
            log = dict(params=params, completed=log['completed'][:valid_until], resumed_from_step=valid_until)
    if len(log['completed'])==len(pipeline) and not all((folder/key).is_file() for key in OUTPUTS[stage]):
        valid_until = _verify_completed_steps(folder, log.get('completed', []), binding, camera_digest)
        log = dict(params=params,completed=log['completed'][:valid_until] if valid_until < len(pipeline) else [])
    launched_subprocesses = 0
    print(folder.name,stage,len(log['completed']),'/',len(pipeline),flush=True)
    for j,cmd in enumerate(pipeline):
        if j < len(log['completed']):
            continue
        path = folder / f'logs/{stage}_{j:02d}_{cmd.split()[0]}.txt'
        seconds = launch(folder,cmd,path,cpu=cpu_onnx)
        launched_subprocesses += 1
        out_hashes = {rel: sha(folder / rel) for rel in _step_output_files(cmd) if (folder / rel).is_file()}
        log['completed'].append(dict(step=cmd,seconds=seconds,outputs_sha256=out_hashes))
        if stage=='fit' and cmd.startswith('ice.fit ') and '--tag fit9' in cmd and (folder/'work/fit9_s3.npz').is_file():
            log['fit9_s3_sha256'] = sha(folder/'work/fit9_s3.npz')
        save(state,log)
    log['launched_subprocesses'] = launched_subprocesses
    if calibrated:
        if inputs['solver'] != solver_hashes():
            raise ValueError('Solver changed during the calibrated fit')
        log['outputs'] = {name:sha(folder/'work'/name) for name in (
            'body.npz','motion.npz','ev8.npz','stance.npz','solution.npz',
            'hands.npz','fingers.npz','no_steel.npz') if (folder/'work'/name).is_file()}
        save(state, log)
    else:
        save(state, log)
    return log
