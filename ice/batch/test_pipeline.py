"""Fast checks for project isolation, reviewed events and the two time axes.

Run from the repository with python -m unittest ice.batch.test_pipeline.
These checks do not need a film, model weights, a browser or GPU.
"""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import ROOT, project, slug
from .pipeline import commands, reusable_rotations, OUTPUTS
from .links import check
from .illustration import colour, replace
from .present import proof
from .sampling import body_sample
from ice.clocking import Clock
from ice.events import head_passes, reviewed_candidates
from ice.kinematics import bridge_axis
from ice.posture import order_chains, suppress


class DataOnlyRelease(unittest.TestCase):
    def test_catalog_does_not_use_old_playback_receipts(self):
        from . import catalog, save, sha
        with TemporaryDirectory() as temp:
            p = Path(temp)/'event'/'sp'/'program'
            for key in ('results','replay','logs','annotations'):
                (p/key).mkdir(parents=True)
            for name in catalog.CORE:
                (p/'results'/name).parent.mkdir(parents=True,exist_ok=True)
                (p/'results'/name).touch()
            for name in ('index.html','data.js','app.js'):
                (p/'replay'/name).touch()
            (p/'input.mp4').write_bytes(b'clip')
            h = sha(p/'input.mp4')
            save(p/'ice-project.json',dict(source_sha256=h,venue_id='rink'))
            save(p/'program.json',dict(sha256=h,appearance={}))
            save(p/'meta.json',dict(slug='program',event_id='event',segment_id='sp',
                 appearance={},clip_sha256=h,venue_id='rink',validation_scope='data'))
            save(p/'annotations/review.json',dict(sha256=h))
            manifest = p/'results/validation/visual/manifest.json'
            save(manifest,dict(positions=1,distinct_frames=1,pose_sha256=sha(p/'results/pose.npz'),
                              review_sha256=sha(p/'annotations/review.json')))
            save(p/'logs/visual_review.json',dict(manifest_sha256=sha(manifest),checked=1))
            save(p/'logs/browser_chrome.json',dict(sha256='stale'))
            with (patch.object(catalog,'browser_checks',side_effect=AssertionError),
                  patch.object(catalog,'snapshot',return_value=None),
                  patch.object(catalog,'summary',return_value={}),
                  patch('ice.batch.integrity.visual_evidence',return_value=dict(checked=1)),
                  patch.object(catalog,'is_verified',side_effect=[False,True])):
                self.assertEqual(catalog.update(p)['status'],'reviewing')
                row = catalog.update(p)
                self.assertEqual(row['status'],'complete')
                self.assertEqual(row['checks']['exact_seek_frames'],{})
                self.assertTrue(row['checks']['replay_arrays'])

    def test_unified_data_scope_does_not_reassign_the_first_wave(self):
        from . import bundle, save
        with TemporaryDirectory() as temp:
            base = Path(temp)
            save(base/'event.json',dict(segments=[dict(id='sp',locked_metadata={'first':'hash'})]))
            for n,name in enumerate(['first','second']):
                save(base/'sp'/name/'meta.json',dict(validation_scope='data',order=n))
            row = dict(files=dict(pose=dict(bytes=10)))
            with patch.object(bundle,'program',return_value=row) as visit:
                self.assertEqual(bundle.inventory(base)['program_count'],1)
                visit.assert_called_once()
                self.assertEqual(visit.call_args.args[0].name,'second')


class AcquisitionEvidence(unittest.TestCase):
    def test_frozen_views_gap_and_overlapping_cut(self):
        from .integrity import acquisition_map
        profile = dict(views=[dict(range=[0,5],acquisition_offset=-2,acquisition_steps=[[2,0],[3,2]]),
                              dict(range=[5,7],acquisition_offset=-3)],
                       clock_evidence=[dict(frame=5,reviewed_gap=0)])
        frames = np.arange(7)
        shot = (frames>=5).astype(int)
        take = np.array([0,1,1,3,4,4,5])
        self.assertEqual(acquisition_map(profile,frames,shot,take),dict(views=7,cuts=1,long=1,holds=1))
        with self.assertRaises(ValueError):
            acquisition_map(profile,frames,shot,frames)
        profile['clock_evidence'][0]['reviewed_gap'] = 1
        with self.assertRaises(ValueError):
            acquisition_map(profile,frames,shot,take)


class CameraEvidence(unittest.TestCase):
    def test_paired_probes_exclude_dissolves_before_reprojection(self):
        from .probes import score, compare
        sample = dict(ids=np.arange(6)*2, shot=np.array([0, 0, 1, 1, 1, 1]),
                      valid=np.array([True, True, True, True, True, False]),
                      dissolve=np.array([True, False, False, True, False, False]),
                      cam=np.zeros((6, 5)), center=np.ones((6, 3)), dim=[60., 30., 8.],
                      board=np.array([[0, 16, 30.], [2, 16, 3.]]),
                      floor=np.array([[4, 0, 4, 1, 4, 4, 0], [6, 0, 10, 5, 500, 10, 0],
                                      [8, 0, 6, 9, 6, 6, 0], [10, 0, 7, 13, 400, 7, 0]], float))
        with patch('ice.batch.probes.board_residual', side_effect=lambda c,i,r,*args: r[:, 2]), \
                patch('ice.batch.probes.project', side_effect=lambda xyz,c,o: xyz[:, :2]):
            z, parts = score(sample)
            self.assertEqual([parts[j]['excluded_probes'] for j in (0, 1)], [1, 2])
            self.assertEqual((z['board_px']['n'], z['board_px']['median']), (1, 3.))
            self.assertEqual((z['floor_px']['n'], z['floor_px']['median']), (2, 5.))
            revised = dict(sample, floor=sample['floor'].copy())
            revised['floor'][:, 4] *= .5  # Updated rink coordinates. Test pixels stay frozen.
            self.assertEqual(compare(sample, revised)[1]['floor_px']['median'], 2.5)
            revised['floor'][0, 1] = 9.
            with self.assertRaises(ValueError):
                compare(sample, revised)
            with self.assertRaises(ValueError):
                compare(sample, dict(sample, dissolve=np.zeros(6, bool)))
            with self.assertRaises(ValueError):
                score(dict(sample, board=np.array([[3, 16, 3.]])))

    def test_mixed_views_and_missing_floor_probes(self):
        from .integrity import camera_evidence
        profile = dict(views=[dict(type='closeup',id='close',range=[0,1]),
                              dict(type='ptz',id='main',range=[1,3]),
                              dict(type='floor',id='left',range=[3,4])])
        data = dict(shot=np.array([0,1,1,2]),camera_ok=np.array([0,0,1,1],bool),
                    view_flags=np.array([1,2,0,0]))
        paint = dict(n=1,median=3.,p90=3.,p95=3.,p99=3.)
        report = dict(samples=4,valid_samples=3,dissolve_samples=1,heldout_ice_normal_px=paint,floor_px=paint.copy(),
                      views=[dict(shot=1,id='main',range=[1,3],samples=2,heldout_ice_normal_px=paint.copy()),
                             dict(shot=2,id='left',range=[3,4],samples=1,heldout_ice_normal_px=dict(n=0),
                                  heldout_floor_px=paint.copy(),floor_px=dict(n=3),board_px=dict(n=2))])
        def check():
            return camera_evidence(profile,report,data)
        self.assertEqual(check(),dict(shots=2,registered=3,observed=2,probes={'heldout_ice_normal_px':1,'floor_px':1}))
        with patch.dict(report, probe_scope='measured', observed_samples=2):
            with self.assertRaises(ValueError):
                check()
            with patch.dict(report['views'][0], observed_samples=1, excluded_probes=2), \
                    patch.dict(report['views'][1], observed_samples=1, excluded_probes=0):
                self.assertEqual(check()['observed'], 2)
                with patch.dict(report, observed_samples=3), self.assertRaises(ValueError):
                    check()
                with patch.dict(report['views'][1], excluded_probes=5), self.assertRaises(ValueError):
                    check()
        with patch.dict(data,camera_ok=np.array([1,0,1,0],bool)), self.assertRaises(ValueError):
            check()
        with patch.dict(report['views'][1],id='main'), self.assertRaises(ValueError):
            check()
        for mutation in (dict(n=2),dict(p90=.1),dict(median=float('nan'))):
            with patch.dict(paint,mutation), self.assertRaises(ValueError):
                check()
        with patch.dict(report['views'][1]['heldout_ice_normal_px'],median=0), self.assertRaises(ValueError):
            check()


class ContactEvidence(unittest.TestCase):
    def test_reviewed_feet_across_gap_and_shared_capture(self):
        from .integrity import reviewed_contacts
        d = dict(view_to_source=np.arange(4),view_to_capture=np.array([0,0,2,3]),
                 camera_ok=np.ones(4,bool),review_support=np.array([0,0,1,-1]),support=np.array([1,0,2,5]),
                 rocker=np.zeros((4,2,5,3)),knee_ice=np.zeros((4,2),bool),
                 contact=np.array([[1,0],[0,0],[0,1],[0,1]],bool))
        d['knee_ice'][3,0] = True
        review = dict(flights=[dict(off=1,off_side='L',on=2,on_side='R')],
                      knee_slide=[[3,3,'L']],visible_free=[[0,1,'R']])
        flight = dict(u0=0,u1=2,launch=dict(dominant='L'),landing=dict(dominant='R'))
        def check():
            return reviewed_contacts(d,review,[flight])
        self.assertTrue(check()['passed'])
        d['rocker'][0,0,:,2] = .02
        self.assertEqual(check()['missed'],[0,1])
        d['rocker'][0,0,:,2] = .001
        flight['landing']['dominant'] = 'L'
        self.assertEqual(check()['endpoint_errors'],[2])
        flight['landing']['dominant'] = 'R'
        d['knee_ice'][3,0] = False
        self.assertEqual(check()['cue_errors']['knee_slide'],[3])
        self.assertFalse(check()['passed'])

    def test_second_foot_and_pick_need_their_own_contact(self):
        from .integrity import reviewed_contacts
        d = dict(view_to_source=np.arange(2),view_to_capture=np.arange(2),
                 camera_ok=np.ones(2,bool),review_support=np.zeros(2,int),support=np.full(2,3),
                 rocker=np.zeros((2,2,5,3)),knee_ice=np.zeros((2,2),bool),
                 contact=np.ones((2,2),bool))
        review = dict(observed_support=[[0,1,'L'],[0,0,'R']],pick_contact=[[1,1,'R']])
        d['rocker'][1,1,:4,2] = .03
        self.assertEqual(reviewed_contacts(d,review,[])['support_views'],4)
        self.assertTrue(reviewed_contacts(d,review,[])['passed'])
        d['contact'][0,1] = False
        d['rocker'][1,1,[0,4],2] = [0.,.04]
        result = reviewed_contacts(d,review,[])
        self.assertFalse(result['passed'])
        self.assertEqual(result['missed'],[0])
        self.assertEqual(result['cue_errors']['pick_contact'],[1])
        self.assertEqual(result['cue_errors']['observed_support'],[0])

    def test_hand_and_seated_support_across_a_cut_and_gap(self):
        from .integrity import reviewed_contacts
        d = dict(view_to_source=np.arange(4),view_to_capture=np.array([0,0,2,3]),
                 camera_ok=np.ones(4,bool),review_support=np.full(4,-1),
                 rocker=np.zeros((4,2,5,3)),knee_ice=np.zeros((4,2),bool),
                 contact=np.zeros((4,2),bool),support=np.array([9,0,8,4]))
        review = dict(seated=[[0,0]],hand_support=[[2,2]],hand_ice=[[2,2,'R']])
        d['knee_ice'][0,0] = True
        self.assertTrue(reviewed_contacts(d,review,[])['passed'])
        d['support'][:2] = [4,9]
        d['contact'][2,0] = True
        q = reviewed_contacts(d,review,[])
        self.assertFalse(q['passed'])
        self.assertEqual(q['cue_errors']['seated_captures'],[0,1])
        self.assertEqual(q['cue_errors']['hand_support_captures'],[2])
        d['contact'][2,0] = False
        d['knee_ice'][2,1] = True
        self.assertEqual(reviewed_contacts(d,review,[])['cue_errors']['hand_support_captures'],[2])

    def test_axial_rotation_independent_of_body_tilt(self):
        from .integrity import torso_twist
        body = np.zeros((3,13,3))
        body[:,11,0],body[:,12,0] = .1,-.1
        body[:,5:7,2] = 1.
        body[:,5,:2] = [[.2,0],[0,.2],[-.2,0]]
        body[:,6,:2] = -body[:,5,:2]
        for x in (body,body[:,:,[2,0,1]]):
            np.testing.assert_allclose(torso_twist(x),[0,90,180])


class Isolation(unittest.TestCase):
    def test_review_loops_use_source_pts_and_include_repeated_exposures(self):
        from .web import review_clips
        from .links import Links
        from urllib.parse import parse_qs, urlsplit
        with TemporaryDirectory() as directory:
            pose = Path(directory)/'pose.npz'
            np.savez(pose, pts=np.arange(32)/10., view_to_capture=np.arange(16),
                     source_to_view=np.repeat(np.arange(16), 2))
            spans = [dict(kind='opening', u=[0, 3]), dict(kind='ending', u=[12, 15])]
            result = dict(window=dict(clip_frames=[2, 28], continuations=spans),
                          before=dict(axial=dict(episodes=[dict(side='L', source_frames=[12, 16])])))
            choice = dict(leg='L', first=12, last=14)
            result['blade_test'] = dict(after=dict(frames=[21, 21]))
            peak = dict(side='R', source_frames=[23, 27], horizontal_deg=152., spatial_deg=71.,
                        pitch_deg=[13., -71.], ankle_m=.246)
            result['after'] = dict(axial=dict(limiting_window=dict(peak, source_frames=[2, 4],
                                                                     horizontal_deg=93., spatial_deg=93.),
                projected_only=dict(windows=13, least_steep=peak, largest_spatial=peak)))
            turns, joins, labels, peaks = review_clips(pose, 'clip.html', result, [choice])
            self.assertIn('右 2–4', peaks[0])
            self.assertEqual(peaks[1], '13')
            self.assertIn('空间 71.0° · 水平 152.0°', peaks[2])
            self.assertIn('踝移 24.6 cm · 俯仰 71.0°', peaks[3])
            self.assertEqual(''.join(peaks).count('review-peak'), 3)
            result['after']['axial']['projected_only'] = dict(windows=0, least_steep=None, largest_spatial=None)
            self.assertEqual(review_clips(pose, 'clip.html', result, [choice])[-1][1:], ['0', '—', '—'])
            html = Links()
            html.feed(turns+joins+labels)
            self.assertEqual(len(html.urls), 4)
            self.assertIn('刀端投影顺序分歧 · 第 21 帧', labels)
            self.assertEqual(turns.count('review-focus'), 1)
            self.assertIn('左刀 · 第 12–16 帧', turns)
            urls = [parse_qs(urlsplit(url).query) for url in html.urls]
            self.assertEqual([int(q['f'][0]) for q in urls], [12, 2, 24, 21])
            self.assertEqual([q['cam'][0] for q in urls], ['feet', 'follow', 'follow', 'feet'])
            self.assertEqual(urls[1]['a'], ['2'])
            self.assertEqual(urls[2]['b'], ['28'])
            for q in urls:
                self.assertEqual(q['mode'], ['split'])
                self.assertLessEqual(int(q['a'][0]), int(q['f'][0]))
                self.assertLess(int(q['f'][0]), int(q['b'][0]))

    def test_optional_refit_table_tracks_the_export_and_clip(self):
        from . import save, sha
        from .web import refit_table
        with TemporaryDirectory() as directory:
            base = Path(directory)
            project = base/'test'
            (project/'logs').mkdir(parents=True)
            pose = project/'pose.npz'
            pose.write_bytes(b'pose')
            receipt = project/'logs'/'verification.json'
            save(receipt, dict(outputs={'pose.npz': sha(pose)}))
            window = dict(source_s=[1.,4.], source_frames=[50,200], clip_frames=[0,150], u=[0,150])
            links = dict(pose='test/pose.npz', meta='test/meta.json', replay='test/replay/index.html')
            p = dict(slug='foo', clip_sha256='clip', links=links, display_window=window, skater_name='A & B')
            s = dict(segment_id='women_fs', programs=[p])
            catalog = dict(events=[dict(event_id='e', name='Event', segments=[s])])
            self.assertFalse(refit_table(base, catalog))
            result = dict(axes=[], pose_sha256=sha(pose), axial=dict(back_samples=0, anomalous_turns=0,
                maximum_turn_deg=80.), proportions=dict(upright_barefoot_proxy_cm=150., leg_cm=73.,
                trunk_stretch_max_cm=1., neck_p98_p2_cm=.3))
            report = dict(event='e', segment='women_fs', code='foo', clip_sha256='clip',
                          before=result, after=result, window=window, isu_height_cm=None,
                          continuations_s=[.5, 0., 0.], pixels=dict(original=[3.,12.],current=[2.,10.]))
            save(base/'V2_COMPARISON.json', dict(version=2, baseline='ref', programs=[report]))
            html = refit_table(base, catalog)
            self.assertEqual(html.count('data-refit="test/replay/index.html"'), 3)
            self.assertIn('A &amp; B', html)
            self.assertIn('空缺', html)
            self.assertIn('50–200', html)
            p['clip_sha256'] = 'different'
            self.assertFalse(refit_table(base, catalog))
            p['clip_sha256'] = 'clip'
            pose.write_bytes(b'new')
            self.assertFalse(refit_table(base, catalog))

    def test_index_append_does_not_rewrite_locked_program(self):
        from . import save,sha
        from .catalog import segment_programs
        with TemporaryDirectory() as temp:
            base=Path(temp)/'event'/'junior_women_sp'
            a,b=base/'accepted',base/'incoming'
            for p in (a,b):
                p.mkdir(parents=True)
                (p/'input.mp4').write_bytes(p.name.encode())
                save(p/'meta.json',dict(event_id='event',segment_id=base.name,slug=p.name,
                    clip_sha256=sha(p/'input.mp4'),status='complete'))
            info=dict(locked_metadata={a.name:sha(a/'meta.json')})
            with patch('ice.batch.catalog.update',return_value=dict(slug=b.name)) as update:
                self.assertEqual([m['slug'] for m in segment_programs(base,info)],[a.name,b.name])
                update.assert_called_once_with(b)
                (a/'meta.json').write_text('{}',encoding='utf-8')
                with self.assertRaises(ValueError):
                    segment_programs(base,info)

    def test_locked_program_excluded_before_project_setup(self):
        from . import save,sha
        from .cli import programs
        with TemporaryDirectory() as temp:
            base=Path(temp)/'event'/'segment'
            a,b=base/'accepted',base/'incoming'
            for p in (a,b):
                save(p/'meta.json',dict(event_id='event',segment_id=base.name,slug=p.name,
                     status='complete',source_slice_s=[0.,1.]))
            save(base.parent/'event.json',dict(segments=[dict(id=base.name,locked_metadata={a.name:sha(a/'meta.json')})]))
            with patch('ice.batch.cli.project',return_value=b) as setup:
                self.assertEqual(list(programs(base,read_only=True)),[a,b])
                setup.assert_not_called()
                self.assertEqual(list(programs(base)),[b])
                with self.assertRaisesRegex(ValueError,'locked'):
                    list(programs(base,[a.name,b.name]))
                setup.assert_called_once_with(b)

    def test_reuse_only_for_identical_image_crops(self):
        import copy
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            work=folder/'work'
            work.mkdir()
            ids=np.arange(4)
            np.savez(work/'motion.npz',ids=ids,spin=[1,0,0,0],flight=[0,0,1,0])
            np.savez(work/'cameras.npz',ids=ids,valid=np.ones(4,bool))
            pts=np.zeros((4,17,2))
            pts[:,11:13,1]=100.
            np.savez(work/'measure.npz',pts=pts,scale=np.full(4,200.),score=np.ones((4,17)))
            def view(path,j):
                a=np.zeros((2,2))
                np.savez(path,ids=j,pose=a,joints=a,points=a,coco=a,uv=a,shape=a)
            for path in OUTPUTS['difficult']:
                view(folder/path,[0,2])
            old=dict(commands=['ice.hardviews 8'],cpu_onnx=False,
                     inputs={'input.mp4':'clip','work/boxes.npy':'boxes','program.json':'first'})
            previous=dict(params=old,completed=[{}])
            new=copy.deepcopy(old)
            new['inputs']['program.json']='second'
            self.assertTrue(reusable_rotations(folder,previous,new))
            for key in ('work/boxes.npy','input.mp4'):
                edited=copy.deepcopy(new)
                edited['inputs'][key]='changed'
                self.assertFalse(reusable_rotations(folder,previous,edited))
            self.assertFalse(reusable_rotations(folder,{},new))
            view(folder/path,[0,3])
            self.assertFalse(reusable_rotations(folder,previous,new))

    def test_readback_needs_complete_mesh_accounting(self):
        from .projection import proof as overlay
        row=dict(passed=True,complete=True,mode='fusion',mismatches=0,webgl_errors=0,js_errors=0,
                 remote_requests=0,sha256='clip',viewer_files={'x':'y'},channel='chrome',tested=4,
                 calibrated=2,max_pts_error_s=0.,projected_joints=24,joints_near_mesh=23,
                 projected_vs_pose_px={k:dict(count=n,rms=.15,max=.36) for k,n in
                                       [('body',50),('hand',84),('blade',8)]},
                 missed_frame_joints=[[2,[8]]])
        check=lambda r:overlay(r,'clip',{'x':'y'},4,'chrome',2)
        check(row)
        for bad in (dict(count=49),dict(rms=float('nan')),dict(max=1.),dict(max=.11)):
            camera=row['projected_vs_pose_px'].copy()
            camera['body']=dict(camera['body'],**bad)
            with self.assertRaises(ValueError):
                check(dict(row,projected_vs_pose_px=camera))
        for change in (dict(tested=3),dict(calibrated=1),dict(webgl_errors=1),dict(complete=False),
                       dict(missed_frame_joints=[[2,[4]]]),dict(joints_near_mesh=24),
                       dict(viewer_files={'x':'z'}),dict(max_pts_error_s=.02)):
            with self.assertRaises(ValueError):
                check(dict(row,**change))

    def test_non_cascading_materials(self):
        self.assertEqual(colour('#A43e0B'),'0xa43e0b')
        self.assertEqual(replace('red green blue',{'red':'green','green':'pink'}),'green pink blue')
        for bad in ('red','#f00','#ffaadd;alert()','FFAACC','#00abcd00'):
            with self.subTest(colour=bad),self.assertRaises(ValueError):
                colour(bad)
        with self.assertRaises(ValueError):
            replace('changed template',{'missing':'blue'})

    def test_presentation_record_binds_viewer_and_skips(self):
        files = {'data.js':'data','athlete.js':'mesh'}
        rec = dict(checked=130,first_pass=128,seek_rechecks=[30,54],mode='split',channel='chrome',
                   rate=1,passed=True,mismatches=0,viewer_files=files,callbacks=127,first_frame_seek=0,
                   calibrated_frames=110,max_pts_error_s=.000002,sha256='source')
        def check_state(**changes):
            proof(dict(rec,**changes),'source',files,130,'chrome')
        check_state()
        check_state(video_quality=dict(total=129,dropped=1),timeline_seconds=2.58,playback_seconds=2.61)
        with self.assertRaises(ValueError):
            check_state(video_quality=dict(total=129,dropped=130))
        for changes in (dict(mode='source'),dict(sha256='wrong'),dict(viewer_files={'data.js':'data'}),
                        dict(seek_rechecks=[30,30]),dict(seek_rechecks=[30,130]),dict(mismatches=1),
                        dict(callbacks=126),dict(first_pass=129),dict(max_pts_error_s=.001)):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                check_state(**changes)

    def test_moved_library_uses_only_valid_local_targets(self):
        with TemporaryDirectory(prefix='冰上 # ') as tmp:
            base = Path(tmp)
            (base/'本地.html').write_text('<div id="detail">本地</div>',encoding='utf8')
            entry = base/'index.html'
            entry.write_text('<a href="本地.html#detail">打开</a>',encoding='utf8')
            with patch('builtins.print'):
                self.assertEqual(check(base)['counts']['targets'],1)
                for href in ['../index.html','本地.html#missing','file:///index.html',
                             '/index.html','https://example.invalid/',r'D:\movie.mp4','missing.js',
                             '%2Findex.html','%5C%5Cserver%5Cfilm']:
                    with self.subTest(href=href),self.assertRaises(ValueError):
                        entry.write_text(f'<a href="{href}">错误链接</a>',encoding='utf8')
                        check(base)

    def test_absolute_metadata_paths_and_json_pointers(self):
        import json
        with TemporaryDirectory() as tmp, patch('builtins.print'):
            file = Path(tmp)/'gltf_validation.json'
            file.write_text('{"resources":[{"pointer":"/buffers/0"}]}',encoding='utf8')
            self.assertTrue(check(tmp)['passed'])
            for bad in ['/home/project','https://example.invalid/',r'\\share\track']:
                file.write_text(json.dumps({'provenance':[[bad]]}), encoding='utf8')
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check(tmp)

    def test_check_frame_links_inside_project(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/'meta.json').write_text('{"source_frame_interval":[100,157]}',encoding='utf8')
            (base/'replay').mkdir()
            (base/'replay/index.html').write_text('player',encoding='utf8')
            with patch('builtins.print'):
                for i in ['0','56','57','-1','NaN']:
                    url = 'replay/index.html?f='+i
                    (base/'index.html').write_text(f'<a href="{url}">Open</a>',encoding='utf8')
                    if i in ('0','56'):
                        self.assertEqual(check(base)['counts']['frame_links'],1)
                    else:
                        with self.assertRaises(ValueError):
                            check(base)
                for suffix in ('a=0&b=56', 'a=2&b=7', 'a=0&b=57', 'a=0', 'a=&b=2',
                               'a=1&b=1', 'a=4&b=0', 'a=0&b=56&f=3'):
                    url = 'replay/index.html?f=1&'+suffix
                    (base/'index.html').write_text(f'<a href="{url}">Open</a>',encoding='utf8')
                    if suffix == 'a=0&b=56':
                        self.assertEqual(check(base)['counts']['loop_links'], 1)
                    else:
                        with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                            check(base)

    def test_reject_non_projects(self):
        for path in (ROOT, ROOT/'work', ROOT/'library'/'venues', ROOT/'library'/'events'/'e'/'s'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                project(path)

    def test_identifiers(self):
        self.assertEqual(slug('test_event-1'), 'test_event-1')
        for value in ('../events','a/other','C:/old','',r'a\b','_bad','名','a.html'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                slug(value)

    def test_core_only(self):
        stages = commands()
        calls = [cmd for stage in stages.values() for cmd in stage]
        self.assertIn('tests.scene',calls)
        self.assertIn('ice.events',stages['fit'])
        self.assertIn('ice.batch.transfer --final',stages['audit'])
        for flag in ('--stress','ice.variants','ice.crossview','ice.movie','ice.stress'):
            self.assertFalse(any(flag in cmd for cmd in calls))


class SurveyAtlas(unittest.TestCase):
    def test_exported_lens_and_source_frame_namespace(self):
        from .atlas import STRIDE, Shot, lens, ray_errors
        from ice.ptz import angles, basis
        cameras = np.array([[-.6,.15,.07,8.1,.02],[.75,.12,-.04,8.5,-.03],
                            [1.3,.07,.08,8.3,.01],[-1.1,.08,.05,9.1,.005]])
        track = lens(basis(cameras), np.exp(cameras[:,3]), cameras[:,4])
        np.testing.assert_allclose(track,cameras,atol=1.e-12)
        # Both programs have the same two source frames. The skipped frame
        # must never be treated as a row index into the camera track.
        shots = [Shot(Path(),0,np.array([11,13]),track[:2]),
                 Shot(Path(),STRIDE,np.array([11,13]),track[2:])]
        uv = np.array([[21.,932.],[640.,561.],[1024.,387.],[1888.,721.]])
        points = np.c_[[11,13,STRIDE+11,STRIDE+13],angles(uv,track),uv,np.ones(4),track[:,3]].astype('f')
        px,logf = ray_errors(points[::-1], shots[::-1])
        self.assertLess(px.max(),.003)
        self.assertLess(logf.max(),1.e-6)
        shots[1].camera[1,1] += .001
        self.assertGreater(ray_errors(points,shots)[0][3],5.)
        points[0,0] = 12
        with self.assertRaises(ValueError):
            ray_errors(points,shots)

    def test_ice_grid_uses_the_measured_dimensions(self):
        from .atlas import ice_grid
        grid,mask = ice_grid((56,26,7),10)
        self.assertEqual(mask.shape,(260,560))
        self.assertFalse(mask[0,0])
        self.assertTrue(mask[130,10])
        np.testing.assert_equal(grid[0,0],[-28.,13.,0.])
        np.testing.assert_equal(grid[130,280],[0.,0.,0.])


class Visibility(unittest.TestCase):
    def test_contrast_clips_without_padding(self):
        from .transfer import contrast_span
        im=np.full((6,8),220,dtype=np.uint8)
        im[:,2:4]=200
        im[:,-2:]=17
        self.assertEqual(contrast_span(im,[0,3,4]),0.)
        self.assertEqual(contrast_span(im,[1,3,6]),20.)
        for roi in ([-3,2,2],[0,0,0],[3,2,float('nan')]):
            with self.assertRaises(ValueError):contrast_span(im,roi)
        with self.assertRaises(ValueError):contrast_span(im[...,None],[2,2,3])

    def test_test_groups_include_unresolved_and_low_confidence(self):
        from .transfer import visibility_audit
        frames=np.array([2,3,1,5,4,6])
        ix=np.arange(len(frames))
        truth=np.zeros((6,2,2))
        weights=np.array([1.,.3,0.,.58,1.,.58])
        roi=np.tile([2,2,4],(6,1))
        conf=np.array([.45,.7,.8,.1,.6,.9])
        predictions={'test':(truth+np.array([3.,4.]),conf)}
        def image(frame,gray):
            self.assertTrue(gray)
            return np.tile([0,frame,frame,0],(4,1))
        with patch('ice.util.get',image):
            r=visibility_audit(frames,(ix,ix,truth,weights,roi),predictions)
        self.assertEqual(r['p95_minus_p05'],frames.tolist())
        a=r['strata']['low']
        self.assertEqual((a['crops'],a['usable'],a['unresolved']),(2,1,1))
        m=a['models']['test']
        self.assertEqual((m['confident'],m['usable_high'],m['unresolved_high']),(1,0,1))
        self.assertEqual(m['endpoint_px']['median'],5.)
        self.assertEqual(r['clarity']['clear']['usable'],2)
        self.assertEqual(r['clarity']['partial']['models']['test']['usable_high'],1)


class Review(unittest.TestCase):
    def test_coverage_and_missing_candidates(self):
        t = SimpleNamespace(idx=np.arange(100),rate=25.)
        auto = [dict(candidate=i) for i in [14,52]]
        e = dict(code='H01',off=10,near=13,on=16,type='hop')
        extra = dict(code='2A',off=64,near=73,on=80,type='rotational')
        review = dict(complete_events=True,flights=[e,extra])
        rows = list(reviewed_candidates(t,auto,review))
        self.assertEqual([r['candidate'] for r,_ in rows],[14,None])
        self.assertIsNone(rows[1][0]['landing_near'])
        review['flights'].append(extra)
        with self.assertRaises(ValueError):
            list(reviewed_candidates(t,auto,review))

    def test_deep_camera_overlap(self):
        c = SimpleNamespace(ids=np.arange(9),shot=np.repeat([0,1,2],3))
        t = SimpleNamespace(rate=25.)
        clock = Clock(c,t,[{},dict(acquisition_offset=-2),{}])
        np.testing.assert_array_equal(clock.take,[0,1,2,1,2,3,6,7,8])
        np.testing.assert_array_equal(clock.missing,[4,5])
        np.testing.assert_array_equal(clock.double,[1,2])
        a = np.arange(9,dtype=float)
        np.testing.assert_allclose(clock.pack(clock.expand(a),mean=True),a)

    def test_partial_outline_and_review_framing(self):
        from ice.viewloss import marker_weights
        from .qa import review_crop, CW
        ids=np.arange(10)
        shots=ids//5
        edits=[[1,2,'L','leg'],[4,4,'R','arm']]
        w=marker_weights(ids,shots,dict(outline_omissions=edits))
        expected=np.ones((10,64))
        expected[1:3,24:38]=0.
        expected[4,38:50]=0.
        np.testing.assert_array_equal(w,expected)
        with self.assertRaises(ValueError):
            marker_weights(ids,shots,dict(outline_omissions=[[4,5,'L','leg']]))
        d=dict(camera_ok=[True],box=[[500,300,140,200]],
               image_observation=np.array([[[265.,342.],[1800.,1000.]]]),
               image_weight=np.ones((1,2)),body_uv=np.full((1,25,2),352.),
               hand_uv=np.zeros((1,2,21,2)),blade_uv=np.full((1,2,2,2),450.))
        x,_,scale=review_crop(d,0)
        self.assertLess(x-scale*CW/2,265.)
        self.assertGreater(x+scale*CW/2,570.)
        self.assertLess(x+scale*CW/2,800.)

    def test_reach_through_hand_occlusion(self):
        from ice.initialize import seed_sweeps
        from ice.posture import suppress
        from ice.skeleton import LENGTHS, norm
        n=11
        c=SimpleNamespace(ids=np.arange(n),shot=np.zeros(n,int),valid=np.ones(n,bool),
                          cam=np.tile([0.,0.,0.,np.log(900.)],(n,1)),
                          center=np.tile([0.,-9.,0.],(n,1)))
        for sign,mode in [(1,'reach_far'),(-1,'reach_near')]:
            obs=dict(uv=np.zeros((n,25,2)),weight=np.ones((n,25)))
            uv=obs['uv']
            uv[:,10]=np.stack([np.linspace(940,980,n),np.full(n,540.)],1)
            uv[4:7,10]=[803.,712.]
            prev=uv.copy()
            info=dict(limb_review=[[1,9,'R',mode],[4,6,'R','wrist_occluded']])
            suppress(c.ids,info,uv,obs['weight'],np.ones(n))
            np.testing.assert_array_equal(obs['weight'][4:7][:,[10,24]],0.)
            np.testing.assert_array_equal(obs['weight'][:,[9,23,16]],1.)
            X=np.zeros((n,25,3))
            X[:,24,2]=.05
            seed_sweeps(X,c,info,obs,1.,50.)
            self.assertGreater(sign*X[5,10,1],.4)
            self.assertAlmostEqual(X[5,10,0],0.,places=6)
            np.testing.assert_allclose(norm(X[1:-1,8]),LENGTHS['upper'])
            np.testing.assert_allclose(norm(X[1:-1,10]-X[1:-1,8]),LENGTHS['fore'])
            np.testing.assert_allclose(norm(X[:,24]-X[:,10]),.05)
            np.testing.assert_array_equal(X[:,9],0.)
            np.testing.assert_array_equal(uv,prev)
        with self.assertRaises(ValueError):
            seed_sweeps(X,c,dict(limb_review=[[0,5,'R','reach'],[5,7,'R','reach_far']]),obs,1.,50.)
        c.shot[4:]=1
        with self.assertRaises(ValueError):
            seed_sweeps(X,c,info,obs,1.,50.)

    def test_slide_surfaces(self):
        from ice.posture import sliding_boots
        ids=np.arange(12)
        review=dict(knee_slide=[[1,11,'L']],boot_slide=[[2,6,'L'],[7,9,'L','toe']])
        for mode,a,b in [(None,2,9),('toe',7,9),('side',2,6)]:
            contacts=sliding_boots(ids,review,mode)
            np.testing.assert_array_equal(contacts[:,0],(ids>=a)&(ids<=b))
            self.assertFalse(contacts[:,1].any())
        for extra in [[3,5,'L','toe'],[9,11,'L'],[0,1,'R'],[7,9,'R','heel']]:
            with self.assertRaises(ValueError):
                sliding_boots(ids,dict(review,boot_slide=review['boot_slide']+[extra]))

    def test_lunge_boot_side(self):
        from ice.posture import sliding_boots
        ids=np.arange(12)
        r=dict(low_lunge=[[1,6,'R']],knee_slide=[[7,11,'R']],boot_slide=[[2,10,'R']])
        contact=sliding_boots(ids,r,'side')
        np.testing.assert_array_equal(contact[:,1],(ids>=2)&(ids<=10))
        self.assertFalse(contact[:,0].any())
        for bad in [[2,9,'L'],[0,6,'R']]:
            with self.assertRaises(ValueError):
                sliding_boots(ids,dict(r,boot_slide=[bad]))

    def test_sweep_ray_branches_and_hidden_boot(self):
        from ice.initialize import seed_sweeps
        from ice.skeleton import LENGTHS, norm
        n=13
        c=SimpleNamespace(ids=np.arange(n),shot=np.zeros(n,int),valid=np.ones(n,bool),
                          cam=np.tile([0.,0.,0.,np.log(900.)],(n,1)),
                          center=np.tile([0.,-9.,0.],(n,1)))
        E=dict(uv=np.zeros((n,25,2)),weight=np.ones((n,25)))
        E['uv'][:,15]=np.stack([np.linspace(940,980,n),np.full(n,540.)],1)
        E['uv'][6,15]=E['weight'][6,15]=0
        saved=E['uv'].copy()
        for sign,mode in [(1,'extend_far'),(-1,'extend_near'),(1,'lift_far')]:
            X=np.zeros((n,25,3))
            info=dict(visible_free=[[0,12,'L']],limb_review=[[1,11,'L',mode]])
            seed_sweeps(X,c,info,E,1.,50.)
            self.assertGreater(sign*X[6,15,1],.5)
            self.assertAlmostEqual(X[6,15,0],0.,places=6)
            np.testing.assert_allclose(norm(X[1:-1,13]),LENGTHS['femur'])
            np.testing.assert_allclose(norm(X[1:-1,15]-X[1:-1,13]),LENGTHS['tibia'])
            np.testing.assert_array_equal(X[[0,-1]],0.)
            np.testing.assert_array_equal(X[:,16],0.)
            np.testing.assert_array_equal(E['uv'],saved)
        info['visible_free']=[]
        with self.assertRaises(ValueError):
            seed_sweeps(X,c,info,E,1.,50.)
        info['visible_free']=[[0,12,'L']]
        c.shot[6:]=1
        with self.assertRaises(ValueError):
            seed_sweeps(X,c,info,E,1.,50.)

    def test_order_is_local_and_not_a_contact(self):
        ids = np.arange(6)
        r = dict(image_order=[[2,3,'ankle','x','L']],legs_occluded=[[4,5]])
        pts = np.ones((6,23,1,3))
        pts[:,[13,15],0,0] = 63
        pts[:,[14,16],0,0] = 25
        flips = np.zeros((6,5,1),dtype=bool)
        sc = np.full(6,120.)
        order_chains(pts,flips,ids,r,sc)
        np.testing.assert_array_equal(pts[:,15,0,0],[63,63,25,25,63,63])
        np.testing.assert_array_equal(pts[:,13,0,0],pts[:,15,0,0])
        np.testing.assert_array_equal(flips[:,4,0],[0,0,1,1,0,0])
        q = np.ones((6,23))
        suppress(ids,r,pts[:,:,0,:2],q,sc)
        self.assertTrue(np.all(q[:4]==1) and np.all(q[4:,13:]==0) and np.all(q[4:,:13]==1))

    def test_passes_need_a_return_and_one_camera(self):
        n = 81
        frames = np.arange(n)
        cam = np.zeros((n,5))
        c = SimpleNamespace(shot=np.zeros(n,int),cam=cam,valid=np.ones(n,bool))
        t = SimpleNamespace(rate=25.,idx=frames)
        p = np.zeros((n,17,2))
        p[:,[0,3,4],0] = (.48*np.cos(np.pi*frames/10))[:,None]
        m = dict(pts=p,scale=np.ones(n))
        review = dict(head_passes=[[20,40,60]])
        for direction in (1,-1):
            spins = [dict(a=0,b=80,sign=direction)]
            dt = np.zeros(n-1)
            with patch('ice.events.np.load',return_value=nullcontext(m)):
                head_passes(c,t,spins,review,dt)
            self.assertAlmostEqual(dt.sum(),2*direction)
            self.assertTrue(np.all(dt[:20]==0) and np.all(dt[60:]==0))
        with patch('ice.events.np.load',return_value=nullcontext(m)):
            with self.assertRaises(ValueError):
                head_passes(c,t,spins,dict(head_passes=[[20,60,80]]),dt)
            c.shot[28:] = 1
            with self.assertRaises(ValueError):
                head_passes(c,t,spins,review,dt)
            c.shot[:] = 0
            p[:] = 0.
            with self.assertRaises(ValueError):
                head_passes(c,t,spins,review,dt)

    def test_leftmost_passes_preserve_a_slow_first_half_turn(self):
        ids=np.arange(181)
        phase=np.interp(ids,[0,20,95,120,140,160,180],
                        [-.25,0.,.50,1.,1.50,2.,2.50])
        c=SimpleNamespace(shot=np.zeros(len(ids),int),cam=np.zeros((len(ids),5)),
                          valid=np.ones(len(ids),bool))
        p=np.zeros((len(ids),17,2))
        p[:,[0,3,4],0]=(-.5*np.cos(2*np.pi*phase))[:,None]
        obs=dict(pts=p,scale=np.ones(len(ids)))
        review=dict(head_passes=[[20,120,160]])
        for sign in (1,-1):
            dt=sign*np.diff(phase)*.97
            with patch('ice.events.np.load',return_value=nullcontext(obs)):
                head_passes(c,SimpleNamespace(rate=50.,idx=ids),
                            [dict(a=10,b=175,sign=sign)],review,dt)
            self.assertAlmostEqual(dt[20:95].sum(),.5*sign,places=5)
            self.assertAlmostEqual(dt[20:160].sum(),2.*sign)
            self.assertTrue((sign*dt>0).all())

    def test_bridge_requires_measured_cycles_and_two_anchors(self):
        # A near-vertical transverse axis makes two spurious negative turns.
        n = 45
        w = np.ones(n)
        w[5:39] = .25
        w[19] = .04
        offset = np.linspace(3.,3.6,n)
        noisy = offset.copy()
        noisy[4:40] -= np.linspace(0,4*np.pi,36)
        checked = np.ones(n,bool)
        angle,used = bridge_axis(noisy,w,checked)
        np.testing.assert_array_equal(np.flatnonzero(used),np.arange(5,39))
        np.testing.assert_allclose(angle,offset,atol=1.e-10)
        for width,mask in ((np.maximum(w,.2),checked),(w,~checked),
                           (w,np.arange(n)>4),(w,np.arange(n)<39),(w,np.arange(n)!=18)):
            raw,take = bridge_axis(noisy,width,mask)
            self.assertFalse(take.any())
            np.testing.assert_allclose(raw,np.unwrap(noisy))

    def test_duplicate_ankle_does_not_override_high_detection(self):
        r = dict(above_knee=[[1,1,'L']])
        ids = np.arange(3)
        pts = np.ones((3,23,3,3))
        pts[:,14,:,1] = 110
        pts[:,15,:,1] = [45,150,154]
        pts[:,16,:,1] = 150
        flips = np.zeros((3,5,3),dtype=bool)
        order_chains(pts,flips,ids,r,np.full(3,180.))
        np.testing.assert_array_equal(pts[1,15,:,2],[1,0,0])
        self.assertTrue(np.all(pts[:,16,:,2]==1))
        self.assertTrue(np.all(pts[[0,2],:,:,2]==1))
        self.assertFalse(flips.any())

    def test_sample_does_not_use_invalid_or_repeat_frames(self):
        ids = np.arange(420)
        c = SimpleNamespace(ids=ids,valid=ids>18,dissolve=(ids<25),
                            label=np.where(ids<380,'main','low'))
        actions = dict(flights=[dict(start=30,end=44,type='rotational'),
                                dict(start=66,end=73,type='hop')],
                       spins=[dict(start=73,end=150)])
        rows = body_sample(c,actions)
        self.assertEqual(rows,body_sample(c,actions))
        self.assertEqual(len(set(i for i,_ in rows)),64)
        self.assertTrue(all(f>=25 for f,_ in rows))
        self.assertEqual({key for _,key in rows},{'main','low','air','hop','spin'})


class FrameFallbackAndCacheGovernance(unittest.TestCase):
    def test_portable_diagnostics_keep_module_and_line(self):
        from run import portable_log
        source = ROOT / 'ice' / 'scene.py'
        for name in (str(source), source.as_posix(), str(source).swapcase()):
            msg = portable_log(f'File "{name}", line 42\n').replace('\\', '/').lower()
            self.assertEqual(msg, 'file "./ice/scene.py", line 42\n')
        for prefix in ('Q' + ':' + chr(92), chr(92) * 2 + 'share' + chr(92)):
            path = prefix + 'private folder' + chr(92) + 'error.py'
            self.assertEqual(portable_log(f"'{path}':6\n"), "'error.py':6\n")
        self.assertEqual(portable_log('loss 0.27 at 02:11:17'), 'loss 0.27 at 02:11:17')

    @staticmethod
    def _encode_bframe_16x9(path, count=36, offset=0):
        import av
        from fractions import Fraction
        with av.open(str(path), 'w') as out:
            v = out.add_stream('libx264', rate=50)
            v.width, v.height = 320, 180
            v.pix_fmt = 'yuv420p'
            v.options = {'x264-params': 'keyint=12:min-keyint=12:scenecut=0:bframes=3:b-adapt=0:crf=10'}
            yy, xx = np.mgrid[0:180, 0:320]
            for i in range(count):
                # Distinct RGB channels and moving spatial bar per frame to catch off-by-1 or channel swaps.
                r = ((xx * 3 + i * 19 + offset) % 220 + 20).astype('uint8')
                g = ((yy * 4 + i * 11) % 220 + 20).astype('uint8')
                b = (((xx + yy) * 2 + i * 29) % 220 + 20).astype('uint8')
                img = np.stack([r, g, b], axis=-1)
                x0 = (i * 8) % (320 - 24)
                img[30:150, x0:x0 + 24] = [245, 40, 20]
                frame = av.VideoFrame.from_ndarray(img, format='rgb24')
                frame.time_base, frame.pts = Fraction(1, 50), i
                out.mux(v.encode(frame))
            out.mux(v.encode())

    @staticmethod
    def _psnr(a, b):
        mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
        return 99.0 if mse == 0.0 else 10.0 * float(np.log10((255.0 ** 2) / mse))

    def test_scan_omits_thumbnails_by_default_and_fallback_matches_jpeg_cache(self):
        import av
        import os
        import cv2
        from ice import scan as scan_mod, util
        if 'libx264' not in av.codecs_available:
            self.skipTest('libx264 encoder unavailable')
        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._encode_bframe_16x9(folder / 'input.mp4', count=36)
            try:
                os.chdir(folder)
                (folder/'ice-project.json').write_text('{"recipe":"venue"}',encoding='utf8')
                with patch('builtins.print'):
                    scan_mod.scan('input.mp4')
                self.assertFalse((folder / 'work/thumbnails.npy').exists())
                self.assertTrue((folder / 'work/scan.npz').is_file())
                self.assertEqual(util.probe()['frames'], 36)

                sample_ids = [0, 1, 2, 3, 11, 12, 13, 23, 24, 34, 35]
                refs = {}
                with av.open('input.mp4') as film:
                    for idx, frame in enumerate(film.decode(video=0)):
                        if idx not in sample_ids:
                            continue
                        image = cv2.resize(frame.to_ndarray(format='bgr24'), (1920,1080),
                                           interpolation=cv2.INTER_CUBIC)
                        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY,97,
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
                        self.assertTrue(ok)
                        for scale in (1, 2, 4, 8):
                            for gray in (False, True):
                                flag = util._IMREAD_EXT[scale] + int(not gray)
                                refs[(idx, gray, scale)] = cv2.imdecode(jpeg, flag)

                self.assertFalse((folder / 'work/frames').exists())

                # Out-of-order random access across GOPs and B-frames at all scales and gray modes.
                for idx in reversed(sample_ids):
                    for scale in (1, 2, 4, 8):
                        for gray in (False, True):
                            got = util.get(idx, gray=gray, scale=scale)
                            ref = refs[(idx, gray, scale)]
                            self.assertEqual(got.shape, ref.shape)
                            self.assertEqual(got.dtype, ref.dtype)
                            self.assertTrue(got.flags.writeable)
                            self.assertGreater(self._psnr(got, ref), 38.0)

                # Mutating a returned frame in-place must not corrupt cached reads.
                first = util.get(12)
                saved = first.copy()
                first[:] = 0
                again = util.get(12)
                np.testing.assert_array_equal(again, saved)

                # Multithreaded sequential and sparse read_many must match and never recreate work/frames/.
                seq = list(util.read_many(range(36), threads=4))
                self.assertEqual(len(seq), 36)
                for idx in sample_ids:
                    self.assertGreater(self._psnr(seq[idx], refs[(idx, False, 1)]), 38.0)

                sparse_ids = [35, 2, 24, 0, 13, 12, 11, 34]
                sparse = list(util.read_many(sparse_ids, lambda k: util.get(k, gray=True, scale=2), threads=4))
                for idx, got in zip(sparse_ids, sparse):
                    self.assertEqual(got.shape, (540, 960))
                    self.assertGreater(self._psnr(got, refs[(idx, True, 2)]), 40.0)

                for bad in (-1, 36, 999):
                    with self.assertRaises(RuntimeError):
                        util.get(bad)
                with self.assertRaises(KeyError):
                    util.get(0, scale=3)
                self.assertFalse((folder / 'work/frames').exists())

                # Explicit opt-in flag writes thumbnails.npy when requested for debugging.
                with patch('builtins.print'):
                    scan_mod.scan('input.mp4', save_thumbnails=True)
                self.assertTrue((folder / 'work/thumbnails.npy').is_file())
            finally:
                util.close_video()
                os.chdir(cwd)

    def test_project_decoders_are_isolated_without_pose_files_or_frames(self):
        import av
        from ice.util import project_frames, read_many
        from .catalog import snapshot
        from . import sha
        if 'libx264' not in av.codecs_available:
            self.skipTest('libx264 encoder unavailable')
        original = Path.cwd()
        with TemporaryDirectory() as tmp:
            roots = [Path(tmp)/key for key in ('one', 'two')]
            for i, p in enumerate(roots):
                (p/'work').mkdir(parents=True)
                (p/'logs').mkdir()
                self._encode_bframe_16x9(p/'input.mp4', 14, offset=i*110)
                np.save(p/'work/boxes.npy', np.tile([960, 540, 320, 480], (14, 1)))
            with project_frames(roots[0]) as first, project_frames(roots[1]) as second:
                ref = [read(12, scale=4) for read in (first, second)]
                self.assertEqual(ref[0].shape, (270, 480, 3))
                self.assertGreater(np.mean(abs(ref[0].astype(float)-ref[1])), 20.)
                def read(j):
                    return (first, second)[j](12, scale=4)
                indices = [1, 0, 0, 1, 0, 1]
                for j, frame in zip(indices, read_many(indices, read, threads=3)):
                    np.testing.assert_array_equal(frame, ref[j])
                    frame[:] = 0
                np.testing.assert_array_equal(first(12, scale=4), ref[0])
            self.assertEqual(Path.cwd(), original)
            for p in roots:
                result = snapshot(p, dict(clip_sha256=sha(p/'input.mp4')))
                self.assertTrue((p/result).is_file())
                self.assertFalse((p/'work/frames').exists())

    def test_rtm_and_hmr_clean_partial_checkpoints_after_verified_save(self):
        import os
        from ice.rtm import save_complete as rtm_save
        from ice.hmr import save_complete as hmr_save
        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / 'work'
            work.mkdir()
            try:
                os.chdir(tmp)
                ids = np.array([0, 2, 4], dtype=np.int32)
                pose = np.ones((3, 133, 5), dtype=np.float32)
                (work / 'rtm_flip_partial.npz').write_bytes(b'partial')
                rtm_save('rtm_flip', ids, pose)
                self.assertFalse((work / 'rtm_flip_partial.npz').exists())
                with np.load(work / 'rtm_flip.npz', allow_pickle=False) as d:
                    np.testing.assert_array_equal(d['ids'], ids)
                    self.assertEqual(d['pose'].shape, (3, 133, 5))

                (work / 'hmr_ax-68_partial.npz').write_bytes(b'partial')
                out = dict(conf=np.ones(3, dtype=np.float32), joints=np.zeros((3, 10, 3), dtype=np.float32))
                hmr_save('hmr_ax-68', ids, out)
                self.assertFalse((work / 'hmr_ax-68_partial.npz').exists())
                with np.load(work / 'hmr_ax-68.npz', allow_pickle=False) as d:
                    np.testing.assert_array_equal(d['ids'], ids)
                    self.assertEqual(d['joints'].shape, (3, 10, 3))
            finally:
                os.chdir(cwd)


class BatchSlim(unittest.TestCase):
    @staticmethod
    def _populate_program(lib, event_id, segment_id, prog_slug, *, status='complete',
                          mirror=False, registration=None):
        from . import save
        venue_file = lib / 'venues' / event_id / 'venue.json'
        if not venue_file.is_file():
            venue_doc = dict(venue_id=event_id)
            if registration:
                venue_doc['registration'] = registration
            save(venue_file, venue_doc)
        p = lib / 'events' / event_id / segment_id / prog_slug
        p.mkdir(parents=True, exist_ok=True)
        for rel in ('input.mp4', 'control.json', 'annotations/review.json',
                    'results/pose.npz', 'results/motion.glb', 'replay/data.js', 'logs/verify.txt'):
            target = p / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f'root:{prog_slug}:{rel}'.encode('utf-8'))
        save(p / 'meta.json', dict(event_id=event_id, segment_id=segment_id, slug=prog_slug,
                                   status='mirror' if mirror else status, venue_id=event_id,
                                   source_slice_s=[0.0, 10.0]))
        save(p / 'ice-project.json', dict(schema=1, recipe='film' if mirror else 'venue',
                                          mirror=mirror, venue_id=event_id, source_sha256='sha'))
        save(p / 'program.json', dict(sha256='sha', views=[]))
        work = p / 'work'
        work.mkdir(exist_ok=True)
        if mirror:
            return p
        kept_frozen = (
            'probe.json', 'time.npz', 'cadence.json', 'boxes.npy',
            'cameras.npz', 'camera_test.json', 'sync_audit.json',
            'motion.npz', 'events.json', 'body_scale.json', 'track.npz',
            'ev8.npz', 'ground.json', 'solution.npz', 'hands.npz', 'fingers.npz',
            'no_steel.npz', 'curvature_inputs.npz', 'run_fit.json', 'run_export.json',
        )
        kept_perception_only = (
            'det.npz', 'background.json', 'keys.npy', 'edge.npy', 'rail.npy',
            'fixed_0.npz', 'fixed_0.json', 'moving_120.npz', 'moving_120.json',
            'moving_120_matches.npy', 'side_240.npz', 'anchor_main.npz',
            'lk_main.npz', 'multi_main.npy', 'near_main.npy',
            'rtm.npz', 'rtm_flip.npz', 'rtm_rot.npz', 'rtm_rot2.npz',
            'vit.npz', 'vit_flip.npz', 'vit_ax-70.npz', 'vit_ax140.npz',
            'hmr.npz', 'hmr_flip.npz', 'hmr_rot.npz', 'hmr_ax-68.npz', 'hmr_ax169.npz',
            'hmr_labels.json', 'seg.npz', 'contours.npz', 'measure.npz',
            'blade.npz', 'blade_heads.npz', 'blade_mist.npz', 'blade_mist_heads.npz',
            'blade_choice.json', 'instep_test.json', 'appearance.npz', 'bootviews.npz',
            'phase.npz', 'flight_signal.npz', 'body.npz', 'orbit.npz', 'observations.npz',
        )
        bloat = (
            'frames/synthetic-0.dat', 'frames/synthetic-1.dat', 'thumbnails.npy',
            'sift/0.npz', 'sift/5.npz', 'distance.npy', 'survey.npy', 'scan.npz',
            'partial.npz', 'hmr_partial.npz', 'hmr_ax-68_partial.npz', 'rtm_flip_partial.npz',
            'initial.npz', 'fit6.npz', 'fit6_s1.npz', 'fit9.npz', 'release.npz', 'release_s2.npz',
            'no_steel_s2.npz', 'start7.npz', 'start9.npz', 'ev7.npz',
            'shank_v10.npz', 'cruise_0.npz', 'trial_slide.npz', 'ablation_free.json',
            'grid0.jpg', 'support_1.jpg', 'scratch/tmp.npz', 'old_batch/a.json',
            'pass13/fit.npz', 'ax_1798/hmr.npz', 'previous_sheets/old.jpg',
        )
        for rel in (*kept_frozen, *kept_perception_only, 'atlas_main.npz', *bloat):
            f = work / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes((rel * 4).encode('utf-8'))
        return p

    def test_status_gate_dry_run_and_both_slim_modes(self):
        from . import save, sha
        from .slim import slim
        with TemporaryDirectory() as tmp:
            lib = Path(tmp) / 'library'
            archive = Path(tmp) / 'archive'
            archive.mkdir(parents=True)
            (archive / 'keep.bin').write_bytes(b'archive-untouched')

            p_tripod = self._populate_program(lib, 'chongqing', 'junior_women_sp', 'skater_a', registration=None)
            p_mirror = self._populate_program(lib, 'chongqing', 'junior_women_sp', 'skater_mirror', mirror=True)
            p_ptz = self._populate_program(lib, 'ankara', 'junior_women_fs', 'skater_b', registration='surveyed_ptz')
            p_wip = self._populate_program(lib, 'ankara', 'junior_women_sp', 'skater_wip',
                                           status='reviewing', registration='surveyed_ptz')

            protected = [f for f in lib.rglob('*') if f.is_file() and 'work' not in f.relative_to(lib).parts]
            protected_hashes = {f: sha(f) for f in protected}
            wip_work_count = sum(1 for f in (p_wip / 'work').rglob('*') if f.is_file())
            ptz_work_count = sum(1 for f in (p_ptz / 'work').rglob('*') if f.is_file())

            # 1) Atomic incomplete status protection: refuses entire run without deleting anything.
            with patch('builtins.print'), self.assertRaisesRegex(ValueError, 'incomplete program.*skater_wip'):
                slim(library=lib)
            self.assertEqual(sum(1 for f in (p_ptz / 'work').rglob('*') if f.is_file()), ptz_work_count)
            self.assertEqual(sum(1 for f in (p_wip / 'work').rglob('*') if f.is_file()), wip_work_count)

            # 2) Dry-run on completed event reports exact deletions and deletes zero files.
            with patch('builtins.print'):
                preview = slim(event='chongqing', dry_run=True, library=lib)
            self.assertTrue(preview['dry_run'])
            self.assertEqual(len(preview['programs']), 2)
            self.assertGreater(preview['deleted_files'], 25)
            self.assertGreater(preview['deleted_bytes'], 0)
            self.assertTrue((p_tripod / 'work/frames/synthetic-0.dat').is_file())
            self.assertTrue((p_tripod / 'work/thumbnails.npy').is_file())

            # 3) --keep-perception across completed events (and --force on WIP segment).
            save(p_wip / 'meta.json', dict(load_wip := dict(
                event_id='ankara', segment_id='junior_women_sp', slug='skater_wip',
                status='reviewing', venue_id='ankara', source_slice_s=[0.0, 10.0]
            )))
            with patch('builtins.print'):
                res_chongqing = slim(event='chongqing', mode='keep-perception', library=lib)
                res_ankara_fs = slim(event='ankara', segment='junior_women_fs', mode='keep-perception', library=lib)
            self.assertEqual(res_chongqing['deleted_files'], preview['deleted_files'])
            self.assertFalse((p_tripod / 'work/frames').exists())
            self.assertFalse((p_tripod / 'work/sift').exists())
            self.assertFalse((p_tripod / 'work/wave').exists())
            self.assertFalse((p_tripod / 'work/pass13').exists())
            self.assertFalse((p_tripod / 'work/ax_1798').exists())
            for gone in ('thumbnails.npy', 'distance.npy', 'survey.npy', 'hmr_partial.npz',
                         'rtm_flip_partial.npz', 'initial.npz', 'fit6_s1.npz', 'fit9.npz',
                         'start9.npz', 'ev7.npz', 'shank_v10.npz', 'cruise_0.npz',
                         'trial_slide.npz', 'ablation_free.json', 'grid0.jpg'):
                self.assertFalse((p_tripod / 'work' / gone).exists(), gone)
                self.assertFalse((p_ptz / 'work' / gone).exists(), gone)
            for kept in ('probe.json', 'time.npz', 'boxes.npy', 'det.npz', 'cameras.npz',
                         'fixed_0.npz', 'moving_120.npz', 'anchor_main.npz', 'lk_main.npz',
                         'edge.npy', 'rtm_rot2.npz', 'vit_ax-70.npz', 'hmr_ax169.npz',
                         'seg.npz', 'contours.npz', 'blade_mist.npz', 'appearance.npz',
                         'bootviews.npz', 'body.npz', 'track.npz', 'observations.npz',
                         'ev8.npz', 'solution.npz', 'hands.npz', 'fingers.npz', 'no_steel.npz', 'run_fit.json'):
                self.assertTrue((p_tripod / 'work' / kept).is_file(), kept)
                self.assertTrue((p_ptz / 'work' / kept).is_file(), kept)
            # Tripod venue keeps compact ray atlas lookup; surveyed_ptz venue drops it.
            self.assertTrue((p_tripod / 'work/atlas_main.npz').is_file())
            self.assertFalse((p_ptz / 'work/atlas_main.npz').exists())
            self.assertGreater(res_ankara_fs['deleted_files'], res_chongqing['deleted_files'])

            # 4) --force allows slimming incomplete program; --frozen-only drops perception & registration caches.
            with patch('builtins.print'):
                frozen = slim(event='ankara', segment='junior_women_sp', programs=['skater_wip'],
                              mode='frozen-only', force=True, library=lib)
            self.assertEqual(frozen['mode'], 'frozen-only')
            self.assertNotIn('perception', frozen['whitelist'])
            for min_kept in ('probe.json', 'time.npz', 'cameras.npz', 'solution.npz',
                             'hands.npz', 'fingers.npz', 'ev8.npz', 'no_steel.npz', 'run_fit.json'):
                self.assertTrue((p_wip / 'work' / min_kept).is_file(), min_kept)
            for dropped in ('hmr.npz', 'rtm.npz', 'vit.npz', 'seg.npz', 'contours.npz',
                            'blade.npz', 'appearance.npz', 'bootviews.npz', 'det.npz',
                            'body.npz', 'orbit.npz', 'observations.npz', 'fixed_0.npz', 'lk_main.npz', 'edge.npy'):
                self.assertFalse((p_wip / 'work' / dropped).exists(), dropped)

            # 5) Root deliverables, mirror, venues, and archive remain 100% untouched.
            self.assertEqual(list((p_mirror / 'work').iterdir()), [])
            for f, digest in protected_hashes.items():
                self.assertEqual(sha(f), digest, f'Touched protected file {f}')
            self.assertEqual((archive / 'keep.bin').read_bytes(), b'archive-untouched')


if __name__=='__main__':
    unittest.main()
