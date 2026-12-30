"""Independent CPU regression tests for clearance, contacts and data-only delivery."""
import copy
import unittest

import numpy as np

from ice.batch.integrity import check_footwear, packet_evidence, replay_footwear
from ice.footwear import ANKLE, CUFF_RADIUS, EDGE, ORIGIN, inside_shell, shell_planes, steel_strip, viewer_shell
from ice.skeleton import BOOT_SECTIONS
from tests.scene import mesh_heights, sweep_mesh


class Shell(unittest.TestCase):
    def test_five_edge_contacts_and_closed_bevel(self):
        vertices, triangles = steel_strip()
        np.testing.assert_allclose(vertices[::5], EDGE, atol=1.e-10)
        self.assertEqual(vertices[::5, 0].tolist(), [0.]*5)
        # Watertight oriented triangulation including both end caps.
        directed = [(i, j) for face in triangles for i, j in zip(face, np.roll(face, -1))]
        self.assertEqual(len(set(directed)), len(directed))
        self.assertEqual(set(directed), {(b, a) for a, b in directed})
        a, b, c = vertices[triangles].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        self.assertGreater(np.linalg.norm(normal, axis=1).min(), 1.e-9)
        self.assertGreater((a*normal).sum(), 0.)

    def test_all_orientations_have_measured_support(self):
        rng = np.random.default_rng(47)
        v = rng.uniform(-.3, .3, (340, 3))
        points = np.vstack((inside_shell(v), steel_strip()[0]))
        self.assertLessEqual(((points-ORIGIN)@shell_planes().T).max(), 1.+1.e-10)
        # Compare with the continuous ellipses, not the triangulation.
        z = rng.normal(size=(480, 3))
        z /= np.linalg.norm(z, axis=1)[:, None]
        r, f, u = z.T
        sections = [h*u+y*f-np.hypot(w*r, d*f) for h,w,d,y in BOOT_SECTIONS]
        bottom = np.minimum.reduce([*sections, (z@EDGE.T).min(1), z@ANKLE-CUFF_RADIUS])
        self.assertGreaterEqual(((z@points.T).min(1)-bottom).min(), -1.e-9)

    def test_glb_reads_scaled_vertices_after_rotation(self):
        q = np.array([[0.,0.,0.,1.],[0.,0.,2**-.5,2**-.5]])
        xyz = np.array([[-.1,.2,.03],[.05,.06,-.2]])
        pos = np.array([[1.,.01,2.],[.1,.08,.05]])
        low = mesh_heights(xyz,q,np.array([[1.,2.,3.],[2.,1.,1.]]),pos)
        np.testing.assert_allclose(low,[.13,-.12])

    def test_between_frame_rotation_cannot_dip_below_contacts(self):
        # Contact at both endpoints. The tip drops ~6 mm with linear translation.
        from ice.scene import support_arc
        a = np.deg2rad(20.)
        v = np.array([[0.,-.10,0.]])
        q = np.array([[0.,0.,-np.sin(a/2),np.cos(a/2)],
                      [0.,0., np.sin(a/2),np.cos(a/2)]])
        pos = np.tile([0.,.10*np.cos(a),0.],(2,1))
        seconds = np.array([118.,118.04],dtype='f').astype(float)
        scale = np.ones((2,3))
        np.testing.assert_allclose(mesh_heights(v,q,scale,pos),0.,atol=1.e-12)
        with self.assertRaisesRegex(AssertionError,'subframe'):
            sweep_mesh(v,q,scale,pos,seconds)
        arc, = support_arc(v,q,pos)
        self.assertAlmostEqual(arc,.5*.1*(2*a)**2)
        keys = np.zeros((2,3,3),'f')
        keys[:,1] = pos
        keys[0,2,1] = arc/(seconds[1]-seconds[0])
        keys[1,0,1] = -keys[0,2,1]
        proof = sweep_mesh(v,q,scale,pos,seconds,keys)
        self.assertTrue(proof['passed'])
        self.assertGreaterEqual(proof['minimum_probe_m'],-1.e-5)
        keys[:,[0,2]] *= .5
        with self.assertRaisesRegex(AssertionError,'subframe'):
            sweep_mesh(v,q,scale,pos,seconds,keys)

    def test_glb_support_respects_yaw_air_and_uneven_time_keys(self):
        from ice.scene import support_arc
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(81)
        v = rng.uniform(-.12,.12,(80,3))
        sec = np.array([0.,.02,.06,.14,.26])
        yaw = Rotation.from_euler('y',np.array([0.,72.,95.,140.,-148.])[:,None],degrees=True)
        pos = np.tile([0.,-v[:,1].min(),0.],(len(sec),1))
        np.testing.assert_allclose(support_arc(v,yaw.as_quat(),pos),0.,atol=1.e-12)
        q = Rotation.random(5,random_state=rng).as_quat()
        q[3:] *= -1.
        pos[:,1] = 1.
        self.assertFalse(support_arc(v,q,pos).any())
        pos[:,1] = -mesh_heights(v,q,np.ones_like(pos),np.zeros_like(pos))
        arc = support_arc(v,q,pos)
        keys = np.zeros((len(sec),3,3),'f')
        keys[:,1] = pos
        keys[:-1,2,1] = (np.diff(pos[:,1])+arc)/np.diff(sec)
        keys[1:,0,1] = (np.diff(pos[:,1])-arc)/np.diff(sec)
        checked = sweep_mesh(v,q,np.ones_like(pos),pos,sec,keys)
        self.assertEqual(checked['intervals'],4)
        self.assertGreater(checked['additional_probes'],0)

    def test_replay_detects_damage_to_axis_contacts_cuff_and_hull(self):
        # A compressed boot can have apparently acceptable centre points
        # but invalid support. Check the actual replay values and topology.
        n = 6
        take = np.array([0,1,1,2,3,4])
        payload = dict(bootShell=viewer_shell(),scale=1.,report=dict(body_scale=1.),
                       display_window=dict(u=[1,3]),blocks={k:['float32',1] for k in ('steel','fwd','up')})
        body = np.zeros((n,17,3))
        body[:,15:17] = ANKLE
        body[:,13:15] = ANKLE+[0.,0.,.4]
        arrays = dict(xyz=body,steel=np.tile(EDGE,(n,2,1,1)),
                      fwd=np.tile([0.,1.,0.],(n,2,1)),up=np.tile([0.,0.,1.],(n,2,1)))
        self.assertEqual(replay_footwear(payload,take,arrays.get)['views'],4)
        for bad in ('hull','quantized','edge','submerged','shin','axis'):
            p, x = copy.deepcopy(payload), copy.deepcopy(arrays)
            if bad=='hull':
                p['bootShell']['vertices'][0,2] -= .01
            if bad=='quantized':
                p['blocks']['steel'] = ['int16',1000]
            if bad=='edge':
                x['steel'][1,1,4,1] -= .003
            if bad=='submerged':
                x['steel'][3,0,:,2] -= .002
            if bad=='shin':
                x['xyz'][4,14] = ANKLE
            if bad=='axis':
                x['fwd'][2,1] *= -1
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay_footwear(p,take,x.get)

    def test_data_gate_checks_both_cuffs_and_the_log(self):
        glb = {s+'_'+key:dict(vertices=100,minimum_m=0.,sweep=dict(passed=True,intervals=2,minimum_probe_m=0.))
               for s in 'LR' for key in ('shoe','cuff')}
        report = dict(checks=dict(scene=dict(footwear=glb)),
                      replay=dict(footwear=dict(passed=True,minimum_m=0.,views=3)))
        checked = dict(samples=3,footwear=copy.deepcopy(glb))
        check_footwear(report,checked)
        for changes in [dict(intervals=1),dict(passed=False),dict(minimum_probe_m=-.001)]:
            damaged = copy.deepcopy(report)
            parts = damaged['checks']['scene']['footwear']
            parts['R_shoe']['sweep'].update(changes)
            with self.assertRaises(ValueError):
                check_footwear(damaged,dict(samples=3,footwear=parts))
        glb['L_cuff']['minimum_m'] = .003
        with self.assertRaises(ValueError):
            check_footwear(report,checked)
        glb['L_cuff']['minimum_m'] = -.0004
        with self.assertRaises(ValueError):
            check_footwear(report,dict(samples=3,footwear=glb))
        del glb['L_cuff']
        with self.assertRaises(ValueError):
            check_footwear(report,dict(samples=3,footwear=glb))

    def test_packet_audit_uses_clip_clock_not_motion_rate(self):
        meta = dict(source_audio={'name':'stream'},source_frame_interval=[30,180],
                    source_slice_s=[1.,6.],source_fps=30.,clip_sha256='clip')
        stream = dict(identical_payload=True,packets=150,first_source_pts=1000,
                      source_time_base='1/1000',clip_time_base='1/16000',
                      max_abs_pts_error_s=0.,source_end_s=6.)
        audit = dict(sha256='clip',interval='[start,end)',source_slice_s=[1.,6.],
                     video=stream,audio=dict(stream,packets=220))
        packet_evidence(meta,audit,150)
        for alt in (dict(meta,source_fps=25.),dict(meta,source_frame_interval=[31,181]),
                    dict(meta,clip_sha256='changed')):
            with self.assertRaises(ValueError):
                packet_evidence(alt,audit,150)
        audit['audio']['max_abs_pts_error_s'] = .0002
        with self.assertRaises(ValueError):
            packet_evidence(meta,audit,150)
