"""CPU contracts for the v2 solve, display clock and metric boundary."""
from types import SimpleNamespace as Record
import unittest
import numpy as np
import torch

from ice import axial
from ice.clocking import Clock
from ice.continuation import (continue_motion, display_window, hermite, outside,
                              slide, _brake_approach, _path, _settle)
from ice.kinematics import centroid_motion
from ice.skeleton import UP, center, foot_shape, mass, norm, turn
from ice.validation import axial_check


def grid(n, hz=50):
    return Clock(Record(shot=np.zeros(n, int)), Record(rate=hz), [{}])


def standing(n):
    """Facing +X, left at +Y. Both knees completely extended."""
    x = np.zeros((n, 25, 3))
    x[:, 0] = [.104, 0., 1.455]
    for j, side in enumerate((1, -1)):
        x[:, 1+j] = [.081, .028*side, 1.477]
        x[:, 3+j] = [0., .067*side, 1.455]
        x[:, 5+j] = [0., .16*side, 1.30]
        x[:, 7+j] = [.02, .22*side, 1.035]
        x[:, 9+j] = [.06, .26*side, .80]
        x[:, 23+j] = [.09, .28*side, .74]
        for k, height in ((11, .88), (13, .50), (15, .12)):
            x[:, k+j] = [0., .09*side, height]
    f = np.zeros_like(x[:, 15:17])
    f[..., 0] = 1.
    return x, f, np.broadcast_to(UP, f.shape).copy()


class AirborneClearance(unittest.TestCase):
    def test_closed_spans_split_at_exposure_gap_cut_contact_and_flight_id(self):
        from ice.reconcile import airborne_spans
        n = 28
        flight = np.zeros(n, int)
        flight[2:19] = 1
        flight[19:24] = 2
        load = np.zeros((n, 2))
        load[7, 0] = .8
        seen = np.ones(n, bool)
        seen[10] = False
        shot = np.arange(n) >= 15
        # Duplicate segment pairs in one exposure must open only one solve.
        rows = [(k, 10, 11) for k in (2, 5, 5, 8, 12, 16, 19, 20)]
        self.assertEqual(airborne_spans(flight, load, seen, shot, rows),
                         [(2,6),(8,9),(11,14),(15,18),(19,23)])
        not_crossings = [(k, 12, 15) for k in (-1,1,6,7,9,10,14,18,23,27)]
        not_crossings += [(3, 0, 10), (12, 4, 5)]
        self.assertFalse(airborne_spans(flight, load, seen, shot, not_crossings))

    def test_failed_flight_reverts_both_pose_and_translation(self):
        from unittest.mock import patch
        from ice.reconcile import airborne_refit
        n = 21
        c = Record(valid=np.ones(n, bool), dissolve=np.zeros(n, bool), shot=np.zeros(n, int))
        x, f, up = standing(n)
        weight = torch.ones((n, 17))
        p = Record(clock=grid(n), rate=50, C=c, M=Record(flight=(np.abs(np.arange(n)-10)<4).astype(int)),
                   s=1., tensor=torch.as_tensor, np=lambda z:z.numpy(),
                   raw=torch.ones(n, 2), tr=torch.ones(n, 3), view=Record(E={'weight':weight}))
        p.forward = lambda *args: {'fit':p.raw.sum()+p.tr.sum()}
        seed = (torch.zeros_like(p.raw), torch.zeros_like(p.tr))
        error = np.zeros((n, 4))
        def solve(problem, pairs, *args, **options):
            self.assertTrue(options['track_legs'] and options['strict_twist'])
            self.assertEqual({k for k,*_ in pairs}, set(range(1,19)))
            self.assertTrue(torch.all(problem.raw[7:14]==0.))
            self.assertTrue(torch.all(problem.tr[7:14]==0.))
            self.assertTrue(torch.all(problem.raw[:7]==1.))
        for remaining in ([(11,10,11)], [(19,10,11)], []):
            with (patch('ice.reconcile.planes', side_effect=[[(10,10,11)],remaining]),
                  patch('ice.reconcile.leg_errors', return_value=error),
                  patch('ice.reconcile.adjust', side_effect=solve),
                  patch('ice.validation.axial_check', return_value={'passed':True}),
                  patch('builtins.print')):
                airborne_refit(p, lambda:(x,f,up), np.zeros((n,2)), c.valid,
                               None, None, seed, set(), error)
            value = 1. if remaining else 0.
            self.assertTrue(torch.all(p.raw[7:14]==value))
            self.assertTrue(torch.all(p.tr[7:14]==value))


class FlatLunge(unittest.TestCase):
    def lunge(self, rate=50):
        n = 2*rate
        x, f, _ = standing(n)
        # Left shin vertical with thigh just above horizontal. The back
        # leg extends below the hip and remains on its original edge.
        x[:, 13, :] = [.38, .09, .49]
        x[:, 15, :] = [.38, .09, .12]
        x[:, 11:13, 2] = .59
        x[:, 14] = [-.20, -.09, .36]
        x[:, 16] = [-.40, -.09, .12]
        x[:, :, 0] += 3.*np.arange(n)[:, None]/rate
        rail = x[:, 15:17, None, :]+np.array([[.12, 0., -.12], [-.12, 0., -.12]])
        root = .8*x[:, 15]+.2*x[:, 16]+[0., 0., .59]
        q = np.ones((n, 2))
        h = np.zeros_like(q)
        self.target = np.arange(rate, rate+round(.24*rate))
        q[self.target, 0] = 0.
        h[self.target, 0] = .035
        return dict(x=x, f=f, rails=rail, root=root, contact=q, height=h, free=h.copy(),
                    eligible=np.ones(n, bool), shot=np.zeros(n, int), missing=np.zeros(n, bool),
                    rate=rate, scale=1.)

    def candidates(self, data):
        from ice.depth import lunge_gaps
        return list(lunge_gaps(**data))

    def test_support_side_and_observed_intervals(self):
        for rate in (25, 50):
            data = self.lunge(rate)
            (j, samples, closed), = self.candidates(data)
            self.assertTrue(closed)
            self.assertEqual(j, 0)
            np.testing.assert_array_equal(samples, self.target)
            data['root'][:, 0] -= .61
            self.assertEqual(self.candidates(data), [])

    def test_never_infer_lifted_stride_or_missing_observation(self):
        data = self.lunge()
        data['contact'][30:50, 0] = 0.
        data['free'][30:50, 0] = .13
        data['missing'][55] = True
        data['eligible'][55] = False
        (_, samples, closed), = self.candidates(data)
        self.assertFalse(closed)
        np.testing.assert_array_equal(samples, self.target[self.target != 55])
        data['missing'][56] = True
        self.assertEqual(self.candidates(data), [])

    def test_no_cut_annotation_skid_pick_or_stationary_stance(self):
        for event in ('cut', 'annotation', 'skid', 'pick', 'still', 'unbent'):
            with self.subTest(event):
                data = self.lunge()
                if event == 'cut':
                    data['shot'][54:] = 1
                elif event == 'annotation':
                    data['eligible'][52] = False
                elif event == 'skid':
                    data['f'][:, 0] = [0., 1., 0.]
                elif event == 'pick':
                    data['f'][56, 0] = [.8, 0., -.6]
                elif event == 'still':
                    data['rails'][:] = data['rails'][0]
                    data['root'][:] = data['root'][0]
                else:
                    data['x'][:, 13] = .5*(data['x'][:, 11]+data['x'][:, 15])
                self.assertEqual(self.candidates(data), [])

    def test_redecode_is_local_and_preserves_explicit_free_foot(self):
        from ice.contact import classify
        from ice.reconcile import lunge_support
        n = 60
        k = grid(n, 25)
        c = Record(ids=np.arange(n), valid=np.ones(n, bool))
        m = Record(flight=np.zeros(n), spin=np.zeros(n), support=np.full(n, -1),
                   omega=np.zeros(n), info={})
        score = np.full((n, 2), 1.5)
        span = np.arange(24, 33)
        score[span, 0] = -.75
        knee = np.zeros_like(score)
        initial, _ = classify(score, knee, c, k, m)
        p = Record(C=c, M=m, clock=k, rate=k.rate, q=initial, np=np.asarray,
                   details=dict(touch_score=score), manual=np.zeros_like(score), form=Record(knee=knee))
        q, proposed, confidence, where = lunge_support(p, 0, span, True)
        np.testing.assert_equal(where, span)
        self.assertTrue((q > .5).all())
        np.testing.assert_equal(proposed[:, 1], score[:, 1])
        np.testing.assert_equal(score[span, 0], -.75)
        np.testing.assert_equal(initial[span, 0], 0.)
        q2, c2 = classify(proposed, knee, c, k, m)
        np.testing.assert_equal(q, q2)
        np.testing.assert_equal(confidence, c2)
        m.info['visible_free'] = [(24, 32, 'L')]
        self.assertIsNone(lunge_support(p, 0, span, True))
        m.info.clear()
        p.q[19, 1] = 0.
        self.assertIsNone(lunge_support(p, 0, span, True))

    def test_final_provenance_requires_measured_contact_and_clearance(self):
        from ice.validation import exported_axial
        n = 50
        x, f, _ = standing(n)
        q = np.ones((n, 2), bool)
        restored = np.zeros_like(q)
        restored[17, 0] = True
        d = dict(body=x, forward=f, contact=q, capture_ok=np.ones(n, bool),
                 camera_count=np.ones(n, int), primary_source=np.arange(n), rps=np.zeros(n),
                 phase=np.ones(n), pitch=np.zeros_like(q, float), roll=np.zeros_like(q, float),
                 blade_velocity=3.*f, lunge_contact=restored, clearance=np.zeros_like(q, float))
        result = exported_axial(d, 25., 1.)
        self.assertEqual(result['lunge_contact']['samples'], 1)
        for field in ('camera_count', 'contact', 'clearance'):
            invalid = {**d, field: d[field].copy()}
            invalid[field][17] = .021 if field == 'clearance' else 0
            with self.assertRaisesRegex(ValueError, 'Refitted contact'):
                exported_axial(invalid, 25., 1.)

    def test_playback_includes_first_contact_with_boards(self):
        from ice.batch.integrity import boundary_samples
        n = 50
        w = dict(clip_frames=[0, 49], first_motion_u=5, finish_u=40, continuations=[],
                 board_hold=dict(start_u=36))
        self.assertIn(36, boundary_samples(w, np.arange(n)))


class CloseupScale(unittest.TestCase):
    def test_gross_crop_error_needs_independent_evidence_within_shot(self):
        from ice.body import closeup_scale
        from ice.cameras import local_basis
        n = 30
        xyz, _, _ = standing(n)
        c = Record(ids=np.arange(n), valid=np.arange(n)<5,
                   local_angles=np.tile([.3, .13, -.04], (n, 1)),
                   shot=np.arange(n)//5)
        pixels = xyz@local_basis(c)[:, :2].transpose(0, 2, 1)*1800+[960, 540]
        q = dict(pts=pixels.copy(), score=np.ones((n, 25)))
        q['score'][7] = 0.   # within-shot dropout between trusted samples
        q['score'][10:15] = 0.  # next shot has no independent evidence
        q['pts'][15:20] *= .5   # disagreement between measurements
        q['pts'][20:25, 0] += 800  # a single facial outlier
        initial = np.full(n, 600.)
        initial[25:] = 1610.
        result = closeup_scale(c, q, xyz, pixels, initial, 50)
        expected = initial.copy()
        expected[5:10] = expected[20:25] = 1800.
        np.testing.assert_allclose(result, expected, atol=1.e-7)
        np.testing.assert_equal(initial[:25], 600.)
        c.valid[:] = True
        np.testing.assert_equal(closeup_scale(c, q, xyz, pixels, initial, 50), initial)


class AxialFrame(unittest.TestCase):
    def test_pelvis_collapse_differs_from_a_vertical_spiral(self):
        from ice.validation import pelvis_check
        x, _, _ = standing(4)
        valid = np.ones(len(x), bool)
        frames = np.arange(len(x))+100
        # Rotate the whole body so the hips are vertical. The anatomical
        # reference frame is intact and must pass in this orientation.
        x = x[..., [0, 2, 1]].copy()
        x[:, :, 1] *= -1
        self.assertTrue(pelvis_check(x, valid, frames)['passed'])
        x[1, 11] = [0., -.97, 0.]
        x[1, 12] = [0., -.79, 0.]
        result = pelvis_check(x, valid, frames)
        self.assertEqual((result['collapsed'], result['u'], result['source_frame']), (1, 1, 101))
        self.assertFalse(result['passed'])
        valid[1] = False
        self.assertTrue(pelvis_check(x, valid, frames)['passed'])
        x[2, 11] = x[2, 12]
        with self.assertRaises(ValueError):
            pelvis_check(x, valid, frames)

    def test_independent_axis_angle_composition_and_reversal_detection(self):
        from scipy.spatial.transform import Rotation
        from ice.batch.comparison import transport_check
        from unittest.mock import patch
        n = 240
        x, f, _ = standing(n)
        bend = np.deg2rad(np.tile([0., 6., 30., 120.], n//4))[:, None]
        x[:, 13:15, 0] = .38*np.sin(bend)
        x[:, 13:15, 2] = .88-.38*np.cos(bend)
        x[:, 15:17] = x[:, 13:15]-.38*UP
        f = turn(f, np.linspace(-.6, 1.7, n)[:, None]*np.array([1., -1.]))
        r = Rotation.random(n, random_state=16).as_matrix()
        x, f = x @ r, f @ r
        z = transport_check(x, f)
        self.assertEqual((z['transport'], z['straight'], z['deep'], z['other_twist']),
                         (2*n, n, n//2, n//2))
        self.assertGreater(z['min_projected_forward'], .999)
        # A left/right sign error in the solver must fail the independent reference.
        with patch('ice.batch.comparison.outward', return_value=-axial.outward(x, f)):
            with self.assertRaises(ValueError):
                transport_check(x, f)
        f[0, 0] = (x[0, 13]-x[0, 15])/.38
        with self.assertRaises(ValueError):
            transport_check(x, f)

    def test_straight_leg_signed_turnout_is_world_invariant(self):
        a = np.array([-68., -48., 0., 108., 125., 160.])
        x, f, up = standing(len(a))
        f = turn(f, a[:, None]*axial.DEG*np.array([1., -1.]))
        yaw = np.linspace(-2., 3., len(a))
        x = turn(x, yaw)+np.array([2., 1., 0.])
        f = turn(f, yaw)
        np.testing.assert_allclose(axial.outward(x, f)/axial.DEG,
                                   np.repeat(a[:, None], 2, axis=1), atol=1.e-7)
        self.assertLess(axial.LOWER/axial.DEG, -45.)
        self.assertGreater(axial.UPPER/axial.DEG, 105.)
        self.assertEqual(axial_check(x, f, np.ones(len(a), bool), 25)['back_samples'], 2)

    def test_transport_and_gradients_at_zero_and_inversion(self):
        x, f, _ = standing(5)
        # Inverted femur, upside down calf, vertical hip line, reversed bend.
        x[1, 13:17, 2] = 2*x[1, 11, 2]-x[1, 13:17, 2]
        x[2, 15:17, 2] = .88
        x[3, 11:13] = [[0., 0., .97], [0., 0., .79]]
        x[4, 13:15, 0] = -.15
        calf, carried, ref = axial.leg_frame(x)
        for v in (carried, ref):
            np.testing.assert_allclose(norm(v), 1., atol=1.e-7)
            np.testing.assert_allclose((calf*v).sum(-1), 0., atol=1.e-7)
        a = torch.tensor(x, requires_grad=True)
        b = torch.tensor(f, requires_grad=True)
        s, c = axial.components(a, b, torch.linalg.cross)
        angle = torch.atan2(s, c+1.e-8)
        angle.sum().backward()
        for data in (angle, a.grad, b.grad):
            self.assertTrue(torch.isfinite(data).all())

    def test_flexion_plane_is_smooth_and_resolves_a_bent_knee(self):
        flex = np.array([0., 9.999, 10., 10.001, 47.999, 48., 48.001, 90.])
        x, _, _ = standing(len(flex))
        a = flex[:, None]*axial.DEG
        x[:, 11:13, 2] = .5+.38*np.cos(a)
        x[:, 11:13, :2] -= (.38*np.sin(a))[..., None]*np.array([.8, .6])
        calf, carried, ref = axial.leg_frame(x)
        np.testing.assert_allclose(ref[0], carried[0])
        np.testing.assert_allclose(ref[-1, 0], [.8, .6, 0.], atol=1.e-7)
        for i in (2, 5):
            np.testing.assert_allclose(ref[i-1]-2*ref[i]+ref[i+1], 0., atol=2.e-8)

    def test_deep_flexion_resolves_opposing_transport_without_zero_chord(self):
        # A leg in a deep fold has an observable knee plane even when the
        # pelvis would transport the toe in the opposite direction.
        angle = np.linspace(0., 150., 1501)
        x, f, _ = standing(len(angle))
        a = angle[:, None]*axial.DEG
        x[:, 13:15, 0] = x[:, 11:13, 0]-.38*np.sin(a)
        x[:, 13:15, 2] = x[:, 11:13, 2]-.38*np.cos(a)
        x[:, 15:17] = x[:, 13:15]-.38*UP
        calf, carry, ref = axial.leg_frame(x)
        np.testing.assert_allclose(norm(ref), 1., atol=1.e-8)
        np.testing.assert_allclose((calf*ref).sum(-1), 0., atol=1.e-8)
        np.testing.assert_allclose(ref[angle < 25], carry[angle < 25], atol=1.e-8)
        np.testing.assert_allclose(ref[angle > 65], -f[angle > 65], atol=1.e-8)
        self.assertLess(norm(np.diff(ref, axis=0)).max(), .05)
        body = torch.tensor(x, requires_grad=True)
        _, _, axis = axial.leg_frame(body, torch.linalg.cross)
        axis.sum().backward()
        np.testing.assert_allclose(axis.detach().numpy(), ref, atol=2.e-8)
        self.assertTrue(torch.isfinite(body.grad).all())

    def test_all_subwindows_checked_and_no_crossing_missing_observations(self):
        from tests.dataset import short_turns
        for rate in (25, 50):
            n = 2*rate
            x, f, _ = standing(n)
            good = np.ones(n, bool)
            half = int(.14*rate)
            f[rate:rate+half, 0] = turn(f[rate:rate+half, 0], 115*axial.DEG)
            fail = axial_check(x, f, good, rate)
            portable = short_turns(x, f, good, rate)
            for field, value in portable.items():
                self.assertAlmostEqual(fail[field], value)
            self.assertFalse(fail['passed'])
            self.assertEqual(fail['back_samples'], 0)
            self.assertGreater(fail['anomalous_windows'], 0)
            self.assertEqual(fail['episodes'][0]['side'], 'L')
            good[rate-1] = good[rate+half] = False
            self.assertTrue(axial_check(x, f, good, rate)['passed'])
            self.assertEqual(short_turns(x, f, good, rate)['anomalous_windows'], 0)
            x[rate:rate+half, 15, 0] += .40
            self.assertTrue(axial_check(x, f, np.ones(n, bool), rate)['passed'])

    def test_longer_window_does_not_hide_two_disjoint_peak_reversals(self):
        x, f, _ = standing(4)
        f[:, 0] = turn(f[:, 0], np.deg2rad([0., 124., 117., -20.]))
        x[[1, 3], 15, 0] = [-.25, .25]
        result = axial_check(x, f, np.ones(4, bool), 25)
        # 0–2 also fails but the peaks 0–1 and 2–3 are separate reversals.
        self.assertEqual(result['anomalous_windows'], 3)
        self.assertEqual(result['anomalous_turns'], 2)
        self.assertEqual([s['source_frames'] for s in result['episodes']], [[0, 1], [2, 3]])
        self.assertAlmostEqual(result['episodes'][1]['angle_deg'], 137.)

    def test_high_pitch_projection_is_audited_and_loaded_blade_still_checked(self):
        from tests.dataset import short_turns
        x, f, _ = standing(2)
        observed = np.ones(2, bool)
        f[:, 0, 0] = np.cos(np.deg2rad(74.))
        f[:, 0, 2] = np.sin(np.deg2rad(74.))
        f[:, 0] = turn(f[:, 0], np.deg2rad([-25., 98.]))
        load = np.zeros((2, 2), bool)
        result = axial_check(x, f, observed, 50, contact=load)
        self.assertTrue(result['passed'])
        self.assertEqual(result['projected_only']['windows'], 1)
        self.assertAlmostEqual(result['projected_only']['minimum_peak_pitch_deg'], 74.)
        self.assertLess(result['projected_only']['maximum_spatial_deg'], 32.)
        peak = result['projected_only']['least_steep']
        self.assertEqual(peak['source_frames'], [0, 1])
        self.assertEqual(peak['side'], 'L')
        self.assertEqual(peak['loaded'], [False, False])
        self.assertAlmostEqual(peak['horizontal_deg'], 123.)
        self.assertEqual(peak, result['projected_only']['largest_spatial'])
        self.assertAlmostEqual(result['limiting_window']['spatial_deg'], result['maximum_turn_deg'])
        load[:, 0] = True
        self.assertFalse(axial_check(x, f, observed, 50, contact=load)['passed'])
        self.assertEqual(short_turns(x, f, observed, 50, load)['anomalous_windows'], 1)

    def test_tangent_is_unsigned_and_spin_flight_and_pivot_are_excluded(self):
        x, f, u = standing(180)
        x[..., 0] -= np.arange(len(x))[:, None]*.06
        c = grid(len(x))
        valid = np.ones(len(x), bool)
        valid[100] = False
        motion = Record(spin=np.zeros(len(x)), flight=np.zeros(len(x)))
        motion.spin[30] = motion.flight[70] = 1
        f[125:151, 0] = [.4, 0., -.91651514]
        load = np.ones(f.shape[:2])
        load[45, 1] = 0.
        t, w = axial.glide_evidence(x, f, u, load, valid, motion, c, 1.)
        np.testing.assert_allclose(t[20], [[-1., 0.]]*2)
        np.testing.assert_allclose(w[20], 1.)
        np.testing.assert_allclose(w[[30, 70, 100]], 0.)
        np.testing.assert_allclose(w[45], [1., 0.])
        np.testing.assert_allclose(w[135], [0., 1.])

    def test_spread_glide_needs_both_flanks_and_a_steady_partner(self):
        from ice.depth import spread_breaks
        from ice.validation import exported_axial
        for rate in (25, 50):
            n = 3*rate
            x, f, _ = standing(n)
            x[:, :, 0] += 5.*np.arange(n)[:, None]/rate
            x[:, 15:17, 1] = [.41, -.41]
            f[:, 1, 0] = -1.
            q = np.ones((n, 2), bool)
            valid = np.ones(n, bool)
            def detect():
                return list(spread_breaks(x, f, q, valid, rate, 1.))
            self.assertFalse(detect())
            f[rate:2*rate, 0, 0] = -1.
            hole = rate+rate//2
            valid[hole] = False
            x[hole, 15] = [100., 100., 1.]
            (side, rows, aim), = detect()
            self.assertEqual(side, 0)
            self.assertNotIn(hole, rows)
            self.assertAlmostEqual(aim[:, 0].min(), 1.)
            d = dict(body=x, forward=f, contact=q, capture_ok=valid, camera_count=valid.astype(int),
                     primary_source=np.arange(n), rps=np.zeros(n), phase=np.ones(n),
                     pitch=np.zeros_like(q, float), roll=np.zeros_like(q, float), blade_velocity=5.*f)
            result = exported_axial(d, rate, 1.)
            self.assertEqual(result['spread_breaks'][0]['side'], 'L')
            self.assertFalse(result['passed'])
            valid[hole+1] = False
            self.assertFalse(detect())
            valid[hole+1] = True
            q[:, 1] = False
            self.assertFalse(detect())
            q[:] = True
            f[2*rate:, 0, 0] = -1.
            self.assertFalse(detect())
            f[2*rate:, 0, 0] = 1.
            x[:, 15:17, 1] = [.12, -.12]
            self.assertFalse(detect())

    def test_sustained_spread_with_intermittent_missing_exposures(self):
        from ice.depth import spread_breaks
        for hz in (25, 50):
            n = 4*hz
            x, f, _ = standing(n)
            x[:, :, 0] += 4.*np.arange(n)[:, None]/hz
            x[:, 15:17, 1] = [.43, -.37]
            f[:, 0, 0] = -1.
            f[hz:3*hz, 1, 0] = -1.
            valid = np.ones(n, bool)
            valid[::hz//2] = False
            q = np.ones((n, 2), bool)
            q[hz:hz+hz//2, 1] = False
            (leg, samples, v), = spread_breaks(x, f, q, valid, hz, 1.)
            self.assertEqual(leg, 1)
            self.assertTrue(valid[samples].all())
            self.assertGreaterEqual(np.ptp(samples), 2*hz)
            self.assertGreater(v[:, 0].min(), .99)
            # Separate genuine lifts are not a continuous opposed glide.
            x[hz:3*hz, 16, 2] += .24
            self.assertFalse(list(spread_breaks(x, f, q, valid, hz, 1.)))

    def test_motion_measures_backward_glide_and_excludes_nonmetric_neighbours(self):
        from ice.validation import motion_diagnostics
        for rate in (25, 50):
            n = 2*rate
            x, f, _ = standing(n)
            ok = np.ones(n, bool)
            cameras = np.ones(n, int)
            cameras[rate] = 0
            speed = -2.*turn(f, np.full(n, 24.*axial.DEG))
            x[rate, 3:5, 1] += 10.
            d = dict(capture_ok=ok, camera_count=cameras, body=x, forward=f,
                     rps=np.zeros(n), phase=np.ones(n), blade_velocity=speed,
                     contact=np.ones((n, 2), bool), pitch=np.zeros((n, 2)), roll=np.zeros((n, 2)))
            result = motion_diagnostics(d, rate)
            self.assertAlmostEqual(result['neck_lateral_p98_mm'], 0.)
            self.assertAlmostEqual(result['glide_p90_deg'], 24., places=5)
            self.assertEqual(result['glide_samples'], 2*(n-4*round(.04*rate)-1))
            x[:, 3:5, 1] += .02*np.sin(np.arange(n)[:, None]*np.pi/4)
            d['phase'][:] = 4
            result = motion_diagnostics(d, rate)
            self.assertGreater(result['neck_lateral_p98_mm'], 1.)
            self.assertIsNone(result['glide_p90_deg'])

    def test_sequence_resolves_ambiguous_reverse_and_allows_backward_glide(self):
        n = 100
        x, f, u = standing(n)
        x[..., 0] -= .05*np.arange(n)[:, None]
        f[27:71, 0] *= -1.
        k = grid(n)
        cam = Record(cam=np.zeros((n, 4)), valid=np.ones(n, bool), dissolve=np.zeros(n, bool))
        m = Record(spin=np.zeros(n), flight=np.zeros(n))
        evidence = dict(blade=np.zeros((n, 2, 2, 2)), bladeq=np.ones((n, 2)))
        evidence['blade'][:, :, 1, 0] = 50.
        evidence['bladeq'][27:71, 0] = 0.
        front, up = axial.resolve_directions(x, f, u, np.ones((n, 2)), cam, m, k, evidence, 1.)
        self.assertTrue((front[..., 0] > .97).all())
        np.testing.assert_allclose((front*up).sum(-1), 0., atol=1.e-7)


class Display(unittest.TestCase):
    def test_preparatory_sweep_holds_a_visible_rest_then_rejoins_local_time(self):
        from ice.continuation import _starting_arms
        for hz in (25, 50):
            n, first = 2*hz, hz
            sample = np.maximum(np.arange(n), first)
            x, _, _ = standing(n)
            weak = np.zeros((n, 71, 3))
            weak[:, :25] = x
            weak[first:, 9, 2] += .14
            weak[first:, 25:46, 1] += .025
            uv = np.full((n, 17, 2), [600., 500.])
            weight = np.ones((n, 17))
            shot = np.zeros(n, int)
            zoom = np.full(n, 500.)
            base = weak[sample].copy()

            def infer():
                y = base.copy()
                _starting_arms(y, weak, sample, 0, uv, weight, zoom, shot, hz, 1.)
                return y

            np.testing.assert_array_equal(infer(), base)  # no image motion
            uv[first:, 9, 1] -= 70.
            z = infer()
            np.testing.assert_allclose(z[:first+1], weak[np.zeros(first+1, int)])
            np.testing.assert_array_equal(z[first+hz//2:], base[first+hz//2:])
            np.testing.assert_array_equal(z[:, [5, 6, 8, 10, 11, 12]], base[:, [5, 6, 8, 10, 11, 12]])
            np.testing.assert_array_equal(z[:, 46:], base[:, 46:])
            np.testing.assert_array_equal(base, weak[sample])
            self.assertTrue(np.all(np.diff(z[:, 9, 2]) >= -1.e-9))
            shot[first-1] = -1
            np.testing.assert_array_equal(infer(), base)
            shot[:] = 0
            weight[:first, 9] = .1
            np.testing.assert_array_equal(infer(), base)
            weight[:] = 1.
            uv[:first:2, 9, 0] += 60.
            np.testing.assert_array_equal(infer(), base)

    def test_low_finish_preserves_a_visible_wrist_without_duplicating_it(self):
        from ice.continuation import _finishing_arms
        for hz in (25, 50):
            n = 2*hz
            x, _, _ = standing(n)
            height = .12-.35*np.minimum(1., np.arange(n)/(hz-1.))
            x[:, 9:11, 2] = x[:, 5:7, 2]+height[:, None]
            uv = np.zeros((n, 25, 2))
            uv[:, 5:7, 1] = 280.
            zoom = np.linspace(700., 1220., n)
            uv[:, 9:11, 1] = 280.-(height*zoom)[:, None]
            quality = np.ones((n, 25))
            quality[:, 10] = .66
            shot = np.arange(n)//hz
            quality[hz:, 7:11] = 0.

            def confidence():
                return _finishing_arms(x, uv, quality, zoom, shot, hz, 1.)

            q = confidence()
            np.testing.assert_allclose(q[:hz, 0], 1.)
            np.testing.assert_array_equal(q[:, 1], 0.)
            np.testing.assert_array_equal(q[hz:], 0.)
            quality[:hz, 10] = 1.
            self.assertFalse(confidence().any())
            uv[:, 10, 0] = .20*zoom
            np.testing.assert_allclose(confidence()[:hz], 1.)
            uv[:, 9:11, 1] = 280.+(height*zoom)[:, None]
            self.assertFalse(confidence().any())
            uv[:, 9:11, 1] = 280.-(height*zoom)[:, None]
            quality[3:hz, 7:9] = 0.
            self.assertFalse(confidence().any())

    def test_low_opening_uses_sustained_visible_overhead_arms_only(self):
        from ice.continuation import _raised_arms
        for hz in (25, 50):
            n = 2*hz
            x, _, _ = standing(n)
            uv = np.zeros((n, 25, 2))
            uv[:, 5:7, 0] = [100., 270.]
            uv[:, 5:7, 1] = 240.
            uv[:, 9:11, 1] = 100.
            x[:, 9:11, 2] = 1.58
            w = np.ones((n, 25))
            w[hz//2:, 7:11] = 0.
            shot = np.arange(n)//hz

            def curve():
                return _raised_arms(x, uv, w, shot, hz, 1.)

            q = curve()
            np.testing.assert_equal(q[:hz//2], 1.)
            self.assertTrue(0. < q[hz-1] < 1.)
            np.testing.assert_equal(q[hz:], 0.)
            uv[:, 9, 1] = 237.
            self.assertFalse(curve().any())
            uv[:, 9, 1] = 100.
            x[:, 10, 2] = 1.12
            self.assertFalse(curve().any())
            x[:, 10, 2] = 1.58
            w[2:, 7:11] = 0.
            self.assertFalse(curve().any())

    def test_cropped_arm_redistributes_rotation_and_retains_flanks(self):
        from ice.continuation import _lowering_arc
        x, _, _ = standing(36)
        angle = 1.44*np.tanh((np.arange(len(x))-17.)/1.4)
        x[:, 7] = x[:, 5]+.23*np.stack((np.cos(angle), np.sin(angle), angle*0.), axis=1)
        x[:, 9] = x[:, 7]+[0., 0., -.20]
        start = x.copy()
        weights = np.ones((len(x), 25))
        weights[7:27, [7, 9]] = .10
        shot = np.zeros(len(x))
        gaze = np.ones(len(x))
        _lowering_arc(x, weights, gaze, shot, 50)
        self.assertLess(norm(np.diff(x[:, 7], axis=0)).max(), .6*norm(np.diff(start[:, 7], axis=0)).max())
        np.testing.assert_allclose(norm(x[:, 7]-x[:, 5]), .23)
        np.testing.assert_allclose(norm(x[:, 9]-x[:, 7]), .20)
        np.testing.assert_array_equal(x[:7], start[:7])
        np.testing.assert_array_equal(x[27:], start[27:])
        np.testing.assert_array_equal(x[:, [8, 10]], start[:, [8, 10]])
        x = start.copy()
        shot[17:] = 1
        _lowering_arc(x, weights, gaze, shot, 50)
        np.testing.assert_array_equal(x, start)
        _lowering_arc(x, weights, gaze*0., shot*0., 50)
        np.testing.assert_array_equal(x, start)

    def test_rink_checks_corners_and_the_physical_height_of_the_board(self):
        from ice.validation import rink_check
        d = {k: np.array([[[0., 0., .8]]]*3) for k in ('body', 'hand', 'rocker', 'centre')}
        dims = [60., 30., 8.]
        window = slice(1, 3)
        d['body'][0] = [50., 0., 0.]
        d['hand'][1] = [2., -15.03, 1.08]
        result = rink_check(d, window, dims, 1.)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['overhang_m'], .03)
        self.assertEqual(result['overhang_markers'], 1)
        self.assertFalse(rink_check(d, window, dims, 1.19)['passed'])
        d['rocker'][1] = [28., 13., .1]
        self.assertFalse(rink_check(d, window, dims, 1.)['passed'])
        d['rocker'][1] = [4., 3., -.002]
        self.assertFalse(rink_check(d, window, dims, 1.)['passed'])

    def test_wall_height_requires_the_venue_of_the_calibrated_cameras(self):
        import tempfile
        from contextlib import chdir
        from pathlib import Path
        from ice.batch import save
        from ice.kinematics import wall_height
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            meta = dict(links=dict(venue='venue.json'), venue_id='arena')
            save(Path('venue.json'), dict(dimensions_m=[60., 30., 8.], venue_id='arena', wall_top_m=1.07))
            self.assertEqual(wall_height(meta, [60., 30., 8.]), 1.07)
            self.assertIsNone(wall_height({}, [60., 30., 8.]))
            with self.assertRaises(ValueError):
                wall_height(meta, [60., 29., 8.])
            meta['venue_id'] = 'other'
            with self.assertRaises(ValueError):
                wall_height(meta, [60., 30., 8.])

    def test_playback_checks_length_range_and_turns_across_both_boundaries(self):
        from ice.validation import continuation_geometry
        x, f, _ = standing(40)
        a, b = 9, 30
        measured = (np.arange(len(x)) < a) | (np.arange(len(x)) > b)
        def geometry():
            return continuation_geometry(x, f, np.zeros(f.shape[:2], bool),
                                         np.arange(len(x)), 50., a, b)
        self.assertTrue(geometry()['passed'])
        x[a+1, 15, 2] += .025
        self.assertFalse(geometry()['passed'])
        self.assertAlmostEqual(geometry()['link_range_excess_m'], .025)
        x[a+1, 15, 2] -= .025
        f[a:b+1, 0] *= -1.
        self.assertEqual(geometry()['anomalous_turns'], 2)
        self.assertEqual(geometry()['back_samples'], b-a+1)
        self.assertFalse(geometry()['passed'])
        self.assertTrue(axial_check(x, f, measured, 50.)['passed'])
        f[a:b+1, 0] *= -1.
        x[b+1:, 15, 2] += .002
        x[a:b+1, 15, 2] += .001
        self.assertTrue(geometry()['passed'])

    def test_clipped_window_repeats_and_acquisition_offsets(self):
        meta = dict(clip_sha256='checked', source_slice_s=[10., 15.],
                    source_frame_interval=[300, 450],
                    cut_review=dict(sha256='checked', first_motion_source_s=10.4,
                                    finish_source_s=13.5))
        t = Record(pts=np.arange(150)/30., idx=np.arange(150)*5//6)
        k = grid(125, 25).shifted(75, 1)
        w = display_window(meta, t, k)
        self.assertEqual(w['source_s'], [10., 14.5])
        self.assertEqual(w['source_frames'], [300, 435])
        self.assertEqual(w['clip_frames'], [0, 135])
        self.assertEqual(w['u'], [0, 113])
        meta['cut_review'].update(first_motion_source_s=12., finish_source_s=14.8)
        w = display_window(meta, t, k)
        self.assertEqual(w['u'], [25, 125])
        self.assertEqual(w['source_frames'], [330, 449])
        meta['cut_review']['sha256'] = 'changed'
        with self.assertRaises(ValueError):
            display_window(meta, t, k)

    def test_reviewed_board_hold_preserves_limbs_and_slide(self):
        from ice.continuation import _board_hand
        from ice.validation import board_hold_check
        dim = np.array([60., 30., 8.])
        top = 1.
        for j, side in ((0, 1), (1, -1)):
            hz = 50
            first = 67
            sample = np.minimum(np.arange(110), 99)
            t = (sample+1)/100.
            anchor = np.array([0., side*13.2])
            free = slide(anchor, [0., side*2.4], t*2., 2.)
            x, f, up = standing(len(t))
            x[:, :, 1] += side*(13.2+1.1*(1.-(1.-t)**5*(1.+2*t)))[:, None]
            profile = foot_shape(x[:, 15:17], f, up, 1.)[2]
            hands = np.repeat(x[:, 9:11, None], 21, axis=2)
            hands[:, j, 1:, 1] += side*np.tile([.05, .09, .12, .15], 5)
            before = norm(x[:, 5:9]-x[:, 7:11])
            _board_hand(x, hands, profile, sample, first, j, top, dim, 1., hz, free, (anchor, t))
            np.testing.assert_allclose(norm(x[:, 5:9]-x[:, 7:11]), before)
            np.testing.assert_allclose(hands[:, :, 0], x[:, 9:11])
            np.testing.assert_allclose(norm(hands[:, j, 12]-hands[:, j, 0]), .15)
            np.testing.assert_allclose(x[-1], x[-10])
            velocity = norm(np.diff(np.vstack([anchor, mass(x)[:, :2]]), axis=0))*hz
            self.assertAlmostEqual(velocity[0], 2.4, delta=.01)
            self.assertLess(np.diff(velocity).max(), 1.e-5)
            self.assertAlmostEqual(velocity[-1], 0.)
            measured = np.zeros(len(t), bool)
            review = dict(start_u=first, hand='LR'[j], inferred=True)

            def check():
                return board_hold_check(hands, measured, review, len(t)-1, dim, top)

            self.assertTrue(check()['passed'])
            hands[first, j, :, 0] += .04
            self.assertFalse(check()['passed'])
            hands[first, j, :, 0] -= .04
            hands[first, j, :, 2] += .09
            self.assertFalse(check()['passed'])
            measured[first] = True
            with self.assertRaises(ValueError):
                check()

    def test_board_hold_follows_the_same_reviewed_clock(self):
        meta = dict(clip_sha256='abc', source_slice_s=[1., 5.], source_frame_interval=[25, 125],
                    cut_review=dict(sha256='abc', first_motion_source_s=1.5, finish_source_s=4.6,
                                    board_hold=dict(hand='L', start_source_s=4.)))
        t, k = Record(pts=np.arange(100)/25., idx=np.arange(100)), grid(100, 25).shifted(70, 1)
        hold = display_window(meta, t, k)['board_hold']
        self.assertEqual(hold, dict(start_u=76, hand='L', start_source_s=4., inferred=True))
        meta['cut_review']['board_hold']['start_source_s'] = 4.8
        with self.assertRaises(ValueError):
            display_window(meta, t, k)

    def test_slide_and_hermite_match_endpoint_velocity_and_hold(self):
        dt = .0001
        time = np.array([0., dt, .75, 1.5-dt, 1.5, 1.6])
        a, b = np.array([.3, 3.]), np.array([2.7, 1.])
        va, vb = np.array([2.5, -.25]), np.array([1., -2.])
        path = slide(a, va, time, 1.5)
        np.testing.assert_allclose((path[1]-path[0])/dt, va, atol=1.e-6)
        np.testing.assert_allclose(path[-1], a+.75*va)
        np.testing.assert_array_equal(path[-1], path[-2])
        np.testing.assert_allclose((path[-2]-path[-3])/dt, 0., atol=1.e-6)
        path = hermite(a, b, va, vb, time[:-1], 1.5)
        np.testing.assert_allclose(path[[0, -1]], [a, b])
        np.testing.assert_allclose((path[1]-path[0])/dt, va, atol=.0004)
        np.testing.assert_allclose((path[-1]-path[-2])/dt, vb, atol=.0004)

    def test_braking_detects_a_reversed_anchor_and_an_independent_backstep(self):
        from ice.validation import braking_check
        n, cut, rate = 90, 30, 50.
        vel = np.zeros((n, 2))
        root = vel.copy()
        root[:cut+1, 0] = (np.arange(cut+1)-cut)/rate
        good = np.arange(n) <= cut
        knees = np.zeros((n, 2), bool)
        knees[:cut+1, 1] = True
        delta = np.arange(n-cut)/rate
        def check():
            return braking_check(root, vel, good, knees, rate, 1., cut, cut+50, False)
        vel[cut] = [-.15, 0.]
        root[cut:] = slide(root[cut], vel[cut], delta, 1.)
        result = check()
        self.assertFalse(result['passed'])
        self.assertTrue(result['knee_slide'])
        self.assertEqual(result['backward_speed_mps'], 0.)
        self.assertAlmostEqual(result['approach_cosine'], -1.)
        # A missing measurement cannot certify an incoming displacement.
        good[cut-5] = False
        self.assertIsNone(check()['measured_approach_m'])
        good[cut-5] = True
        root[cut:] *= -1
        vel[cut] *= -1
        self.assertTrue(check()['passed'])
        root[cut+15, 0] -= .01
        self.assertFalse(check()['passed'])
        # An opening with a slow measured endpoint must be held in place.
        root[:cut+1] = root[cut]
        test = lambda: braking_check(root, vel, ~good, knees, rate, 1., cut, 10, True)
        self.assertTrue(test()['passed'])
        root[:cut, 0] -= .002
        self.assertFalse(test()['passed'])

    def test_braking_anticipates_a_reaching_hand_without_reversing(self):
        rate, duration = 50., 2.4
        anchor, v = np.array([2., -13.]), np.array([.85, -2.7])
        s = np.arange(171)/rate/duration
        path = slide(anchor, v, s*duration, duration)
        dim = (60., 30., 8.)
        offsets = np.zeros((len(s), 3, 2))
        offsets[:, 1, 1] = -.35-.4*np.sin(2*np.pi*s.clip(0., 1.))**2
        offsets[:, 2, 1] = -.88*s.clip(0., 1.)
        self.assertGreater(outside(path[:, None]+offsets, dim).max(), 1.)
        for order in (slice(None), slice(None, None, -1)):
            new = _brake_approach(path[order], anchor, s[order], offsets[order], dim)[order]
            self.assertEqual(outside(new[:, None]+offsets, dim).max(), 0.)
            np.testing.assert_array_equal(new[:, 0], path[:, 0])
            delta = rate*np.diff(new, axis=0)
            np.testing.assert_allclose(delta[0], v, atol=.01)
            self.assertLess(np.diff(norm(delta)).max(), 1.e-8)
            self.assertLess(norm(np.diff(delta, axis=0)).max()*rate, 8.)
            np.testing.assert_array_equal(delta[120:], 0.)
        safe = path*.4
        np.testing.assert_array_equal(_brake_approach(safe, anchor*.4, s, offsets, dim), safe)

    def test_cropped_palm_retains_supported_height_and_damps_only_yaw(self):
        from ice.continuation import _braced_hands, _floor_hand
        n, cut, rate = 100, 26, 50
        x, _, _ = standing(n)
        x[:, :, 2] -= .75
        x[:, 11:13, 2] = .15
        x[:, 13:15, 2] = .055
        hand = np.zeros((n, 2, 21, 3))
        hand[:, 0, :, 2] = .009
        p = Record(xyz=x, s=1., hz=rate, ic=np.arange(n), frames=np.arange(n),
                   h=np.zeros((n, 2)), good=np.arange(n) < cut, hand_xyz=hand,
                   root=np.zeros((n, 3)), display_window=dict(first_motion_u=0, finish_u=85),
                   C=Record(local_body=np.zeros(n, bool)),
                   M=Record(info=dict(hand_ice=[[6, cut-1, 'L']])),
                   E=Record(uv=np.zeros((n, 25, 2)), weight=np.ones((n, 25))),
                   H=Record(uv=np.zeros((n, 2, 21, 2))))
        ix = np.arange(cut, n)
        self.assertEqual(_braced_hands(p, cut-1, ix), {0: .009})
        p.E.uv[cut+5, 9] = [410., 500.]
        self.assertFalse(_braced_hands(p, cut-1, ix))
        p.E.uv[:] = 0.
        hand[cut-2, 0, :, 2] = .05
        self.assertFalse(_braced_hands(p, cut-1, ix))
        yaw = (np.arange(n)-cut+1)/rate
        v = np.full((n, 2), .3)
        path = _path(p, cut, n, ix, yaw, v, braced=True)
        np.testing.assert_array_equal(path[:, :2], _path(p, cut, n, ix, yaw, v)[:, :2])
        self.assertAlmostEqual(path[-1, 2], .09)
        self.assertAlmostEqual(path[0, 2]*rate, 1., delta=.02)
        x[:, 5, 2] -= .08
        # Leave enough elbow flexion to reach the floor in the first half.
        # In the second half a small gap is preferable to stretching the arm.
        x[:n//2, 7, 0] -= .09
        hand[:, 0] = x[:, 9:10]
        hand[:, 0, 1:, 2] -= .025
        def lengths():
            return norm(x[:, [5, 7]]-x[:, [7, 9]])
        original = lengths()
        _floor_hand(x, hand, 0, .009, np.zeros(n), 1.)
        np.testing.assert_allclose(lengths(), original)
        low = hand[:, 0, :, 2].min(1)
        np.testing.assert_allclose(low[:n//2], .009)
        self.assertTrue(((low[n//2:] > .009) & (low[n//2:] < .010)).all())
        np.testing.assert_allclose(hand[:, 0, 0], x[:, 9])

    def test_opening_hold_and_interior_short_yaw_arc(self):
        p = Record(hz=50., good=np.ones(180, bool), root=np.zeros((180, 3)),
                   display_window=dict(first_motion_u=15, finish_u=160))
        yaw = np.full(180, 179.*axial.DEG)
        yaw[100:] = -yaw[100:]
        p.root[100:, 0] = 2.
        v = np.zeros((180, 2))
        v[:, 0] = .31
        near = _path(p, 0, 50, np.arange(50), yaw, v)
        np.testing.assert_allclose(near[:, 0], 0.)
        v[:, 0] = 2.
        open_ = _path(p, 0, 50, np.arange(50), yaw, v)
        np.testing.assert_allclose(open_[:16, 0], -.70)
        self.assertAlmostEqual(-open_[-1, 0]*50, 2., places=2)
        bridge = _path(p, 51, 100, np.arange(51, 100), yaw, v)
        np.testing.assert_allclose(bridge[24], [1., 0., np.pi])
        self.assertTrue((np.diff(bridge[:, 0]) > 0.).all())

    def test_published_speed_and_pixel_percentiles_exclude_closeups(self):
        from tests.dataset import measured_summaries
        from ice.cameras import summarize
        pixels = np.zeros((5, 17, 2))
        pixels[:, :, 0] = np.array([1., 2., 700., 3., 4.])[:, None]
        data = dict(body_uv=pixels, image_observation=np.zeros_like(pixels),
                    image_weight=np.ones((5, 17)), camera_count=np.array([2, 0, 1, 1]),
                    camera_ok=np.array([1, 1, 0, 1, 1], bool), view_to_capture=np.array([0, 0, 1, 2, 3]),
                    camera_name=np.array(['a', 'b', 'closeup', 'a', 'a']),
                    speed=np.array([1., np.nan, 2., 3.]))
        def report(errors):
            return dict(image_fit_residual_px=summarize(np.repeat(errors, 17)))
        metrics = dict(speed_mps=summarize([1., 2., 3.]),
                       source_view_errors_px=summarize(np.repeat([1., 2., 3., 4.], 17)),
                       view_diagnostics={'a': report([1., 3., 4.]), 'b': report([2.])})
        measured_summaries(data, metrics)
        metrics['source_view_errors_px'] = summarize(pixels[:, :, 0])
        with self.assertRaises(AssertionError):
            measured_summaries(data, metrics)

    def test_metric_path_does_not_bridge_unobserved_motion(self):
        x = np.zeros((120, 3))
        x[:, 0] = np.arange(120)/25.
        x[60:, 0] += 10.
        measured = np.ones(120, bool)
        measured[49:62] = False
        result = centroid_motion(x, measured, 25.)
        x[~measured] = 1.e5
        changed = centroid_motion(x, measured, 25.)
        for a, b in zip(result, changed):
            np.testing.assert_array_equal(a[measured], b[measured])
        np.testing.assert_allclose(result[2][measured], 1., atol=1.e-5)
        self.assertAlmostEqual(result[3][-1], (48+57)/25., places=6)

    def test_boundaries_keep_calibrated_pose_fixed_and_hold_whole_body(self):
        n = 240
        k = grid(n)
        x, f, u = standing(n)
        target = np.c_[np.arange(n)/25., np.zeros(n)]
        h = np.broadcast_to(x[:, 9:11, None], (n, 2, 21, 3)).copy()
        h[:, :, :, 2] -= .006*np.arange(21)
        d = (60., 30., 8.)
        x, h, profile = _settle(x, h, f, u, target, 1., d)
        good = np.zeros(n, bool)
        good[50:100] = good[151:190] = True
        p = Record(k=k.grid, hz=50., K=k, C=Record(local_body=good, dim=d),
                   frames=k.grid, M=Record(info={}),
                   ic=k.grid, E=Record(weight=np.zeros((n, 25))),
                   display_window=dict(first_motion_u=10, finish_u=225, u=[2, 233]),
                   good=good, continued=np.zeros(n, bool), s=1.,
                   inferred_legs=np.zeros(n, bool), xyz=x, hand_xyz=h,
                   root=mass(x), F=f, U=u, pivot=profile, h=profile[..., 2].min(2),
                   rails=profile[:, :, (0, 4)])
        # A weak shot can have a completely different translation.
        p.xyz[~good] += [8., -6., 1.]
        p.hand_xyz[~good] += [8., -6., 1.]
        anchor = x[good].copy()
        continue_motion(p, np.tile([2., 0.], (n, 1)))
        np.testing.assert_array_equal(p.xyz[good], anchor)
        np.testing.assert_array_equal(p.continued, ~good)
        self.assertEqual([r['kind'] for r in p.display_window['continuations']],
                         ['opening', 'interior', 'ending'])
        for y in (p.xyz, p.hand_xyz, p.pivot, p.root):
            self.assertTrue(np.isfinite(y).all())
            self.assertGreaterEqual(y[..., 2].min(), -1.e-10)
            np.testing.assert_allclose(np.ptp(y[:11], axis=0), 0., atol=1.e-9)
            np.testing.assert_allclose(np.ptp(y[225:], axis=0), 0., atol=1.e-9)
        np.testing.assert_allclose(p.root[100:151, :2], target[100:151], atol=1.e-9)
        np.testing.assert_allclose(p.hand_xyz[:, :, 0], p.xyz[:, 9:11], atol=1.e-9)
        np.testing.assert_allclose(p.h[:11], 0., atol=1.e-8)
        np.testing.assert_allclose(norm(x[:, 11:13]-x[:, 13:15]), .38, atol=1.e-8)
        self.assertAlmostEqual(p.root[225, 0], p.root[189, 0]+.72, places=7)

    def test_crop_needs_sustained_support_or_two_raised_anchors(self):
        from ice.continuation import _arm_gaps
        for hz in (25, 50):
            n = 4*hz
            first, edge = hz, 3*hz
            seen = np.arange(n) >= edge
            covered = compact = seen.copy()
            height = np.full(n, -.24)
            def gaps():
                return list(_arm_gaps(seen, covered, compact, height, first, edge, hz))
            self.assertEqual(gaps(), [('waist', 0, edge)])
            seen[first] = True
            self.assertFalse(gaps())
            seen[first] = False
            compact[edge+1:] = False
            self.assertFalse(gaps())
            a = 2*hz
            seen[:a+1] = True
            height[:a+1] = .14
            height[edge:] = .44
            self.assertEqual(gaps(), [('raise', a, edge)])
            height[edge] = -.1
            self.assertFalse(gaps())

    def test_cropped_wrist_transfers_without_moving_the_visible_hand(self):
        from ice.continuation import _opening_arms
        n = 50
        x, _, _ = standing(n+10)
        ids = np.arange(n)
        anchor = np.zeros(71*3).reshape(71, 3)
        anchor[:25] = x[n]
        x[:n, 10, 2] = 1.27
        x[:n, 10, 0] = .10
        h = np.broadcast_to(x[:n, 9:11, None], (n, 2, 21, 3)).copy()
        weight = np.ones((len(x), 25))
        weight[:n, 10] = 0.
        p = Record(xyz=x, k=np.arange(len(x)), s=1., hz=25., frames=np.arange(len(x)),
                   ic=np.arange(len(x)), E=Record(weight=weight, uv=np.full((len(x), 25, 2), 400.)),
                   H=Record(uv=np.full((len(x), 2, 21, 2), 400.)))
        before = x.copy()
        _opening_arms(p, ids, x[:n], h, np.maximum(ids, 30), anchor)
        np.testing.assert_array_equal(before[n:], x[n:])
        np.testing.assert_array_equal(before[:, [5, 7, 9]], x[:, [5, 7, 9]])
        np.testing.assert_allclose(x[:n, 10, 2], .80)
        np.testing.assert_allclose(norm(x[:, 6:10:2]-x[:, 8:12:2]),
                                   norm(before[:, 6:10:2]-before[:, 8:12:2]))
        np.testing.assert_allclose(x[:n, 9:11], h[:, :, 0])

    def test_only_sustained_same_glove_waist_overlap_restores_both_arms(self):
        from ice.continuation import _paired_waist, _resting_arms
        for hz in (25., 50.):
            for j, sign in enumerate((1., -1.)):
                n = int(2*hz)
                first = int(hz)
                x, _, _ = standing(n)
                x[:, 9:11] = [.12, 0., 1.]
                uv = np.full((n, 25, 2), 600.)
                uv[:, 5:7, 1] -= 300.
                uv[:, 5, 0] += 80.
                uv[:, 7+j, 0] += sign*70.
                obs = np.repeat(uv[:, 9:11, None], 21, axis=2)
                obs[:, :, 12] += [sign*95., 27.]
                weight = np.ones((n, 25))
                weight[:, [8-j, 10-j]] = .3

                def detect():
                    return _paired_waist(x, uv, weight, obs, first, hz, 1.)

                pose = detect()
                self.assertEqual(pose[0], j)
                # A frontal clasp, two distinct fingers, both wrists
                # clearly seen, a fleeting overlap or a raised arm.
                uv[:, 5, 0] += 150.
                self.assertIsNone(detect())
                uv[:, 5, 0] -= 150.
                obs[:, j, 12, 1] += 60.
                self.assertIsNone(detect())
                obs[:, j, 12, 1] -= 60.
                weight[:, 10-j] = 1.
                self.assertIsNone(detect())
                weight[first-2:, 10-j] = .3
                self.assertIsNone(detect())
                weight[:, 10-j] = .3
                x[:, 9:11, 2] += .30
                self.assertIsNone(detect())
                x[:, 9:11, 2] -= .30

                # A gloved palm with separated index and little fingers.
                h = np.repeat(x[:, 9:11, None], 21, axis=2)
                h[:, :, 12, 0] -= .14
                h[:, :, 5, 2] -= .03
                h[:, :, 17, 2] += .03
                rest = x.copy()
                _resting_arms(x, h, np.maximum(first, np.arange(n)), pose, hz, 1.)
                self.assertGreater(x[first, 9, 1], .14)
                self.assertLess(x[first, 10, 1], -.14)
                self.assertTrue((h[first, :, 12, 0] < 0.).all())
                np.testing.assert_array_equal(x[first+int(.4*hz):], rest[first+int(.4*hz):])
                np.testing.assert_allclose(x[:first], np.broadcast_to(x[first], x[:first].shape))
                np.testing.assert_allclose(norm(x[:, 5:9]-x[:, 7:11]), norm(rest[:, 5:9]-rest[:, 7:11]))
                np.testing.assert_allclose(x[:, 9:11], h[:, :, 0])

    def test_hand_links_preserve_anchor_lengths_and_are_independently_checked(self):
        from ice.continuation import _finger_lengths
        from ice.validation import continuation_geometry
        n = 11
        x, f, _ = standing(n)
        h = np.broadcast_to(x[:, 9:11, None], (n, 2, 21, 3)).copy()
        h[:, :, 1:, 0] += np.tile([.06, .09, .11, .13], 5)
        anchor = np.zeros((2, 71, 3))
        anchor[:, 25:67] = (h[[0, -1]]-h[[0, -1], :, :1]).reshape(2, 42, 3)
        def check():
            return continuation_geometry(x, f, np.ones((n, 2), bool), np.arange(n), 50, 1, n-2, h)
        h[5, 0, 3, 0] -= .009
        self.assertFalse(check()['passed'])
        _finger_lengths(x, h, anchor, np.linspace(0., 1., n))
        self.assertTrue(check()['passed'])
        np.testing.assert_allclose(x[:, 23:25], h[:, :, 9])

    def test_reviewed_support_requires_ground_and_local_body(self):
        from ice.continuation import _floor_evidence
        n = 100
        x, _, _ = standing(n)
        ids = np.arange(n)
        h = np.broadcast_to(x[:, 9:11, None], (n, 2, 21, 3)).copy()
        p = Record(s=1., hz=25., frames=ids+100, xyz=x, hand_xyz=h,
                   M=Record(info={'knee_slide': [[100, 149, 'R']], 'hand_ice': [[150, 199, 'L']]}))
        seen = ids >= 20
        np.testing.assert_allclose(_floor_evidence(p, ids, seen), 0.)
        p.xyz[:, 14, 2] = .065
        p.hand_xyz[:, 0, :, 2] = .01
        legs, upper = _floor_evidence(p, ids, seen)
        self.assertLess(upper[5], .01)
        self.assertGreater(legs[30], .99)
        self.assertGreater(upper[30], .99)
        self.assertLess(legs[70], .01)
        self.assertGreater(upper[70], .99)

    def test_occluded_kneel_uses_matching_boots_without_borrowing_across_a_cut(self):
        from ice.continuation import _stable_kneel, _local
        n = 120
        x, f, u = standing(n)
        ids = np.arange(n)
        ix = ids[:110]
        hand = np.broadcast_to(x[:, 9:11, None], (n, 2, 21, 3)).copy()
        yaw = np.zeros(n)
        yaw[:45] = 1.25
        path = np.zeros((len(ix), 3))
        observed = np.full((n, 17, 2), 150.)
        observed[:, 16, 0] += 155.
        model = observed.copy()
        model[:45, 15, 0] += 110.
        x[:45, 15, 0] += .32
        p = Record(frames=ids, ic=ids, hz=50., xyz=x, F=f, U=u, hand_xyz=hand,
                   E=Record(uv=observed, weight=np.full((n, 17), .7)), V=Record(points=model),
                   C=Record(shot=np.zeros(n), local_body=np.ones(n, bool)),
                   M=Record(info={'knee_slide': [[0, 110, 'R']], 'settled_kneel': [[0, 44], [62, 88]]}))
        weak = _local(p, ix, yaw)
        raw = weak.copy()
        weight, leg = _stable_kneel(p, ix, weak, yaw, path)
        self.assertEqual(leg, 1)
        self.assertEqual(weight[0], 1.)
        np.testing.assert_allclose(weak[0, 11:17], raw[66, 11:17])
        np.testing.assert_allclose(weak[-1], raw[-1])
        p.C.shot[52:] = 1
        self.assertIsNone(_stable_kneel(p, ix, raw, yaw, path))
        p.C.shot[:] = 0
        p.E.uv[50:, 15, 0] += 82.
        self.assertIsNone(_stable_kneel(p, ix, raw, yaw, path))

    def test_boot_support_and_knee_height_preserve_both_rigid_links(self):
        from ice.continuation import _plant_kneel
        from ice.skeleton import boot_clearance
        x, f, u = standing(3)
        x[:, 11:13, 2] = .41
        x[:, 13:15, 0] = .22
        x[:, 13:15, 2] = [.32, .08]
        x[:, 15:17, 0] = [.35, -.15]
        x[:, 15:17, 2] = [.13, .18]
        x[2, 16, 2] += .14
        original = x.copy()
        _plant_kneel(x, f, u, 1, np.array([1., 0., 1.]), 1.)
        def links(v):
            return norm(v[:, 13:17]-v[:, 11:15])
        np.testing.assert_allclose(links(x), links(original), atol=1.e-8)
        np.testing.assert_array_equal(x[1:], original[1:])
        sole = foot_shape(x[:, 15:17], f, u, 1.)[2]
        bottom = np.minimum(sole[..., 2].min(2), boot_clearance(sole[:, :, 2], f, u, 1.))
        self.assertAlmostEqual(bottom[0, 0], bottom[0, 1], places=6)
        self.assertAlmostEqual(x[0, 14, 2]-bottom[0, 1], .057, delta=.005)

    def test_face_cutaway_between_low_anchors_preserves_kneeling(self):
        n = 160
        k = grid(n)
        x, f, u = standing(n)
        good = (k.grid < 12) | (k.grid >= 145)
        # The local prior stands upright. Both calibrated sides instead
        # have folded knees, with hands held clear of the thighs.
        x[good, :, 2] -= .58
        x[good, 13:15, 0] = .30
        x[good, 13:15, 2] = .064
        x[good, 15:17, 0] = -.075
        x[good, 15:17, 2] = .12
        x[good, 7:11, 0] += .18
        x[good, 9:11, 2] += .17
        x[good, 23:25] = x[good, 9:11]
        x[105:120, 0, 2] += .04
        h = np.repeat(x[:, 9:11, None], 21, axis=2)
        d = (60., 30., 8.)
        target = np.zeros((n, 2))
        target[145:, 0] = .2
        x, h, profile = _settle(x, h, f, u, target, 1., d)
        weight = np.zeros((n, 25))
        weight[:, :5] = .95
        p = Record(k=k.grid, hz=50., K=k, C=Record(local_body=good, dim=d),
                   frames=k.grid, M=Record(info={}),
                   ic=k.grid, E=Record(weight=weight),
                   display_window=dict(first_motion_u=80, finish_u=150, u=[30, 159]),
                   good=good, continued=np.zeros(n, bool), s=1.,
                   inferred_legs=np.zeros(n, bool), xyz=x, hand_xyz=h,
                   root=mass(x), F=f, U=u, pivot=profile, h=profile[..., 2].min(2),
                   rails=profile[:, :, (0, 4)])
        anchor = p.xyz[good].copy()
        continue_motion(p, np.zeros((n, 2)))
        np.testing.assert_array_equal(p.xyz[good], anchor)
        self.assertLess(p.xyz[:, 11:13, 2].max(), .35)
        self.assertLess(p.xyz[:, 13:15, 2].max(), .09)
        self.assertGreater(p.xyz[112, 0, 2]-p.xyz[80, 0, 2], .025)
        np.testing.assert_allclose(np.ptp(p.xyz[12:81], axis=0), 0., atol=1.e-9)
        np.testing.assert_allclose(p.root[:81, :2], 0., atol=1.e-9)
        self.assertLess(norm(np.diff(p.xyz, axis=0)).max(), .03)

    def test_bridge_uses_lengths_even_for_opposite_arm_directions(self):
        from ice.continuation import _bones
        anchors, _, _ = standing(2)
        anchors[1, 7] = 2*anchors[1, 5]-anchors[1, 7]
        anchors[1, 9] = 2*anchors[1, 5]-anchors[1, 9]
        raw, _, _ = standing(21)
        hands = np.zeros((21, 2, 21, 3))
        x, _ = _bones(raw, hands, anchors, np.linspace(0., 1., 21))
        np.testing.assert_allclose(x[:, [5, 7, 9]], raw[:, [5, 7, 9]])

    def test_corner_clamp_is_rigid(self):
        x, f, u = standing(2)
        h = np.repeat(x[:, 9:11, None], 21, axis=2)
        d = (60., 30., 8.)
        y, h, profile = _settle(x, h, f, u, np.array([[30., 15.], [-30., -15.]]), 1., d)
        for cloud in (y, h, profile):
            self.assertLess(outside(cloud[..., :2], d).max(), 1.e-7)
        np.testing.assert_allclose(center(y, 3)-center(y, 5), center(x, 3)-center(x, 5))
        np.testing.assert_allclose(foot_shape(y[:, 15:17], f, u)[2], profile, atol=1.e-9)


class LocalEvidence(unittest.TestCase):
    def test_camera_height_pairs_are_independent_of_fitted_depth(self):
        from ice.validation import view_heights
        d = dict(camera_ok=np.array([True, True, False]),
                 view_to_capture=np.array([0, 0, 1]), capture_ok=np.array([True, False]),
                 camera_count=np.array([2, 0]), camera_name=np.array(['near', 'side', 'close']),
                 camera_centre=np.array([[0., 0., 1.], [-3., 3., 1.], [0., 0., 0.]]),
                 camera_R=np.array([[[1,0,0],[0,0,-1],[0,1,0]],
                                    [[0,-1,0],[0,0,-1],[1,0,0]], np.eye(3)]),
                 camera_distortion=np.zeros(3), camera_focal=np.full(3, 600.),
                 image_observation=np.tile([960., 440.], (3, 17, 1)),
                 image_weight=np.ones((3, 17)), body=np.tile([0., 3., 1.5], (2, 25, 1)),
                 trunk_tilt=np.zeros(2))
        for key in ('pitch', 'roll', 'clearance', 'knee'):
            d[key] = np.zeros((2, 2))
        d['image_observation'][1, 4, 1] -= 10.
        d['image_weight'][0, 0] = .5
        measured = view_heights(d, [960, 540])
        self.assertEqual(set(measured['views']), {'near', 'side'})
        self.assertAlmostEqual(measured['views']['side']['ray_ear_p90_m'], 1.525)
        pair, = measured['simultaneous']
        self.assertEqual(pair['joints'], list(range(1, 17)))
        self.assertAlmostEqual(pair['height_delta_m'][3], -.05)
        d['body'][:, :, :2] += .5
        self.assertEqual(measured['simultaneous'], view_heights(d, [960, 540])['simultaneous'])
        d['camera_R'][1] = d['camera_R'][0]
        self.assertFalse(view_heights(d, [960, 540])['simultaneous'])

    def test_adjacent_cut_extrapolates_only_observed_fixed_views(self):
        from ice.validation import _adjacent
        n = 6
        names = np.repeat(['near', 'side'], 3)
        eye = np.repeat([[0., 0., 1.], [-3., 3., 1.]], 3, axis=0)
        # Deliberate 5 cm vertical offset. The two cameras have different
        # slopes on their own sides of the cut but target the same plan point.
        frames = np.arange(n)
        slopes = np.repeat([.042, -.027], 3)
        z = np.repeat([1.5, 1.55], 3)+slopes*(frames-2.5)
        rays = np.stack([np.zeros(n), np.full(n, 3.), z], axis=1)-eye
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        rays = np.repeat(rays[:, None], 3, axis=1)
        weight = np.ones((n, 3))
        weight[0, 0] = weight[-1, 2] = .64
        def test(idx=frames, u=frames):
            return _adjacent(idx, u, names, eye, rays, weight)
        rec, = test()
        self.assertEqual(rec['joints'], [1])
        self.assertEqual(rec['u'], [2, 3])
        self.assertAlmostEqual(rec['height_delta_m'][0], -.05, delta=.001)
        gap = frames+(frames >= 3)
        self.assertFalse(test(u=gap))
        self.assertFalse(test(idx=gap))
        eye[-1, 0] += .001
        self.assertFalse(test())

    def test_seated_contact_allows_pelvic_roll_and_unconstrained_exit(self):
        from ice.reconcile import seated_gap
        x = torch.zeros((4, 25, 3), dtype=torch.double)
        x[:, 11:13, 2] = torch.tensor([[.21, .10], [.16, .25], [.03, .09], [.31, .32]])
        x.requires_grad_(True)
        gap = seated_gap(x, torch.arange(3), 1.)
        np.testing.assert_allclose(gap.detach(), [0., .035, .031], atol=1.e-7)
        gap.sum().backward()
        np.testing.assert_equal(x.grad[:, 11, 2].numpy(), [0., 1., -1., 0.])
        self.assertFalse(x.grad[:, 12].any())

    def test_low_support_knee_does_not_override_observed_steel(self):
        from unittest.mock import patch
        from ice.correct import knee_contacts
        n = 52
        x, _, _ = standing(n)
        x[:, 13:15, 2] = .062
        x[:, 15:17] = [.34, 0., .07]
        ids = np.arange(n)
        clock = grid(n).shifted(26, -1)
        c = Record(valid=np.ones(n, bool), ids=ids)
        m = Record(flight=np.zeros(n), support=np.full(n, -1))
        t = Record(rate=50, pts=ids/50.)
        m.support[18:22] = 0
        with patch('ice.correct.review_file', return_value=dict(observed_support=[[26, 34, 'L']])):
            knee = knee_contacts(c, m, t, Record(xyz=x, scale=1.), clock)
        self.assertFalse(knee[18:22, 0].any())
        self.assertFalse(knee[25:35, 0].any())
        self.assertTrue((knee[8:42, 1] > .5).all())

    def test_pool_weights_films_instead_of_exposure_counts(self):
        from ice.batch.segments import pool
        from ice.skeleton import LENGTHS
        def member(name, scale, count):
            return dict(clip_sha256=name, scale=scale, stance_legs=count,
                        lengths={k:v*scale for k,v in LENGTHS.items()})
        a, b = member('one', .99, 200), member('two', 1.01, 3100)
        scale, lengths, ratio = pool([a, b])
        self.assertAlmostEqual(scale, 1.)
        self.assertAlmostEqual(ratio, 1.)
        self.assertAlmostEqual(lengths['tibia'], LENGTHS['tibia'])
        with self.assertRaises(ValueError):
            pool([a, a])
        with self.assertRaises(ValueError):
            pool([a, member('bad', 1.24, 200)])
        with self.assertRaises(ValueError):
            pool([a, member('bad', 1.01, 0)])

    def test_static_camera_transform_has_identity_and_scales_focal(self):
        from ice.batch.static_survey import camera, gauge, FIXED
        c = np.array([[.15, .07, .01, np.log(2400.), -.01],
                      [-.35, .16, -.02, np.log(1600.), -.04]])
        for key in FIXED:
            np.testing.assert_allclose(camera(key, c, np.zeros(10)), c)
            coeff = np.zeros(10)
            coeff[4] = .03
            ray, factor = gauge(key, c[:, :2], coeff)
            r = camera(key, c, coeff)
            np.testing.assert_allclose(r[:, :2], ray)
            np.testing.assert_allclose(factor, 1.03)
            np.testing.assert_allclose(np.exp(r[:, 3])*factor, np.exp(c[:, 3]))

    def test_panel_split_holds_out_both_reference_time_and_wall_band(self):
        from ice.batch.static_survey import panel_ties
        times = np.arange(8)*10
        def row(s, pts, x, shift=0.):
            return [x, 14., .7, 0., .1, s, .7, shift, 0., pts]
        rows = np.array([row(.3, 0, 2.), row(.3, 40, 4.), row(.3, 10, 201.),
                         row(1.1, 30, 300.), row(1.1, 10, 5.), row(1.1, 60, 7.),
                         row(1.1, 60, 100., .4)])
        self.assertEqual(panel_ties(rows,times)[0,0], 3.)
        self.assertEqual(panel_ties(rows,times,test=True)[0,0], 6.)
        with self.assertRaisesRegex(ValueError, 'independent'):
            panel_ties(rows[:-2],times,test=True)
        with self.assertRaisesRegex(ValueError, 'controls'):
            panel_ties(rows,times[:5])

    def test_blue_gradient_is_subpixel_and_rejects_flat_or_clipped_edges(self):
        from ice.batch.static_survey import blue_transition
        strips = np.zeros((3,55,3),np.uint8)
        strips[0,:34,0] = 150
        strips[1,:,0] = 150
        strips[2,:41,0] = 150
        peak = blue_transition(strips)
        self.assertAlmostEqual(peak[0,0], 3.5)
        np.testing.assert_array_equal(peak[:,1], [1,0,0])

    def test_lip_holdout_recovers_base_to_top_and_rejects_training_columns(self):
        from ice.ptz import project
        from ice.batch.static_survey import rim_height, rim_columns
        cam = np.tile([0., 0., 0., np.log(3500.), 0.], (5, 1))
        eye = np.tile([0., -20., 3.], (5, 1))
        foot = np.c_[np.arange(-2, 3), np.full(5, 15.), np.zeros(5)]
        base = project(foot, cam, eye)
        top = project(foot + [0., 0., 1.2], cam, eye)
        pix = np.c_[np.arange(5), base, top[:, 1]]
        _, z = rim_height(pix, cam, eye, [60., 30., 8.], 0.)
        np.testing.assert_allclose(z, 1.2, atol=1.e-9)
        sample = dict(main=np.zeros((1, 11)), height=np.arange(.84, 1.51, .002))
        with self.assertRaisesRegex(ValueError, 'Training column'):
            rim_columns(sample, 'main')

    def test_static_holdout_uses_two_elevations_and_one_plan_intersection(self):
        from ice.batch.static_survey import height_errors
        left = np.array([0., -20., 5.])
        right = np.array([20., 0., 5.])
        def info(delta):
            return dict(cameras=dict(main=dict(center_m=left+[0., 0., delta]),
                                     right=dict(center_m=right)),
                        static_adjustment=dict(coefficients=dict(main=np.zeros(10),
                                                                 right=np.zeros(10))))
        def sight(c, x):
            d = np.array([x, 0., 1.])-c
            return np.arctan2(d[0], d[1]), np.arctan2(-d[2], norm(d[:2]))
        pairs = np.array([[*sight(left, x), *sight(right, x), .94] for x in (0., .13, .13)])
        # The zero-azimuth cell trains. Duplicates in the held-out cell
        # provide only one independent check.
        row = height_errors(info(.040), info(0.), {'right': pairs})['right']
        self.assertEqual(row['n'], 1)
        self.assertAlmostEqual(row['before']['signed_m'], .04, places=6)
        self.assertAlmostEqual(row['after']['p90_m'], 0., places=6)

    def test_continuous_sweep_sees_two_clear_frames_crossing(self):
        from ice.separation import _constraints
        q = np.array([[[-.10, 0., 0.], [.12, 0., 0.]],
                      [[.10, 0., 0.], [-.12, 0., 0.]]])
        pairs = np.array([0]), np.array([1]), np.array([.04])
        rows = list(_constraints(q, q+[0., .15, 0.], pairs, np.array([0])))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][3], .5, places=3)
        same = q[[0, 0]]
        self.assertFalse(list(_constraints(same, same+[0., .15, 0.], pairs, np.array([0]))))

    def test_cached_fit_skips_inference_and_reconciles_before_hands(self):
        from ice.batch.pipeline import commands, cached_fit
        fit = cached_fit(commands()['fit'])
        self.assertLess(fit.index('ice.reconcile'), fit.index('ice.hands fit9 hands'))
        self.assertLess(fit.index('ice.reconcile'), fit.index('ice.ablate fit9 ev8 no_steel'))
        for step in ('ice.hmr', 'ice.rtm', 'ice.vit', 'ice.bootviews',
                     'ice.appearance', 'ice.mask', 'ice.blade'):
            self.assertFalse(any(command.startswith(step) for command in fit))

    def test_presentation_changes_do_not_invalidate_fitted_geometry(self):
        from ice.batch.pipeline import commands, publication_hashes, solver_hashes
        fit = solver_hashes()
        for stage in ('export', 'audit'):
            publish = publication_hashes(commands()[stage])
            self.assertIn('ice.continuation', publish)
            self.assertIn('ice.scene', publish)
            self.assertNotIn('continuation', fit)
            self.assertNotIn('ice.hmr', publish)
            self.assertIn('ice.batch.qa' if stage == 'audit' else 'tests.scene', publish)

    def test_publish_requires_current_solver_and_segment_pool(self):
        from ice.batch.pipeline import matches_fit, solver_hashes
        pool = 'annotations/segment_pool.json'
        inputs = {'work/cameras.npz': 'same', pool: 'shared', 'cut_review': {'sha256': 'clip'}}
        saved = {'work/cameras.npz': 'same', pool: 'shared', 'solver': solver_hashes()}
        fit = dict(params=dict(inputs=saved, commands=['ice.reconcile']),
                   completed=[dict(step='ice.reconcile')])
        self.assertTrue(matches_fit(fit, inputs))
        self.assertFalse(matches_fit(fit, dict(inputs, **{pool: 'changed'})))
        self.assertFalse(matches_fit(fit, {k: v for k, v in inputs.items() if k != pool}))
        self.assertFalse(matches_fit(dict(fit, completed=[]), inputs))
        saved['solver']['reconcile'] = 'older'
        self.assertFalse(matches_fit(fit, inputs))
        del saved['solver']
        self.assertFalse(matches_fit(fit, inputs))

    def test_two_clear_signs_correct_timing_but_do_not_override_conflicts(self):
        from ice.reconcile import directional_windows
        for rate in (25, 50):
            n = 2*rate
            measured = np.full((n, 2), .17)
            estimated = measured.copy()
            measured[rate:, 1] = -.17
            estimated[rate-rate//4:, 1] = -.17
            valid = np.ones_like(measured, bool)
            shots = np.zeros(n, int)
            def detected():
                return list(directional_windows(measured, estimated, valid, valid, shots, rate))
            side, a, b, _ = detected()[0]
            self.assertEqual(side, 1)
            self.assertEqual(b-a, rate//4)
            # A camera switch is not continuous evidence of a toe turn.
            shots[rate:] = 1
            self.assertFalse(detected())
            shots[:] = 0
            valid[rate:] = False
            self.assertFalse(detected())
            valid[:] = True
            # A front-to-back-to-front detector error during a single glide.
            measured[rate:, 1] = .17
            self.assertFalse(detected())

    def test_joined_skate_and_shin_share_a_side(self):
        from ice.reconcile import _key
        for left in (10, 12, 14):
            for right in (11, 13, 15):
                self.assertEqual(_key(left, right, True), (10, 11, 1.))
                self.assertEqual(_key(right, left, True), (10, 11, -1.))
        self.assertNotEqual(_key(5, 7, True)[:2], (10, 11))

    def test_upright_region_includes_transitions_and_allows_flexion(self):
        import torch
        from ice.reconcile import upright_region
        angle = np.deg2rad([0., 15., 18., 5.])
        knee = np.deg2rad([[55., 0.], [23., 40.], [5., 5.], [29., 50.]])
        def axes(a):
            return torch.as_tensor(np.stack((np.sin(a), np.zeros_like(a), np.cos(a)), axis=-1))
        r = Record(chest=axes(angle)*.42, pelvis=torch.zeros(4, 3),
                   femur=axes(knee), calf=axes(knee*0))
        self.assertEqual(upright_region(r).tolist(), [True, True, False, False])

    def test_interlocked_elbows_need_wrist_order_and_observed_depth_swap(self):
        from ice.depth import swapped_limbs, crossing_seed
        from ice.skeleton import turn
        n, k = 45, 22
        x = np.zeros((n, 25, 3))
        x[:, 5, 1] = .16
        x[:, 6, 1] = -.16
        x[:, 9, 2] = -.15
        initial = x.copy()
        x[k+1:, 7, 0] = .34
        good, zero = np.ones(n, bool), np.zeros(n, int)
        shots = zero.copy()
        yaw = np.arange(n)*1.7

        def find(y):
            return list(swapped_limbs(turn(y, yaw), turn(initial, yaw), good, shots, zero, zero,
                                        np.zeros((n, 2)), [(k, 2, 3)], 25, 1.))

        self.assertFalse(find(initial))
        area, t, kind, side = find(x)[0]
        self.assertEqual((t, kind, side), (k, 'arm crossing', 1))
        raw = np.zeros((n, 21, 3))
        raw[:, 7, 2] = x[:, 9, 2]
        candidate, order = crossing_seed(raw, raw.copy(), area, k, kind, side, 25, 1.)
        self.assertFalse(order)
        self.assertGreater(candidate[k-area[0], 6, 2], candidate[k-area[0], 5, 2])
        np.testing.assert_array_equal(candidate[:, 7:], raw[area, 7:])
        np.testing.assert_array_equal(candidate[[0, -1]], raw[area[[0, -1]]])
        good[k+1] = False
        self.assertFalse(find(x))
        good[k+1] = True
        shots[k+1:] = 1
        self.assertFalse(find(x))
        shots[:] = 0
        x[:, 9, 2] = 0.
        self.assertFalse(find(x))

    def test_one_foot_crossing_keeps_anchored_boot_and_excludes_spins(self):
        from ice.depth import swapped_limbs, crossing_seed
        n, k = 60, 30
        x = np.zeros((n, 25, 3))
        x[:, 11, 1] = .2
        x[:, 13, 1] = .12
        initial = x.copy()
        x[k+1:, 13, 0] = .30
        load = np.zeros((n, 2))
        spin = np.zeros(n, int)
        load[:, 0] = 1.

        def find():
            return list(swapped_limbs(x, initial, np.ones(n, bool), np.zeros(n), np.zeros(n),
                                        spin, load, [(k, 8, 11)], 50, 1.))

        area, t, kind, side = find()[0]
        self.assertEqual((t, kind, side), (k, 'support crossing', 1))
        raw = np.zeros((n, 21, 3))
        raw[:, [13, 17, 19], 0] = .17
        ref = np.zeros_like(raw)
        ref[:, 9, 1] = .10
        candidate, order = crossing_seed(raw, ref, area, k, kind, side, 50, 1.)
        self.assertTrue(order)
        np.testing.assert_array_equal(candidate[:, [13, 17, 19]], raw[area][:, [13, 17, 19]])
        self.assertLess(candidate[k-area[0], 14, 1], -.09)
        spin[k] = 1
        self.assertFalse(find())
        spin[:] = 0
        load[:, 1] = 1
        self.assertFalse(find())

    def test_crossed_free_leg_uses_consistent_knee_and_ankle_depth(self):
        from ice.depth import swapped_limbs
        from ice.skeleton import turn
        for rate in (25, 50):
            n, k = 2*rate, rate
            yaw = np.linspace(-1.2, 2.4, n)
            for sign in (-1, 1):
                x = np.zeros((n, 25, 3))
                x[:, 11, 1] = .17
                x[:, 13, :2] = [.09*sign, .03]
                x[:, 15, :2] = [.24*sign, -.08]
                prior = x.copy()
                x[k+1:, [13, 15], 0] = -.29*sign
                load = np.zeros((n, 2))
                load[:, int(sign < 0)] = 1.
                valid, shots, flight, spin = np.ones(n, bool), np.zeros(n), np.zeros(n), np.zeros(n)

                def find():
                    return list(swapped_limbs(turn(x, yaw), turn(prior, yaw), valid, shots,
                                              flight, spin, load, [(k, 8, 11)], rate, 1.))

                (area, t, kind, side), = find()
                self.assertEqual((t, kind, side), (k, 'stride crossing', int(sign < 0)))
                # Contradictory depth, ordinary changes of direction and
                # unobserved flanks cannot trigger this proposal.
                prior[:, 13, 0] *= -1
                self.assertFalse(find())
                prior[:, 13, 0] *= -1
                x[k+1:, 13, 0] *= -1.7
                self.assertFalse(find())
                x[k+1:, 13, 0] /= -1.7
                valid[k-1] = False
                self.assertFalse(find())
                valid[k-1] = True
                load[:] = 1.
                self.assertFalse(find())

    def test_transfer_needs_observed_crossing_and_opposite_support_on_each_flank(self):
        from ice.depth import swapped_limbs
        for rate in (25, 50):
            n, k = rate*2, rate
            half = round(.13*rate)
            for side in (0, 1):
                sign = 1-2*side
                x, _, _ = standing(n)
                x[:, [13, 15], 0] = x[:, [14, 16], 0]+sign*np.array([.07, .16])
                prior = x.copy()
                x[k+1:, [13, 15], 0] -= .31*sign
                angle = np.linspace(-2., 2., n)
                valid, dropped = np.ones(n, bool), np.zeros(n, bool)
                flight, spin, shots = np.zeros((3, n), int)
                load = np.ones((n, 2))
                load[:k-half, side] = 0.
                load[k+half+1:, 1-side] = 0.

                def match():
                    return list(swapped_limbs(turn(x, angle), turn(prior, angle), valid, shots,
                                              flight, spin, load, [(k, 10, 11)], rate, 1.,
                                              missing=dropped))

                (_, hit, kind, front), = match()
                self.assertEqual((hit, kind, front), (k, 'stride crossing', side))
                valid[k-2] = False
                self.assertFalse(match())  # uncalibrated is different from skipped
                dropped[k-2] = True
                self.assertEqual(len(match()), 1)
                shots[k+2:] += 1
                self.assertFalse(match())
                shots[:] = 0
                load[:] = 1.
                self.assertFalse(match())
                load[:k-half, side] = load[k+half+1:, 1-side] = 0.
                valid[k-2], dropped[k-2] = True, False
                valid[k+1], dropped[k+1] = False, True
                self.assertFalse(match())
                valid[k+1], dropped[k+1] = True, False
                prior[:, 13, 0] = prior[:, 14, 0]-.07*sign
                self.assertFalse(match())

    def test_half_turn_restart_is_limited_to_observed_folded_hips(self):
        from ice.reconcile import folded_knee, fold_distance
        from ice.rig import Rig, encode
        n = 7
        x, f, up = standing(n)
        for side in (0, 1):
            x, f, up = standing(n)
            knee = x[:, 13+side] = x[:, 11+side]+[0., .008, .38]
            x[:, 15+side] = knee+.38*UP
            f[:, side, 0] = -1.
            x[2, 13+side, 1] += .03  # outside the ambiguous region
            x[3, 13+side, 1] -= .008  # exact half-turn already resolved
            f[4, side, 0] = 1.  # no safe alternative
            measured = np.array([True, False, True, True, True, True, True])
            angle = np.linspace(-2., 2., n)
            x, f = turn(x, angle), turn(f, angle)
            ids, leg, correction = folded_knee(x, f, measured)
            np.testing.assert_array_equal(ids, [0, 5, 6])
            np.testing.assert_array_equal(leg, side)
            lengths = norm(x[:, 11:13]-x[:, 13:15])
            x[ids, 13+leg] += correction
            np.testing.assert_allclose(norm(x[:, 11:13]-x[:, 13:15]), lengths)
            self.assertLess(norm(correction).max(), .009)
            np.testing.assert_allclose(axial.outward(x, f)[ids, side], 0., atol=.001)
            rig = Rig(1., torch.as_tensor)
            rig(torch.as_tensor(encode(x, f, up, 1.)), torch.zeros(n, 3))
            np.testing.assert_allclose(fold_distance(rig)[ids, side].numpy(), 0., atol=.0001)

    def test_landing_shortfall_requires_a_sustained_reach_and_both_crossings(self):
        from ice.depth import landing_windows
        for rate in (25, 50):
            for leg in (0, 1):
                n, k = 2*rate, rate
                x, _, _ = standing(n)
                off = 15+leg
                x[:, off, 0] = .15
                x[k:k+2, off, 0] = [.07, -.04]
                x[k:k+2, off, 1] = x[k, 16-leg, 1]+np.array([-.08, .04])
                prior = x.copy()
                prior[:, off, 0] = .41
                valid = np.ones(n, bool)
                shots = np.zeros(n)
                flight = np.arange(n) < k-round(.20*rate)
                load = np.ones((n, 2))
                load[:, leg] = 0.

                def detect():
                    return list(landing_windows(x, prior, valid, shots, flight, load,
                                                [(k, 10, 11)], rate, 1.))

                (_, hit, side, _), = detect()
                self.assertEqual((hit, side), (k, leg))
                x[k+1, off, 1] -= .14
                self.assertFalse(detect())
                x[k+1, off, 1] += .14
                x[k+1, off, 0] = .03
                self.assertFalse(detect())
                x[k+1, off, 0] = -.40
                self.assertFalse(detect())
                x[k+1, off, 0] = -.04
                prior[:k-1, off, 0] = .13
                self.assertFalse(detect())

    def test_aerial_crossing_follows_either_wrap_without_exchanging_joint_ids(self):
        from ice.depth import swapped_limbs, crossing_seed
        n, k = 43, 21
        for sign in (-1, 1):
            x = np.zeros((n, 25, 3))
            x[:, 11, 1] = .16
            x[:, 13, 0] = x[:, 15, 0] = .08*sign
            prior = x.copy()
            x[k+1:, 13, 0] -= .4*sign
            trials = list(swapped_limbs(x, prior, np.ones(n, bool), np.zeros(n), np.ones(n),
                                         np.zeros(n), np.zeros((n, 2)), [(k, 10, 11)], 25, 1.))
            area, t, kind, side = trials[0]
            self.assertEqual((t, kind, side), (k, 'flight crossing', int(sign < 0)))
            raw = np.zeros((n, 21, 3))
            raw[:, 9, 1] = .16
            candidate, order = crossing_seed(raw, raw, area, k, kind, side, 25, 1.)
            self.assertFalse(order)
            pose = candidate[k-area[0]]
            self.assertGreater(sign*(pose[13, 0]-pose[14, 0]), .11)
            np.testing.assert_allclose(pose[13]+pose[14], 0.)

    def test_bracketed_boot_depth_needs_agreeing_flanks_and_support(self):
        from ice.depth import bracketed_crossings
        from ice.skeleton import turn
        n, k = 92, 46
        yaw = .08*np.arange(n)
        x = np.zeros((n, 25, 3))
        x[:, 11, 1] = .18
        x[:, 15, 0] = -.15
        ref = x.copy()
        x[k:k+3, 15, 0] = .16
        q, flight = np.ones((n, 2)), np.zeros(n, int)
        valid, shots = np.ones(n, bool), np.zeros(n, int)
        rows = [(k-1, 11, 14), (k+2, 12, 13)]

        def trials():
            return list(bracketed_crossings(turn(x, yaw), turn(ref, yaw), valid, shots,
                                             flight, np.zeros(n), q, rows, 50, 1.))

        (_, mid, _, side), = trials()
        self.assertEqual((mid, side), (k, 1))
        shots[k+4:] = 1
        self.assertFalse(trials())
        shots[:] = 0
        q[:, 1] = 0.
        self.assertFalse(trials())
        flight[:k-4] = 1
        self.assertEqual(trials()[0][-1], 1)
        ref[:k-4, 15, 0] *= -1.
        self.assertFalse(trials())
        x[k+6:, 15, 0] *= -1.
        q[:, 1] = 1.
        self.assertFalse(trials())

    def test_ankles_on_release_can_cross_without_a_knee_discontinuity(self):
        from ice.depth import swapped_limbs, crossing_seed
        for rate in (25, 50):
            n, k = 2*rate, rate
            x = np.zeros((n, 25, 3))
            x[:, 11, 1] = .18
            x[:, 15, 0] = .20
            prior = x.copy()
            x[k+1:, 15, 0] = -.28
            flight = np.zeros(n, int)
            flight[:k-round(.16*rate)] = 1
            load = np.zeros((n, 2))
            load[flight == 0, 1] = 1.
            valid = np.ones(n, bool)

            def find():
                return list(swapped_limbs(x, prior, valid, np.zeros(n), flight, np.zeros(n),
                                            load, [(k, 11, 14), (k, 13, 14)], rate, 1.))

            (area, t, kind, side), = find()
            self.assertEqual((t, kind, side), (k, 'landing crossing', 0))
            raw = np.zeros((n, 21, 3))
            raw[:, 9, 1] = .18
            seed, planes = crossing_seed(raw, raw, area, k, kind, side, rate, 1.)
            self.assertEqual(planes[-1][0], k)
            self.assertGreater(seed[k-area[0], 13, 0], .07)
            np.testing.assert_array_equal(seed[area > k+1], raw[area[area > k+1]])
            np.testing.assert_allclose(planes[-1][-1], [1., 0., 0.])
            flight[:] = 0
            self.assertEqual(find()[0][2], 'stride crossing')
            prior[:] = x
            self.assertFalse(find())
            prior[:, 15] = 0.
            self.assertFalse(find())

    def test_rotating_wrap_uses_instantaneous_half_step_axes(self):
        from ice.depth import crossing_seed
        from ice.skeleton import turn
        yaw = np.arange(15)*np.pi/3
        raw = np.zeros((15, 21, 3))
        raw[:, 9, 1] = .18
        initial = turn(raw, yaw)
        for side in range(2):
            _, planes = crossing_seed(initial, initial, np.arange(15), 7,
                                       'flight crossing', side, 25, 1., signed=True)
            self.assertTrue(planes)
            for k, i, j, gap, direction in planes:
                phi = .5*(yaw[k]+yaw[k+1])
                expected = (1-2*side)*np.array([np.cos(phi), np.sin(phi), 0.])
                np.testing.assert_allclose(direction, expected, atol=1.e-10)

    def test_landing_depth_needs_flight_one_load_and_independent_mismatch(self):
        from ice.depth import landing_windows, landing_seed
        from ice.rig import encode
        n = 61
        x, f, up = standing(n)
        x[:, 15, 0] = -.05
        prior = x.copy()
        prior[:, 15, 0] = .24
        valid = np.ones(n, bool)
        shots = np.zeros(n, int)
        load = np.tile([.03, .98], (n, 1))
        flight = np.arange(n) < 21
        rows = [(30, 10, 11)]
        def windows(y):
            return list(landing_windows(x, y, valid, shots, flight, load, rows, 50, 1.))
        (area, k, side, direction), = windows(prior)
        self.assertEqual(side, 0)
        raw = encode(x, f, up, 1.)
        seed = landing_seed(raw, x, prior, f, up, area, k, side, direction, 50, 1.)
        np.testing.assert_array_equal(seed[:, 14], raw[area, 14])
        np.testing.assert_array_equal(seed[:, :11], raw[area, :11])
        self.assertGreater(seed[k-area[0], 13, 0], .2)
        self.assertFalse(windows(x))
        load[:] = 1.
        self.assertFalse(windows(prior))
        load[:, 0] = .03
        shots[27:] = 1
        self.assertFalse(windows(prior))
        shots[:] = 0
        flight[:] = False
        self.assertFalse(windows(prior))

    def test_slide_requires_sustained_rail_extent_and_independent_tip_order(self):
        from ice.depth import heel_evidence
        for rate in (25, 50):
            n = rate
            ankle = np.full((n, 2), 340.)
            px = np.full(n, 350.)
            rail = np.broadcast_to(ankle[:, None], (n, 2, 2)).copy()
            t = np.arange(n)/rate
            support = t >= .12
            above = t > .53
            extended = t > .50
            visible = (t >= .38) & (t < .80)
            rail[visible] += [[-5., 37.], [5., -37.]]
            rail[1::2] = rail[1::2, ::-1]
            def detect():
                return list(heel_evidence(rail, ankle, px, support, above, extended, rate))
            (i, hits, w, line, dx), = detect()
            np.testing.assert_array_equal(i, np.flatnonzero(support))
            np.testing.assert_array_equal(hits, np.flatnonzero(visible))
            self.assertAlmostEqual(dx, -10./350.)
            np.testing.assert_allclose(line, 340.)
            self.assertEqual(w[0], 0.)
            self.assertEqual(w[-1], 1.)
            above[:] = False
            self.assertFalse(detect())
            above[:] = extended
            support[:] = False
            self.assertFalse(detect())
            support[:] = True
            rail[:, :, 1] = 340.
            rail[n//2, :, 1] += [35., -35.]
            self.assertFalse(detect())

    def test_low_slide_recovers_weak_depth_only_before_an_unregistered_cut(self):
        from ice.depth import slide_depth
        for rate in (25, 50):
            n, cut = 2*rate, rate
            x, _, _ = standing(n)
            t = (np.arange(n)-cut)/rate
            x[:, :, 2] -= .65
            # A perspective-ambiguous terminal rebound in the optical axis.
            q = -.5*2.8*(t+.09)**2
            x[:, :, 0] += q[:, None]
            valid = t <= 0.
            shot = (~valid).astype(int)
            eye = np.broadcast_to([40., .2, 1.5], (n, 3)).copy()
            supported = valid.copy()
            def fit():
                return slide_depth(x, eye, valid, shot, supported, rate, 1.)
            idx, delta = fit()
            self.assertEqual(idx[-1], cut)
            self.assertTrue(valid[idx].all())
            np.testing.assert_allclose(delta[0], 0.)
            self.assertGreater(norm(delta[-1]), .01)
            self.assertTrue((np.diff(q[idx]+delta[:, 0]) > 0.).all())
            # Neither the closeup nor inferred world motion may enter this fit.
            x[~valid] += 12.
            np.testing.assert_allclose(fit()[1], delta)
            # The same apparent reversal from a side view has resolved
            # parallax. A cut inside the stencil or broken support also fails.
            eye[:, :2] = [.2, 40.]
            self.assertIsNone(fit())
            eye[:, :2] = [40., .2]
            shot[cut-3] = 2
            self.assertIsNone(fit())
            shot[cut-3] = 0
            supported[cut-2] = False
            self.assertIsNone(fit())
            supported[cut-2] = True
            valid[:] = True
            self.assertIsNone(fit())
            valid[:] = t <= 0.
            x[:, :, 0] += t[:, None]
            self.assertIsNone(fit())

    def test_kneel_anchor_is_measured_and_preserves_pelvis_motion(self):
        from ice.depth import settled_anchors, settled_seed
        n = 120
        ids = np.arange(n)
        seen = ids < 73
        slide = np.ones((n, 2), bool)
        errors = np.zeros((n, 4))
        errors[60:, 3] = .26
        weight = np.full_like(errors, .81)
        def find():
            return list(settled_anchors(ids, seen, np.zeros(n), [(60, 119)], slide,
                                        [(59, 8, 11)], errors, weight, 50, 1.))
        (k, hold, measured), = find()
        self.assertLess(k, 59)
        self.assertTrue(seen[measured].all())
        self.assertEqual(hold[-1], n-1)
        raw = np.zeros((n, 21, 3))
        raw[:, 9:15, 0] = ids[:, None]*.01
        raw[:, 14, 0] -= .16
        raw[60:, 14, 0] += .21
        region, seed = settled_seed(raw, k, hold, 50)
        np.testing.assert_allclose(seed[:, 9:11], raw[region, 9:11])
        np.testing.assert_allclose(seed[-1, 14, 0], raw[-1, 10, 0]-.16)
        weight[60:, 3] = .22
        self.assertFalse(find())
        weight[:] = .85
        slide[:, 0] = False
        self.assertFalse(find())

    def test_double_hold_requires_both_skates_single_support_and_a_turn(self):
        from ice.reconcile import double_holds
        n = 32
        held = np.ones((n, 2), bool)
        seen = np.ones(n, bool)
        turn_label = np.ones(n, int)
        load = np.tile([.08, .98], (n, 1))
        phase = np.linspace(1., 1.+3.*np.pi, n)
        def found():
            return list(double_holds(held, seen, turn_label, load, phase, 50))
        (ids, free), = found()
        np.testing.assert_array_equal(ids, np.arange(n))
        self.assertEqual(free, 0)
        for signal in (held[:, 1], seen, turn_label):
            signal[n//2] = 0
            self.assertEqual(found(), [])
            signal[n//2] = 1
        load[:, 0] = .8
        self.assertEqual(found(), [])
        load[:, 0] = .08
        phase *= .25
        self.assertEqual(found(), [])

    def test_folded_leg_initializer_rejects_transient_depth_and_preserves_arms(self):
        from ice.reconcile import folded_seed
        n = 40
        area = np.arange(4, n-4)
        ids = np.arange(8, n-8)
        phase = np.linspace(-.2, 3.*np.pi, n)
        base = np.random.default_rng(12).standard_normal((21, 3))*.1
        truth = turn(np.broadcast_to(base, (n, 21, 3)), phase)
        raw = truth.copy()
        raw[13:19, 14, :2] += [.15, -.14]
        raw[13:19, 18] *= -1
        raw[6:11, 15] += .12
        raw[area[0], 14] += .05
        estimated = folded_seed(raw, phase, area, ids)
        np.testing.assert_allclose(estimated[ids-area[0], 14], truth[ids, 14], atol=1.e-9)
        np.testing.assert_allclose(estimated[ids-area[0], 18], truth[ids, 18], atol=1.e-9)
        np.testing.assert_array_equal(estimated[:, 15:17], raw[area, 15:17])
        np.testing.assert_array_equal(estimated[:, :9], raw[area, :9])
        np.testing.assert_array_equal(estimated[0], raw[area[0]])

    def test_paired_pivot_needs_both_shoes_weak_steel_and_a_change_of_sense(self):
        from ice.reconcile import paired_windows
        for rate in (25, 50):
            n, a, b = 4*rate, rate, 2*rate
            _, f, _ = standing(n)
            f[a:, 0, 0], f[b:, 1, 0] = -1., -1.
            model = f[..., 0]*.13
            dx = model.copy()
            dx[a:b, 1] *= -1.
            seen = np.ones((n, 2), bool)
            steel = np.zeros_like(dx)
            valid, shot, take = np.ones(n, bool), np.zeros(n, int), np.arange(n)
            velocity = np.broadcast_to([2., 0.], (n, 2, 2))
            def candidates():
                return list(paired_windows(dx, model, seen, steel, valid, shot, take,
                                           rate, f, velocity))
            (side, ids, _), = candidates()
            self.assertEqual(side, 1)
            np.testing.assert_array_equal(ids, np.arange(a, b))
            # Direct observation of a spread eagle outweighs foot keypoints.
            steel[a:b, 1] = .8
            self.assertFalse(candidates())
            steel[:] = 0.
            seen[a:b, 0] = False
            self.assertFalse(candidates())
            seen[:] = True
            take[b:] += 1
            self.assertFalse(candidates())
            take[b:] -= 1
            shot[a:] += 1
            self.assertFalse(candidates())
            shot[:] = 0
            f[b:, 1, 0] = 1.
            self.assertFalse(candidates())

    def test_glide_switch_requires_two_travel_senses_and_trusted_toes(self):
        from ice.reconcile import glide_switches, seed_switch
        from ice.rig import encode
        for rate in (25, 50):
            n, j = 4*rate, 2*rate
            x, f, up = standing(n)
            f[j:, 1, 0] = -1.
            x[..., 0] = np.arange(n)[:, None]*2./rate
            rails = np.repeat(x[:, 15:17, None], 2, axis=2)
            screen = np.broadcast_to([1., 0., 0.], (n, 3))
            shots = np.zeros(n, int)
            seen = np.ones((n, 2), bool)
            model = f[..., 0].copy()*.15
            image = model.copy()
            k = j-round(.22*rate)
            image[k:, 1] = -.16
            def cases():
                return list(glide_switches(image, model, seen, np.ones_like(seen), shots,
                                            rate, rails, f, screen))
            case, = cases()
            side, old, exposure, locked, travel, sense = case
            self.assertEqual((side, old, exposure, sense), (1, j-.5, k-.5, -1.))
            self.assertLess(locked.min(), k)
            self.assertGreater(locked.max(), k)
            raw = encode(x, f, up, 1.)
            proposed = raw.copy()
            indices = np.arange(k-rate//3, j+rate//3)
            seed_switch(proposed, indices, side, old, exposure, travel, sense, rate)
            np.testing.assert_array_equal(proposed[:, 13:18], raw[:, 13:18])
            self.assertLess(proposed[j-1, 18, 0], -.12)
            np.testing.assert_allclose(norm(proposed[:, 18]), .136)
            seen[k:j, 1] = False
            self.assertFalse(cases())
            seen[:] = True
            shots[j:] = 1
            self.assertFalse(cases())
            shots[:] = 0
            f[:, 1, 0] = 1.
            self.assertFalse(cases())

    def test_crossing_refit_requires_a_new_error_on_a_visible_limb(self):
        from ice.reconcile import displaced
        before = np.tile([.012, .12, .02, .03], (2, 1))
        after = np.tile([.15, .13, .07, .13], (2, 1))
        weight = np.tile([.72, .8, .8, .22], (2, 1))
        bad = displaced(before, after, weight, np.array([True, False]))
        self.assertEqual(np.argwhere(bad).tolist(), [[0, 0]])

    def test_pelvis_restart_uses_body_axes_and_preserves_planted_ankles(self):
        from ice.reconcile import pelvis_restart
        from ice.rig import encode
        for hz in (25, 50):
            n = 2*hz
            raw = encode(*standing(n), 1.)
            angle = np.linspace(-np.pi, 3.*np.pi, n)
            valid = np.ones(n, bool)
            shots = np.zeros(n, int)
            spin = np.zeros(n, int)
            def propose(data):
                return pelvis_restart(turn(data, angle), angle, valid, shots, spin, hz)
            # Rotate the complete body onto its side. A vertical hip line
            # is consistent with this torso and must be left alone.
            side = raw[:, :, [0, 2, 1]].copy()
            side[:, :, 1] *= -1.
            self.assertFalse(propose(side)[1])
            initial = raw.copy()
            raw[hz, 9:11] = [[0., 0., .97], [0., 0., .79]]
            raw[hz, 13] += [.15, .06, 0.]
            fixed, affected = propose(raw)
            self.assertIn(hz, affected)
            np.testing.assert_allclose(fixed[:, 9:11], turn(initial, angle)[:, 9:11], atol=1.e-8)
            np.testing.assert_allclose(fixed[:, 13:15], turn(raw, angle)[:, 13:15], atol=1.e-8)
            spin[:] = 1
            np.testing.assert_allclose(propose(raw)[0], turn(initial, angle), atol=1.e-8)
            shots[hz+1:] = 1
            self.assertFalse(propose(raw)[1])
            shots[:] = 0
            valid[hz-1] = False
            self.assertFalse(propose(raw)[1])

    def test_missed_grip_penalty_stays_strong_for_an_isolated_outlier(self):
        from ice.hands import finger_shell
        rails = torch.tensor([[[-.1, 0., 0.], [.1, 0., 0.]]], dtype=torch.double)
        def force(distance, scale):
            x = torch.zeros((1, 21, 3), dtype=torch.double)
            x[:, 1:, 2] = distance
            x.requires_grad_(True)
            loss = finger_shell(x*scale, rails*scale, scale)
            loss.backward()
            return float(x.grad[:, 1:, 2].sum())
        self.assertAlmostEqual(force(.04, 1.), force(.04, 1.1), delta=.01)
        self.assertGreater(force(.04, 1.), 4.*force(.017, 1.))

    def test_spin_ankle_recovery_respects_camera_and_free_foot(self):
        from ice.reconcile import spin_sections
        n = 80
        bad = np.arange(30, 43)
        trusted, shots, spin = np.ones(n, bool), np.zeros(n, int), np.ones(n, int)
        load = np.tile([.05, .95], (n, 1))
        weight = np.ones_like(load)
        before = np.zeros_like(weight)
        before[bad, 0] = .34
        current = before*.6
        def ranges():
            return list(spin_sections(trusted, shots, spin, load, before, current, weight, 50., 1.))
        self.assertEqual(ranges(), [(0, 26, 46)])
        current[bad, 0] = .03
        self.assertFalse(ranges())
        current[bad, 0] = .20
        weight[:, 0] = .35
        self.assertFalse(ranges())
        weight[:, 0] = 1.
        load[35, 0] = .9
        self.assertFalse(ranges())
        load[:, 0] = 0.
        shots[36:] = 1
        self.assertFalse(ranges())
        shots[:] = 0
        trusted[36] = False
        self.assertFalse(ranges())
        trusted[:] = True
        spin[:] = 0
        self.assertFalse(ranges())

    def test_spinning_rays_recover_occluded_depth_and_keep_the_grip(self):
        from ice.reconcile import spin_depth, spin_leg_restart
        from ice.rig import encode
        for rate in (25., 50.):
            n = 50
            frames = np.arange(19, 32)
            time = (np.arange(n)-25.)/rate
            x, f, up = standing(n)
            x[:, 13] = [.25, .09, .59]
            x[:, 15] = [.62, .12, .51]
            x[:, 15, 1] += .15*time
            angle = time*17.
            x = turn(x, angle)+np.c_[time*.45, time*.56, time*0.][:, None]
            eye = np.tile([0., 18., 2.5], (n, 1))
            rays = x[:, 13:17]-eye[:, None]
            weight = np.ones((n, 4))
            shots = np.zeros(n, int)
            valid = np.ones(n, bool)
            spin = np.ones(n, int)
            # A second shot and a missing detection must contribute no depth.
            shots[:17] = 1
            rays[:17, :, 0] += 2.
            weight[25, 2] = 0.
            rays[25, 2] = [8., 0., 0.]
            bad = x.copy()
            bad[frames, 15, 1] -= .31
            bad[frames, 13, 1] -= .16
            def delta(ids, leg):
                pred = spin_depth(bad, angle, rays, eye, weight, valid, shots, spin, ids, leg, rate)
                return pred-bad[ids[:, None], [13+leg, 15+leg]]
            held = np.zeros((n, 2), bool)
            held[frames, 0] = True
            f[frames, 0] = [0., 1., 0.]
            data = encode(bad, f, up, 1.)
            result, ids = spin_leg_restart(data, angle, held, [(0, 18, 32)], delta)
            np.testing.assert_array_equal(ids, frames)
            self.assertLess(norm(result[frames, 13]-x[frames, 15]).max(), .04)
            self.assertLess(norm(result[frames, 11]-x[frames, 13]).max(), .02)
            unchanged = [k for k in range(21) if k not in (11, 13)]
            np.testing.assert_allclose(result[:, unchanged], data[:, unchanged], atol=1.e-8)
            np.testing.assert_array_equal(result[:19], data[:19])
            np.testing.assert_array_equal(result[32:], data[32:])
            weight[:] = 0.
            np.testing.assert_allclose(delta(frames, 0), 0., atol=1.e-8)

    def test_outer_twist_margin_keeps_turnout_and_corrects_inward_rotation(self):
        from ice.reconcile import twist_excess
        values = torch.tensor([-86., -53., 0., 110., 120.], requires_grad=True)
        excess = twist_excess(values*axial.DEG)/axial.DEG
        np.testing.assert_allclose(excess.detach().numpy(), [32., 0., 0., 0., 8.], atol=1.e-5)
        excess.square().sum().backward()
        np.testing.assert_allclose(values.grad.numpy(), [-64., 0., 0., 0., 16.], atol=2.e-5)

    def test_occluded_shin_order_requires_consistent_depth_and_support(self):
        from ice.reconcile import crossing_order
        x, _, _ = standing(24)
        cameras = np.tile([0., 18., 1.], (len(x), 1))
        valid = np.ones(len(x), bool)
        shots = np.zeros(len(x), int)
        q = np.tile([.05, .95], (len(x), 1))
        rows = [(9, 10, 11), (10, 10, 11), (17, 14, 11)]
        def order():
            return crossing_order(x, cameras, q, valid, shots, rows)
        planes = order()
        self.assertEqual([r[0] for r in planes], [8, 9, 10, 11])
        self.assertTrue(all(r[-1][1] > .99 for r in planes))
        cameras[:, 1] *= -1.
        self.assertTrue(all(r[-1][1] > .99 for r in order()))
        valid[10] = False
        self.assertFalse(order())
        valid[10] = True
        shots[10:] = 1
        self.assertFalse(order())
        shots[:] = 0
        q[:, 0] = 1.
        self.assertFalse(order())
        q[:, 0] = 0.
        cameras[:] = [18., 0., 1.]
        self.assertFalse(order())

    def test_single_support_knee_restart_is_local_and_rotates_with_pelvis(self):
        from ice.reconcile import leg_restart
        from ice.rig import encode
        for hz in (25, 50):
            n = hz*2
            x, f, u = standing(n)
            raw = encode(x, f, u, 1.)
            raw[hz, 11:13, 1] *= -1.
            raw[hz, 13] += [.15, -.09, .07]
            load = np.broadcast_to([0., 1.], (n, 2)).copy()
            valid = np.ones(n, bool)
            shot = np.zeros(n, int)
            rows = [(hz, 9, 10), (hz, 10, 11)]
            def restart(data):
                return leg_restart(data, load, valid, shot, rows, hz, 1.)
            seed, affected = restart(raw)
            self.assertEqual(affected, [hz])
            self.assertGreater(seed[hz, 11, 1], seed[hz, 12, 1])
            np.testing.assert_allclose(seed[:, 14:], raw[:, 14:])
            np.testing.assert_allclose(seed[:, :11], raw[:, :11])
            np.testing.assert_allclose(seed[hz, 13], raw[0, 13])
            yaw = np.linspace(-np.pi, 3*np.pi, n)
            rotated, _ = restart(turn(raw, yaw))
            np.testing.assert_allclose(rotated, turn(seed, yaw), atol=1.e-8)
            load[:, 0] = .95
            self.assertFalse(restart(raw)[1])
            load[:, 0] = 0.
            shot[hz+1:] = 1
            self.assertFalse(restart(raw)[1])
            shot[:] = 0
            valid[hz-2] = False
            self.assertFalse(restart(raw)[1])

    def test_support_sensitivity_keeps_the_raw_upright_sample(self):
        from ice.batch.agreement import support_sensitivity
        from ice.validation import upright_glide
        z = np.zeros((5, 25, 3))
        z[:, 3:5, 2] = np.array([1.60, 1.54, 3., 3., 3.])[:, None]
        z[:, 11:13, 2] = [.88, .96]
        z[:, 15:17, 2] = [.14, .10]
        d = dict(body=z, camera_count=np.array([1, 1, 0, 1, 1]),
                 capture_ok=np.array([True, True, True, False, True]),
                 trunk_tilt=np.array([0., 0., 0., 0., 12.]),
                 **{name: np.zeros((5, 2)) for name in ('clearance', 'pitch', 'roll', 'knee')})
        d['pitch'][0, 1] = 10.
        np.testing.assert_array_equal(upright_glide(d), [True, True, False, False, False])
        result = support_sensitivity(d, 1., .12)
        self.assertEqual(result['upright_frames'], 2)
        self.assertEqual(result['upper_single_side'], 1)
        self.assertAlmostEqual(result['upper_hip_offset_mean_cm'], 4.)
        self.assertAlmostEqual(result['upper_ankle_rise_mean_cm'], 2.)
        self.assertAlmostEqual(result['level_hip_p90_cm'], 161.3)
        self.assertAlmostEqual(result['level_hip_and_boot_p90_cm'], 159.5)
        d['camera_count'][:] = 0
        self.assertIsNone(support_sensitivity(d, 1., .12))

    def test_repeatability_checks_measured_lengths_and_height_separately(self):
        from ice.batch.agreement import differences
        m = dict(upright_frames=42, height_cm=160., leg_cm=78., thigh_cm=40., shin_cm=38.)
        self.assertTrue(differences([m, dict(m, height_cm=161.5)])['passed'])
        self.assertFalse(differences([m, dict(m, leg_cm=76.4)])['passed'])
        self.assertFalse(differences([m, dict(m, height_cm=158.)])['passed'])
        with self.assertRaises(ValueError):
            differences([m, dict(m, upright_frames=0)])
        with self.assertRaises(ValueError):
            differences([m, dict(m, height_cm=np.nan)])

    def test_repeatability_rejects_a_partial_or_mixed_export(self):
        from ice.batch import save
        from ice.batch.agreement import export_scale
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            p = Path(temp)
            fit = dict(scale=1.01, skate=dict(rail=.24))
            summary = dict(body_scale=fit['scale'], display_window=dict(u=[5, 8]))
            schema = dict(boot_dimensions_m=fit['skate'], display_window=summary['display_window'])
            save(p/'work/body_scale.json', fit)
            save(p/'results/summary.json', summary)
            save(p/'results/schema.json', schema)
            log = p/'work/run_export.json'
            run = dict(params=dict(commands=['ice.export', 'ice.report']), completed=[{}])
            save(log, run)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                export_scale(p)
            save(log, dict(run, completed=[{}, {}]))
            self.assertEqual(export_scale(p), fit['scale'])
            for bad in (dict(body_scale=1.02), dict(display_window=dict(u=[0, 8]))):
                save(p/'results/summary.json', dict(summary, **bad))
                with self.assertRaisesRegex(ValueError, 'Inconsistent'):
                    export_scale(p)
            save(p/'results/summary.json', summary)
            save(p/'results/schema.json', dict(schema, boot_dimensions_m=dict(rail=.22)))
            with self.assertRaisesRegex(ValueError, 'Inconsistent'):
                export_scale(p)

    def test_only_resume_local_refit_for_a_verified_predecessor(self):
        from ice.batch import sha
        from ice.batch.pipeline import reconciliation_restart
        from pathlib import Path
        from tempfile import TemporaryDirectory
        def params(model, refit):
            return dict(commands=['ice.fit', 'ice.reconcile', 'ice.finalize'],
                        inputs=dict(solver=dict(fit=model, reconcile=refit)))
        with TemporaryDirectory() as temp:
            p = Path(temp)
            (p/'work').mkdir()
            ckpt = p/'work/fit9_s3.npz'
            ckpt.write_bytes(b'fitted state')
            old = dict(params=params('a','b'), completed=[dict(step='ice.fit'),dict(step='ice.reconcile')],
                       fit9_s3_sha256=sha(ckpt))
            new = reconciliation_restart(p, old, params('a','c'))
            self.assertEqual(new['completed'], [dict(step='ice.fit')])
            self.assertEqual(old['params'], params('a','b'))
            self.assertIsNone(reconciliation_restart(p, old, params('d','c')))
            old['params']['inputs']['solver']['hands'] = 'v1'
            current = params('a','b')
            current['inputs']['solver']['hands'] = 'v2'
            self.assertEqual(reconciliation_restart(p, old, current)['prior_hands_sha256'], 'v1')
            self.assertIsNone(reconciliation_restart(p, old, params('a','c')))
            ckpt.write_bytes(b'stale')
            self.assertIsNone(reconciliation_restart(p, old, current))

    def test_timing_perturbation_excludes_missing_and_unregistered_views(self):
        from ice.selection import measured_positions
        clock = Record(grid=np.arange(5), take=np.array([0, 1, 1, 1, 3, 4]))
        x = np.array([[0.,0.], [1.,0.], [3.,0.], [99.,99.], [55.,55.], [4.,0.]])
        measured = np.array([1,1,1,0,0,1],bool)
        p, good = measured_positions(clock, x, measured)
        np.testing.assert_array_equal(good, [True,True,False,False,True])
        np.testing.assert_allclose(p[good], [[0.,0.],[2.,0.],[4.,0.]])

    def test_browser_evidence_requires_anchors_and_uses_source_clock(self):
        from ice.batch.integrity import boundary_samples
        from ice.batch.comparison import audit_display
        take = np.array([0, 1, 1, 2, 4, 5, 6, 7, 8, 9, 10], dtype=np.uint16)
        # Capture 1 appears twice and capture 3 was missed.
        w = dict(clip_frames=[1, 9], first_motion_u=2, finish_u=9,
                 continuations=[dict(u=[0, 1], anchors_u=[2]), dict(u=[3, 6], anchors_u=[2, 7])])
        required = boundary_samples(w, take)
        self.assertEqual(required, {0, 1, 3, 4, 6, 7, 9})
        expected = dict(channel='chrome', viewer_files={'data.js': 'current'}, clip_frames=[1, 9])
        rec = dict(expected, passed=True, samples=sorted(required | {8}), max_component_error_m=.0005,
                   wall_top_m=1.19150001)
        audit_display(rec, expected, required, len(take), 1.1915)
        for bad in (dict(passed=False), dict(clip_frames=[0, 9]), dict(samples=sorted(required-{7})),
                    dict(samples=sorted(required | {11})), dict(samples=[0]+rec['samples']),
                    dict(wall_top_m=float('nan')), dict(wall_top_m=1.17), dict(max_component_error_m=.002),
                    dict(channel='msedge'), dict(viewer_files={'data.js': 'old'})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit_display({**rec, **bad}, expected, required, len(take), 1.1915)

    def test_webgl_checks_include_disputed_blades_and_extreme_windows(self):
        from ice.batch.comparison import blade_samples
        peak = dict(source_frames=[22, 34])
        cases = dict(least_steep=None, largest_spatial=None)
        q = dict(projected_only=cases, limiting_window=peak)
        self.assertEqual(blade_samples(q, dict(frames=[])), {22, 34})
        cases.update(least_steep=peak, largest_spatial=dict(source_frames=[8, 19]))
        self.assertEqual(blade_samples(q, dict(frames=[9, 34, 9])), {8, 9, 19, 22, 34})

    def test_comparison_refresh_only_carries_the_reference_and_checks_identity(self):
        from ice.batch.comparison import _attach_references
        key = ('event', 'segment', 'code')
        row = dict(zip(key, key))
        row.update(clip_sha256='clip', before=dict(pose_sha256='pose'), after={'measured': 2})
        guide = dict(row, isu_bio_id='test', isu_height_cm=None, after={'measured': 1})
        data = {key: row}
        out, = _attach_references(data, dict(programs=[guide]))
        self.assertEqual(out['after']['measured'], 2)
        self.assertEqual(out['isu_bio_id'], 'test')
        self.assertNotIn('isu_bio_id', row)
        self.assertIsNone(out['isu_height_cm'])
        for items in ([], [guide, guide], [dict(guide, code='other')], [dict(guide, clip_sha256='wrong')],
                      [dict(guide, before=dict(pose_sha256='another'))]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                _attach_references(data, dict(programs=items))

    def test_cross_camera_controls_freeze_pixels_and_use_the_reviewed_clock(self):
        from ice.batch.rays import _joint_cuts, _score
        # The first six exposures straddle a cut. The last two are simultaneous.
        order = np.array([0, 0, 0, 1, 1, 1, 0, 1])
        camera = dict(camera_name=np.array(['a', 'b'])[order], view_to_source=np.arange(8),
                      view_to_capture=np.arange(8), principal=np.zeros(2),
                      camera_focal=np.full(8, 20.), camera_distortion=np.zeros(8),
                      camera_R=np.broadcast_to(np.eye(3), (8, 3, 3)),
                      camera_centre=np.array([[-1., 0., 0.], [0., -1., .03]])[order])
        pixels = np.broadcast_to(np.eye(2)[order, None]*20., (8, 17, 2))
        w = np.zeros((8, 17))
        w[:, 3] = .9
        old = dict(camera, image_observation=pixels, image_weight=w)
        fixed = dict(camera, view_to_capture=np.array([0, 1, 2, 3, 4, 5, 6, 6]),
                     camera_centre=camera['camera_centre']*[1., 1., 0.])
        good = np.ones(8, bool)
        rows, pairs = _joint_cuts('one', old, fixed, good)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]['pair'], rows[0]['frame'], rows[0]['marker']), ('a-b', 3, 3))
        np.testing.assert_allclose(rows[0]['z'], [-3., 0.], atol=1.e-9)
        self.assertEqual(_score(pairs)['z_cm'], [[3., 0.], [3., 0.]])
        good[[2, 7]] = False
        self.assertEqual(_joint_cuts('one', old, fixed, good), ([], []))

    def test_ear_ray_at_frozen_horizontal_stance(self):
        from ice.batch.rays import _ear_height
        # At z = 0 the foot lies 4 m from the camera horizontally. The ear
        # is another metre farther and its observed slope is -0.1.
        camera = dict(principal=np.array([400., 300.]), camera_focal=np.array([100.]),
                      camera_R=np.diag([1., -1., -1.])[None], camera_distortion=np.zeros(1),
                      camera_centre=np.array([[0., 0., 2.]]))
        ix = np.array([0])
        ear, boot = np.array([[1400., 300.]]), np.array([[600., 300.]])
        h = _ear_height(camera, ix, ear, boot, np.zeros((1, 3)), np.array([[1., 0., 0.]]))
        np.testing.assert_allclose(h, [150.])

    def test_comparison_joins_source_views_and_freezes_pixel_evidence(self):
        from ice.batch.comparison import common_pixels
        old = dict(view_to_source=np.array([0, 1, 2, 4, 6]),
                   camera_ok=np.array([True, True, False, True, True]),
                   image_weight=np.zeros((5, 25)), image_observation=np.zeros((5, 25, 2)),
                   body_uv=np.ones((5, 25, 2)))
        new = dict(view_to_source=np.array([0, 2, 4, 5, 6]),
                   camera_ok=np.array([True, True, False, True, True]),
                   image_weight=np.ones((5, 25)), image_observation=np.ones((5, 25, 2)),
                   body_uv=np.zeros((5, 25, 2)))
        old['image_weight'][:, 7] = .90
        old['image_weight'][:, 18] = .90
        old['body_uv'][4, 7] = [3., 4.]
        new['body_uv'][4, 7] = [0., 2.]
        result = common_pixels(old, new)
        self.assertEqual(result['n'], 2)
        self.assertAlmostEqual(result['original'][0], .5*(np.sqrt(2.)+5.))
        self.assertEqual(result['current'][0], 1.)
        new['camera_ok'][:] = False
        with self.assertRaises(ValueError):
            common_pixels(old, new)

    def test_ordered_blade_pixels_use_the_nearest_skate_and_a_calibrated_view(self):
        from ice.batch.comparison import blade_test
        sample = dict(proposal=0, subset='test', weight=.5, heel=[8., 2.], pick=[12., 2.],
                      roi=[10., 2., 50.])
        labels = {i: dict(sample, frame=i) for i in range(4)}
        labels[2]['subset'] = 'train'
        labels[3]['weight'] = .04
        d = dict(source_to_view=np.arange(4), view_to_source=np.arange(4),
                 camera_ok=np.array([True, False, True, True]), blade_uv=np.zeros((4, 2, 2, 2)))
        # The other crop is closer by midpoint and its heel and pick are exchanged.
        d['blade_uv'][0, 1] = [[12., 2.], [8., 2.]]
        result = blade_test(d, labels)
        self.assertEqual((result['crops'], result['order_disagreements'], result['frames']), (1, 1, [0]))
        self.assertEqual(result['p90'], 4.)
        labels[0]['roi'] = [10., 2., 100.]
        self.assertEqual(blade_test(d, labels)['frames'], [])  # Strict margin of 4 percent
        d['camera_ok'][0] = False
        with self.assertRaises(ValueError):
            blade_test(d, labels)

    def test_selected_turn_maps_source_frames_without_bridging_unmeasured_captures(self):
        from ice.batch.comparison import selected_turn
        n = 15
        x, f, _ = standing(n)
        f[2:4, 0] *= -1
        d = dict(body=x, forward=f, contact=np.zeros((n, 2), bool), time=np.arange(n)/25.,
                 capture_ok=np.ones(n, bool), camera_count=np.ones(n, int),
                 view_to_capture=np.r_[14, np.arange(n)], source_to_view=np.array([1, 1, 6, 14]))
        d['camera_count'][4] = 0
        # Four samples, a gap, then nine samples with one pair more than .28 s apart.
        r = selected_turn(d, 'L', 1, 3)
        self.assertEqual((r['count'], r['bad'], r['back']), (6+35, 4, 2))
        self.assertAlmostEqual(r['max_turn_deg'], 180.)
        self.assertEqual(selected_turn(d, 'R', 1, 3)['bad'], 0)
        self.assertEqual(selected_turn(d, 'L', 2, 3)['absolute_twist_deg'], 0.)
        for span in [('L', -1, 2), ('X', 1, 2), ('R', 0, 1), ('R', 2, 4)]:
            with self.assertRaises(ValueError):
                selected_turn(d, *span)

    def test_selected_turn_keeps_the_larger_excursion_as_a_separate_diagnostic(self):
        from ice.batch.comparison import selected_turn
        x, f, _ = standing(3)
        x[-1, 16, 0] += .4
        f[-1, 1] *= -1
        d = dict(body=x, forward=f, contact=np.ones((3, 2), bool), time=np.arange(3)/50.,
                 capture_ok=np.ones(3, bool), camera_count=np.ones(3, int),
                 view_to_capture=np.arange(3), source_to_view=np.arange(3))
        r = selected_turn(d, 'R', 0, 2)
        self.assertEqual((r['count'], r['bad']), (1, 0))
        self.assertAlmostEqual(r['max_turn_deg'], 0.)
        self.assertAlmostEqual(r['all_turn_deg'], 180.)
        self.assertAlmostEqual(r['ankle_at_max_m'], .4)
        d['capture_ok'][1] = False
        with self.assertRaises(ValueError):
            selected_turn(d, 'R', 0, 2)

    def test_comparison_separates_boundary_motion_from_measured_statistics(self):
        from ice.batch.comparison import display_columns
        empty = display_columns(dict(nonfinite=0, regions=[]))
        self.assertTrue(all(v == 0 for v in empty.values()))
        span = dict(maximum_acceleration_mps2=6., outside_m=0., stationary_drift_m=None,
                    slide_speed_increase_mps=None, boundary_velocity_error_mps=[.001, .017],
                    playback=dict(boundary_max_marker_step_m=[.08, .13]))
        last = {**span, 'slide_speed_increase_mps': .0004, 'maximum_acceleration_mps2': 4.,
                'playback': dict(boundary_max_marker_step_m=[.09]),
                'boundary_velocity_error_mps': [.004]}
        result = display_columns(dict(nonfinite=0, regions=[span, last]))
        self.assertEqual(result['display_max_gain_mps'], .0004)
        self.assertEqual(result['display_max_acceleration_mps2'], 6.)
        self.assertEqual(result['display_max_boundary_velocity_error_mps'], .017)
        self.assertEqual(result['display_boundary_max_marker_step_m'], .13)

    def test_numerical_archive_rejects_stale_members(self):
        import tempfile
        from pathlib import Path
        from zipfile import ZipFile
        from ice.batch.bundle import check, encoded, MANIFEST, README
        import hashlib
        payload = b'first marker table'
        file = dict(path='results/markers.json', bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        data = dict(programs=[dict(files={'results/markers.json':file})])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'test.zip'
            def build(raw):
                with ZipFile(path, 'w') as archive:
                    archive.writestr(MANIFEST, encoded(data))
                    archive.writestr('README.md', README.encode())
                    archive.writestr(file['path'], raw)
            build(payload)
            check(path, data)
            build(payload[::-1])
            with self.assertRaises(ValueError):
                check(path, data)
    def test_event_index_carries_complete_display_clock_and_export_links(self):
        from ice.batch import load, save
        from ice.batch.catalog import rebuild
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as temp:
            root = Path(temp)
            venue, event = root/'venues'/'rink', root/'events'/'season'
            group = event/'short'
            venue.mkdir(parents=True)
            group.mkdir(parents=True)
            save(venue/'venue.json', {})
            save(event/'event.json', dict(event_id='season', name='Event', venue_id='rink',
                                         segments=[dict(id='short', name='Short')]))
            clock = dict(source_frames=[2003, 2036], clip_frames=[3, 36], u=[2, 28],
                         clip_sha256='a'*64)
            links = {k:'example/results/'+v for k,v in
                     [('pose','pose.npz'), ('summary','summary.json'), ('schema','schema.json')]}
            row = dict(slug='example', skater_name='Example', mirror=False, status='complete',
                       clip_sha256=clock['clip_sha256'], links=links,
                       metrics_summary=dict(rate_hz=25, display_window=clock))
            save(group/'segment.json', dict(name='Short', event_id='season', segment_id='short',
                 venue_id='rink', programs=[row], program_count=1))
            (group/'index.html').touch()
            with patch('ice.batch.catalog.LIBRARY', root), patch('ice.batch.catalog.venue_dir', return_value=venue), \
                    patch('ice.batch.web.library_page'), patch('builtins.print'):
                rebuild()
            item, = load(root/'catalog.json')['events'][0]['segments'][0]['programs']
            self.assertEqual(item['display_window'], clock)
            self.assertEqual(item['links'], {k:'events/season/short/'+v for k,v in links.items()})
