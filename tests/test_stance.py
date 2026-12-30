"""Small synthetic checks for the calibrated stance pass."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from ice.articulate import FitAnchor, free_motion
from ice.body import leg_proportion
from ice.continuity import Continuity, chord_speed, temporal_differences
from ice.skeleton import LENGTHS
from ice.stancecheck import bend, extension
from ice.validation import release_turns
from ice.motioncheck import turnbacks, uninterrupted
from ice.batch.pipeline import cached_fit, calibrated_fit, commands
from ice.batch.fitstats import coverage
from ice.viewloss import Projection


class TestStance(unittest.TestCase):
    def test_lower_limb_tolerance_does_not_relax_palms(self):
        view = Projection.__new__(Projection)
        view.radii = torch.ones(25, dtype=torch.float64)
        view.calibrate_legs()
        self.assertEqual(Projection.joint_scales, (.72, .61))
        for scale, upper in zip(view.joint_scales, (.72, .61), strict=True):
            expected = torch.tensor([upper]*11+[1.]*12+[upper]*2, dtype=view.radii.dtype)
            torch.testing.assert_close(scale, expected)
        self.assertTrue((view.radii == 1.).all())

    def test_rate_invariant_acceleration_jerk_and_linear_chord(self):
        for rate in (25., 50.):
            t = torch.arange(12, dtype=torch.float64)[:,None,None]/rate
            unit = torch.tensor([.004], dtype=t.dtype)
            acc, jerk, noise = temporal_differences(8.*t**2+25.*t**3, unit, rate)
            torch.testing.assert_close(acc, (16.+150.*t[1:-1])/(50.**2*.004))
            torch.testing.assert_close(jerk, torch.full_like(jerk, 150./(50.**3*.004)))
            torch.testing.assert_close(noise, torch.zeros_like(noise))
            torch.testing.assert_close(chord_speed(3.*t, rate), torch.full_like(jerk[:,:,0], 3.))

    def test_chord_duration_and_noise_scale(self):
        seed = torch.tensor([0., 1., 2., 5.], dtype=torch.float64)[:,None,None]
        self.assertAlmostEqual(chord_speed(seed, 25.).item(), 2./.060)
        self.assertAlmostEqual(chord_speed(seed, 50.).item(), 5./.060)
        impulses = torch.eye(6, dtype=torch.float64)[:,:,None]
        unit = torch.ones(6, dtype=impulses.dtype)
        for rate in (25., 50.):
            _, _, noise = temporal_differences(impulses, unit, rate)
            self.assertAlmostEqual(noise.square().sum().item(), 20.)

    def test_noise_stencil_never_straddles_a_cut_or_an_excluded_capture(self):
        from unittest.mock import patch
        n = 30
        clock = SimpleNamespace(pack=lambda t:t, expand=lambda t:t, labels=lambda t, **kw:t)
        obs = dict(uv=np.zeros((n,25,2)), weight=np.ones((n,25)), bladeq=np.ones((n,2)))
        p = SimpleNamespace(s=.98, clock=clock, view=SimpleNamespace(E=obs, px_m=np.full(n,300.)),
                            q=np.ones((n,2)), rate=25., C=SimpleNamespace(shot=(np.arange(n)>=12).astype(int)),
                            np=np.asarray, tensor=lambda a:torch.as_tensor(a, dtype=torch.float64))
        active = np.arange(n) != 22
        seed = torch.zeros((n,36,3), dtype=torch.float64)
        with patch('ice.continuity.components', return_value=seed):
            reg = Continuity(p, active, elastic=True)
        for weights, width in ((reg.weight, 4), (reg.noise_weight, 6)):
            for i, row in enumerate(weights):
                valid = active[i:i+width].all() and not i < 12 < i+width
                self.assertEqual(bool((row > 0).all()), valid)
                if not valid:
                    self.assertEqual(row.sum(), 0.)

    def test_arm_and_root_anchor_survives_restarts(self):
        p = SimpleNamespace(s=.91, raw=torch.randn(3, 21, 3), tr=torch.randn(3, 3))
        raw, root = p.raw.clone(), p.tr.clone()
        anchor = FitAnchor(p)
        p.tr.add_(1.)
        tight = list(range(11))+[15, 16]
        loose = [11, 12, 13, 14, 17, 18, 19, 20]
        for guard, lower in ((False, .078), (True, .023)):
            p.raw.add_(1.)
            center, sigma, origin, tr_sigma = anchor.bounds(p.raw, guard)
            torch.testing.assert_close(center[:,tight], raw[:,tight])
            torch.testing.assert_close(center[:,loose], p.raw[:,loose])
            torch.testing.assert_close(origin, root)
            self.assertAlmostEqual(tr_sigma, .008)
            torch.testing.assert_close(sigma[:,tight], torch.full((1,13,1), .011*p.s))
            torch.testing.assert_close(sigma[:,loose], torch.full((1,8,1), lower))

    def test_spin_or_flight_on_any_view_protects_capture(self):
        clock = SimpleNamespace(take=np.array([0,1,1,2,3,4,5]), grid=np.arange(6),
                                labels=lambda values: values[[0,1,3,4,5,6]])
        motion = SimpleNamespace(spin=np.array([0,0,1,0,0,0,0]),
                                 flight=np.array([0,0,0,2,0,0,0]))
        camera = SimpleNamespace(valid=np.arange(7) != 4, dissolve=np.arange(7) == 5)
        active = free_motion(SimpleNamespace(clock=clock, M=motion, C=camera))
        np.testing.assert_array_equal(active, [True,False,False,False,False,True])

    def test_empty_extension_cohort_has_no_angle(self):
        stats = extension(dict(body=np.zeros((2,17,3))), dict(end_on=np.zeros((2,2), bool)))
        self.assertIsNone(stats['end_on']['degrees_p25_p50_p75'])
        self.assertEqual(stats['end_on']['n'], 0)

    def test_distinct_local_coverage(self):
        sample = dict(n=8, seconds=2., evaluations=9, steps=7, label='local')
        records = [dict(sample, runs=[[0,4]]),dict(sample,runs=[[2,5],[6,7]])]
        measured = np.array([1,1,1,0,1,1,1,1],bool)
        stats = coverage(records,measured)
        self.assertEqual(stats['unique'],6)
        self.assertEqual(stats['unique_measured'],5)
        self.assertEqual(stats['with_repetitions'],8)
        self.assertEqual(stats['evaluations'],18)
        self.assertEqual(stats['iterations'],14)
        self.assertEqual(stats['denominator'],7)

    def test_fresh_pipeline(self):
        chain = calibrated_fit(cached_fit(commands()['fit']))
        self.assertIn('ice.initialize',chain)
        self.assertIn('ice.body',chain)
        self.assertIn('ice.contact',chain)
        self.assertIn('ice.reconcile --calibrated',chain)
        self.assertIn('ice.finalize stance',chain)
        self.assertFalse(any('solution' in step or 'ice.refit' in step for step in chain))
        self.assertEqual(sum(step.startswith('ice.fit ') for step in chain),5)

    def test_reversal_requires_both_legs_and_one_shot(self):
        t = np.arange(21)
        shot = np.zeros(len(t),dtype=int)
        depth = np.stack((.055*np.minimum(t,20-t),.05*t),axis=-1)
        valid = np.ones(len(t),dtype=bool)
        review = turnbacks(depth,valid,shot,5,t+200)
        self.assertEqual(len(review),1)
        self.assertEqual(review[0]['frames'],[205,210,215])
        valid[10] = False
        self.assertFalse(turnbacks(depth,valid,shot,5,t))
        valid[10] = True
        shot[10:] = 2
        self.assertFalse(turnbacks(depth,valid,shot,5,t))
        self.assertEqual(uninterrupted(valid,shot,11).sum(),1)

    def test_release_with_low_steel_and_occluded_score(self):
        t = np.arange(28)
        h = np.deg2rad(np.clip((t-4)*17., 0., 153.))
        f = np.zeros((len(t), 2, 3))
        f[:, 1, 0] = 1.
        f[:, 0, 0], f[:, 0, 1] = np.cos(h), np.sin(h)
        f[15:, 0] = [-.28, 0, -.96]
        q = np.ones((len(t), 2), bool)
        q[8:, 0] = False
        clear = np.zeros_like(q, dtype=float)
        clear[14:, 0] = .04
        valid = np.ones_like(t, dtype=bool)

        def check():
            return release_turns(f, valid, q, 50., t+100, clear)

        self.assertEqual(len(check()), 1)
        self.assertEqual(check()[0]['side'], 'L')
        self.assertEqual(check()[0]['source_frames'][1:], [113, 115])
        valid[11] = False
        self.assertFalse(check())
        valid[11] = True
        f[:, 1] = f[:, 0]
        self.assertFalse(check())

    def test_no_extra_length_from_high_tail_or_bent_pose(self):
        thigh, shin = LENGTHS['femur'], LENGTHS['tibia']
        x = np.zeros((100, 17, 3))
        x[:, 11, 2] = thigh
        x[:, 15, 1] = shin
        x[66:] *= 1.15
        side = np.zeros(len(x), dtype=int)
        self.assertAlmostEqual(leg_proportion(x, side, side, 1.)[0], 1.)
        span = np.full(len(x), thigh+shin)
        span[::2] = np.nan
        ratio, fraction, views = leg_proportion(x, side, side, 1., span)
        self.assertAlmostEqual(ratio, 1.)
        self.assertAlmostEqual(fraction, thigh/(thigh+shin))
        self.assertEqual(views['0']['L']['extended'], 50)
        self.assertEqual(leg_proportion(x[:2], side[:2], side[:2], 1.)[0], 1.)

    def test_projection_hides_flexion(self):
        xyz = np.zeros((2, 17, 3))
        xyz[:, 11:13, 1] = .35
        xyz[:, 15:17, 1] = -.35
        xyz[1, 13:15, 2] = .12
        np.testing.assert_allclose(bend(xyz[:, :, :2]), 0., atol=1e-5)
        self.assertTrue((bend(xyz)[1] > 35.).all())
