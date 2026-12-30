"""CPU tests for temporal continuity and the independent reporting clock."""
import unittest

import numpy as np

from ice.batch.comparison import motion_quality
from ice.continuity import reliability
from ice.skeleton import foot_shape, turn
from ice.smoothness import cohort, compare, coordinates, episodes, residual, windows
from ice.validation import axial_check
from tests.test_v2 import standing


def pose(n=100):
    x, f, u = standing(n)
    idx = np.arange(n)
    return dict(body=x, forward=f, up=u, blade=foot_shape(x[:, 15:17], f, u)[1],
                image_observation=x[..., :2], body_uv=x[..., :2], image_weight=np.ones((n, 25)),
                blade_weight=np.ones((n, 2)), box=np.ones((n, 4)),
                time=idx/50., primary_source=idx, view_to_capture=idx, source_to_view=idx,
                capture_ok=np.ones(n, bool), camera_count=np.ones(n, int), phase=np.ones(n, int),
                camera_ok=np.ones(n, bool), shot=np.zeros(n, int), contact=np.ones((n, 2), bool))


class PilotMetrics(unittest.TestCase):
    def test_comparison_excludes_every_tap_near_a_changed_source(self):
        old, new = pose(), pose()
        for d in (old, new):
            d.update(camera_centre=np.tile([2., 1., 2.], (100, 1)), trunk_tilt=np.zeros(100),
                     view_to_source=np.arange(100))
        # Keep the view array independent of the 3-D array in this fixture.
        new['body_uv'] = new['body_uv'].copy()
        new['body_uv'][:,9:11,0] += 8.
        new['primary_source'] = new['primary_source'].copy()
        new['primary_source'][50] = -1
        new['body'][50, 9, 0] += 1.
        with self.assertRaisesRegex(ValueError, 'primary_source'):
            cohort(old, new)
        q = motion_quality(old, new)
        self.assertEqual(q['cohort']['centers'], 91)
        self.assertEqual(q['cohort']['unmatched_captures'], 1)
        self.assertEqual(q['after']['pelvis']['wrist']['episodes'], 0)
        self.assertAlmostEqual(q['pixels']['wrist']['current'][1], 8.)
        self.assertAlmostEqual(q['pixels']['legs']['current'][1], 0.)
        new['time'][50] += .004
        with self.assertRaisesRegex(ValueError, 'time'):
            motion_quality(old, new)

    def test_complete_comparison_and_speed_diagnostic(self):
        wave, old, new = pose(), pose(), pose()
        t = wave['time']
        for d in (wave, old, new):
            d['body'][..., 0] += 2.*t[:, None]
            d['blade'][..., 0] += 2.*t[:, None, None]
        old['body'][::2, 9, 1] += .02
        old['blade'][::2, 0, 1, 1] += .02
        old['contact'][45:60, 0] = False
        result = compare(wave, old, new)
        self.assertEqual(result['cohort']['centers'], 96)
        self.assertEqual(result['diagnostics']['baseline']['subsets']['transition']['centers'], 8)
        self.assertTrue(result['checks']['pelvis_wrist_episodes'])
        self.assertAlmostEqual(result['world']['candidate']['metrics']['tip']['speed_p95_m_s'], 2.)

    def test_prediction_excludes_center_and_retains_cubic(self):
        y = (np.arange(11, dtype=float)**3).reshape(-1, 1, 1)
        np.testing.assert_allclose(residual(y), 0.)
        y[5] += .008
        self.assertAlmostEqual(residual(y)[3, 0], 8.)
        f = np.tile([1., 0., 0.], (5, 1, 1))
        f[2] *= -1.
        self.assertAlmostEqual(residual(f, True)[0, 0], 180.)

    def test_pelvis_axes_remove_world_motion_and_use_steel(self):
        d = pose()
        before = coordinates(d)
        angle = np.linspace(0., 9., len(d['time']))
        for k in ('body', 'blade', 'forward', 'up'):
            y = d[k]
            a = angle.reshape((-1,)+(1,)*(y.ndim-2))
            d[k] = turn(y, a)
            if k in ('body', 'blade'):
                d[k] += a[..., None]*np.array([1., 2., .1])
        d['body'][:, 17:23] += 3.
        for k, value in coordinates(d).items():
            np.testing.assert_allclose(value, before[k], atol=1.e-10)

    def test_no_gaps_cuts_or_pooled_sides(self):
        good = np.ones(20, bool)
        good[5] = False
        shot = (np.arange(20) >= 12).astype(int)
        mask = windows(good, shot)
        self.assertEqual(np.flatnonzero(~mask).tolist(), [1, 2, 3, 4, 5, 8, 9, 10, 11])
        err = np.zeros((len(mask), 2))
        err[[6, 7, 12], 0] = 6.
        err[6, 1] = 8.
        self.assertEqual(episodes(err, mask, 5., 5), 3)

    def test_all_failed_windows_and_legacy_only_exclusion(self):
        old, base = pose(), pose()
        old['forward'][50, 0] *= -1.
        bad = np.zeros(100, bool)
        result = axial_check(old['body'], old['forward'], old['capture_ok'], 50., failed_frames=bad)
        self.assertGreater(result['anomalous_windows'], 1)
        self.assertTrue(bad[36:65].all())
        mask, info = cohort(old, base)
        self.assertFalse(mask[20:79].any())
        self.assertGreater(info['excluded'], 0)
        current = pose()
        current['capture_ok'][8] = False
        with self.assertRaisesRegex(ValueError, 'Lost eligible windows'):
            compare(old, base, current)

    def test_uncertainty_local_to_leg_and_wrist(self):
        n = 40
        uv = np.zeros((n, 25, 2))
        uv[:, 16, 0] = 60.
        weight = np.ones((n, 25))
        q = np.ones((n, 2))
        contact = q.copy()
        q[9, 0] = 0.
        contact[22:, 1] = 0.
        weight[9, 10] = .1
        uv[32, 16, 0] = 0.
        leg, hand = reliability(uv, np.full(n, 100.), weight, q, contact, 50.)
        self.assertGreater(leg[8, 0], leg[8, 1])
        self.assertGreater(hand[10, 1], hand[10, 0])
        self.assertGreater(leg[21, 1], leg[21, 0])
        self.assertTrue((leg[32] > leg[27]).all())


if __name__ == '__main__':
    unittest.main()
