"""From task_a run python -m unittest tools.test_d1g2_taska_lift. Only NumPy is needed."""
import json
import unittest

import numpy as np

from .d1g2_taska_depth import DepthProfile, K_TASK_A, StepTracker, US, VS
from .d1g2_taska_lift import TaskALift, combine


GRAVITY = np.array([0., 0., -1.], dtype=np.float32)


def depth_frame(edge=1.30, height=.04, pitch=0., grade=0.):
    """Analytic optical Z for a level floor and raised deck, or one inclined plane.

    The 30-degree mount is fixed on a body pitched nose down by pitch radians.
    Model the entire image independently of the detector's sampling and transforms.
    """
    c, s = np.cos(pitch), np.sin(pitch)
    x0 = .4075*c + .10*s
    z0 = .45 - .4075*s + .10*c
    angle = np.deg2rad(30.) + pitch
    v = (np.arange(480) - 239.5) / 732.999267578125
    forward = np.cos(angle) - v*np.sin(angle)
    down = np.sin(angle) + v*np.cos(angle)
    if grade:
        z = (z0 - grade*x0) / (down + grade*forward)
    else:
        floor, deck, face = z0/down, (z0-height)/down, (edge-x0)/forward
        z = np.where(face > floor, floor, np.maximum(deck, face))
    return np.broadcast_to(z[:, None], (480, 640)).astype(np.float32)


class DepthTests(unittest.TestCase):
    def test_full_frame_and_sparse_samples_with_pitch(self):
        detector = DepthProfile()
        for pitch in (0., .05, -.04):
            gravity = [np.sin(pitch), 0., -np.cos(pitch)]
            frame = depth_frame(pitch=pitch)
            sparse = frame[np.ix_(VS, US)]
            self.assertEqual(sparse.shape, (120, 9))
            for sample in (frame, sparse):
                np.testing.assert_allclose(detector.measure(sample, gravity), [1.30, .04], atol=2e-6)

    def test_flat_ramp_and_missing_columns(self):
        detector = DepthProfile()
        patch = depth_frame()[np.ix_(VS, US)]
        patch[:, :5] = [np.inf, np.nan, 0., -1., 500.]
        for frame in (depth_frame(height=0.), depth_frame(grade=.03), patch,
                      np.zeros((480, 640)), np.full((480, 640), np.nan)):
            self.assertIsNone(detector.measure(frame, GRAVITY))

    def test_two_frames_then_two_control_ticks(self):
        tracker = StepTracker()
        for tick in range(8):
            frame = depth_frame(edge=1.30-.01*tick) if tick % 5 == 0 else None
            distance = tracker.update(tick, .5, GRAVITY, frame)
            if tick < 7:
                self.assertIsNone(distance)
        self.assertAlmostEqual(distance, 1.23, places=5)
        self.assertEqual(tracker.state()['age_ms'], 40)
        self.assertAlmostEqual(tracker.state()['height'], .04, places=5)
        for tick in range(8, 167):
            tracker.update(tick, 0., GRAVITY)
        self.assertIsNone(tracker.distance)

    def test_isolated_frames_cannot_confirm(self):
        tracker = StepTracker()
        for tick in range(20):
            frame = depth_frame() if tick in (0, 15) else None
            self.assertIsNone(tracker.update(tick, 0., GRAVITY, frame))


class LiftTests(unittest.TestCase):
    def setUp(self):
        self.action = np.linspace(-.4, .4, 23, dtype=np.float32)
        self.proprio = np.zeros(81, dtype=np.float32)
        self.proprio[0] = .70
        self.proprio[9:12] = GRAVITY
        self.command = np.array([.70, 0., 0.], dtype=np.float32)

    def actor(self, obs):
        self.assertEqual(obs.shape, (24,))
        self.assertTrue(np.isfinite(obs).all())
        return np.ones(6, dtype=np.float32)

    def approach(self, mode, height=.04):
        controller = TaskALift(K_TASK_A.astype(np.float32), 30., self.actor, mode)
        # Two fresh images. Odometry carries the detected edge through the blind zone.
        for tick in range(76):
            frame = depth_frame(edge=1.30-.014*tick, height=height) if tick in (0, 5) else None
            out, status = controller.step(tick, self.proprio, self.command, self.action, frame)
            json.dumps(status, allow_nan=False)
        self.assertTrue(status['confirmed'])
        return controller, out, status

    def test_physical_units_and_order(self):
        original = self.action.copy()
        out = combine(self.action, [.025, -.05, 1.5, -.1, .125, -3.])
        expected = [0., .1, -.2]*2 + [0., -.4, .5]*2 + [.3, .3, -.6, -.6] + [0.]*7
        np.testing.assert_allclose(out-original, expected, atol=1e-7)
        np.testing.assert_array_equal(self.action, original)
        self.assertEqual(out.dtype, original.dtype)

    def test_shadow_and_assist(self):
        _, shadow, proposal = self.approach('shadow')
        _, assist, applied = self.approach('assist')
        self.assertFalse(proposal['applied'])
        self.assertTrue(applied['applied'])
        self.assertTrue(np.any(proposal['proposed_delta']))
        np.testing.assert_array_equal(shadow, self.action)
        np.testing.assert_array_equal(assist, combine(self.action, proposal['proposed_delta']))
        keep = [0, 3, 6, 9, *range(16, 23)]
        np.testing.assert_array_equal(assist[keep], self.action[keep])

    def test_5cm_edge_does_not_invoke_4cm_assistance(self):
        _, out, status = self.approach('assist', height=.05)
        self.assertFalse(status['applied'])
        np.testing.assert_array_equal(out, self.action)

    def test_veto_during_active_lift_and_no_stale_restart(self):
        for name in ('stop', 'turn', 'disabled', 'tilt'):
            with self.subTest(name=name):
                controller, _, active = self.approach('assist')
                self.assertTrue(active['applied'])
                cmd = self.command.copy()
                p = self.proprio.copy()
                if name == 'stop':
                    cmd[0] = 0.
                elif name == 'turn':
                    cmd[2] = -.5
                elif name == 'tilt':
                    p[9:12] = [.94, 0., -.341]
                out, status = controller.step(76, p, cmd, self.action, enabled=name!='disabled')
                self.assertFalse(status['applied'])
                np.testing.assert_array_equal(out, self.action)
                out, status = controller.step(77, self.proprio, self.command, self.action)
                self.assertFalse(status['confirmed'])
                np.testing.assert_array_equal(out, self.action)


if __name__ == '__main__':
    unittest.main()
