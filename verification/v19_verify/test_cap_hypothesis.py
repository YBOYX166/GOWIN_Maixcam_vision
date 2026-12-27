"""Adversarial checks of a private optical hypothesis. No device access."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import dev_roll as d
import cap_hypothesis as cap
import cap_witness_study as study
from geometry_v11 import measure
from geometry_v11.field_lab import panel

np = d.np


def sample():
    # Left and right brightness differ beyond a hard silhouette. The logo is
    # confined to one end. Quantized depth only exists in the outer bands.
    left = np.full((2, 55, 11), 35., dtype="f")
    left[:, :11, 3] += 22.
    left[:, :, 7:] += 24.
    right = left.copy()
    right[:, :, -3:] += 8.
    depth = np.zeros_like(left)
    depth[:, :, -3:] = -3.
    bins = np.broadcast_to((np.arange(55)//3)[:, None], (55, 11))
    good = np.ones_like(left, dtype=bool)
    good[:, :, 3:8] = False
    return cap.Swath(left, right, depth, good, bins)


def scene():
    cam = dict(fx=500., fy=500., cx=320., cy=240., d_cx=0., baseline_mm=30.)
    patch_ = panel.Surface(np.array([0., 0., 1.]), 500., .01, np.array([0., 0., 500.]),
                           np.array([[1., 0.], [0., -1.], [0., 0.]]), 1., None, None)
    left = np.full((480, 640), 35, "u1")
    left[:181] = 70
    left[190:193, 200:263] = 80
    right = np.roll(left, -30, axis=1)
    right[:175] += 9
    q = np.full((3, 480, 640), 30*64, "u2")
    q[:, :175] -= 4*64
    ev = SimpleNamespace(eyes=(left, right), med=q, pairs=np.ones_like(q, bool))
    frames = [dict(left=left, right=right)]*8
    hi = np.array([120., 50.])
    args = (ev.eyes, cam, patch_, np.eye(2), -hi, hi, 1, 1, 12.)
    return args, ev, frames


class TestOwnership(unittest.TestCase):
    def check_failure(self, example, name):
        with self.assertRaisesRegex(measure.NUMERIC, name):
            cap.decide(example, {})

    def test_two_halves(self):
        s, report = sample(), {}
        cap.decide(s, report)
        self.assertEqual(report["paired"], 55)
        self.assertEqual(report["continuation"], 0)
        cap.decide(replace(s, left=255-s.left, right=255-s.right), {})

    def test_in_plane_logo(self):
        s = sample()
        s.error[:, :, -3:] = 0.
        self.check_failure(s, "missing_recession")

    def test_flat_sheet_continues(self):
        s = sample()
        s.error[1, 3:8, -3:] = 0.
        self.check_failure(s, "contradictory_depth")

    def test_foreground_fence(self):
        s = sample()
        s.error[0, ::3, -3:] = 2.
        self.check_failure(s, "contradictory_depth")

    def test_first_peak_is_real(self):
        s = sample()
        s.error[:, :, 5] = -2.
        s.good[:, :, 5] = True
        self.check_failure(s, "contradictory_depth")

    def test_missing_interior(self):
        s = sample()
        s.good[0, :, :3] = False
        self.check_failure(s, "missing_front")

    def test_weak_exterior(self):
        s = sample()
        s.right[0, :, -3:] -= 7.
        self.check_failure(s, "no_stereo_break")

    def test_competing_print(self):
        s = sample()
        s.left[:, :, 3] += 20.
        s.right[:, :, 3] += 20.
        self.check_failure(s, "competing_step")

    def test_transient(self):
        s = sample()
        s.right[0, :, 7] = 15.
        self.check_failure(s, "split_optical_step")

    def test_single_region(self):
        s = sample()
        self.check_failure(replace(s, bins=np.ones_like(s.bins)), "missing_front")

    def test_aliasing_quarantined(self):
        s = sample()
        s.error[0, 0, -2] = np.nan
        self.check_failure(s, "unusable_swath")

    def test_true_geometry(self):
        args, ev, frames = scene()
        log = {}
        top = cap.rescue(panel.scan, args, ev, frames, [(50., .4), (60., .38)], log)
        self.assertTrue(log["confirmed"])
        self.assertAlmostEqual(top[0], 59.5, delta=.2)
        self.assertEqual(args[5][1], 50.)

    def test_no_third_or_non_top(self):
        args, ev, frames = scene()
        with self.assertRaisesRegex(measure.NUMERIC, "not_two"):
            cap.rescue(panel.scan, args, ev, frames, [(50., .4), (60., .38), (54., .37)], {})
        with self.assertRaisesRegex(measure.NUMERIC, "not_upper"):
            cap.rescue(panel.scan, args[:7]+(-1, 12.), ev, frames, [], {})

    def test_already_good_unmodified(self):
        args, ev, frames = scene()
        with patch.object(cap, "rescue", side_effect=AssertionError("called")):
            result = study.capture(ev, frames, {}, lambda *a: 42, *args)
            self.assertEqual(result, 42)

    def test_lower_ambiguity_stays_rejected(self):
        args, ev, frames = scene()
        def reject(*_):
            raise ValueError("ambiguous_border")
        with self.assertRaisesRegex(ValueError, "ambiguous_border"):
            study.capture(ev, frames, {}, reject, *args[:7], -1, 12.)

    def test_audit_completeness(self):
        for stats in ({"audit.calls": 2}, {"audit.errors": 1}, {"a.disagreement": 1}):
            with self.assertRaises(ValueError):
                study.checked(stats)
        study.checked({"audit.calls": 2, "audit.complete": 2})


if __name__ == "__main__":
    unittest.main()
