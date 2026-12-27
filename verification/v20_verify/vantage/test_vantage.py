"""Optical checks on constructed solids. No images or device IO."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11 import measure
from geometry_v11.v20 import vantage as v
from geometry_v11.v20.continuity import footprint
from geometry_v11.v20.continuity.borders import Pose, projection


HD = dict(fx=1120., fy=1126., baseline_mm=32., cx=636., cy=362., d_cx=.23,
          width=1280, height=720)
VGA = dict(fx=585., fy=589., baseline_mm=30.4, cx=318., cy=237., d_cx=-.17,
           width=640, height=480)


def fixture(cam, yaw=15., depth=2000., width=210., x=0., tilt=12., roll=0.):
    a, t, r = np.deg2rad([yaw, tilt, roll])
    vert = np.array([0., -np.cos(t), -np.sin(t)])
    right = np.array([1., 0., 0.])
    back = np.array([0., -np.sin(t), np.cos(t)])
    long = right*np.cos(a) + back*np.sin(a)
    other = back*np.cos(a) - right*np.sin(a)
    rot = np.array([[np.cos(r), np.sin(r), 0.], [-np.sin(r), np.cos(r), 0.], [0., 0., 1.]])
    axes = np.array([vert*216., long*420., other*width]) @ rot
    bits = ((np.arange(8)[:, None] & [1, 2, 4]) > 0).astype(float)-.5
    points = [x+cam["baseline_mm"]*.5, 26., depth] + bits @ axes
    return dict(measure.geometry([420., width, 216.], points, cam), method="walls")


def dense(pose, cam, k):
    left, right = projection(pose.xyz()[pose.panel(k)], cam)
    count = footprint.Count()
    for _, _, pts in footprint._tiles(pose, cam, k, left, right):
        count.add(pts)
    return count.summary()


class TestVantage(unittest.TestCase):
    def test_exact_scanline(self):
        for cam in (HD, VGA):
            for a in (14., -32., 46., 71.):
                p = Pose.read(fixture(cam, a, x=-42., roll=6.), cam)
                for k in (0, 1):
                    with self.subTest(width=cam["width"], angle=a, axis=k):
                        actual = dense(p, cam, k)
                        row = v._extent(p, cam, k)
                        self.assertEqual(row["n"], actual["n"])
                        np.testing.assert_allclose(row["span"], actual["span"], atol=1.e-9)
                        self.assertEqual(row["sufficient"], actual["sufficient"])
                        padded = v._extent(p, cam, k, pad=.5)
                        self.assertLessEqual(padded["n"], row["n"])
                        self.assertTrue(np.all(np.array(padded["span"]) <= np.array(row["span"])+1.e-9))

    def test_each_endpoint(self):
        for a in (14., -14.):
            # Do not use the planner's rotation or feasibility test as our oracle.
            start = fixture(HD, a)
            info = v.suggest(start, HD)
            self.assertEqual(info["reason"],"retry_turn", info)
            self.assertFalse(info["current"][0]["sufficient"])
            self.assertFalse(info["accepted"] or info["accuracy_verified"] or info["metric_authorized"])
            cue = info["cue"]
            self.assertEqual(cue["away"], "right" if a>0 else "left")
            for err in np.arange(-5., 5.1, .5):
                vertex = fixture(HD, a+np.sign(a)*(cue["angle_deg"]+err))
                pose = Pose.read(vertex, HD)
                for k in (0, 1):
                    row = dense(pose, HD, k)
                    self.assertTrue(row["sufficient"])
                    self.assertGreaterEqual(row["n"], cue["min_count"])
                    self.assertGreaterEqual(min(row["span"])+1.e-9, cue["min_extent"])

    def test_no_unnecessary_retake(self):
        for cam in (HD, VGA):
            info = v.suggest(fixture(cam, 42.), cam)
            self.assertEqual(info["reason"], "area_available")
            self.assertIsNone(info["cue"])
        old = {k:v0 for k,v0 in VGA.items() if k not in ("width","height")}
        self.assertEqual(v.suggest(fixture(VGA,42.),old), v.suggest(fixture(VGA,42.),VGA))

    def test_receipt_uses_only_the_recorded_view(self):
        for cam in (VGA, HD):
            for angle in (11., 43.):
                model = fixture(cam, angle)
                check = v.report(model["corners"], cam)
                expected = v.suggest(model, cam)["current"]
                self.assertEqual(check["count_min"], min(q["n"] for q in expected))
                self.assertEqual(check["min_fraction"], min(min(q["span"]) for q in expected))
                self.assertEqual(check["sufficient"], angle == 43.)
                self.assertTrue(check["diagnostic_only"])
                self.assertFalse(check["verified_depth"])
                self.assertNotIn("corners",check)
                self.assertNotIn("dims",check)

    def test_no_bad_instructions(self):
        thin = v.suggest(fixture(VGA, 14., depth=3000., width=45.), VGA)
        self.assertEqual(thin["reason"], "no_safe_turn")
        self.assertIsNone(thin["cue"])
        beyond_d96 = dict(HD, baseline_mm=63.)
        close = v.suggest(fixture(beyond_d96, 14., depth=810.), beyond_d96)
        self.assertEqual(close["reason"],"out_of_view_or_range")
        self.assertIsNone(close["cue"])
        with self.assertRaisesRegex(ValueError, "clipped_stereo"):
            v.suggest(fixture(HD, 14.), dict(HD, cx=1260.))
        with self.assertRaisesRegex(ValueError, "inconsistent_shape"):
            v.suggest(dict(fixture(HD), volume_cm3=123.), HD)
        with self.assertRaisesRegex(ValueError, "unsupported_size"):
            v.suggest(fixture(HD), dict(HD, height=721))
        with self.assertRaisesRegex(ValueError, "unsupported_size"):
            v.suggest(fixture(VGA), {k:n for k,n in VGA.items() if k!="width"})


if __name__ == "__main__":
    unittest.main()
