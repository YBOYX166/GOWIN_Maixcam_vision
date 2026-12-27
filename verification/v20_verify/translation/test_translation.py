"""Analytic invariants. No photos, calibration files or simulator required."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20 import translation as slide
from geometry_v11.v20.rigid import BITS


def scene(yaws=(16, 42, 71), tilt=15.0, floor=450.0, size=(342.0, 179.0, 161.0)):
    r = np.deg2rad(tilt)
    right = np.array([1.0, 0.0, 0.0])
    far = np.array([0.0, -np.sin(r), np.cos(r)])
    up = np.cross(right, far)
    L, W, H = size
    boxes = []
    for angle, (x, z) in zip(yaws, [(20, 1940), (-18, 2025), (18, 1980)], strict=True):
        a = np.deg2rad(angle)
        v = np.cos(a) * right - np.sin(a) * far
        w = np.sin(a) * right + np.cos(a) * far
        center = (H / 2 - floor) * up + x * right + z * far
        corners = center + BITS @ np.stack([up * H, v * L, w * W])
        boxes.append(dict(xyz=center, corners=corners, dims=list(size)))
    return boxes


class Slide(unittest.TestCase):
    def test_invert_three_centers(self):
        for tilt in (0.0, 15.0, 33.0):
            boxes = scene(tilt=tilt)
            g, p = slide.Ground.start(boxes, {})
            xyz = np.array([b["xyz"] for b in boxes])
            np.testing.assert_allclose(p[:3], boxes[0]["dims"])
            np.testing.assert_allclose(g.vertices(p), [b["corners"] for b in boxes], atol=1.0e-8)
            np.testing.assert_allclose(g.local(p)[:, 3:6], xyz, atol=1.0e-8)
            np.testing.assert_allclose(g.shifts(p).sum(axis=0), 0, atol=1.0e-8)
            self.assertAlmostEqual(g.offset, 450.0)
            p[9:] = 0
            np.testing.assert_allclose(g.shifts(p), 0)
            np.testing.assert_allclose(g.vertices(p), g.layout.vertices(p[:9]))

    def test_permute(self):
        a = scene()
        for k in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
            boxes = [a[i] for i in k]
            g, p = slide.Ground.start(boxes, None)
            np.testing.assert_allclose(g.vertices(p), [b["corners"] for b in boxes], atol=1.0e-8)

    def test_rigidity(self):
        g, p = slide.Ground.start(scene(), None)
        p[9:] += [12.0, -45.0, 67.0, -23.0]
        p[6:9] += [0.03, 0.05, -0.02]
        v = g.vertices(p)
        for corners in v:
            axes = corners[[1, 2, 4]] - corners[0]
            np.testing.assert_allclose(axes @ axes.T, np.diag(p[[2, 0, 1]] ** 2), atol=1.0e-7)
            self.assertAlmostEqual(np.min(corners @ g.layout.vertical), -450.0)

    def test_witness(self):
        for q, s in ((False, True), (True, None), (1, True), (True, 1)):
            with self.assertRaisesRegex(ValueError, "witness_required"):
                slide.estimate([], {}, confirmed=q, same_support=s)

    def test_evidence(self):
        for last, kind in (
            (scene(floor=516.0)[-1], "different_floor"),
            (scene(tilt=9.0)[-1], "different_vertical"),
        ):
            with self.assertRaisesRegex(ValueError, kind):
                slide.Ground.start(scene()[:2] + [last], None)
        for boxes, reason in [
            (scene(yaws=(12, 12, 53)), "repeat_bearing"),
            (scene(size=(202, 200, 80)), "ambiguous_axis"),
            (scene()[:2], "three_views"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                slide.Ground.start(boxes, None)
        far = scene(tilt=0.0)
        far[0]["xyz"][2] -= 528.0
        far[0]["corners"][:, 2] -= 528.0
        with self.assertRaisesRegex(ValueError, "too_far_apart"):
            slide.Ground.start(far, None)


if __name__ == "__main__":
    unittest.main()
