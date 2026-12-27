"""Synthetic inputs for the shared centre model. No stored predictions."""

import unittest

import closed_fit
from closed_fit import rigid
from test_recover import model, hd_scene, np
from geometry_v11.v20 import wire


class FixedCentre(unittest.TestCase):
    def setUp(self):
        self.cam = hd_scene.camera("hd_crop")
        self.boxes = [model(self.cam, y) for y in (-15, -42, -67)]

    def shape(self, boxes=None):
        return rigid.Layout.from_boxes(boxes or self.boxes, self.cam, confirmed=True, fixed=True)

    def test_coordinate_frame(self):
        fg, p = self.shape()
        xyz = fg.vertices(p)
        np.testing.assert_allclose(xyz, [b["corners"] for b in self.boxes], atol=1.0e-8)
        p[7] = np.pi / 16.0
        moved = fg.vertices(p)
        np.testing.assert_allclose(moved[[0, 2]], xyz[[0, 2]], atol=1.0e-8)
        np.testing.assert_allclose(moved.mean(1), xyz.mean(1), atol=1.0e-8)
        self.assertGreater(abs(moved[1] - xyz[1]).max(), 1.0)
        first = np.linalg.norm(xyz[:, 0:1] - xyz, axis=-1)
        second = np.linalg.norm(moved[:, 0:1] - moved, axis=-1)
        np.testing.assert_allclose(first, second, atol=1.0e-8)
        p[0], p[1] = p[1], p[0]
        with self.assertRaisesRegex(ValueError, "axis_inversion"):
            fg.vertices(p)

    def test_motion(self):
        for m, e in [
            (self.boxes[0], "repeat_bearing"),
            (model(self.cam, -67, (25.0, 0.0, 0.0)), "pivot_moved"),
            (model(self.cam, -67, spin=5.0), "different_vertical"),
        ]:
            with self.assertRaisesRegex(ValueError, e):
                self.shape(self.boxes[:2] + [m])

    def test_confirmation(self):
        for fixed, confirmed in [(True, False), (False, True), (False, False), (True, 1)]:
            with self.assertRaisesRegex(ValueError, "confirmed_pivot_required"):
                rigid.refine(self.boxes, self.cam, None, None, confirmed=confirmed, fixed=fixed)

    def test_duplicate_burst(self):
        def test(frames):
            rigid.refine(self.boxes, self.cam, frames, frames, confirmed=True, fixed=True)

        f = np.zeros(rigid.hd_probe.HD, wire.DTYPE)
        with self.assertRaisesRegex(ValueError, "expected_hd"):
            test([f] * 3)
        f.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "missing_views"):
            test([f] * 2)
        with self.assertRaisesRegex(ValueError, "repeated_exposure"):
            test([f] * 3)


if __name__ == "__main__":
    unittest.main()
