"""Contract and measurement tests. Only mathematical inputs are needed."""

import unittest
import angles
import hd_scene
from geometry_v11.v20 import hd_probe, recover
from geometry_v11.v20.recover import band, rim
from hd_scene import np


def model(cam, angle, shift=(0.0, 0.0, 0.0), spin=0.0):
    scene = hd_scene.Scene(1500, angle, "print", "pilot", 72)
    origin, axes, _ = hd_scene.placement(scene)
    c, s = np.cos(np.radians(spin)), np.sin(np.radians(spin))
    axes = axes @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    idx = ((np.arange(8)[:, None] & [2, 4, 1]) > 0) - 0.5
    xyz = origin + np.asarray(shift)
    pts = xyz + (idx * hd_scene.DIMS[scene.form]) @ axes
    return dict(
        hd_probe.geometry(dict(corners=pts.tolist()), cam), accuracy_verified=False, method="facets"
    )


class Recovery(unittest.TestCase):
    def test_finite_lid(self):
        pts = np.zeros((8, 2))
        pts[band.UPPER] = [[0.0, 2.0], [18.0, 2.0], [16.0, 5.0], [2.0, 5.0]]
        for i, j in ((1, 3), (3, 1)):
            where, d, gaps, span = band.ray(pts, i, j)
            np.testing.assert_allclose(d, [0.0, 1.0])
            np.testing.assert_allclose(gaps, 3.0)
            self.assertEqual(span, 18.0)
        with self.assertRaisesRegex(ValueError, "flat_projection"):
            band.ray(pts, 1, 1)

    def test_subpixel_after_blur(self):
        gap = np.array([1.3, 2.2, 3.6, 4.3])
        offset = np.array([-1.75, 0.25, 0.75, -0.5])
        t = band.OFFSETS - offset[:, None]
        for blur in band.BLUR:
            for sign in (1.0, -1.0):
                u = np.tanh(0.85 * t / blur)
                v = np.tanh(0.85 * (t - gap[:, None]) / blur)
                loc, polarity, ok = band.response(110.0 + sign * (44.0 * u - 31.0 * v), gap)
                self.assertTrue(ok.all())
                np.testing.assert_allclose(loc, offset)
                self.assertTrue((polarity == sign).all())

    def test_a_border_or_one_step_is_insufficient(self):
        t = band.OFFSETS[None, :] - 0.625
        for s in [0.0 * t, np.tanh(0.85 * t / 0.9), np.tanh(0.85 * (t - 3.0) / 1.25)]:
            self.assertFalse(band.response(180.0 - 59.0 * s, np.array([3.0]))[-1].any())

    def test_shift_and_lean(self):
        cam = hd_scene.camera("hd_crop")
        first = model(cam, 15)
        center, dims = recover.reference([first, model(cam, 40)], cam)
        np.testing.assert_allclose(center, first["xyz"], atol=1.e-10)
        np.testing.assert_allclose(dims, first["dims"])
        for other, reason in [
            (first, "repeat_bearing"),
            (model(cam, 40, (27.0, 0.0, 0.0)), "different_pivot"),
            (model(cam, 40, (0.0, 0.0, 135.0)), "different_pivot"),
            (model(cam, 40, spin=6.0), "different_vertical"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                recover.reference([first, other], cam)

    def test_operator_confirmation(self):
        for action in [recover.recover, rim.recover]:
            for ok, fixed in ((False, True), (True, False), (1, True)):
                with self.assertRaisesRegex(ValueError, "confirm_one_fixed_pivot"):
                    action([], {}, [], confirmed=ok, fixed=fixed)


if __name__ == "__main__":
    unittest.main()
