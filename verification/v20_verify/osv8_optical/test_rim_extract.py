"""Independent, in-memory monochrome silhouette controls."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if __package__:
    from . import rim_extract as rim
else:
    import rim_extract as rim

p = rim.p


def scene(*, shift=0., shadow=False, dark=False, flat=False, seed=317):
    """Render partial pixel coverage, optical blur and a textured floor."""
    e = np.array([293.65+shift, 260.45])
    l, r, t = np.array([[-32., -7.9], [53., -5.4], [1.1, -41.3]])
    q = np.stack((e+l+t, e+l+r+t, e+r+t, e+r, e, e+l))
    if flat:
        q = np.array([[261., 208.], [348., 208.], [348., 260.], [261., 260.]])
    rng = np.random.default_rng(seed)
    floor = rng.normal(187. if dark else 98., 9., (480, 640)).astype("f")
    field = floor.copy()
    area = np.s_[175:291, 220:385]
    y, x = np.mgrid[area]
    dist = np.full(x.shape, np.inf)
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        dx, dy = b-a
        dist = np.minimum(dist, (dx*(y-a[1])-dy*(x-a[0]))/np.hypot(dx, dy))
    alpha = np.clip(dist+.5, 0., 1.)
    if shadow:
        # Same floor pattern with a smooth, asymmetric darkening.
        contact = np.clip((y-241.)/12., 0., 1.)*np.exp(-(np.minimum(0., dist)/5.)**2)
        field[area] *= 1.-.34*contact*np.clip((x-230.)/62., .45, 1.)
    ink = np.full(x.shape, 74. if dark else 192.)
    ink[(dist > 5.) & ((x+2*y) % 19 < 4)] += 65. if dark else -65.
    field[area] = (1.-alpha)*field[area]+alpha*ink

    def sensor(src):
        return np.rint(cv.GaussianBlur(src, (7, 7), .85)).clip(0, 255).astype("u1")

    image, blank = sensor(field), sensor(floor)
    image.flags.writeable = blank.flags.writeable = False
    region = p._foreground(blank, image, np.ones_like(image), p._pose._anchors(blank))
    return image, blank, region, q


class TestRim(unittest.TestCase):
    def test_subpixel_small_top_in_global_coordinates(self):
        image, blank, region, expected = scene()
        with patch.object(rim.panel, "_walls", side_effect=AssertionError("second_eye_forbidden")):
            found = rim.corners(image, blank, region)
        self.assertEqual(found.shape, (6, 2))
        self.assertEqual(found.dtype, np.float64)
        errors = np.linalg.norm(found-expected, axis=1)
        self.assertLess(np.median(errors), .85)
        self.assertLess(errors.max(), 2.5)
        self.assertFalse(image.flags.writeable or blank.flags.writeable)
        self.assertGreater(cv.contourArea(np.float32(found), True), 0.)

    def test_shadow_does_not_define_bottom_or_stereo_row(self):
        measured = []
        for shift, seed in ((0., 817), (-7.4, 415)):
            image, blank, region, expected = scene(shift=shift, shadow=True, seed=seed)
            q = rim.corners(image, blank, region)
            self.assertLess(abs(q[:, 1]-expected[:, 1]).max(), 1.5)
            measured.append(q)
        left, right = measured
        self.assertLess(abs(left[:, 1]-right[:, 1]).max(), 1.5)
        self.assertTrue((left[:, 0] > right[:, 0]).all())
        # The existing two-eye gate is invoked only after both observations.
        self.assertEqual(rim.panel._walls(left, right).shape, (2, 2, 4, 2))

    def test_reversed_brightness_has_same_corner_order(self):
        image, blank, region, expected = scene(dark=True)
        found = rim.corners(image, blank, region)
        self.assertLess(abs(found-expected).max(), 2.5)

    def test_coarse_hull_need_not_already_resolve_the_roof(self):
        image, blank, region, expected = scene()
        # Deliberately remove the top split from the *search mask*.
        mask, offset = rim.panel._boundary(image, blank, region)
        occupied = np.flatnonzero(mask.any(axis=0))
        y = np.flatnonzero(mask.any(axis=1))[0]
        for x in occupied:
            first = np.flatnonzero(mask[:, x])[0]
            mask[y:first, x] = 1
        with patch.object(rim.panel, "_boundary", return_value=(mask, offset)):
            observed = rim.corners(image, blank, region)
        self.assertLess(np.max(abs(observed[:3]-expected[:3])), 2.5)

    def test_no_completion_of_a_rectangle_or_an_empty_frame(self):
        image, blank, region, _ = scene(flat=True)
        with self.assertRaises(p._Insufficient):
            rim.corners(image, blank, region)
        with self.assertRaises(p._Insufficient):
            rim.corners(blank, blank, region)

    def test_malformed_eye_does_not_emit_coordinates(self):
        image = np.zeros((480, 640), np.uint8)
        for wrong in (image[:-1], image.astype(float), image[None], None):
            with self.assertRaises(p._Insufficient):
                rim.corners(wrong, image, None)


if __name__ == "__main__":
    cv.setNumThreads(1)
    cv.setRNGSeed(0)
    unittest.main(verbosity=2)
