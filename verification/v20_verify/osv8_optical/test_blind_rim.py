"""Small analytic coverage mixtures only. No files or calibration."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if __package__:
    from . import blind_rim as rim
else:
    import blind_rim as rim


HEX = np.array([[184.3, 170.5], [289.4, 126.4], [431.6, 172.4],
                [431.6, 313.1], [306.7, 369.6], [184.3, 316.5]])


def scene(ink=False, dark=False, shadow_only=False, registered=False):
    rng = np.random.default_rng(381)
    empty = cv.GaussianBlur(rng.integers(28, 176, (480, 640), np.uint8), (3, 3), .6)
    tx, ty = (3, -2) if registered else (0, 0)
    transform = np.array([[1., 0., tx], [0., 1., ty]])
    floor = cv.warpAffine(empty, transform, (640, 480), borderMode=cv.BORDER_REPLICATE)
    y, x = np.ogrid[:480, :640]
    distance = np.full(floor.shape, np.inf, np.float32)
    for i, (u, v) in enumerate(HEX):
        dx, dy = HEX[(i+1) % 6]-HEX[i]
        np.minimum(distance, ((y-v)*dx-(x-u)*dy)/np.hypot(dx, dy), out=distance)
    alpha = .5+.5*np.tanh(distance/1.25)
    if shadow_only:
        observed = floor*(1.-.42*alpha)
    else:
        front = (42. if dark else 182.)+.023*(x-320)
        if ink:
            # Interior vertical print edge and an oblique shadow on the floor.
            front = front-112.*(x > HEX[2, 0]-4.5)
            fade = .8+.2*np.tanh((y-.31*x-185.)/1.8)
            floor = floor*fade
        observed = front*alpha+floor*(1.-alpha)
    image = np.rint(observed).clip(0, 255).astype(np.uint8)
    mask = np.uint8(distance >= 0.)
    core = cv.erode(mask, np.ones((11, 11), np.uint8))
    region = core, cv.boundingRect(mask), transform, np.zeros((4, 2))
    image.flags.writeable = empty.flags.writeable = False
    return image, empty, region


class BlindRim(unittest.TestCase):
    def test_both_polarities_and_frame_of_reference(self):
        for dark in (True, False):
            a, b, region = scene(dark=dark, registered=True)
            with patch.object(rim.panel, "_walls", side_effect=AssertionError("no other eye")):
                result = rim.corners(a, b, region)
            self.assertEqual(result.shape, (6, 2))
            self.assertEqual(result.dtype, np.float64)
            errors = np.linalg.norm(result-HEX, axis=1)
            self.assertLess(float(np.median(errors)), .75)
            self.assertLess(float(errors.max()), 1.8)
            self.assertFalse(a.flags.writeable or b.flags.writeable)

    def test_illumination_and_parallel_interior_print(self):
        a, b, region = scene(ink=True)
        result = rim.corners(a, b, region)
        self.assertLess(np.max(abs(result[[2, 3], 0]-HEX[[2, 3], 0])), 1.)
        self.assertGreater(cv.contourArea(np.float32(result), True), 0.)

    def test_search_hull_is_not_a_measurement(self):
        a, b, region = scene()
        _, origin = rim.panel._boundary(a, b, region)
        jitter = np.array([[1.5, .5], [-1., 1.8], [2., -.3], [-2., 1.],
                           [1.5, -1.8], [-1., -.5]])
        results = []
        for sign in (1., -1.):
            with patch.object(rim.panel, "_hexagon", return_value=HEX-origin+sign*jitter):
                results.append(rim.corners(a, b, region))
        np.testing.assert_allclose(results[0], results[1], atol=.8)

    def test_coarse_contour_cannot_rescue_an_unmeasured_edge(self):
        a, b, region = scene()
        seed = rim.panel._boundary(a, b, region)
        partial = a.copy()
        partial[:, 414:] = b[:, 414:]
        with patch.object(rim.panel, "_boundary", return_value=seed):
            with self.assertRaises(ValueError):
                rim.corners(partial, b, region)

    def test_darkening_the_same_background_is_not_an_object(self):
        a, b, region = scene(shadow_only=True)
        for invalid in (a, b, a[:-1], a.astype(float), None):
            with self.assertRaises(ValueError) as failure:
                rim.corners(invalid, b, region)
            self.assertIsInstance(failure.exception, rim.panel.p._Insufficient)


if __name__ == "__main__":
    unittest.main()
