"""Analytic grayscale controls. No images, camera files or calibration read."""
import unittest

import numpy as np

if __package__:
    from .trace_sides import trace
else:
    from trace_sides import trace


HEX = np.array([[154.3, 178.3], [281.1, 105.7], [433.6, 175.4],
                [433.6, 323.5], [278.4, 395.2], [154.3, 319.1]])
SHIFT = np.array([[-1.9, .7], [2., -2.2], [.9, 2.], [-1.7, -1.2],
                  [1.8, 1.9], [1.3, -1.8]])


def render(vertices=HEX, *, dark=False, blur=1., ink=False, contrast=123., noisy=False):
    y, x = np.ogrid[:480, :640]
    d = np.full((480, 640), np.inf)
    for i, (a, b) in enumerate(vertices):
        dx, dy = vertices[(i+1) % 6]-vertices[i]
        np.minimum(d, ((y-b)*dx-(x-a)*dy)/np.hypot(dx, dy), out=d)
    mask = .5+.5*np.tanh(d/blur)
    light = 43.+.068*x+.047*y
    if ink:
        # A second crisp transition four pixels inside the right upright.
        contrast = contrast-90.*(.5+.5*np.tanh((vertices[2, 0]-4.-x)/.85))
    image = light+contrast*(1.-mask if dark else mask)
    if noisy:
        image += np.random.default_rng(47).normal(0., .8, image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


class TraceSides(unittest.TestCase):
    def test_both_polarities_vertical_sides_and_perturbed_search(self):
        for dark in (False, True):
            image = render(dark=dark, noisy=True)
            image.flags.writeable = False
            fits = []
            for sign in (1, -1):
                expected = HEX+sign*SHIFT
                expected.flags.writeable = False
                result = trace(image, expected)
                self.assertEqual(result.shape, (6, 2))
                self.assertTrue(np.issubdtype(result.dtype, np.floating))
                self.assertFalse(np.shares_memory(result, expected))
                np.testing.assert_allclose(result, HEX, atol=.45)
                fits.append(result)
            np.testing.assert_allclose(fits[0], fits[1], atol=.35)

    def test_local_occlusion_and_spatial_polarity_change(self):
        image = render()
        image[:, :245] = render(dark=True)[:, :245]
        image[222:258, 410:465] = 77
        np.testing.assert_allclose(trace(image, HEX+SHIFT), HEX, atol=.5)

    def test_short_resolved_slope(self):
        small = HEX.copy()
        small[1] = small[0]+[18., -10.]
        np.testing.assert_allclose(trace(render(small), small+.5*SHIFT), small, atol=.75)

    def test_missing_edge_is_not_supplied_by_a_perfect_prediction(self):
        image = render()
        image[158:341, 418:452] = 91
        with self.assertRaisesRegex(ValueError, "^weak_edge$"):
            trace(image, HEX)
        with self.assertRaises(ValueError):
            trace(render(), HEX+[8., 0.])

    def test_parallel_ink_track_must_not_be_ranked_by_proximity(self):
        with self.assertRaisesRegex(ValueError, "^ambiguous_edge$"):
            trace(render(ink=True), HEX)

    def test_soft_shadow_and_flat_or_weak_light_are_not_contours(self):
        for image in (render(blur=7.), render(contrast=2.), np.full((480, 640), 127, np.uint8)):
            with self.assertRaisesRegex(ValueError, "^weak_edge$"):
                trace(image, HEX)

    def test_nearly_parallel_adjacent_edges_and_tiny_segments(self):
        flat = HEX.copy()
        flat[1, 1] = 175.
        with self.assertRaisesRegex(ValueError, "^parallel_edges$"):
            trace(render(flat), flat)
        short = HEX.copy()
        short[1] = short[0]+[4., -3.]
        with self.assertRaisesRegex(ValueError, "^short_edge$"):
            trace(render(short), short)

    def test_real_hd_addressing_without_resampling(self):
        vga = render()
        hd = np.zeros((720, 1280), np.uint8)
        hd[238:718, 640:1280] = vga
        shift = [640., 238.]
        np.testing.assert_allclose(trace(hd, HEX+shift)-shift, trace(vga, HEX), atol=1.e-8)

    def test_invalid_data_rejects_without_wraparound_or_reflection(self):
        image = render()
        for bad in (HEX[1:], HEX[::-1], HEX-[200., 0.], np.full_like(HEX, np.nan)):
            with self.assertRaises(ValueError):
                trace(image, bad)
        for bad in (image[:200], image[..., None], image.astype(np.float32)):
            with self.assertRaisesRegex(ValueError, "^invalid_image$"):
                trace(bad, HEX)


if __name__ == "__main__":
    unittest.main()
