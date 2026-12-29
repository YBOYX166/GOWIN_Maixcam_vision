"""Analytic single-image controls. Pixel truth is used only for assertions."""
import unittest

import numpy as np

if __package__:
    from . import strip_line as sl
else:
    import strip_line as sl


Y, X = np.ogrid[:160, :240]
HORIZONTAL = np.array([[30., 70.], [210., 70.]])


def _band(ends=HORIZONTAL, shift=(0., 0.), sign=1.):
    a, b = ends
    dx, dy = b-a
    normal = np.array([-dy, dx])/np.hypot(dx, dy)
    start, end = ends + np.asarray(shift)[:, None]*normal
    edge = end-start
    length = np.linalg.norm(edge)
    return start, edge, length, sign*np.array([-edge[1], edge[0]])/length


def _distance(ends):
    a, _, _, n = _band(ends)
    return (X-a[0])*n[0]+(Y-a[1])*n[1]


def _step(d, width=.8):
    return .5+.5*np.tanh(d/width)


def _image(gray):
    image = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    image.flags.writeable = False
    return image


class StripLine(unittest.TestCase):
    def measured(self, image, truth=HORIZONTAL, shift=(0., 0.), sign=1., atol=.4):
        args = _band(truth, shift, sign)
        for a in (args[0], args[1], args[3]):
            a.flags.writeable = False
        line = sl.locate(image, *args)
        self.assertEqual(line.dtype, np.float64)
        self.assertEqual(line.shape, (3,))
        self.assertAlmostEqual(np.linalg.norm(line[:2]), 1., places=12)
        self.assertGreater(line[:2] @ args[3], 0.)
        np.testing.assert_allclose(truth @ line[:2]+line[2], 0., atol=atol)
        return line

    def test_epipolar_parallel_vertical_slanted_and_reversed_normal(self):
        for truth in (HORIZONTAL+[0., .31], np.array([[112.7, 20.], [112.7, 142.]]),
                      np.array([[27.2, 42.6], [214.4, 109.8]])):
            image = _image(187.-112.*_step(_distance(truth)))
            with self.subTest(truth=truth):
                fwd = self.measured(image, truth, (2.3, -1.4))
                rev = self.measured(image, truth, (2.3, -1.4), -1.)
                np.testing.assert_allclose(fwd, -rev, atol=.08)
                self.measured(image, truth[::-1], (1.6, 1.6))

    def test_single_displaced_band_does_not_supply_position(self):
        image = _image(48.+105.*_step(_distance(HORIZONTAL)))
        for offset in (-3.4, 3.4):
            self.measured(image, shift=(offset, offset))
        with self.assertRaises(ValueError):
            sl.locate(image, *_band(shift=(10., 10.)))

    def test_low_contrast_with_noise_and_no_signal(self):
        d = _distance(HORIZONTAL)
        noise = np.random.default_rng(573).normal(0., .8, d.shape)
        self.measured(_image(87.+18.*_step(d)+noise), shift=(1.2, -.8))
        for gray in (91.+2.*_step(d), 109.+noise, 88.+.5*d):
            with self.assertRaises(ValueError):
                sl.locate(_image(gray), *_band())

    def test_unrelated_background_peaks_do_not_define_a_parallel_edge(self):
        # Six clean columns and five textured columns in each period.
        # The latter give the original rival vote >40% distributed support
        # within a pixel, but neither phase nor signed step repeats.
        d = _distance(HORIZONTAL)
        i = X % 11
        amplitude = np.array([38, 0, -38, 0, 0, 38, 0, -38, 0, 38, 0])[i]
        jitter = np.array([-.65, 0, .65, 0, 0, 0., 0, -.65, 0, .65, 0])[i]
        texture = amplitude*(1.-_step(d+4.-jitter, .65))
        image = _image(73.+108.*_step(d)+texture)
        with self.assertRaisesRegex(ValueError, "ambiguous_edge"):
            sl.trace._line(image, *_band())
        self.measured(image)

    def test_shadow_is_not_a_measured_edge(self):
        d = _distance(HORIZONTAL)
        with self.assertRaises(ValueError):
            sl.locate(_image(55.+126.*_step(d, 8.)), *_band())
        self.measured(_image(45.+40.*_step(d+4., 8.)+115.*_step(d)))

    def test_parallel_ink_rejects_even_when_weak_or_partially_hidden(self):
        d = _distance(HORIZONTAL)
        main = 55.+118.*_step(d)
        for ink in (32.*_step(d-4.), 71.*_step(d-4.)*((X < 98) | (X > 133)),
                    32.*_step(d-4.)*np.where(X % 2, -1., 1.)):
            with self.assertRaisesRegex(ValueError, "ambiguous_edge"):
                sl.locate(_image(main-ink), *_band())

    def test_local_occlusion_and_loss_of_span(self):
        main = 60.+88.*_step(_distance(HORIZONTAL))
        self.measured(_image(np.where((X > 95) & (X < 137), 101., main)))
        for mask in ((X < 90) | (X > 145), X < 100):
            with self.assertRaises(ValueError):
                sl.locate(_image(np.where(mask, 101., main)), *_band())

    def test_short_ambiguous_band_and_clipping(self):
        d = _distance(HORIZONTAL)
        image = _image(44.+115.*_step(d)-45.*_step(d-4.))
        with self.assertRaisesRegex(ValueError, "short_ambiguous_strip"):
            sl.locate(image, *_band(np.array([[80., 70.], [102., 70.]])))
        with self.assertRaisesRegex(ValueError, "clipped_profiles"):
            sl.locate(image, *_band(HORIZONTAL-[0., 67.]))
        with self.assertRaisesRegex(ValueError, "invalid_segment"):
            sl.locate(image, *_band()[:3], [1., 0.])


if __name__ == "__main__":
    unittest.main()
