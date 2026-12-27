"""Analytic foreground tests, no stored samples."""

import unittest, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20.extent import Occupancy, estimate
from types import SimpleNamespace as Bag


def make(inlier=True, narrow=False):
    a = Occupancy.__new__(Occupancy)
    a.l, a.h, a.margin, a.t, a.height = -106.0, 106.0, 28.0, 12.0, 140.0
    x = np.arange(-128.0, 128.0, 0.25)
    xyz = np.arange(-106.0, 109.0, 4.0)
    band = np.arange(30.0, 118.0, 4.0)
    X, Y = np.meshgrid(xyz, band)
    if not inlier:
        Y[:] = 55
    a.data = X.ravel(), Y.ravel(), None
    a.s = Bag(step=4)
    edge = (abs(x) > 104.75) & (abs(x) < 105.75)
    e = np.where(edge, 13.0, 0.0)
    r = np.where(abs(x) > 105.0, 0.0, 0.17)
    if narrow:
        r[(x < -85) & (x >= -96)] = -0.1
        r[(x >= -85) & (x < -73)] = 1.0
        e[abs(x + 85) < 1] = 99.0
    a.slab = lambda: (x, x, e, e, r, x)
    return a


class Test(unittest.TestCase):
    def test_three_strips(self):
        np.testing.assert_allclose(make().limits(), [-101, 101])
        np.testing.assert_allclose(make(False).limits(), [-78, 78])

    def test_repeated_paper(self):
        p = make(True, True)
        old = super(Occupancy, p).ends()
        corrected = p.ends()
        self.assertGreater(old[0] - corrected[0], 15)
        self.assertLess(abs(corrected[0] + 105.0), 1.5)
        self.assertEqual(old[1], corrected[1])

    def test_noise_is_not_a_wall(self):
        p = make(False, True)
        np.testing.assert_array_equal(super(Occupancy, p).ends(), p.ends())

    def test_no_photometric_peak(self):
        p = make()
        p.slab = lambda: tuple(np.zeros(170) for _ in range(6))
        with self.assertRaisesRegex(ValueError, "no_supported_transition"):
            p.ends()

    def test_witness(self):
        with self.assertRaisesRegex(ValueError, "witness"):
            estimate([], {}, confirmed=False, same_support=True)


if __name__ == "__main__":
    unittest.main()
