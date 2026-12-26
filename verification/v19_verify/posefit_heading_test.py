"""No false exclusion on feasible poses at different yaw, up and depth."""
import unittest

import dev_roll as d
from geometry_v11 import measure
from posefit_heading import center_lower, exclude, RADIUS
from posefit_radius import superset, bound
from posefit_rays import move
from posefit_test import fixture

np = d.np


class Bounds(unittest.TestCase):
    def test_valid_pose_in_relaxation(self):
        for z, yaw, polarity in ((595., 0., 1.), (975., -36., -1.), (2110., 41., 1.), (2711., 75., -1.)):
            seed = fixture(z, yaw, polarity)
            p = move(seed, np.array([.7, -.3, .06, .001, .002, -.002, .5, -.8, .21]))
            item = measure.geometry(seed.side[[1, 2, 0]], seed.points(), seed.cam)
            ref = measure.geometry(p.side[[1, 2, 0]], p.points(), p.cam)
            for eye in ("left", "right"):
                self.assertLess(np.linalg.norm(np.array(ref[eye])-item[eye], axis=-1).max(), RADIUS)
            x = np.vstack([p.center, p.axes*p.side[:, None]]).ravel()
            dims = np.r_[ref["rig_range_mm"], p.side]
            choices = np.array([.99, 1.01])[:, None]*dims
            up = seed.axes[0]
            A, b, box = superset(item, up, choices, RADIUS, True)
            self.assertLessEqual(float(np.max(A@x-b)), 1.e-7)
            self.assertTrue(np.all(abs(x) <= box))
            t, v = center_lower(item, choices)
            self.assertLessEqual(t@x, v+1.e-7)
            self.assertFalse(exclude(item, up, choices)[0])

    def test_verified_infeasibility(self):
        # The relaxation itself permits any translational or angular jump.
        # A proof must still survive the residual in the numerical dual.
        A = np.zeros((2, 12))
        A[:, 0] = [1., -1.]
        self.assertGreater(bound(A, np.array([1., -3.]), np.ones(12)*5.), .9)
        self.assertLessEqual(bound(A, np.array([1., 3.]), np.ones(12)*5.), 0.)


if __name__ == "__main__":
    unittest.main()
