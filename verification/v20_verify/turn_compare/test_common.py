"""Numerical checks for the offline three-pose reprojection experiment."""
from itertools import permutations
from unittest import TestCase, main

from test_fit import CAM, fit, box, np
from geometry_v11.v20.turn_compare import common


def at(yaw, size, z, flip=False):
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    axes = np.array([[0., -1., 0.], [c, 0., s], [-s, 0., c]])
    sides = [size[2], size[0], size[1]]
    if flip:
        axes[[1, 2]] = axes[[2, 1]]
        sides[1], sides[2] = sides[2], sides[1]
    return [36., 110., z] + ((fit.lines.COEFFICIENTS-.5)*sides) @ axes


class Projection(TestCase):
    def setUp(self):
        self.views = [at(17, [250., 121., 155.], 850.),
                      at(-41, [254., 117., 152.], 1150., True),
                      at(79, [249., 123., 150.], 2140.)]

    def test_exact_projection_and_gradients(self):
        q = common.Envelope.read(self.views, CAM)
        x = np.array([251., 121.2, 151.5])
        r, j = q.residual(x)
        ref = [common.repeat_projection.movement(v, x, CAM) for v in self.views]
        np.testing.assert_allclose(r.reshape(3, 16).max(1), ref, atol=1.e-9)
        h = 1.e-5
        fd = np.stack([(q.residual(x+i)[0] - q.residual(x-i)[0])/(2*h)
                       for i in h*np.eye(3)], axis=1)
        np.testing.assert_allclose(j, fd, atol=1.e-7)

    def test_consistent_without_known_scale_or_order(self):
        x = np.array([300., 141., 155.])
        v = [at(18, x, 1100.), at(45, x, 900., True), at(65, x, 1620.)]
        y, radius = common.solve(v, CAM)
        np.testing.assert_allclose(y, x)
        self.assertLess(radius, 1.e-8)

    def test_no_favored_pose(self):
        q = common.Envelope.read(self.views, CAM)
        starting = q.residual(np.median(q.sides, axis=0))[0].max()
        size, best = common.solve(self.views, CAM)
        self.assertLess(best, starting)
        for order in permutations(self.views):
            dims, radius = common.solve(order, CAM)
            self.assertAlmostEqual(radius, best, places=5)
            self.assertTrue(np.all(dims >= q.sides.min(0)-1.e-8))
            self.assertTrue(np.all(dims <= q.sides.max(0)+1.e-8))
        self.assertTrue(np.all(np.isfinite(size)))

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "three_views_required"):
            common.solve(self.views[:2], CAM)
        with self.assertRaisesRegex(ValueError, "ambiguous_axis"):
            common.solve([*self.views[:2], box(111.)["corners"]], CAM)
        with self.assertRaisesRegex(ValueError, "inconsistent_rigid_spans"):
            common.solve([*self.views[:2], at(31, [370., 121., 155.], 1300.)], CAM)


if __name__ == "__main__":
    main()
