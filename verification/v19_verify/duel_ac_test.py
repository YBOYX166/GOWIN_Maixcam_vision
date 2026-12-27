"""Synthetic corner directions, observability and PSF differentiation."""
import unittest
from dev_roll import np
import duel_ac as a


class CornerTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-12:13, -12:13]
        self.xy = np.column_stack([x.ravel(), y.ravel()])
        self.angle = np.array([[[1.,0.], [0.,1.]]])
        self.shift = np.array([.82,-.60])
        self.proj = np.einsum("ij,skj->isk", self.xy, self.angle)
        self.m, self.dm = a._design(self.proj, self.angle, self.shift, 1.)

    def test_analytic_derivative(self):
        for i, direction in enumerate(np.eye(2)):
            y, _ = a._design(self.proj, self.angle, self.shift+1.e-6*direction, 1.)
            self.assertLess(np.max(abs((y-self.m)*1.e6-self.dm[:, :, i])), 1.e-6)

    def test_true_displacement(self):
        observation = self.m @ np.array([36., 172.])
        delta, info = a._fit(observation, self.xy, self.angle, np.ones(len(observation)))
        self.assertLess(np.linalg.norm(self.shift-delta), .01)
        self.assertGreater(np.linalg.eigvalsh(info).min(), 1.)

    def test_constant_region_uninformative(self):
        y = self.m @ np.array([91., 91.])
        self.assertIsNone(a._fit(y, self.xy, self.angle, np.ones(len(y))))

    def test_interior_no_background(self):
        v = np.sqrt(.75)
        y_shape = np.array([[[0., 1.], [v,.5]], [[-v,-.5], [-v,.5]], [[v,-.5], [0.,-1.]]])
        proj = np.einsum("ij,skj->isk", self.xy, y_shape)
        m, dm = a._design(proj, y_shape, self.shift, 1.)
        self.assertTrue(np.isfinite(m).all())
        self.assertLess(np.max(abs(m.sum(axis=1) - 1.)), 1.e-8)
        self.assertLess(np.max(abs(dm.sum(axis=1))), 1.e-8)

    def test_abstention(self):
        model, _ = a.solve(None, {}, None, None, None)
        self.assertNotIn("dims", model)
        self.assertIn("reason", model)


if __name__ == "__main__":
    unittest.main()
