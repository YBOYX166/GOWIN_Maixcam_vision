"""Analytic checks independent of captures, labels, and measured dimensions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20 import view_balance as vb

item = vb.leverage.Observation
base = np.array([320., 148., 110.])


def case(offset, precision=1.):
    return item(base * np.exp(offset), np.eye(3) * precision)


class Balance(unittest.TestCase):
    def test_directional_support(self):
        # Each camera independently sees just one dimension clearly.
        obs = [case(.03 * (1. - np.eye(3)[i]), 1 + 99 * np.eye(3)[i]) for i in range(3)]
        for arm in vb.METHODS:
            result = vb.estimate(obs, arm)
            np.testing.assert_allclose(result.weights, 1 / 3)
            np.testing.assert_allclose(result.spans, base * np.exp(.06 / 102))

    def test_intersection_can_discard_redundant_view(self):
        obs = [case(.02, 2.), case(0., 5.), case(-.03, 1.)]
        r = vb.estimate(obs, "intersection")
        np.testing.assert_allclose(r.weights, [0., 1., 0.], atol=1e-8)
        np.testing.assert_allclose(r.spans, base)

    def test_worst_equals_two_active_extremes(self):
        # Squared penalties (x+0.03)^2 and 4(x-0.03)^2 coincide at x=.01.
        obs = [case(-.03), case(.003), case(.03, 4.)]
        r = vb.estimate(obs, "worst_view")
        np.testing.assert_allclose(r.spans, base * np.exp(.01), rtol=1e-8)
        np.testing.assert_allclose(r.weights, [2/3, 0, 1/3], atol=1e-7)

    def test_full_metric_stationarity(self):
        rnd = np.random.default_rng(193)
        obs = []
        for _ in range(4):
            a = rnd.normal(size=(3, 3))
            obs.append(item(base*np.exp(rnd.normal(size=3)*.02), a.T @ a + np.eye(3)))
        for arm in vb.METHODS:
            r = vb.estimate(obs, arm)
            sensitivity = np.array([o.p for o in obs])
            x = np.log(r.spans)
            delta = x - np.log([o.spans for o in obs])
            gradients = (sensitivity @ delta[:, :, None])[..., 0]
            np.testing.assert_allclose(r.weights @ gradients, 0., atol=1e-10)
            if arm == "intersection":
                m = np.einsum("i,ijk->jk", r.weights, sensitivity)
                gain = np.trace(sensitivity @ np.linalg.inv(m), axis1=-2, axis2=-1)
                self.assertLess(max(gain), 3.000001)
            else:
                q = (gradients * delta).sum(axis=1)
                self.assertLess(max(q) - r.weights @ q, 1.01e-8)
            dup = vb.estimate(obs[::-1] + obs[:2], arm)
            np.testing.assert_allclose(dup.spans, r.spans)

    def test_refuse_open_fork_or_repeat(self):
        fork = {0: {1,2,3}, 1: {0,2}, 2: {0,1,3}, 3: {0,2}}
        with self.assertRaisesRegex(ValueError, "split_group"):
            vb.propose(0, fork, {}, {}, "worst_view")
        for arm in vb.METHODS:
            with self.assertRaisesRegex(ValueError, "no_distinct_views"):
                vb.estimate([case(.01), case(.01), case(.03)], arm)
            with self.assertRaisesRegex(ValueError, "singular_metric"):
                vb.estimate([case(.01), case(.02), case(.03, 0.)], arm)
            with self.assertRaisesRegex(ValueError, "inconsistent_rigid_spans"):
                vb.estimate([case(.01), case(.02), case(.35)], arm)


if __name__ == "__main__":
    unittest.main()
