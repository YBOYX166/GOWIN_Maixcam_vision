"""Structural counterexamples for the closed-view comparison, no image input."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as S

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20 import triad as t
from geometry_v11 import measure


class Views(unittest.TestCase):
    def test_open(self):
        g = {0: {1, 2, 3}, 1: {0, 2}, 2: {1}, 3: {0, 1}}
        self.assertEqual(t.triangles(0, g), [])
        with self.assertRaises(measure.NUMERIC):
            t.propose(0, g, {}, {}, "closed")
        g[2].add(0)
        self.assertEqual(t.triangles(0, g), [(1, 2)])

    def test_nearer(self):
        votes = [[0.1, 0.2, 0.3], [0.7, -0.1, 0]]
        np.testing.assert_allclose(t.common_change(votes), [0.1, 0, 0])
        np.testing.assert_allclose(t.common_change(-np.array(votes)), [-0.1, 0, 0])
        np.testing.assert_allclose(t.common_change(votes[::-1]), [0.1, 0, 0])
        np.testing.assert_allclose(t.common_change([votes[0], [0, 0, 0]]), 0.0)

    def test_equal_cameras_supply_no_direction(self):
        x = S(spans=np.array([201.0, 106.0, 120.0]), p=np.eye(3))
        for name in t.METHODS:
            with self.assertRaises(measure.NUMERIC):
                t.estimate([x, x, x], name, [(0, 1)])

    def test_two_different_signs(self):
        a = np.array([201.0, 106.0, 120.0])

        def one(k, s):
            return S(spans=a * np.exp(s), p=np.eye(3) * k)

        views = [one(1, 0.0), one(2, 0.012), one(3, -0.014)]
        for arm in ("bilateral", "concordance"):
            with self.assertRaises(measure.NUMERIC):
                t.estimate(views, arm, [(0, 1)])
        views[2] = one(3, 0.014)
        m = t.estimate(views, "bilateral", [(0, 1)])
        np.testing.assert_allclose(np.log(m / a), [0.006] * 3)

    def test_unrelated_votes(self):
        a = np.array([201.0, 106.0, 120.0])

        def one(k, s):
            return S(spans=a * np.exp(s), p=np.eye(3) * k)

        views = [one(1, 0.0), one(2, 0.012), one(3, -0.014), one(3, 0.015)]
        with self.assertRaises(measure.NUMERIC):
            t.estimate(views, "concordance", [(0, 1), (1, 2)])

    def test_wrong_scale(self):
        a = S(spans=np.array([201.0, 106.0, 120.0]), p=np.eye(3))
        b = S(spans=a.spans * 1.5, p=4 * np.eye(3))
        for arm in t.METHODS:
            with self.assertRaises(measure.NUMERIC):
                t.estimate([a, a, b], arm, [(0, 1)])


if __name__ == "__main__":
    unittest.main()
