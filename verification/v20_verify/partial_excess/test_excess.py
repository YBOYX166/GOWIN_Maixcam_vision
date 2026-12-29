"""Small analytic point/edge fixtures only. No files, images, camera or native library."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software" / "host_pc"))
from geometry_v11.joint import bundle, lines
from geometry_v11.v20 import partial_fit as fit
from geometry_v11.v20.partial_excess import estimate as est
from geometry_v11.v20.registration import leverage


class MatrixTests(unittest.TestCase):
    def test_infeasible_gauss_newton_trial_backtracks(self):
        from unittest.mock import patch
        path = []
        def equations(view, p, axes, sides):
            self.assertGreater(p[2], 60.)
            path.append(p[2])
            b = np.zeros(9)
            b[2] = 100. if p[2]>115. else 0.
            return np.eye(9), b, abs(p[2]-115.)
        with patch.object(fit,"_linearize",equations):
            q = est._minimize(None,np.array([0.,0.,140.]),np.eye(3),np.ones(3)*20.,fixed=True)
        self.assertEqual(path,[140.,90.])
        self.assertEqual(q[0][2],90.)

    def test_unobserved_axis_receives_the_witness(self):
        a, b = np.diag([9., 4., 0.]), np.diag([1., 8., 6.])
        np.testing.assert_allclose(est.excess(a, b), np.diag([0., 4., 6.]), atol=1.e-12)
        with self.assertRaisesRegex(ValueError, "unobserved_joint_direction"):
            est.excess(a, a)
        with self.assertRaisesRegex(ValueError, "negative_precision"):
            est.excess(a, np.diag([1., 2., -1.]))

    def test_full_rank_agrees_with_original(self):
        rng = np.random.default_rng(335)
        for _ in range(16):
            x, y = rng.normal(size=(2, 3, 3))
            p, q = x.T @ x + np.eye(3), y.T @ y + np.eye(3)
            np.testing.assert_allclose(est.excess(p, q), leverage.excess(p, q), atol=1.e-10)
            np.testing.assert_allclose(est.excess(q, q), np.zeros((3, 3)), atol=1.e-12)

    def test_basis_change_and_psd(self):
        p = np.diag([9., 4., 0.])
        q = np.array([[2., 1., .5], [1., 7., 2.], [.5, 2., 6.]])
        a = np.array([[2., 1., .4], [0., -1., .1], [.3, 1., 1.]])
        original = est.excess(p, q)
        self.assertGreaterEqual(np.linalg.eigvalsh(original)[0], -1.e-10)
        np.testing.assert_allclose(est.excess(a.T @ p @ a, a.T @ q @ a),
                                   a.T @ original @ a, atol=1.e-10)

    def test_query_cannot_supply_thickness_or_borrow_a_weaker_axis(self):
        def local(x, precision):
            return est.Local(np.zeros(3), np.eye(3), np.array(x), 1.e4 * np.diag(precision))
        front = local([160., 300., np.nan], [9., 4., 0.])
        one = local([170., 300., 120.], [1., 8., 6.])
        two = local([170., 300., 130.], [1., 8., 6.])
        full, _ = est.combine([front, one, two], "full")
        proposed, _ = est.combine([front, one, two], "excess")
        self.assertGreater(full[0], proposed[0])
        np.testing.assert_allclose(proposed, [160., 300., np.sqrt(120. * 130.)])
        weak = local([160., 300., 120.], [1., 8., .001])
        for method in est.INDEPENDENT:
            with self.assertRaisesRegex(ValueError, "single_depth_witness"):
                est.combine([front, one, weak], method)
            with self.assertRaisesRegex(ValueError, "single_depth_witness"):
                est.combine([front, one], method)


class CoupledTests(unittest.TestCase):
    def test_pose_elimination_and_log_units(self):
        # Eliminating six free pose entries cancels every upper residual.
        # The lower two measurements leave a non-axis-aligned nullspace.
        rng = np.random.default_rng(51)
        j = rng.normal(size=(8, 9))
        j[:6, :6], j[6:, :6] = np.eye(6), 0.
        residual = rng.normal(size=8)
        sides = np.array([142., 314., 127.])
        p, g = est._profile(j.T @ j, j.T @ residual, sides)
        a = j[6:, 6:] * sides
        np.testing.assert_allclose(p, a.T @ a, atol=1.e-8)
        np.testing.assert_allclose(g, a.T @ residual[6:], atol=1.e-10)

    def test_transferred_gradient_uses_the_same_relative_modes(self):
        base = np.diag([9., 4., 0.])
        full = np.array([[2., 1., .5], [1., 7., 2.], [.5, 2., 6.]])
        v = np.array([1., 1., 3.])
        singular = np.outer(v, v)
        x = np.array([.013, -.021, .037])
        for q in (full, singular):
            weight, g = est._transfer(base, q, q @ x)
            np.testing.assert_allclose(weight, est.excess(base, q), atol=1.e-10)
            np.testing.assert_allclose(g, weight @ x, atol=1.e-10)
        # An unmeasurable component cannot become a force in another mode.
        _, projected = est._transfer(base, singular, singular @ x + [1., -1., 0.])
        np.testing.assert_allclose(projected, singular @ x, atol=1.e-10)

    def test_pairwise_nullspace_is_allowed_but_global_nullspace_is_not(self):
        def observation(diagonal, target):
            p = 1.e4 * np.diag(diagonal)
            return p, -(p @ target)
        front = observation([9., 0., 0.], [.01, -.06, .1])
        one = observation([1., 0., 6.], [.09, -.04, .02])
        two = observation([0., 8., 6.], [.03, -.03, .04])
        delta, report = est._step([front, one, two])
        np.testing.assert_allclose(delta, [.01, -.03, .03], atol=1.e-12)
        np.testing.assert_allclose(report["hidden_information_fraction"], [0., .5, .5])
        with self.assertRaisesRegex(ValueError, "unobservable_side"):
            est._step([front, one, one])
        weak = observation([0., 8., .001], [0., 0., .04])
        with self.assertRaisesRegex(ValueError, "single_depth_witness"):
            est._step([front, one, weak])

    def test_cancelled_gradients_and_forbidden_query_thickness(self):
        front = np.diag([90000., 40000., 0.])
        q = np.diag([0., 0., 60000.])
        g = np.array([0., 0., 123.])
        delta, _ = est._step([(front, np.zeros(3)), (q, g), (q, -g)])
        np.testing.assert_allclose(delta, np.zeros(3), atol=1.e-12)
        with self.assertRaisesRegex(ValueError, "hidden_depth_leak"):
            est._step([(front, g), (q, g), (q, -g)])


CAM = dict(fx=623., fy=621., cx=318.5, cy=239.75, baseline_mm=30.4, d_cx=.125)
SIDES = np.array([162., 284., 128.])


def synthetic_view(yaw, distance, query):
    """Project a measured front plus an optional side in two ideal pinholes."""
    c, s = np.cos(.24), np.sin(.24)
    n, right, forward = np.array([0., -c, -s]), np.array([1., 0., 0.]), np.array([0., -s, c])
    origin = distance * forward - 300. * n
    u, v = np.cos(yaw), np.sin(yaw)
    axes = np.stack([n, u * right + v * forward, -v * right + u * forward])
    points = origin + (fit.COEFF * SIDES) @ axes
    k = 0 if yaw > 0 else 2
    edges = [(0, 1), (2, 3), (0, 2), (1, 3)]
    if not query:
        edges += [(k, k + 4), (k + 1, k + 5), (k + 4, k + 5)]
    ids = np.repeat(np.array(edges), 9, axis=0)
    t = np.tile(np.linspace(.1, .9, 9), len(edges))[:, None]
    targets = lines.projection((1. - t) * points[ids[:, 0]] + t * points[ids[:, 1]], CAM)
    band = lines.Lines(ids, targets, np.full(len(ids), .8), None, None, None)
    rays, codes = [], []
    for face in ([2] if query else [2, 1]):
        for a in np.linspace(.14, .86, 5):
            for b in np.linspace(.13, .87, 6):
                unit = [a, b - .5, 0.] if face == 2 else [a, k / 2. - .5, b]
                xyz = origin + (SIDES * unit) @ axes
                rays.append([*list(xyz / xyz[2]), face])
                d = CAM["fx"] * CAM["baseline_mm"] / xyz[2] + CAM["d_cx"]
                codes.append(np.rint(64. * d) / 64. - CAM["d_cx"])
    data = bundle.Interior(np.array([1, k, 0]), np.array(rays), np.array(codes),
                           np.full(len(rays), 8.), (0, 0 if query else 30, 30))
    chart = SimpleNamespace(n=n, h=300., cam=CAM)
    return fit.Example(chart, origin + [.4, -.6, .8], axes, SIDES * [1.008, .994, 1.012],
                       (band,), data, (data, data), query)


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.views = [synthetic_view(.04, 1050., True), synthetic_view(.53, 1020., False),
                     synthetic_view(-.68, 1280., False)]

    def test_full_refit_and_original_checks(self):
        for method in est.METHODS:
            result, report = est.solve(self.views, method)
            opposed, _ = est.solve(self.views, method, perturb=1.04)
            self.assertEqual(report["hidden_information_fraction"][0], 0.)
            self.assertEqual(report["final_depth_fraction"][0], 0.)
            for view, p, q in zip(self.views, result, opposed, strict=True):
                fit.check(view, p)
                np.testing.assert_allclose(lines.basis(p)[1], SIDES, rtol=.01)
                np.testing.assert_allclose(lines.basis(p)[1], lines.basis(q)[1], rtol=.002)

    def test_no_query_depth_and_no_rim_leak(self):
        query = self.views[0]
        other = replace(query, init=query.init * [1., 1., 1.75])
        p, q = est.independent(query), est.independent(other)
        np.testing.assert_array_equal(p.precision[2], np.zeros(3))
        np.testing.assert_allclose(p.precision, q.precision, rtol=1.e-8, atol=1.e-8)
        with self.assertRaisesRegex(ValueError, "rear_edge_reserved"):
            est.independent(replace(query, measured_rim=True))
        with self.assertRaisesRegex(ValueError, "one_query_and_two_witnesses"):
            est.solve(self.views[:2], "excess")

    def test_coupled_has_no_independent_three_span_fit(self):
        from unittest.mock import patch
        front = self.views[0]
        different = replace(front, init=front.init * [1., 1., 1.75])
        with patch.object(est, "independent", side_effect=AssertionError("independent fit")):
            result, _ = est.solve(self.views, "coupled")
            changed, _ = est.solve([different, *self.views[1:]], "coupled")
        np.testing.assert_allclose(result, changed, atol=1.e-9)
        with self.assertRaisesRegex(ValueError, "rear_edge_reserved"):
            est.solve([replace(front, measured_rim=True), *self.views[1:]], "coupled")

    def test_conflicting_second_half_vetoes_the_result(self):
        query = self.views[0]
        wrong = replace(query.halves[1], code=query.halves[1].code + 2.)
        bad_view = replace(query, halves=(query.halves[0], wrong))
        pts, _ = est.solve(self.views, "excess")
        with self.assertRaisesRegex(ValueError, "temporal_depth_mismatch"):
            fit.check(bad_view, pts[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
