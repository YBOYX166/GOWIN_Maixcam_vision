"""Small numerical checks for the scale sensitivity diagnostic."""

from pathlib import Path
import sys, unittest
from analytic import CAM, make, np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20.continuity import borders, scale_limits as sl


class Envelope(unittest.TestCase):
    def test_feasible_directions_never_exceed_witness(self):
        rng = np.random.default_rng(106)
        jac = rng.normal(size=(28, 9))
        eps = rng.uniform(0.35, 1.0, len(jac))
        residual = rng.normal(size=len(jac))
        w, b = sl.envelope(jac, eps, residual)
        A = jac / (eps + abs(residual))[:, None]
        np.testing.assert_allclose(w @ A, sl.SELECT, atol=1.0e-9)
        moves = rng.normal(size=(9, 1024))
        moves /= np.max(abs(A @ moves), axis=0)
        self.assertTrue((abs(sl.SELECT @ moves) * 1.25 <= b[:, None] + 1.0e-9).all())

    def test_correlated_copies_do_not_buy_precision(self):
        for n in (1, 8, 100):
            jac = np.tile(np.eye(9), (n, 1))
            _, b = sl.envelope(jac, np.ones(n * 9), np.zeros(n * 9))
            np.testing.assert_allclose(b, 1.25 * abs(sl.SELECT).sum(1), atol=1.0e-9)
        with self.assertRaisesRegex(ValueError, "unobservable_scale"):
            sl.envelope(np.ones((20, 9)), np.ones(20), np.zeros(20))

    def test_scale_unit_invariance(self):
        rng = np.random.default_rng(206)
        x = rng.normal(size=(20, 9))
        c = np.exp(rng.uniform(-3.0, 3.0, 20))
        _, a = sl.envelope(x, np.ones(20), np.ones(20))
        _, b = sl.envelope(x * c[:, None], c, c)
        np.testing.assert_allclose(a, b, rtol=1.0e-8)

    def test_wall_derivative_and_new_evidence(self):
        seeds, eyes = make()
        width = []
        for initial, pair in zip(seeds["seeds"], eyes, strict=True):
            v = borders.estimate(initial["model"], CAM, pair)
            pose = v.pose
            a0, a1 = [sl.locations(pose, CAM, k)[0] for k in (0, 1)]
            self.assertGreater(min(len(a0), len(a1)), 4)
            idx = np.repeat([0, 1], [len(a0), len(a1)])
            uv = np.vstack([a0, a1])
            xy = (uv - [CAM["cx"], CAM["cy"]]) / [CAM["fx"], CAM["fy"]]
            rays = np.column_stack([xy, np.ones(len(uv))])
            d, j = sl.wall_system(pose, CAM, rays, idx)
            for direction in np.eye(9):
                step = direction * 1.0e-6
                pos = sl.wall_system(pose.modify(step), CAM, rays, idx)[0]
                neg = sl.wall_system(pose.modify(-step), CAM, rays, idx)[0]
                np.testing.assert_allclose((pos - neg) / 2.0e-6, j @ direction, atol=1.0e-6)
            r, J, e = borders.system(pose, CAM, v.observations)
            w, line = sl.envelope(J, e, r)
            _, combined = sl.envelope(
                np.vstack([J, j]), np.r_[e, 0.5 * np.ones(len(d))], np.r_[r, np.zeros(len(d))], w
            )
            self.assertTrue((combined <= line + 1.0e-9).all())
            width.append([float(a.max()) for a in (v.guard, line, combined)])
        print("max log sensitivities", np.round(width, 5))
        self.assertTrue(any(combined < line for base, line, combined in width))

    def test_no_duplicate_or_hidden_channels(self):
        seeds, eyes = make()
        a = [s["model"] for s in seeds["seeds"]]
        q = np.zeros((720, 1280), "u2")
        c = np.zeros(q.shape, "u1")
        tails = [[(q, c)] * 3] * 3
        self.assertEqual(sl.audit(a, CAM, eyes, tails)["reason"], "reused_exposure")
        c[10, 10] = 255
        self.assertEqual(sl.audit(a, CAM, eyes, tails)["reason"], "expected_live_only")
        self.assertFalse(sl.audit(a, CAM, eyes, [])["metric_authorized"])


if __name__ == "__main__":
    unittest.main()
