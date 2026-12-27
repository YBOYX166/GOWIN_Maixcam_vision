"""Analytic geometry only. No board, sample library or box files required."""

from pathlib import Path
import sys
from types import SimpleNamespace as Struct
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20 import upright as u
from geometry_v11.v20.upright import window
from geometry_v11.v20.upright.unfold import Upright

CAM = dict(
    width=1280, height=720, cx=635.0, cy=369.0, d_cx=0.12, fx=1147.0, fy=1146.0, baseline_mm=30.46
)


def fabricated(theta=0.55, delta=0.0):
    # Derive disparities directly from two real rectangular walls.
    f, B = CAM["fx"], CAM["baseline_mm"]
    C = np.array([-18.0, 510.0, 2820.0])
    a = np.cos(theta)
    b = np.sin(theta)
    dis = np.array([[-a, 0, b], [b, 0, a]])
    legs = np.array([360.0, 195.0])
    s = np.arange(1, 101) / 101.0
    xyz = C + dis[:, None, :] * legs[:, None, None] * s[None, :, None]
    x = f * xyz[:, :, 0] / xyz[:, :, 2]
    d = f * B / xyz[:, :, 2]
    low, high = x.min(), x.max()
    ends = C + dis * legs[:, None]
    outside = f * ends[:, 0] / ends[:, 2]
    hx = f * C[0] / C[2]
    y = np.arange(75.0, 181.0, 4.0)
    y, x = np.meshgrid(y, x.flatten())
    q = np.repeat(d.reshape(-1, 1), y.shape[1], axis=1)
    q[:, ::7] += delta
    p = Upright.__new__(Upright)
    p.f = f
    p.b = B
    p.s = Struct(fb=B * f, cam=CAM, ground=Struct(h=510.0))
    p.basis = np.eye(3)
    p.t = 60
    p.height = 149
    p.d0 = np.median(q)
    p.data = x.ravel(), y.ravel(), q.ravel()
    return p, outside, hx, C, legs


class Analytic(unittest.TestCase):

    def test_slope_and_scale(self):
        for theta in (0.40, 0.64, 0.9, 1.09):
            p, edges, hx, C, legs = fabricated(theta)
            t, h, d, mad, cols = p.rib(edges)
            self.assertAlmostEqual(t, theta, places=3)
            self.assertLess(abs(h - hx), 0.18)
            self.assertLess(mad, 0.001)
            A, B, line = p.spans(*edges, t, h, d)
            np.testing.assert_allclose([A, B], legs, rtol=0.005)
            pose = p.pose(edges, t, h, d, 198.0)
            np.testing.assert_allclose(pose.points()[0], C, atol=0.55)
            m = u.hd.geometry(dict(corners=pose.points()), p.s.cam)
            self.assertEqual(m["dims"][2], 198.0)

    def test_column_contamination(self):
        p, ends, hx, c, _ = fabricated(delta=5.0)
        normal = fabricated()[0].rib(ends)
        moved = p.rib(ends)
        # The variables have different units. The crease retains the
        # same subpixel budget as test_slope_and_scale.
        self.assertLess(abs(moved[0] - normal[0]), np.deg2rad(0.1))
        self.assertLess(abs(moved[1] - hx), 0.18)
        self.assertLess(abs(moved[2] - normal[2]), 0.5 / 64)

    def test_edge_on(self):
        p, *_ = fabricated()
        with self.assertRaisesRegex(ValueError, "end_on"):
            p.spans(-90.0, 32.0, 0.0, 0.0, 15.0)

    def test_patch(self):
        a = np.array([[0, 0], [28, 0], [28, 10], [0, 10]], float)
        x = np.array([4, 5, 6, 23, 24])
        y = np.full(5, 5)
        self.assertEqual(window.within(a, x, y, 5, 5).tolist(), [False, True, True, True, False])
        self.assertEqual(
            window.within(a[::-1], x, y, 6, 5).tolist(), [False, False, True, False, False]
        )
        self.assertFalse(window.within(a, x, y + 1, 5, 5).any())

    def test_requires_both_walls(self):
        p, ends, hx, c, _ = fabricated()
        pose = p.pose(ends, 0.55, hx, p.s.fb / c[2], 280.0)
        m = u.hd.geometry(dict(corners=pose.points()), CAM)
        probe, cnt = window.support(m, CAM)
        self.assertEqual(probe.method, "walls")
        self.assertGreater(min(cnt[1], cnt[2]), 100)

        q = np.zeros((CAM["height"], CAM["width"]), "u2")
        for side in probe.faces:
            q[side.y, side.x] = np.rint(side.expected * 64)
        self.assertTrue(probe(q, q > 0)["ok"])
        q[probe.faces[-1].y, probe.faces[-1].x] = 0
        self.assertFalse(probe(q, q > 0)["ok"])

    def test_conflict_on_thin_roof_only(self):
        q = np.ones((720, 1280), "u2") * 503
        shot = [dict(disp_q=q, conf=np.zeros_like(q, dtype="u1"))] * 11

        def run(n, bad):
            primary = lambda *_: dict(ok=True, reason="ok")
            old = lambda *_: dict(
                supported=[1, 2], reason="q6_plane_conflict", faces=[dict(conflict=True, face=bad)]
            )
            with patch.object(
                window, "support", return_value=(primary, {0: n, 1: 90, 2: 115})
            ), patch.object(window.hd, "prepare_q6", return_value=old), patch.object(
                window.solid_evidence, "outside"
            ):
                return window.verify({}, CAM, shot)

        self.assertFalse(run(0, 0)["legacy_ok"])
        for n, side in [(0, 1), (0, 2), (1, 0), (131, 0)]:
            with self.assertRaisesRegex(ValueError, "original_conflict"):
                run(n, side)

    def test_identity(self):
        for confirmed, fixed in [(False, True), (True, False), (None, None)]:
            with self.assertRaisesRegex(ValueError, "confirm_same_pivot"):
                u.estimate([], CAM, confirmed=confirmed, fixed=fixed)

    def test_short(self):
        self.assertEqual(u.acquire([], CAM)["reason"], "need_8_plus_3")


if __name__ == "__main__":
    unittest.main()
