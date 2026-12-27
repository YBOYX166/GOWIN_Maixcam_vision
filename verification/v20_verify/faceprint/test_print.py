"""Calibrated controls; no private inputs, scorer, devices or files."""

import unittest
import numpy as np
import cv2
from print_predict import fp

t = fp.ties
cam = dict(
    width=1280, height=720, fx=1074.0, fy=1069.0, cx=643.0, cy=357.0, d_cx=0.24, baseline_mm=30.43
)


def boxes():
    tilt = 0.16
    v = np.array([0.0, -np.cos(tilt), -np.sin(tilt)])
    a = np.array([1.0, 0.0, 0.0])
    b = np.cross(v, a)
    out = []
    for angle in (13.0, 41.0, 67.0):
        co, si = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        u = co * a + si * b
        w = -si * a + co * b
        basis = [v * 250.0, u * 340.0, w * 170.0]
        if len(out) == 1:
            basis = [basis[0], basis[2], -basis[1]]
        center = np.array([70.0, -42.0, 1730.0])
        pts = center + fp.rigid.BITS @ basis
        geom = fp.hd_probe.geometry(dict(corners=pts, dims=[340.0, 170.0, 250.0]), cam)
        out.append(geom)
    return out


class Controls(unittest.TestCase):
    def test_axis_reorder(self):
        items = boxes()
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            seq = [items[k] for k in order]
            layout, p = fp.initial(seq, cam)
            np.testing.assert_allclose(
                layout.vertices(p), [item["corners"] for item in seq], atol=1.0e-9
            )
            pair = t.axes(t.normaliser(layout), p)
            self.assertTrue((pair[0, :, 0] > 0).all() or (pair[0, :, 0] < 0).all())
            np.testing.assert_allclose(np.linalg.norm(pair, axis=-1), 1.0)

    def test_eye_projection(self):
        layout, p = fp.initial(boxes(), cam)
        pair = t.axes(t.normaliser(layout), p)
        samples = np.array([[-12.0, 27.0], [13.0, -36.0], [10.0, 10.0]])

        for head in t.heads(p, cam, pair):
            M = t.frame(head, p, pair, layout.vertical)
            i, n = head.view, head.axis
            xyz = (
                p[3:6]
                + head.side * pair[n, i] * p[n] / 2
                + samples[:, 0, None] * pair[1 - n, i]
                - samples[:, 1, None] * layout.vertical
            )
            obs = t.xy_from(t.homogeneous(samples), M)
            np.testing.assert_allclose(obs, fp.lines.projection(xyz, cam)[head.eye], atol=1e-9)

    def test_angular_duplicate(self):
        a, b, c = boxes()
        with self.assertRaisesRegex(ValueError, "repeat_bearing"):
            fp.initial([c, a, c], cam)

    def test_center_moved(self):
        a, b, c = boxes()
        verts = np.asarray(b["corners"]) + [46, 0, 0]
        shifted = fp.hd_probe.geometry(dict(corners=verts, dims=b["dims"]), cam)
        with self.assertRaisesRegex(ValueError, "pivot_moved"):
            fp.initial([a, shifted, c], cam)

    def test_empty(self):
        v = np.full((120, 233), 130, np.uint8)
        self.assertIsNone(t.correspond(v, v))
        with self.assertRaisesRegex(ValueError, "unlinked_prints"):
            fp.informative(t.Ties(None, None, [], []))

    def test_paper_motion(self):
        a = np.random.default_rng(426).integers(30, 228, (130, 206), dtype=np.uint8)
        b = cv2.warpAffine(a, np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0]]), (206, 130))
        p, q = t.correspond(a, b)
        self.assertGreater(len(p), 15)
        np.testing.assert_allclose(np.median(q - p, axis=0), [3, -2], atol=0.12)

    def test_permission(self):
        for confirmed, fixed in [(False, True), (True, False), (1, True)]:
            with self.assertRaisesRegex(ValueError, "confirm_same_pivot"):
                fp.estimate([], cam, confirmed=confirmed, fixed=fixed)

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "three_turns_required"):
            fp.estimate([], cam, confirmed=True, fixed=True)

    def test_wrong_handedness(self):
        layout, p = fp.initial(boxes(), cam)
        a, b, sign = t.normaliser(layout)
        dp = p.copy()
        dp[6:] = [0.01, -0.02, 0.03]
        pair = t.axes((a, b, sign), dp)
        for i, v in enumerate(layout.vertices(dp)):
            axes, size = fp.lines.basis(v)
            k = 1 + int(size[2] > size[1])
            self.assertAlmostEqual(abs(pair[0, i] @ axes[k]), 1.0)
            self.assertAlmostEqual(abs(pair[1, i] @ axes[3 - k]), 1.0)


if __name__ == "__main__":
    unittest.main()
