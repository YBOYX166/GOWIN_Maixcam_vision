"""Geometric topology and uncertainty controls. No data or archive access."""
from types import SimpleNamespace
import unittest

import dev_roll as d
from geometry_v11.joint import lines
from ridgefit_graph import Stroke, PAIRS, ladders, links, pairs
from ridgefit_solve import COORD, WALL, fit, optical

np, cv2 = d.np, d.cv2


def stroke(a, b):
    edge = np.asarray([a, b], float)
    delta = edge[1]-edge[0]
    l = np.linalg.norm(delta)
    n = delta[[1, 0]]*[-1., 1.]/l
    return Stroke(edge, np.r_[n, -n@edge[0]], np.diag([.04, .25]), 1., float(l))


def setup():
    cam = dict(fx=628., fy=613., cx=323.1, cy=241.3, d_cx=.24, baseline_mm=30.2)
    yaw = .54
    axes = np.array([[0., -1., 0.], [np.cos(yaw), 0., np.sin(yaw)],
                     [-np.sin(yaw), 0., np.cos(yaw)]])
    tilt = cv2.Rodrigues(np.array([.18, .02, .04]))[0]
    axes = axes@tilt.T
    p = tilt@np.array([20., 320., 1227.])
    dims = np.array([168., 242., 162.])
    pts = p+(COORD*dims)@axes
    uv = lines.projection(pts, cam)
    chart = SimpleNamespace(cam=cam, n=axes[0], h=320.)
    eyes = [[stroke(q[i], q[j]) for i, j in PAIRS] for q in uv]
    f, c, _ = optical(cam, 0)
    code = np.zeros((480, 640), dtype="u2")
    for k, ids in WALL.items():
        mask = np.zeros((480, 640), dtype="u1")
        cv2.fillConvexPoly(mask, np.rint(uv[0, ids]).astype("i"), 1)
        y, x = np.nonzero(mask)
        ray = np.column_stack([(x-c[0])/f[0], (y-c[1])/f[1], np.ones(len(x))])
        disp = cam["fx"]*cam["baseline_mm"]*(ray@axes[k])/(p@axes[k])
        code[y, x] = np.rint((disp+cam["d_cx"])*64.).astype("u2")
    evidence = SimpleNamespace(observed=(code, code > 0), med=np.stack([code]*3),
                               pairs=np.stack([code > 0]*3))
    return chart, eyes, evidence, dims


class Rig(unittest.TestCase):
    def test_two_walls_and_open_crossbar(self):
        for lost in (False, True):
            with self.subTest(lost=lost):
                chart, views, ev, spans = setup()
                if lost:
                    views[1].pop(4)
                graphs = [ladders(v) for v in views]
                candidates = list(pairs(*graphs))
                self.assertTrue(candidates)
                solved = False
                for pair in candidates:
                    pose, audit = fit(pair, chart, ev)
                    solved |= np.max(abs(np.sort(pose.side)/np.sort(spans)-1.)) < .001
                    self.assertLess(audit["end_shift_px"], .1)
                self.assertTrue(solved)

    def test_missing_in_both_eyes_has_no_vote(self):
        _, views, _, _ = setup()
        for eye in views:
            eye.pop(5)
        hypotheses = [ladders(v) for v in views]
        self.assertFalse(list(pairs(*hypotheses)))

    def test_crossing_is_not_an_endpoint(self):
        through = stroke([0., 0.], [100., 0.])
        cross = stroke([50., -50.], [50., 50.])
        tee = stroke([50., -50.], [50., -.5])
        self.assertFalse(any(links([through, cross]).values()))
        self.assertTrue(any(links([through, tee]).values()))

    def test_printed_rectangle_is_not_a_cuboid(self):
        _, views, _, _ = setup()
        for view in views:
            self.assertFalse(ladders([view[i] for i in (0, 1, 3, 4)]))

    def test_weak_stereo_pair(self):
        _, views, _, _ = setup()
        graphs = [ladders(v) for v in views]
        for candidate in graphs[1]:
            candidate.points[:, 1] += 18.
        self.assertFalse(list(pairs(*graphs)))


if __name__ == "__main__":
    unittest.main()
