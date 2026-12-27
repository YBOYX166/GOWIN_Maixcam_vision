"""Deterministic synthetic tests for the common-scale optical fit. No camera I/O."""
import unittest

from dev_roll import np, cv2
from geometry_v11.joint import lines
from geometry_v11.optics import projective as pg

import duel_c
import duel_cs


CAM = dict(fx=540., fy=572., baseline_mm=31.5, cx=327.5, cy=237., d_cx=.31)


def _setup():
    p, a = .41, .48
    s, c = np.sin, np.cos
    axes = np.array([[0., -c(p), -s(p)],
                     [c(a), -s(p)*s(a), c(p)*s(a)],
                     [-s(a), -s(p)*c(a), c(p)*c(a)]])
    pose = pg.Pose(np.array([20., 8., 724.]), axes, np.array([155., 271., 133.]), CAM)
    v, u = np.mgrid[:480, :640]
    maps = np.repeat((((v*640+u) << 8).astype("uint32"))[..., None], 2, axis=2)
    maps.flags.writeable = False
    return pose, maps


def _signal(x, y):
    return 117.+26.*np.sin(.47*x+.08*y)+25.*np.cos(.39*y-.19*x)+23.*np.sin(.17*y-.28*x)


def _render(pose, shift):
    # Render the planar signal at each eye's integer sites by inverse ray
    # correspondence, not by the sampler or linearisation under test.
    v, u = np.mgrid[:480, :640]
    cam = pose.cam
    pts = pose.points()
    seen = lines.facing(pts, cam)
    xy = lines.projection(pts, cam)[1]
    result = np.full_like(u, 100., dtype=float)
    for k, b in enumerate(lines.BITS):
        if not seen[:, k].any():
            continue
        idx = b if seen[1, k] else 0
        a, d = lines.BITS[lines.BITS != b]
        quad = xy[idx+np.array([0, a, a+d, d])]
        mask = np.zeros_like(u, dtype="uint8")
        cv2.fillConvexPoly(mask, np.rint(quad+np.array([0., shift])).astype("i"), 1)
        coeff = cam["fx"]*cam["baseline_mm"]*pose.axes[k]/(pts[idx]@pose.axes[k])
        du, dv = coeff[0]/cam["fx"], coeff[1]/cam["fy"]
        yy = v[mask > 0]-shift
        xx = (u[mask > 0]+cam["d_cx"]+coeff[2]+dv*(yy-cam["cy"])-du*cam["cx"])/(1.-du)
        result[mask > 0] = _signal(xx, yy)
    return dict(raw_left=_signal(u, v).round().astype("u1"),
                raw_right=(.81*result+23.).round().astype("u1"))


class ScaleEvidence(unittest.TestCase):
    def test_two_directions(self):
        pose, maps = _setup()
        patches = duel_c._map_patches(pose, maps)
        for expected in (.28, -.27):
            with self.subTest(delta=expected):
                step = np.zeros(9)
                step[2] = expected
                raw = _render(pose.step(step), .17)
                fit = duel_cs._Direction.build([raw]*4, patches, pose)
                xy, sigma, neff = fit.solve()
                self.assertLess(abs(xy[0]-expected), .025)
                self.assertLess(abs(xy[1]-.17), .025)
                self.assertGreater(neff, 8)
                self.assertGreater(sigma, 0.)

    def test_weak_texture(self):
        pose, maps = _setup()
        flat = np.full((480, 640), 128, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "few_bright_patches"):
            duel_cs._Direction.build([dict(raw_left=flat, raw_right=flat)]*4,
                                     duel_c._map_patches(pose, maps), pose)

    def test_no_anchor(self):
        _, maps = _setup()
        for candidate in (duel_c, duel_cs):
            self.assertIn("reason", candidate.solve((), CAM, maps, None, None)[0])


if __name__ == "__main__":
    unittest.main()
