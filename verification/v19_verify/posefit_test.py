"""Unit checks for geometry and sensor derivatives, no dataset, board or archive."""
import unittest

import dev_roll as d
from geometry_v11.optics import projective as pg
from posefit_depth import Native, profile
from posefit_model import Fit, normal, signal
from posefit_rays import State, base, move, visible
from posefit_render import Image, coverage, probes
from udp_contest_v9 import DTYPE

np = d.np


def fixture(z=1423., yaw=28., polarity=1.):
    cam = dict(fx=604., fy=638., cx=311.2, cy=233.7, d_cx=-.23, baseline_mm=30.)
    theta = .21
    c, s = np.cos(theta), np.sin(theta)
    phi = np.deg2rad(yaw)
    a, b = np.cos(phi), np.sin(phi)
    front = np.array([0., -s, c])
    right = np.array([1., 0., 0.])
    axes = np.array([[0., -c, -s], polarity*(a*right+b*front), -b*right+a*front])
    center = np.array([19., z*.025, z])
    return pg.Pose(center, axes, np.array([175., 285., 163.]), cam)


def depth_fixture(point, faces):
    estimates = []
    for k in (*faces.keys(), 3):
        i = k % 3
        foot = base(point.pose)
        if k < 3:
            wall = point.pts[faces[k]].mean(0)
        else:
            wall = foot+.8*point.pose.side[1]*point.pose.axes[1]
        other = np.delete(point.pose.axes, i, axis=0)
        for a, b in np.ndindex(5, 5):
            xyz = wall+np.array([a-2., b-2.])@other*(13. if k < 3 else 60.)
            ray = xyz/xyz[2]
            value = point.pose.cam["baseline_mm"]*point.pose.cam["fx"]/xyz[2]
            estimates.append([k, *ray, value])
    array = np.array(estimates)
    ids = array[:, 0].astype(int)
    groups = [(int(k), np.where(ids == k)[0]) for k in np.unique(ids)]
    q = np.tile(array[:, -1], (3, 1))
    sigma = np.full(len(ids), .04)
    return Native(faces, None, None, array[:, 1:4], q, ids, sigma, sigma, groups, {})


def exact_fit(z, angle, polarity):
    real = State.at(fixture(z, angle, polarity))
    delta = np.array([.7, -.5, .07, -.0012, .004, .001, .6, -.8, .2])
    initial = State.at(move(real.pose, delta))
    ids = visible(initial.pose)
    xy, group = probes(initial)
    mask, _ = coverage(real, ids, xy, 1., False)
    colors = np.linspace(40., 215., mask.shape[-1])
    grey = mask@colors
    image = Image(xy, np.tile(group, 2), ids, np.stack([grey]*3), np.full(len(grey), 6.))
    metric = depth_fixture(real, ids)
    return Fit(initial, image, metric), real


class Physics(unittest.TestCase):
    def test_nine_derivatives(self):
        for z, sign in ((800., -1.), (2837., 1.)):
            pose = fixture(z, -32., sign)
            ref = State.at(pose)
            ids = visible(pose)
            depth = depth_fixture(ref, ids)
            xy, _ = probes(ref)
            mask, grad = coverage(ref, ids, xy[:, ::6], .92)
            q, dq = ref.planes(ids, depth.rays, depth.labels)
            np.testing.assert_allclose(q, depth.codes[0], atol=1.e-9)
            np.testing.assert_allclose(mask.sum(-1), 1., atol=1.e-10)
            self.assertGreaterEqual(mask.min(), 0.)
            np.testing.assert_allclose(grad.sum(-2), 0., atol=1.e-10)
            for j in range(9):
                h = 1.e-6 if 3 <= j < 6 else 1.e-5
                u, v = (State.at(move(pose, np.eye(9)[j]*sign*h)) for sign in (1., -1.))
                np.testing.assert_allclose((u.pts-v.pts)/(2.*h), ref.dx[..., j], atol=1.e-5)
                np.testing.assert_allclose((u.uv-v.uv)/(2.*h), ref.du[..., j], atol=1.e-5)
                a, b = [p.planes(ids, depth.rays, depth.labels)[0] for p in (u, v)]
                np.testing.assert_allclose((a-b)/(2.*h), dq[:, j], atol=1.e-5)
                a, b = [coverage(p, ids, xy[:, ::6], .92, False)[0] for p in (u, v)]
                np.testing.assert_allclose((a-b)/(2.*h), grad[..., j], atol=2.e-5)

    def test_ideal_joint_recovery(self):
        for z, angle, polarity in ((821., 24., 1.), (2072., -34., -1.), (2925., 33., 1.)):
            with self.subTest(z=z):
                fit, real = exact_fit(z, angle, polarity)
                solved, checks = fit.iterate()
                self.assertLess(checks["after"], checks["before"])
                self.assertLess(np.max(abs(solved.uv-real.uv)), .02)
                self.assertGreater(np.linalg.norm(fit.initial.pts-solved.pts, axis=-1).min(), 0.)
                self.assertLess(np.max(abs(solved.pose.side/real.pose.side-1.)), .001)
                for held in fit.held(solved):
                    self.assertLess(held["held_after"], held["held_before"])

    def test_unobserved_dimension_forbidden(self):
        a = np.eye(9)
        a[:, 6] = a[:, 7]
        with self.assertRaisesRegex(ValueError, "rank_deficient_pose"):
            normal(a.T@a, np.ones(9))
        # No finite image boundary. Translating the far side cannot be
        # inferred from an unbounded visible wall and supporting floor.
        pose = fixture()
        p = State.at(pose)
        faces = visible(pose)
        depth = depth_fixture(p, faces)
        _, h, g = depth.evaluate(p).sum()
        with self.assertRaisesRegex(ValueError, "rank_deficient_pose"):
            normal(h, g)

    def test_common_offset_not_counted_many_times(self):
        for n in (9, 900):
            e = np.zeros(n)
            j = np.ones((n, 1))
            sigma = np.full(n, .04)
            _, h, _, _ = profile(e, j, sigma, .06, 1)
            self.assertAlmostEqual(float(h[0, 0]), 1./(.06**2+.04**2/n), places=6)

    def test_floor_and_foot_are_joint(self):
        pose = fixture()
        for axis in np.eye(9)[:3]:
            changed = move(pose, .15*axis)
            self.assertGreater(np.linalg.norm(base(changed)-base(pose)), 0.)
            self.assertGreater(np.linalg.norm(changed.points()-pose.points(), axis=-1).min(), 0.)
        for axis in np.eye(9)[3:]:
            np.testing.assert_allclose(base(move(pose, .01*axis)), base(pose), atol=1.e-8)

    def test_unlit_eye(self):
        item = np.zeros((480, 640), dtype=DTYPE)
        item["raw_left"] = np.arange(640)%222
        with self.assertRaisesRegex(ValueError, "poor_signal"):
            signal((item,)*8)


if __name__ == "__main__":
    unittest.main()
