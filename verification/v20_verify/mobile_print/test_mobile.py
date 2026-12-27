"""Analytic correspondence controls, independent of camera logs."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "faceprint"))
import test_print as stage
import numpy as np
from geometry_v11.v20 import mobile_print as mov
from geometry_v11.optics.projective import Pose
from geometry_v11.v20.mobile_print import material as m


def setup():
    poses = [Pose.read(np.asarray(b["corners"]), stage.cam) for b in stage.boxes()]
    order = [np.array([0, 1, 2]), np.array([0, 2, 1]), np.array([0, 1, 2])]
    anchors = np.random.default_rng(874).uniform(0.15, 0.85, (56, 2))
    specs = [(0, (1, 3, 2, 0)), (1, (3, 7, 6, 2))]
    sides = []
    for idx, verts in specs:
        H = m.basis(poses[idx], verts, 1)
        xy = m.ties.xy_from(m.ties.homogeneous(anchors), H)
        sides.append(m.Side(idx, 1, verts, xy))
    link = m.Link.calibrated(*sides, poses)
    return poses, order, link


class Verify(unittest.TestCase):
    def test_same_plane_despite_movement(self):
        poses, _, link = setup()
        self.assertLess(abs(link.residual(poses)).max(), 1.0e-8)

    def test_jacobian(self):
        poses, order, link = setup()
        lift = [mov.photo.lifting(p, o) for p, o in zip(poses, order)]
        error, J = link.residual(poses, lift)
        steps = np.diag([1e-4, 1e-4, 1e-5, 1e-6, 1e-6, 1e-6] * 2 + [1e-4] * 3)

        def trial(delta):
            x = np.r_[delta[:12], np.zeros(6), delta[12:]]
            return link.residual(mov.solve.step(poses, order, x)).ravel()

        actual = np.stack([(trial(d) - trial(-d)) / (2 * d[i]) for i, d in enumerate(steps)], axis=-1)
        np.testing.assert_allclose(J, actual, rtol=2e-6, atol=2e-5)

    def test_wrong_angle_disagrees(self):
        poses, order, link = setup()
        delta = np.zeros(21)
        delta[4] = 0.045
        wrong = mov.solve.step(poses, order, delta)
        err = link.residual(wrong)
        self.assertGreater(np.median(np.linalg.norm(err, axis=1)), 1.0)

    def test_extra_unsupported_view(self):
        poses, _, link = setup()
        with self.assertRaisesRegex(ValueError, "no_test_coverage"):
            mov.score([link], poses)

    def test_outside_print(self):
        poses, _, link = setup()
        pt = m.ties.homogeneous(np.full((3, 2), 1.3))
        M = m.basis(poses[0], link.A.index, 1)
        with self.assertRaisesRegex(ValueError, "match_off_cardboard"):
            m.uvmap(M, m.ties.xy_from(pt, M))


if __name__ == "__main__":
    unittest.main()
