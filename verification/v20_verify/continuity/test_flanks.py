"""In-memory optical controls for the independent two-wall experiment."""
import unittest

from test_diagonal import CAM, SIZE, Pose, projection, samples, np
import cv2
from geometry_v11.v20.continuity import flanks


def erase(frames, uv, segments):
    # Mask only the intensity steps of the synthetic scene. Leave the
    # interior native Q6 observations as rendered by the analytic fixture.
    for e, name in enumerate(("left", "right")):
        mask = np.zeros(frames[0].shape, "u1")
        for i, j, fraction in segments:
            a, b = uv[e, [i, j]]
            p, q = np.rint([a, a+fraction*(b-a)]).astype(int)
            cv2.line(mask, tuple(p), tuple(q), 1, 22)
        for frame in frames:
            frame[name][mask != 0] = 100


class Flanks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed, cls.frames = samples()
        cls.pose = Pose.read(cls.seed, CAM)
        cls.uv = projection(cls.pose.xyz(), CAM)

    def check(self, frames, seed, reason):
        result = flanks.analyze(frames, CAM, seed)
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["metric_authorized"])
        self.assertEqual(result["reason"], reason, result["trace"])
        if reason != "supported":
            self.assertIsNone(result["model"])
        return result

    def test_partial_borders_without_seed_scale(self):
        frames = [f.copy() for f in self.frames]
        # The missing outer upright is bounded by a rear roof edge.
        # Only a fraction of the other bottom edge survives.
        erase(frames, self.uv, [(1, 5, 1.), (1, 3, 1.), (2, 3, .57)])
        a = self.check(frames, self.seed, "supported")
        support = a["trace"]["left_support"]
        self.assertNotIn("0", support)
        self.assertNotIn("3", support)
        self.assertLess(support["4"], 21)
        self.assertIn("7", support)
        np.testing.assert_allclose(a["model"]["xyz"], self.pose.center, atol=1.)
        np.testing.assert_allclose(a["model"]["dims"], SIZE, atol=1.)
        # Deliberately change every metric coordinate, including the range.
        scaled = dict(corners=np.asarray(self.seed["corners"])*1.35)
        b = self.check(frames, scaled, "supported")
        np.testing.assert_allclose(a["model"]["corners"], b["model"]["corners"], atol=1.e-7)
        erase(frames, self.uv, [(4, 5, 1.)])
        self.check(frames, self.seed, "unobserved_extent")

    def test_refuse_unmeasured(self):
        self.check(self.frames, None, "no_seed")
        self.check(self.frames[:4], self.seed, "unexpected_sampling")
        self.check([self.frames[0]]*8, self.seed, "duplicate_images")
        frames = [f.copy() for f in self.frames]
        mask = np.zeros(frames[0].shape, "u1")
        cv2.fillConvexPoly(mask, np.rint(self.uv[0, [1, 3, 7, 5]]).astype("i"), 1)
        for frame in frames:
            frame["conf"][mask != 0] = 0
        self.check(frames, self.seed, "few_native_points")

    def test_native_scale_and_held_right(self):
        frames = [f.copy() for f in self.frames]
        for frame in frames[4:]:
            frame["disp_q"][frame["conf"] == 2] += 32
        self.check(frames, self.seed, "split_disagreement")
        for frame, original in zip(frames, self.frames, strict=True):
            frame["disp_q"] = original["disp_q"]
            frame["right"] = 0
        self.check(frames, self.seed, "weak_edge_support")

    def test_jacobian(self):
        uv = self.uv[0]
        walls = [flanks.wall(self.frames, CAM, uv[list(face)]) for face in flanks.FACES]
        edges = {k: flanks.rays(uv[[a, b]], CAM)
                 for k, (a, b, _, _) in enumerate(flanks.EDGES)}
        axes, c = flanks.initialise(walls, edges, flanks.rays(uv[[3, 7]], CAM), CAM)
        c += [2., -1., -.5, .8, .4, -.1]
        jac, _, _ = flanks.system(axes, c, walls, edges, CAM)

        def residual(step):
            rotated = axes @ cv2.Rodrigues(step[:3])[0].T
            return flanks.system(rotated, c+step[3:], walls, edges, CAM)[1]

        for i, delta in enumerate(np.eye(9)):
            eps = 1.e-6 if i < 3 else 1.e-4
            numeric = (residual(delta*eps)-residual(-delta*eps))/(2.*eps)
            np.testing.assert_allclose(jac[:, i], numeric, atol=1.e-6, rtol=1.e-6)


if __name__ == "__main__":
    unittest.main()
