"""Numerical invariants only. Exact synthetic starts are NOT scored predictions."""
from dataclasses import replace
import pickle
import unittest

import hd_scene as sim
from hd_scene import np, cv2
from test_hd import cuboid
from geometry_v11.joint import lines
from geometry_v11.optics import native
from geometry_v11.v20 import partial, partial_fit as fit, partial_match as match
import landmark


class TestPartial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.cam = sim.camera("vga")
        cls.views = []
        cls.marks = []
        for i, (dist, yaw) in enumerate(((1200, 24.), (1080, -39.), (1580, 45.))):
            scene = sim.Scene(dist, yaw, "print", "regular", 3025+i)
            p = np.array(cuboid(scene)["corners"])
            f = tuple(sim.frames(scene, cls.cam))
            ev = native.Evidence(f)
            chart = native.Chart((sim.placement(scene)[1][2], 345.), cls.cam)
            cls.views.append(fit.observe(chart, ev, p, query=not i))
            uv = lines.projection(p[[1, 3, 2, 0]], cls.cam)
            cls.marks.append(tuple(match._field(im, quad, np.array([0, 0]))
                                   for im, quad in zip(match.eyes(f), uv, strict=True)))
            if not i:
                cls.points, cls.images, cls.frames = p, ev.eyes, f

    def test_unknown_depth_is_a_nullspace(self):
        view = self.views[0]
        h, b, cost = fit._linearize(view, view.origin, view.axes, view.init)
        np.testing.assert_array_equal(h[8], np.zeros(9))
        self.assertEqual(b[8], 0.)
        new = view.init * [1., 1., 1.75]
        _, _, other = fit._linearize(view, view.origin, view.axes, new)
        self.assertAlmostEqual(cost, other, places=8)
        with self.assertRaisesRegex(ValueError, "unobservable_side"):
            fit._normal([view], [(view.origin, view.axes)], new)
        with self.assertRaisesRegex(ValueError, "single_depth_witness"):
            fit.solve(self.views[:2])

    def test_initialization_is_not_size_evidence(self):
        p, info = fit.solve(self.views)
        q, _ = fit.solve(self.views, perturb=1.04)
        self.assertEqual(info["hidden_information_fraction"][0], 0.)
        self.assertGreater(min(info["hidden_information_fraction"][1:]), .02)
        self.assertLess(info["cost"][1], info["cost"][0])
        for view, a, b in zip(self.views, p, q, strict=True):
            first, _ = fit.check(view, a)
            second, _ = fit.check(view, b)
            np.testing.assert_allclose(first["dims"], second["dims"], rtol=.002)
            np.testing.assert_allclose(first["dims"], sim.DIMS["regular"], rtol=.01)

    def test_visible_edge_and_reflected_direction(self):
        labels = dict(partial._directions(self.points, self.cam))
        self.assertEqual(set(labels), {"direct", "reflected"})
        a, b = labels.values()
        np.testing.assert_allclose(lines.basis(a)[1], lines.basis(b)[1])
        self.assertLess(lines.basis(a)[0][2, 0] * lines.basis(b)[0][2, 0], 0.)
        seen = partial._held_rim(self.images, self.points, self.cam)
        self.assertTrue(all(k >= 4 for k in seen["edge"]))
        blank = [np.full_like(i, 110) for i in self.images]
        with self.assertRaisesRegex(ValueError, "no_independent_rear_rim"):
            partial._held_rim(blank, self.points, self.cam)
        self.assertEqual(list(match.canonical(blank, self.points, self.cam)), [])

    def test_temporal_veto(self):
        query = self.views[0]
        old = query.halves[1]
        changed = replace(old, code=old.code + 2.)
        with self.assertRaisesRegex(ValueError, "temporal_depth_mismatch"):
            fit.check(replace(query, halves=(query.halves[0], changed)), self.points)

    def test_landmark_pose_and_camera_derivatives(self):
        for view in self.views:
            p = view.origin + (fit.COEFF * view.init) @ view.axes
            for eye, uv in enumerate(lines.projection(p[:4], self.cam)):
                pos, g, pixel = landmark.local(self.cam, eye, uv, view.origin, view.axes)
                analytic = np.concatenate([g, pixel], axis=2)
                np.testing.assert_allclose(pos, fit.COEFF[:4, :2] * view.init[:2], atol=1.e-7)
                for k, step in enumerate(np.eye(8) * 1.e-6):
                    a, b = (landmark.local(self.cam, eye, uv + v[6:], view.origin + v[:3],
                            view.axes @ cv2.Rodrigues(v[3:6])[0].T)[0] for v in (step, -step))
                    np.testing.assert_allclose((a - b) / 2.e-6, analytic[:, :, k], atol=1.e-6)

    def test_landmarks_need_independent_eyes(self):
        tracks = landmark.connect(self.views, self.marks)
        self.assertEqual(len(tracks), 6)
        points, _ = fit.solve(self.views)
        refined, info = landmark.solve(self.views, tracks, points)
        self.assertLess(info["cost"][1], info["cost"][0])
        for view, p in zip(self.views, refined, strict=True):
            fit.check(view, p)
        weak = list(self.marks)
        weak[0] = (weak[0][0], np.zeros_like(weak[0][1]))
        with self.assertRaisesRegex(ValueError, "incomplete_print_tracks"):
            landmark.connect(self.views, weak)

    def test_no_gallery_no_identity_and_replay(self):
        model, audit = partial.reconstruct(self.frames, self.cam, [])
        self.assertIsNone(model)
        self.assertFalse(audit["identity_confirmed"] or audit["publishable"])
        self.assertEqual(audit["reason"], "insufficient_reciprocal_views")
        _, bad = partial.reconstruct([self.frames[0]] * 8, self.cam, [], same_item=True)
        self.assertEqual(bad["reason"], "repeated_eye")
        self.assertFalse(bad["publishable"])
        keys, _, _ = partial._observe(self.frames, self.cam)
        own = partial.Anchor(keys, ())
        _, bad = partial.reconstruct(self.frames, self.cam, [own], same_item=True)
        self.assertEqual(bad["reason"], "replayed_query")
        self.assertFalse(bad["publishable"])
        for item in (own, self.views[0]):
            with self.assertRaisesRegex(TypeError, "ephemeral"):
                pickle.dumps(item)


if __name__ == "__main__":
    unittest.main(verbosity=2)
