"""Synthetic-only two-wall controls, with no board or image files.

Run single-threaded from verification/v19_verify with
python -s -B -X utf8 -m unittest -v test_corner_bundle_study
Requires the normal project native.Evidence library, never compiled here.
"""
import unittest

from test_flank import LowView, generate
import corner_bundle_study as cb
from geometry_v11.joint import lines
from geometry_v11.optics import native
import numpy as np


def shifted_frames(frames, callback):
    result = []
    for k, frame in enumerate(frames):
        f = frame.copy()
        callback(f, k)
        f.flags.writeable = False
        result.append(f)
    return result


def fixture(mirror=False):
    return LowView(yaw=38., roll=-3., offset=-55., mirror=mirror)


def score(test, result, scene):
    test.assertEqual(result["method"], "corner_bundle_research")
    test.assertFalse(result["accuracy_verified"])
    test.assertFalse(result["floor_observed"])
    test.assertTrue(result["hidden_inferred"])
    test.assertNotIn("dims", result)
    model = result["rectangular_hypothesis"]
    test.assertEqual(np.shape(result["observed_corners_mm"]), (6, 3))
    test.assertEqual(np.shape(model["inferred_corners_mm"]), (2, 3))
    error = abs(np.array(model["dims_mm"]) / scene.truth - 1.)
    test.assertLess(error.max(), .01)
    test.assertLess(max(result["stress_fraction"]), cb.MAX_RELATIVE)


class EndToEnd(unittest.TestCase):
    def test_front_only_real_raster(self):
        scene = LowView(yaw=0., roll=3., offset=0.)
        frames = generate(scene)
        with self.assertRaisesRegex(ValueError, "no_oblique_front"):
            cb.solve(native.Evidence(frames), scene.cam, frames)

    def test_other_pose_and_scale(self):
        scene = LowView(yaw=41., roll=-2., offset=-15., z=870., length=380., width=180., h=227.)
        frames = generate(scene)
        score(self, cb.solve(native.Evidence(frames), scene.cam, frames), scene)

    def test_production_nomination_both_handedness(self):
        for mirror in (True, False):
            with self.subTest(mirror=mirror):
                scene = fixture(mirror)
                frames = generate(scene)
                ev = native.Evidence(frames)
                trace = {}
                result = cb.solve(ev, scene.cam, frames, trace=trace)
                score(self, result, scene)
                self.assertLess(trace["held_1"]["projection_rms_px"], .3)
                self.assertLess(trace["held_2"]["projection_rms_px"], .3)
                self.assertTrue(all(not f.flags.writeable for f in frames))

    def test_visible_but_under_resolved(self):
        scene = LowView(yaw=22., roll=4., offset=-55.)
        frames = generate(scene)
        t = {}
        with self.assertRaisesRegex(ValueError, "insufficient_metric_resolution"):
            cb.solve(native.Evidence(frames), scene.cam, frames, trace=t)
        self.assertGreater(max(t["sensitivity"]["stress"]), cb.MAX_RELATIVE)
        self.assertLess(t["joint_1"]["projection_rms_px"], .5)

    def test_replay_and_motion(self):
        scene = fixture()
        frames = generate(scene)
        replay = frames[:4] * 2
        with self.assertRaisesRegex(ValueError, "replayed_eye"):
            cb.solve(native.Evidence(replay), scene.cam, replay)
        def cover(f, k):
            if k == 4:
                f["raw_right"][200:245, 300:345] = 0
        moving = shifted_frames(frames, cover)
        with self.assertRaisesRegex(ValueError, "moved_surface"):
            cb.solve(native.Evidence(moving), scene.cam, moving)
        with self.assertRaisesRegex(ValueError, "unrelated_evidence"):
            cb.solve(native.Evidence(moving), scene.cam, frames)


class NumericalControls(unittest.TestCase):
    """Use one checked search window to exercise the new estimator in isolation."""
    @classmethod
    def setUpClass(cls):
        scene = fixture()
        cls.cam = scene.cam
        cls.frames = generate(scene)
        cls.ev = native.Evidence(cls.frames)
        _, box, _ = cb.flank.solve(cls.ev, cls.cam, cls.frames)
        cls.uv = lines.projection(np.array(box["corners"][:6]), cls.cam)
        cls.window = cb._window(cls.ev, cls.cam, cls.frames, cls.uv, 1, {})

    def test_projection_and_plane_derivatives(self):
        win = self.window
        x = cb._initial(win, self.cam)
        _, j, _ = cb._linearize(x, self.cam, win)
        for i, column in enumerate(np.eye(9)):
            h = 1.e-6 if 3 <= i <= 5 else 1.e-4
            plus = cb._linearize(x.shifted(column*h), self.cam, win)[0]
            minus = cb._linearize(x.shifted(-column*h), self.cam, win)[0]
            np.testing.assert_allclose((plus-minus)/(2*h), j[:, i], rtol=2.e-6, atol=2.e-6)

    def test_baseline_scale_is_not_observable(self):
        # Alter only the assumed physical baseline. The pixels cannot
        # detect this mistake; model lengths scale linearly with it.
        cam = dict(self.cam, baseline_mm=self.cam["baseline_mm"] * 1.08)
        a = cb._fit(self.ev, self.cam, self.frames, self.uv, {}, cb.uninterrupted)
        b = cb._fit(self.ev, cam, self.frames, self.uv, {}, cb.uninterrupted)
        np.testing.assert_allclose(b.sizes / a.sizes, 1.08, atol=1.e-6)
        np.testing.assert_allclose(lines.projection(a.vertices(), self.cam),
                                   lines.projection(b.vertices(), cam), atol=1.e-5)

    def test_no_encoded_dimensions_in_window(self):
        # Deform the four outer windows and give the common crease a small
        # offset. A snapped projection tied to the old fit would follow it.
        changed = self.uv.copy()
        changed[:, [0, 1], 0] += .7
        changed[:, [2, 3], 0] -= 1.2
        changed[:, [4, 5], 0] += 1.2
        a = cb._fit(self.ev, self.cam, self.frames, self.uv, {}, cb.uninterrupted)
        b = cb._fit(self.ev, self.cam, self.frames, changed, {}, cb.uninterrupted)
        self.assertLess(float(abs(a.sizes / b.sizes - 1.).max()), .004)

    def test_single_face_or_truncation(self):
        uv = self.uv.copy()
        uv[:, 4:] = uv[:, :2]
        with self.assertRaisesRegex(ValueError, "unresolved_span"):
            cb._geometry(uv)
        uv = self.uv.copy()
        uv[1, 2, 0] = 1.
        with self.assertRaisesRegex(ValueError, "clipped_search"):
            cb._geometry(uv)

    def reject_change(self, alter, reason):
        changed = shifted_frames(self.frames, alter)
        ev = native.Evidence(changed)
        with self.assertRaisesRegex(ValueError, reason):
            cb._fit(ev, self.cam, changed, self.uv, {}, cb.uninterrupted)

    def test_print_or_nonorthogonal_fold(self):
        def flat(f, k):
            good = f["disp_q"] != 65535
            f["disp_q"][good] = 30 * 64
        self.reject_change(flat, "nonorthogonal_or_unresolved")
        face = np.array(cb.FACES[1])
        polygon = self.uv[0, face]
        mask = np.zeros((480, 640), "u1")
        cb.cv2.fillConvexPoly(mask, np.rint(polygon).astype("i"), 1)
        yy, xx = np.nonzero(mask)
        rays = cb.panels.rays(np.column_stack([xx, yy]), self.cam)
        a, b = (wall.coefficient for wall in self.window.walls)
        # Rotate the independent side plane into the front by blending
        # inverse-depth equations, preserving agreement on their hinge.
        plane = .50 * a + .50 * b
        d = np.rint((rays @ plane + self.cam["d_cx"]) * 64.).astype("u2")
        def skew(f, k):
            f["disp_q"][yy, xx] = d
            f["conf"][yy, xx] = 194
        self.reject_change(skew, "nonorthogonal_or_unresolved")

    def test_independent_halves_and_endpoint_presence(self):
        def missing(f, k):
            if k == 3:
                f["conf"][:] = 0
        self.reject_change(missing, "insufficient_q")
        def shifted(f, k):
            if k >= 4:
                f["right"] = np.roll(f["right"], 2, axis=0)
        self.reject_change(shifted, "unpaired_corner|no_step|patchy")
        def lost(f, k):
            if k >= 4:
                f["right"][:] = 33
        self.reject_change(lost, "no_step")

    def test_coherent_q_bias_between_halves(self):
        # The image outlines agree and every individual Q6 plane is still
        # smooth. A separately fitted metric pose must fail cross-validation.
        def bias(f, k):
            if k >= 4:
                good = f["disp_q"] != 65535
                f["disp_q"][good] += 26
        self.reject_change(bias, "wall_reprojection|corner_reprojection|surface_changed")

    def test_foreground_and_painted_termination(self):
        # Only ONE exterior band is contradicted. A check for continuation
        # on both sides simultaneously would miss the printed termination.
        idx = 1
        p = self.uv[0, list(cb.FACES[idx])]
        a, b = p[2:]
        along = b-a
        out = along[[1, 0]] * [1., -1.] / np.linalg.norm(along)
        if out @ (a - p.mean(0)) < 0.:
            out *= -1.
        xy = np.rint(a + np.linspace(.1, .9, 96)[:, None, None]*along
                     + np.arange(8, 24)[None, :, None]*out).astype(int).reshape(-1, 2)
        x, y = xy.T
        extension = cb.panels.rays(xy, self.cam) @ self.window.walls[idx].coefficient
        def continued(f, k):
            f["disp_q"][y, x] = np.rint((extension + self.cam["d_cx"]) * 64.).astype("u2")
            f["conf"][y, x] = 194
        self.reject_change(continued, "near_or_print")
        def near(f, k):
            f["disp_q"][y, x] = 62 * 64
            f["conf"][y, x] = 194
        self.reject_change(near, "near_or_print")


if __name__ == "__main__":
    unittest.main()
