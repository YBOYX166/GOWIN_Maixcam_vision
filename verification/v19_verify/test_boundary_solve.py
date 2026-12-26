"""Small, in-memory synthetic checks. No private data, board, capture or DLL.

python -s -B verification/v19_verify/test_boundary_solve.py
python -s -B verification/v19_verify/test_boundary_solve.py Rays
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dev_roll import cv2, np
from geometry_v11 import field_corner, panels
from geometry_v11.joint import lines
from test_metric_alternative import CAM, analytic, burst, geometry, render
import boundary_solve as bs


def measured_floor(truth):
    up = truth.axes[0]
    return field_corner.Chart((up, -truth.points()[0]@up), truth.cam)


def observations(truth):
    strokes, tiles = analytic(truth)
    edges = [bs.Edge("exact", s.ends, np.stack((s.normals, s.normals)), 0., 0., 1.)
             for s in strokes]
    return bs._optical(edges, 1, truth.cam), tiles


def static_eight(truth):
    # Same calibrated synthetic renderer as the pose tests. Generate
    # independent samples, never construct a proposal from the true box.
    frames = []
    for i in range(8):
        data = render(truth, np.random.default_rng(2027+i))
        f = np.zeros((480, 640), bs.DTYPE)
        for key in ("left", "right"):
            f[key] = data[key]
            f["raw_"+key] = data[key]
        f["disp_q"] = data["disp_q"]
        f["conf"] = (data["disp_q"] > 0).astype("u1")*194
        f.setflags(write=False)
        frames.append(f)
    q = np.stack([f["disp_q"] for f in frames])
    med = np.stack([np.sort(v, axis=0)[len(v)//2] for v in (q, q[:4], q[4:])])
    pairs = med > 0
    eyes = tuple(np.rint(np.mean([f[key] for f in frames], axis=0)).astype("u1")
                 for key in ("left", "right"))
    return SimpleNamespace(items=(frames[-1], frames[3], frames[7]), med=med, pairs=pairs,
                           eyes=eyes, observed=(med[0], pairs[0])), frames


class Rays(unittest.TestCase):
    def test_intersections_and_analytic_jacobian(self):
        for z in (500., 1000., 2000., 3000.):
            with self.subTest(z=z):
                t = geometry(z=z)
                chart = measured_floor(t)
                light, tiles = observations(t)
                signed = np.r_[t.points()[0]@t.axes.T, t.points()[7]@t.axes.T]
                args = chart, t.axes, signed, light, tiles
                opt, J, d, D = bs._residual(*args)
                np.testing.assert_allclose(opt, 0., atol=1.e-8)
                np.testing.assert_allclose(d, 0., atol=1.e-8)
                for k, step in enumerate(np.r_[np.full(6, 1.e-4), 2.e-7]):
                    u = np.zeros(7)
                    u[k] = step
                    def evaluate(s):
                        Q = cv2.Rodrigues(s*chart.n*u[6])[0]
                        return bs._residual(chart, t.axes@Q.T, signed+s*u[:6], light, tiles)
                    a, _, b, _ = evaluate(1.)
                    c, _, e, _ = evaluate(-1.)
                    np.testing.assert_allclose((a-c)/(2.*step), J[:, k], atol=2.e-6, rtol=1.e-5)
                    np.testing.assert_allclose((b-e)/(2.*step), D[:, k], atol=2.e-6, rtol=1.e-5)
                for eye in (0, 1):
                    xy = panels.project(t.points()[:4], CAM, eye)
                    p = bs._pierce(CAM, xy, eye, t.axes[2], signed[2])
                    np.testing.assert_allclose(p, t.points()[:4], atol=1.e-8)

    def test_metric_fit_uses_the_second_plane(self):
        truth = geometry()
        chart = measured_floor(truth)
        strokes, native = analytic(truth)
        edges = [bs.Edge("pair", x.ends, np.stack([x.normals]*2), 0., 1., 1.) for x in strokes]
        signed = np.r_[truth.points()[0]@truth.axes.T, truth.points()[7]@truth.axes.T]
        data = SimpleNamespace(subset=lambda _: native)
        fitted, _ = bs._joint(chart, edges, data,
                              truth.axes@cv2.Rodrigues(chart.n*.001)[0].T,
                              signed+np.array([.6, -.3, .7, -.6, .4, -.5]), 1)
        np.testing.assert_allclose(truth.points(), fitted.points(), atol=.004)

    def test_readonly_guard(self):
        with self.assertRaisesRegex(ValueError, "read_only_burst"):
            bs.cold([], CAM)

    def test_programming_error_is_not_a_refusal(self):
        self.assertEqual(bs.reason(ValueError("no_floor")), "no_floor")
        with self.assertRaisesRegex(ValueError, "broadcast"):
            bs.reason(ValueError("could not broadcast array"))

    def test_comparison_independence(self):
        import compare_boundary as compare
        # Simulate a refusal on one path. Neither path can inject or
        # delete a measurement on the other. No sample reader is called.
        seed = SimpleNamespace(proposal={"method": "synthetic"})
        with (patch.object(compare.d, "digest", return_value="synthetic"),
              patch.object(compare.acquire, "cold", side_effect=ValueError("no_reference")),
              patch.object(compare.boundary, "cold", return_value=seed),
              patch.object(compare, "_review", side_effect=ValueError("review_veto"))):
            result, _ = compare.solve((), CAM)
        self.assertEqual(result["refine"]["reason"], "no_reference")
        self.assertEqual(result["boundary_seed"]["method"], "synthetic")
        self.assertEqual(result["boundary_refine"]["reason"], "review_veto")

    def test_tangent_and_behind_camera(self):
        with self.assertRaisesRegex(ValueError, "horizon_ray"):
            bs._pierce(CAM, np.array([CAM["cx"], CAM["cy"]]), 0, np.array([1., 0., 0.]), 1.)
        with self.assertRaisesRegex(ValueError, "negative_depth"):
            bs._pierce(CAM, np.array([0., 0.]), 1, np.array([0., 0., 1.]), -5.)


class Profiles(unittest.TestCase):
    def setUp(self):
        self.chart = measured_floor(geometry())
        self.x = np.full(33, 355.)
        self.y = np.linspace(200., 290., 33)
        self.xy = np.stack([self.x, self.y], axis=-1)[None, :, :]
        self.z = 1025.
        self.code = round(64.*(CAM["fx"]*CAM["baseline_mm"]/self.z+CAM["d_cx"]))

    def test_continued_print_foreground_and_depth_gap(self):
        # The same measured intensity edge can border a print stripe, an
        # occluder or genuine negative space. The depth evidence differs.
        for jump, continued, blocker in ((0, True, False), (128, False, True), (-128, False, False)):
            with self.subTest(jump=jump):
                q = np.full((3, 480, 640), self.code, "u2")
                q[:, :, 356:] = self.code+jump
                ev = SimpleNamespace(med=q, pairs=q > 0, observed=(q[0], q[0] > 0))
                inside, extension, front = bs._profile(self.chart, ev, self.xy, np.array([1., 0.]),
                                                        np.array([0., 0., 1.]), self.z, False)
                self.assertTrue(inside.all())
                self.assertTrue((extension == continued).all())
                self.assertTrue((front == blocker).all())

    def test_exposure_change_between_eyes(self):
        # Independent sensor gains, with contrast polarity switching along
        # the height of the object. No image-specific brightness threshold.
        m = np.array([1., 0.])
        xy = self.xy[0]
        yy, xx = np.ogrid[:480, :640]
        polar = np.where(yy < 242, 1., -1.)
        v = (xx > 355)*polar*50.+120.
        for gain in (1., .71):
            image = cv2.GaussianBlur(np.rint(v*gain).astype("u1"), (5, 5), .75)
            l = bs._refine_line(image, xy, m, np.where(self.y < 242, 1., -1.), "test")
            self.assertLess(abs(l@np.array([355.5, 245., 1.])), .12)

    def test_print_does_not_get_reinterpreted_as_a_fold(self):
        q = np.full((3, 480, 640), self.code, "u2")
        ev = SimpleNamespace(med=q, pairs=q > 0, observed=(q[0], q[0] > 0))
        # Even if a different candidate predicts a plausible fold,
        # actual exterior measurements must prefer that candidate.
        _, repeats, _ = bs._profile(self.chart, ev, self.xy, np.array([1., 0.]),
                                    np.array([0., 0., 1.]), self.z, False,
                                    adjacent=(np.array([0., 0., 1.]), self.z+5.))
        self.assertTrue(repeats.all())

    def test_mixed_normals_require_the_other_half(self):
        grid = np.mgrid[208:280:8, 264:369:8]
        y, x = grid.reshape(2, -1)
        uv = np.column_stack([x, y])
        basis = np.stack((self.chart.u, self.chart.t))
        ray = panels.rays(uv, CAM)@basis.T
        front = ray@np.array([5.6, 7.])
        neighbor = ray@np.array([-8.75, 7.])
        fold = np.minimum(front, neighbor)
        q = np.zeros((3, 480, 640), "u2")
        q[:, y, x] = np.rint((fold+CAM["d_cx"])*64.).astype("u2")
        ev = SimpleNamespace(med=q, pairs=q > 0)
        members = np.ones(len(uv), bool)
        self.assertIsNotNone(bs._split(self.chart, ev, uv, ray, members))
        q[2, y, x] = np.rint((front+CAM["d_cx"])*64.).astype("u2")
        self.assertIsNone(bs._split(self.chart, ev, uv, ray, members))
        q[1, y, x] = q[2, y, x]
        self.assertIsNone(bs._split(self.chart, ev, uv, ray, members))


class Images(unittest.TestCase):
    def test_front_and_top(self):
        # Generate an optical pair plus independent 4th and 8th grayscale
        # slots and real-valued Q6 medians. No prior solid is passed.
        t = geometry(yaw=0., pitch=.44, roll=.023)
        chart, ev = measured_floor(t), burst(t)
        faces = bs.nominate(chart, ev, {})
        self.assertGreater(len(faces), 0)
        diag = {}
        pose, rear = bs.reconstruct(chart, ev, faces[0], diag)
        self.assertIn("lid", [x.name for x in rear])
        self.assertTrue(diag["front_verified"])
        np.testing.assert_allclose(np.sort(pose.side), np.sort(t.side), rtol=.025)

    def test_no_depth_from_a_flat_sheet(self):
        t = geometry(yaw=0., pitch=0., roll=0.)
        chart, ev = measured_floor(t), burst(t)
        face = bs.nominate(chart, ev, {})[0]
        with self.assertRaisesRegex(ValueError, "unobserved_thickness"):
            bs.reconstruct(chart, ev, face, {})

    def test_second_half_veto(self):
        t = geometry(yaw=0., pitch=.44)
        chart, ev = measured_floor(t), burst(t)
        face = bs.nominate(chart, ev, {})[0]
        ev.pairs[2] = False
        with self.assertRaisesRegex(ValueError, "terminal_q6"):
            bs.reconstruct(chart, ev, face, {})


class CalibratedBurst(unittest.TestCase):
    """Known synthetic support. This excludes motion and the floor estimator."""
    def check_scene(self, z, yaw, pitch, sides):
        truth = geometry(z=z, yaw=yaw, pitch=pitch, sizes=sides)
        ev, frames = static_eight(truth)
        chart = measured_floor(truth)
        trace = {}
        proposal = bs.find(chart, ev, frames, trace)
        engine = bs.current.Refit(chart, ev.eyes, *ev.observed, proposal)
        bs.acquire.half_check(trace, ev, engine)
        bs.visibility.check(frames, chart.cam, proposal)
        bs.solid_evidence.check(proposal, chart.cam, ev.eyes, ev.observed, refit=engine)
        dims = [max(sides[1:]), min(sides[1:]), sides[0]]
        np.testing.assert_allclose(proposal["dims"], dims, rtol=.025)
        self.assertFalse(proposal["accuracy_verified"])
        return trace

    def test_0500(self):
        self.check_scene(500., 0., .48, (120., 180., 110.))

    def test_1000(self):
        self.check_scene(1000., .57, .31, (143., 235., 115.))

    def test_2000(self):
        self.check_scene(2000., -.54, .22, (285., 400., 218.))

    def test_3000(self):
        trace = self.check_scene(3000., .61, .15, (312., 381., 223.))
        self.assertGreater(min(trace["fold_gain_px"]), 2./64.)
        self.assertTrue(set(trace["accepted"]["witnesses"]) & {"low", "high"})


if __name__ == "__main__":
    unittest.main()
