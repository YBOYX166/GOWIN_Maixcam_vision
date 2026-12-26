"""CPU-only synthetic controls for change of edge profile at a 2D vertex.

Run from verification/v19_verify. No saved media or board. The synthetic
parallax and the rendered brightness are deliberately independent controls;
this does not evaluate a dark-scene FPGA stereo matcher.
"""
import json
import unittest
from types import SimpleNamespace

from dev_roll import np
import vertex_end_study as study


def strip(component):
    y = study.Y[:, None]
    ideal = 110. - 102.*study._cdf(y/1.10) + component
    rng = np.random.default_rng(91)
    return ideal + rng.normal(0., .7, size=(4, len(y), len(study.X)))


class ChangePoint(unittest.TestCase):
    def test_latent_shift_and_direct_matte(self):
        x, y = study.X, study.Y[:, None]
        for profile, conditional in ((23.*study.G[:, None], True),
                                     (25.*study._cdf(y/1.1), False)):
            with self.subTest(conditional=conditional):
                centre, _, shape = study._change(strip(profile*study._cdf((.45-x)/1.1)), {})
                self.assertLess(abs(centre-.45), .15)
                self.assertEqual(shape, conditional)

    def test_smooth_ramp_straight_cross_and_print(self):
        x, y = study.X, study.Y[:, None]
        for change in (0., 20.*np.sin(x), 33.*study._cdf(x),
                       5.*np.sin(3.*x)*y, .5*x*x*study.G[:, None]):
            with self.assertRaisesRegex(ValueError, "no_interaction|smooth_transition"):
                study._change(strip(change), {})

    def test_shift_between_observations(self):
        a = strip(35.*study.G[:, None]*study._cdf(-1.-study.X))
        b = strip(35.*study.G[:, None]*study._cdf(1.-study.X))
        with self.assertRaises(ValueError):
            study._change(np.stack([a[0], a[1], b[2], b[3]]), {})

    def test_texture_challenge(self):
        rng = np.random.default_rng(8)
        xy = np.column_stack([np.arange(20, 70), np.full(50, 30)])
        obs, predicted = np.full(50, 4.), np.full(50, 10.)
        def score(first):
            second = np.roll(first, -4, axis=1)
            return study._texture((first, second), xy, obs, predicted)
        first = rng.integers(8, 150, size=(64, 96), dtype="u1")
        self.assertGreater(score(first), .15)
        # Same texture at two disparities cannot disprove continuation.
        periodic = np.tile(first[:, :6], (1, 16))
        self.assertAlmostEqual(score(periodic), 0.)
        self.assertIsNone(score(np.zeros_like(first)))


class ShadowFixture:
    """Dark exterior and interior, but the edge spread changes on the box.

    Synthetic forward projection defines the fixture only. The caller of
    supplement sees the two-dimensional seed, camera, already solved hinge
    and line tangents, never the actual endpoint or the object dimensions.
    """
    def __init__(self, *, background=4., shift=0., upper=True, reverse=False):
        self.cam = dict(fx=160., fy=160., cx=152., cy=68., baseline_mm=15., d_cx=0.)
        self.axes = np.array([[0.,-1.,0.], [-1.,0.,0.], [0.,0.,1.]])
        self.H = np.array([[-49.5,27.,240.], [-49.5,-42.,240.]])
        self.uv = np.array([[[119.,86.], [119.,40.], [73.,86.], [73.,40.], [139.,86.], [139.,40.]]]*2)
        self.uv[1, :, 0] -= 10.
        yy, xx = np.indices((128, 256))
        inside = np.minimum(86.-yy, yy-40.)
        brightness = 110.-102.*study._cdf(inside/1.1)
        # No one-dimensional step at x=72 in the dark part of the object.
        response = (1. if not reverse else -1.)*23.*np.exp(-.5*(inside/1.10)**2)
        noise = np.random.default_rng(79)
        q = np.where(xx < 72, background*64., 640.).astype("u2")
        self.raw = []
        for _ in range(8):
            f = {"disp_q": q}
            for eye, channel in enumerate(study.cb.CAMERAS):
                x0 = 72. + eye*(shift-10.)
                image = brightness + response*study._cdf(xx-x0)
                f[channel] = np.clip(np.rint(image + noise.normal(0., .5, image.shape)), 0., 255.).astype("u1")
            self.raw.append(f)
        med = np.stack([q]*3)
        self.ev = SimpleNamespace(med=med, pairs=np.ones_like(med, bool), pool=np.full_like(med, 4))
        self.edges = {}
        for eye in (0, 1):
            for j in ((3, 4) if upper else (3,)):
                mid = self.uv[eye, study.cb.EDGES[j]].mean(0)
                self.edges[eye, j] = study.optical.Line(np.array([0.,1.]), float(mid[1]), .3, mid, 46.)

    def run(self, k=1):
        log = {}
        before = set(self.edges)
        result = study.supplement(self.ev, self.cam, self.raw, self.uv, k, self.axes, self.H, self.edges, log)
        if before != set(self.edges):
            raise AssertionError("the input observations changed")
        json.dumps(log, allow_nan=False)
        return result, log


class StereoControls(unittest.TestCase):
    def test_new_corner_when_old_constant_contrast_does_not_end(self):
        for reverse in (True, False):
            s = ShadowFixture(reverse=reverse)
            eyes = tuple(np.mean([f[name] for f in s.raw[:4]], axis=0, dtype="f") for name in study.cb.CAMERAS)
            old = {}
            previous = study.optical._stops(eyes, s.edges, s.axes[0], s.uv, s.cam, old)
            self.assertEqual(previous, {})
            self.assertIn("no_stop", old["stops"]["L3"])
            for k in (1, 2):
                got, log = s.run(k)
                self.assertEqual(set(got), {(0,7),(1,7),(0,8),(1,8)}, log)
                for (eye, _), line in got.items():
                    self.assertLess(abs(line.mid[0]-(72.-10.*eye)), .20)
                self.assertTrue(log["3"]["L"]["shape_only"])
                self.assertEqual(log["3"]["status"], "paired_candidate")

    def test_no_matte_and_no_other_height_is_not_a_corner(self):
        got, t = ShadowFixture(upper=False).run()
        self.assertFalse(got)
        self.assertEqual(t["3"]["status"], "unwitnessed_shadow")

    def test_continued_plane_occluder_and_unobserved_background(self):
        for value in (10., 13.):
            got, t = ShadowFixture(background=value).run()
            self.assertFalse(got)
            self.assertEqual(t["3"]["status"], "continued_or_occluded")
        s = ShadowFixture()
        s.ev.pairs[:] = False
        got, t = s.run()
        self.assertFalse(got)
        self.assertEqual(t["3"]["status"], "unknown_exterior")

    def test_wrong_right_corner(self):
        got, t = ShadowFixture(shift=2.25).run()
        self.assertFalse(got)
        self.assertEqual(t["3"]["status"], "unpaired_vertex")

    def test_original_stops_are_never_overwritten(self):
        s = ShadowFixture()
        first, _ = s.run()
        s.edges.update(first)
        extra, t = s.run()
        self.assertFalse(extra)
        self.assertEqual(t["added"], [])
        s.edges[0, 7] = s.edges[0, 7].shift(8.)
        extra, t = s.run()
        self.assertFalse(extra)
        self.assertEqual(t["3"]["status"], "terminal_conflict")
        self.assertEqual(t["4"]["status"], "other_height_contradicted")

    def test_full_fold_nomination(self):
        from test_base_hinge_study import LowView, shaded, native
        scene = LowView(yaw=38., roll=-3., offset=-55.)
        frames = shaded(scene)
        ev = native.Evidence(frames)
        _, box, _ = study.optical.flank.solve(ev, scene.cam, frames)
        uv = study.lines.projection(np.asarray(box["corners"][:6]), scene.cam)
        for k in (1, 2):
            info = study.analyze(ev, scene.cam, frames, uv, k)
            json.dumps(info, allow_nan=False)
            for key in ("3", "4", "5", "6"):
                self.assertEqual(info["vertices"][key]["status"], "paired_candidate")


if __name__ == "__main__":
    unittest.main()
