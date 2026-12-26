"""Synthetic two-layer visibility tests. No scene files or board.

Each eye independently projects a foreground half-plane that occludes a
textured, more distant wall. The hidden-eye edge has nearly zero direct
contrast. The occlusion condition, not a hard-coded position, should be
observable on either side of a projected object. The synthetic Q6 channel
is absent by default and is only enabled for independent veto tests.
"""
import json
import unittest

from types import SimpleNamespace
from dev_roll import np, cv2
import background_strip_study as bg


class Strip:
    """Rectified two-layer rays, direct silhouette in only one camera."""
    def __init__(self, sign=1, foreground=21., background=5.6, hidden_offset=.9,
                 texture="varied", observed=True, seed=447, moving=False):
        self.sign, self.eye = sign, 0 if sign == 1 else 1
        self.cam = dict(fx=300., fy=300., cx=200., cy=80., d_cx=0., baseline_mm=30.)
        self.x = 200.+sign*42.35
        self.slope = .036
        self.uv = np.zeros((2,6,2))
        y0 = np.array([136., 24.]*3)
        self.uv[:, :, 1] = y0
        x0 = self.line(y0)
        inner = np.array([35.,35.,126.,126.,0.,0.])
        self.uv[self.eye,:,0] = x0-sign*inner+hidden_offset
        self.uv[1-self.eye,:,0] = x0-sign*(inner+foreground)-.5
        h, w = 160, 400
        # Integer pixel centres with subpixel occupancy and optical blur.
        yy, xx = np.indices((h,w), dtype="f")
        noise = np.random.default_rng(seed)
        def view(other, shifted):
            field = np.zeros((h,w), "f")
            for delta in (-.375, -.125, .125, .375):
                z = sign*(xx + delta-self.line(yy))
                toward = z + (foreground if other else 0.) - shifted
                world = z + (background if other else 0.)
                if texture == "flat":
                    signal = np.full_like(xx, 80.)
                elif texture == "periodic":
                    signal = 64.+17.*np.sin(np.pi*world/4.)
                else:
                    signal = (64. + 5.*np.sin(.81*world+.27*yy)
                              + 4.*np.cos(.34*world-.51*yy) + 4.*np.sin(1.45*world-.17*yy)
                              + 7.*np.cos(.021*world**2+.52*yy))
                    if texture == "gap":
                        signal = np.where(abs(world) < 6., 64., signal)
                # A bright mark is exposed to the revealing eye. It is
                # behind the object and cannot be seen by the hidden eye.
                if observed:
                    signal += 50.*np.exp(-.5*((world+foreground-background)/2.4)**2)
                field += .25*np.where(toward >= 0., signal, 64.)
            return cv2.GaussianBlur(field, (5,5), .77)
        images = [view(False, 0.), view(True, 0.)]
        later = [view(False, 2.), view(True, 2.)] if moving else images
        self.frames = []
        q = np.full((h, w),65535,"u2")
        for k in range(8):
            current = images if k%4 < 2 else later
            item = dict(disp_q=q)
            for eye, name in enumerate(("left","right")):
                raw = current[int(eye!=self.eye)] + noise.normal(0., .55, q.shape)
                item[name] = np.clip(np.rint(raw),0.,255.).astype("u1")
            self.frames.append(item)
        med = np.stack([q]*3)
        self.ev = SimpleNamespace(med=med, pairs=np.zeros_like(med,bool), pool=np.zeros_like(med,"u1"))

    def line(self, y):
        return self.x+(y-80.)*self.slope

    def test(self, k=1):
        t = {}
        result = bg.supplement(self.ev,self.cam,self.frames,self.uv,k,t)
        return result,t["2"]


class Occlusion(unittest.TestCase):
    def test_signed_exposure_gap_in_each_eye(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                s = Strip(sign=sign)
                for k in (1, 2):
                    rows, t = s.test(k)
                    self.assertEqual(t["status"], "occlusion_candidate")
                    self.assertEqual(set(rows), {(s.eye, 2)})
                    self.assertEqual(t["exterior_q_votes"], 0)
                    self.assertGreater(t["exposed_strip_min_px"], 10.)
                    y = np.array([40., 80., 120.])
                    predicted = bg._line_x(rows[s.eye, 2], y)
                    np.testing.assert_allclose(predicted, s.line(y), atol=.30, rtol=0.)

    def test_prediction_not_seed(self):
        guesses = []
        for offset in (-1.8, .9, 2.4):
            s = Strip(hidden_offset=offset)
            rows, t = s.test()
            self.assertEqual(t["status"], "occlusion_candidate")
            estimates = bg._line_x(rows[s.eye, 2], 80.)
            guesses.append(estimates)
            self.assertLess(abs(estimates-s.x), .3)
        self.assertLess(np.ptp(guesses), .25)

    def test_exterior_q_only_challenges_the_optical_match(self):
        for sign in (1, -1):
            s = Strip(sign=sign)
            def observe(d):
                s.ev.med[:] = round(d*64.)
                s.ev.pool[:] = 4
                s.ev.pairs[:] = True
                for frame in s.frames:
                    frame["disp_q"][:] = round(d*64.)
            initial, _ = s.test()
            observe(5.6)
            accepted, t = s.test()
            self.assertEqual(t["status"], "occlusion_candidate")
            self.assertGreater(t["exterior_q_votes"], 16)
            self.assertEqual(initial[s.eye, 2].b, accepted[s.eye, 2].b)
            observe(19.)
            rows, t = s.test()
            self.assertFalse(rows)
            self.assertEqual(t["status"], "exterior_q_conflict")

    def test_diagnostics_only(self):
        s = Strip()
        before = [[f[key].copy() for key in ("left","right","disp_q")] for f in s.frames]
        audit = bg.analyze(s.ev, s.cam, s.frames, s.uv, 1)
        json.dumps(audit, allow_nan=False)
        self.assertEqual(audit["added"], ["L2"])
        self.assertNotIn("corners", audit)
        self.assertNotIn("dims", audit)
        for f, old in zip(s.frames, before):
            for key, image in zip(("left", "right", "disp_q"), old):
                np.testing.assert_array_equal(image, f[key])

    def test_background_uniqueness(self):
        for kind, failure in (("flat","flat_anchor"), ("periodic","repeated_anchor")):
            s = Strip(texture=kind)
            rows, t = s.test()
            self.assertFalse(rows)
            self.assertEqual(t["status"], "insufficient_background_texture")
            self.assertIn(failure, t["anchor_failures"])

    def test_unobservable_gap_is_not_a_measured_edge(self):
        # The outer area has valid stereo texture, but the near-boundary
        # strip is dark in both eyes. Do not use the first textured sample.
        s = Strip(texture="gap")
        rows, t = s.test()
        self.assertFalse(rows)
        self.assertGreater(t["valid_anchors"], 6)
        self.assertEqual(t["status"], "inadequate_visibility_bands")

    def test_no_independent_revealing_silhouette(self):
        s = Strip(observed=False)
        rows, t = s.test()
        self.assertFalse(rows)
        self.assertGreater(t["supporting_bands"], 3)
        self.assertIn("direct", t["status"])

    def test_same_plane_wrong_order_and_sub_psf_gap(self):
        for foreground in (5.6, 3., 7.5):
            with self.subTest(foreground=foreground):
                s = Strip(foreground=foreground)
                rows, t = s.test()
                self.assertFalse(rows, t)
                self.assertNotEqual(t["status"], "occlusion_candidate")

    def test_temporal_disagreement(self):
        s = Strip(moving=True)
        rows, t = s.test()
        self.assertFalse(rows)
        self.assertIn(t["status"], ("moving_boundary", "unstable_short_window"))

    def test_uncovered_aperture(self):
        s = Strip()
        s.uv[:, :, 0] += 145.
        rows, t = s.test()
        self.assertFalse(rows)
        self.assertIn("outside_image", t["anchor_failures"])


if __name__ == "__main__":
    unittest.main()
