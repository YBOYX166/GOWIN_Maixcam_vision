"""Single-threaded synthetic tests. No board, media or stored captures.

Run from verification/v19_verify:
python -s -B -X utf8 -m unittest -v test_base_hinge_study

The synthetic Q6 channel represents independently available geometry.
It is not an FPGA matcher simulation. These tests intentionally vary
photometric visibility separately from geometric observability.
"""
import unittest

from test_flank import LowView, np, native
from test_auto_v19 import sample
from geometry_v11.joint import lines
from udp_contest_v9 import DTYPE
import cv2
import base_hinge_study as study


def shaded(scene):
    # Render dark faces independently in each eye. The far background in
    # the middle height bands has the same DN as the exterior, so the two
    # lateral vertical silhouettes are unavailable. The contact line and
    # top are illuminated. No scene parameters are sent to the observer.
    _, _, d = scene.render()
    points = scene.center - .5*scene.axes.sum(0) + lines.COEFFICIENTS @ scene.axes
    uv = lines.projection(points, scene.cam)
    y, x = np.indices((480, 640), dtype="f")
    eyes = []
    for eye, u in enumerate(uv):
        lum = (7., (12., 30.)[eye])
        light = np.full((480, 640), 98., "f")
        masks = []
        for j, ids in enumerate(study.cb.FACES):
            p = u[list(ids)]
            centre = p.mean(0)
            inside = np.ones_like(light, bool)
            for a, b in zip(p, np.roll(p, 1, 0)):
                n = (b-a)[[1, 0]] * [1., -1.]
                inside &= ((x-a[0])*n[0] + (y-a[1])*n[1]) * (n @ (centre-a)) >= 0.
            # A wide dark background stripe at the same level, outside
            # the two faces. Its boundary is far from the bottom endpoint.
            side = x < u[0, 0] if j == 0 else x >= u[0, 0]
            fraction = (y-p[3, 1]) / (p[2, 1]-p[3, 1])
            light[side & (fraction > .18) & (fraction < .82)] = lum[j]
            masks.append(inside)
        for inside, value in zip(masks, lum):
            light[inside] = value
        eyes.append(cv2.GaussianBlur(light, (5, 5), .84))
    # The simulated distant backdrop supplies a narrow valid Q6 layer
    # around the two outside silhouette bands, as well as the nearer box.
    dilation = cv2.dilate((d>0).astype("u1"), np.ones((23,23),"u1"))
    d[(d == 0.) & (dilation != 0)] = .4*np.median(d[d>0.])
    data = (*eyes, d)
    return [np.frombuffer(sample(data, k), DTYPE).reshape(480, 640) for k in range(8)]


def change(frames, alter):
    result = []
    for k, frame in enumerate(frames):
        f = frame.copy()
        alter(f, k)
        f.flags.writeable = False
        result.append(f)
    return result


class Endpoints(unittest.TestCase):
    def test_stops_and_polarity(self):
        cam = dict(fx=200., fy=210., cx=48., cy=32., d_cx=.3)
        slope = np.array([0., -1., 0.])
        for sign in (1., -1.):
            for tangent in (-1., 1.):
                with self.subTest(sign=sign, tangent=tangent):
                    y, x = np.indices((64, 96))
                    inside = ((x-47.5)*tangent < 0.) & (y < 32)
                    img = cv2.GaussianBlur((100. + sign*60.*inside).astype("f"), (5,5), .9)
                    edge = study.Edge(np.array([0., 1.]), 31.5, .3, np.array([tangent, 0.]),
                                      np.array([49., 31.5]), 32.)
                    end = study._termination(img, edge, slope, cam, 0, "step", {})
                    np.testing.assert_allclose(end.point, [47.5, 31.5], atol=.15)

    def test_no_invented_stops(self):
        cam = dict(fx=200., fy=210., cx=48., cy=32., d_cx=0.)
        edge = study.Edge(np.array([0., 1.]), 31.5, .3, np.array([1., 0.]), np.array([48., 31.5]), 32.)
        y, x = np.indices((64, 96))
        for mask in (y < 32, (y < 32)&(x < 42), (y < 32)&((x < 46)|(x > 51)), x < 48):
            img = cv2.GaussianBlur((10.+75.*mask).astype("f"), (5,5), .9)
            with self.assertRaises(ValueError):
                study._termination(img, edge, np.array([0., -1., 0.]), cam, 0, "step", {})


class LowContrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = LowView(yaw=38., roll=-3., offset=-55.)
        cls.cam = cls.scene.cam
        cls.frames = shaded(cls.scene)
        cls.ev = native.Evidence(cls.frames)
        _, box, _ = study.flank.solve(cls.ev, cls.cam, cls.frames)
        cls.uv = lines.projection(np.asarray(box["corners"][:6]), cls.cam)

    def test_original_rejection_and_new_observation(self):
        with self.assertRaisesRegex(ValueError, "no_step_left_0"):
            study.cb.solve(self.ev, self.cam, self.frames)
        t = {}
        r = study.solve(self.ev, self.cam, self.frames, trace=t)
        self.assertFalse(r["accuracy_verified"])
        self.assertTrue(r["hidden_inferred"])
        self.assertNotIn("dims", r)
        self.assertNotIn("observed_corners_mm", r)
        self.assertEqual(np.shape(r["measured_base_ends_mm"]), (2, 3))
        dims = np.asarray(r["rectangular_hypothesis"]["dims_mm"])
        self.assertLess(abs(dims / self.scene.truth - 1.).max(), .01)
        for half in ("half_1", "half_2"):
            self.assertLess(t[half]["hinge_loo_px"], 1.25)
            self.assertLess(t[half]["base_d_error_px"], 1.25)
        self.assertLess(max(r["stress_fraction"]), study.cb.MAX_RELATIVE)

    def test_jacobian(self):
        win = study._window(self.ev, self.frames, self.cam, 1, self.uv, {})
        x = win.initial
        r, j, _ = study._rows(x, self.cam, win)
        # Only actual optical measurements are entered, no zero-weight
        # placeholders for an invisible vertical or an inferred endpoint.
        self.assertEqual(len(r), 20+sum(len(p.rays) for p in win.walls))
        for i, col in enumerate(np.eye(9)):
            h = 1.e-6 if 3 <= i <= 5 else 1.e-4
            plus = study._rows(x.shifted(col*h), self.cam, win)[0]
            minus = study._rows(x.shifted(-col*h), self.cam, win)[0]
            np.testing.assert_allclose((plus-minus)/(2*h), j[:, i], rtol=2.e-6, atol=2.e-6)

    def reject(self, alter, reason):
        f = change(self.frames, alter)
        with self.assertRaisesRegex(ValueError, reason):
            study._fit(native.Evidence(f), f, self.cam, self.uv, {})

    def test_flat_depth_and_half_jump(self):
        def flat(f, k):
            f["disp_q"][f["disp_q"] < 6144] = 30*64
        self.reject(flat, "unresolved_dihedral")
        def jump(f, k):
            if k >= 4:
                good = f["disp_q"] < 6144
                f["disp_q"][good] += 26
        self.reject(jump, "reprojection|surface_changed|detached_foot|held_optical_conflict")

    def test_missing_heldout_crease_and_external_width(self):
        y, x = np.indices((480,640))
        held = (((x//8)+(y//8)) % 2) == 1
        for pair, reason in [((0,1), "no_held_join"), ((2,3), "no_held_end")]:
            a, b = self.uv[0, list(pair)]
            u = b-a
            dist = abs((x-a[0])*u[1] - (y-a[1])*u[0]) / np.linalg.norm(u)
            mask = held & (dist < 16.)
            def erase(f, k):
                f["conf"][mask] = 0
            self.reject(erase, reason)

    def test_erased_endpoint(self):
        x, y = np.rint(self.uv[0, 2]).astype(int)
        def erase(f, k):
            f["left"][y-8:y+9, x-10:x+11] = 58
        self.reject(erase, "no_stop_left_bottom_0|ambiguous_stop_left_bottom_0")

    def test_unchanged_in_stereo_geometry_if_seed_has_wrong_span(self):
        altered = self.uv.copy()
        altered[:, [2, 3], 0] -= .9
        altered[:, [4, 5], 0] += .9
        a = study._fit(self.ev, self.frames, self.cam, self.uv, {})
        b = study._fit(self.ev, self.frames, self.cam, altered, {})
        self.assertLess(abs(a.sizes / b.sizes - 1.).max(), .004)


if __name__ == "__main__":
    unittest.main()
