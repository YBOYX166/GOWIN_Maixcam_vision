"""CPU-only tests on generated intensities and original-format synthetic words.

Execute as python -B verification/v19_verify/test_zncc_window_model.py -v.
The analytic textures and geometry below are never imported by the estimator.
"""
from types import SimpleNamespace
import json
import math
import os
import unittest

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

import zncc_window_model as z


CAM = dict(fx=600., fy=610., cx=320., cy=240., baseline_mm=30., d_cx=.125)
DTYPE = np.dtype([("raw_left", "u1"), ("raw_right", "u1"), ("left", "u1"),
                  ("right", "u1"), ("disp_q", "<u2"), ("conf", "u1")])


def _lg(a):
    e = a.bit_length()-1
    fraction = ((a << 16) >> e) & 65535
    j, low = divmod(fraction, 256)
    x, y = (round(65536.*math.log2(1.+n/256.)) for n in (j, j+1))
    return 65536*e+x+((y-x)*low+128)//256


def _independent_code(left, right, k):
    # Scalar reference with the negative and positive branches separate.
    l = list(map(int, left.ravel()))
    lv = 121*sum(x*x for x in l)-sum(l)**2
    values = []
    for i in (2, 1, 0):
        r = list(map(int, right[:, i:i+11].ravel()))
        rv = 121*sum(x*x for x in r)-sum(r)**2
        cov = 121*sum(a*b for a, b in zip(l, r))-sum(l)*sum(r)
        score = 2*_lg(cov)-_lg(lv)-_lg(rv) if min(cov, lv, rv) > 0 else -566484
        values.append(max(score, -566484))
    a, b, c = values
    den = 2*b-a-c
    if b < -81460 or b < max(a, c) or den <= 1891:
        return None
    if c >= a:
        return k*64+(64*(c-a)+den)//(2*den)
    return k*64-(64*(a-c)+den-1)//(2*den)


def _photo(x, y, u, v):
    """Continuous irradiance, smooth and localized away from the patch centre."""
    return np.rint(55.+131.*np.exp(-((x-u)**2+(y-v)**2)/(2*1.45**2))).astype("u1")


def _pair(d, du, dv, u, v):
    k = int(math.floor(d+.5))
    y = np.arange(-5, 6)[:, None]
    left = _photo(np.arange(-10, 11), y, u, v)
    # Project the same continuous surface into both pixel lattices. The
    # renderer does not use the estimator's interpolated image or its peaks.
    x = (np.arange(-6, 7)+(d-k)+dv*y)/(1.-du)
    right = _photo(x, y, u, v)
    return left, right, k


def _ground(d, du, dv):
    a = np.array([du*CAM["fx"], dv*CAM["fy"], d-CAM["d_cx"]])
    return SimpleNamespace(n=-a/np.linalg.norm(a), h=CAM["fx"]*CAM["baseline_mm"]/np.linalg.norm(a))


def _scene(*, wrong_direction=False, bad_word=False, one_half=False):
    # Independent nonoverlapping generated dots. A whole-cell disparity
    # period per lattice step lets us compare opposite texture offsets at
    # the same fractional phase, not different pixel-locking phases.
    du, dv = 1./21., 1./11.
    high = _ground(44., du, dv)
    x, y = z._lattice(z._regions(CAM, high, None)["floor"])
    chosen = (180 < x) & (x < 420) & (120 < y) & (y < 290)
    x, y = x[chosen], y[chosen]
    dc = 44.+(((CAM["cx"]-x[0])*du+(CAM["cy"]-y[0])*dv) % 1.)
    plane = _ground(dc, du, dv)
    frame = np.zeros(z.SIZE, dtype=DTYPE)
    for i, j in zip(x, y):
        d = dc+du*(i-CAM["cx"])+dv*(j-CAM["cy"])
        s = 1. if (i//42) % 2 else -1.
        # The negative control is a mosaic. At each centre its disparity
        # agrees with the global plane but each local slope is reversed.
        sign = -1 if wrong_direction else 1
        left, right, k = _pair(d, sign*du, sign*dv, .6+s*1.3, .55+s*1.6)
        q = _independent_code(left[:, 5:16], right, k)
        if q is None:
            raise AssertionError("invalid analytic test construction")
        frame["left"][j-5:j+6, i-10:i+11] = left
        frame["right"][j-5:j+6, i-k-6:i-k+7] = right
        frame["disp_q"][j, i] = q
        frame["conf"][j, i] = 0xc2
    # Only the named sites represent a simulated valid FPGA centre.
    if bad_word:
        frame["disp_q"][y[0], x[0]] += 1
    frames = [frame.copy() for _ in range(8)]
    if one_half:
        for item in frames[4:]:
            item["conf"][:] = 2
    for item in frames:
        item.flags.writeable = False
    return frames, plane, dc, len(x)


class SensorResponse(unittest.TestCase):
    def test_integer_arithmetic_and_signed_order(self):
        values = np.array([1, 2, 255, 256, 257, 1023, 1025, 2**29-1, 2**30, 2**31-1])
        self.assertEqual(z._log(values).tolist(), [_lg(int(a)) for a in values])
        for d in (14.62, 15., 15.38):
            left, right, k = _pair(d, .02, -.03, 1.2, -1.3)
            mid = left[:, 5:16]
            q = z.sensor_q6(mid, right, k)
            self.assertEqual(q, _independent_code(mid, right, k))
            self.assertIsNotNone(q)
            if abs(d-k) > .1:
                self.assertEqual(np.sign(q/64.-k), np.sign(d-k))
        flat = np.full((11, 13), 66, "u1")
        self.assertIsNone(z.sensor_q6(flat[:, :11], flat, 10))
        self.assertIsNone(z.sensor_q6(mid, 255-right, k))

    def test_half_code_rounding_and_curvature(self):
        # den=4096, diff=±64 -> predicted fraction ±0.5 Q6 code.
        t = np.array([[-2080, 0, -2016], [-2016, 0, -2080], [-945, 0, -946],
                      [-946, 0, -946], [-4000, 0, 0], [0, 0, -4000]])
        q, valid = z._peak(t, np.full(len(t), 8))
        self.assertEqual(q.tolist(), [513, 512, -1, 512, 544, 480])
        self.assertEqual(valid.tolist(), [True, True, False, True, True, True])

    def test_horizontal_vertical_and_mixed_slope(self):
        for a, b in ((.06, 0.), (0., .07), (.03, .04)):
            for s in (-1, 1):
                with self.subTest(du=a, dv=b, sign=s):
                    left, right, k = _pair(24., a, b, 2.*s, 2.*s)
                    actual = _independent_code(left[:, 5:16], right, k)
                    self.assertIsNotNone(actual)
                    result = z.response(left, 24., a, b)
                    self.assertEqual(result["status"], "ok")
                    for key in ("gradient_px", "window_px"):
                        self.assertGreater(s*result[key], 1./64.)
                    self.assertGreater(s*(actual/64.-24.), 1./64.)
                    self.assertLessEqual(abs(result["modeled_q6"]-actual), 2)

    def test_texture_imbalance_alone_is_not_slope(self):
        for u in (-2.5, 2.5):
            left, _, _ = _pair(18.26, 0., 0., u, 2.)
            result = z.response(left, 18.26, 0., 0.)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["gradient_px"], 0.)
            self.assertEqual(result["window_px"], 0.)

    def test_invalid_aperture_and_ambiguous_texture(self):
        y, x = np.mgrid[:11, :21]
        for a in (x*0+70, x*8+10, y*11, x % 3*50):
            result = z.response(a.astype("u1"), 22., .02, .04)
            self.assertEqual(result["status"], "unresolved_texture")
        left, _, _ = _pair(18., 0., 0., 2., 2.)
        self.assertEqual(z.response(left, 18., .75, 0.)["status"], "unresolved_peak_or_aperture")
        with self.assertRaises(ValueError):
            z.response(left, np.nan, 0., 0.)


def _burst(a):
    frames = [a.copy() for _ in range(8)]
    for f in frames:
        f.flags.writeable = False
    return frames


def _box(x=50.):
    corner = np.array([x, 180., 750.])
    vectors = np.array([[0., -150., 0.], [240., 0., 0.], [0., 0., 240.]])
    return corner + ((np.arange(8)[:, None] & np.array([1, 2, 4])) > 0)@vectors


class GeometricSupport(unittest.TestCase):
    def test_project_both_eyes_and_hide_silhouette_from_floor(self):
        ground = _ground(25., .01, .06)
        regions = z._regions(CAM, ground, _box())
        self.assertEqual(set(regions), {"floor", "axis0", "axis1", "axis2"})
        for eye in (0, 1):
            x = np.array([320.+600.*(170.-30.*eye)/750.-eye*.125])
            y = np.array([240.+610.*105./750.])
            self.assertTrue(regions["axis2"].safe(x, y, eye)[0])
            self.assertFalse(regions["floor"].safe(x, y, eye)[0])
        # The positive-x face at x=15 has no common binocular visibility.
        self.assertNotIn("axis1", z._regions(CAM, ground, _box(15.)))
        result = z._plane(np.array([25., .01, .06]), 9, CAM)
        np.testing.assert_allclose(result["normal"], ground.n, atol=1.e-12)
        self.assertAlmostEqual(result["h_mm"], ground.h, places=9)

    def test_per_eye_aperture_and_right_conflicts(self):
        left = np.array([[4., 4.], [56., 4.], [56., 57.], [4., 57.]])
        right = np.array([[5., 5.], [45., 5.], [45., 48.], [5., 48.]])
        region = z._Region("axis1", CAM, (left, right))
        y = np.array([24, 24])
        self.assertEqual(region.safe(np.array([14, 15]), y, 0).tolist(), [False, True])
        self.assertEqual(region.safe(np.array([11, 12]), y, 1).tolist(), [False, True])
        # A single common pixel on the same scanline invalidates both cells.
        row = np.array([10, 10, 10, 21])
        low = np.array([7, 19, 35, 7])
        self.assertEqual(z._disjoint(row, low, low+12).tolist(), [False, False, True, True])

    def test_right_cross_face_with_real_peak_never_votes(self):
        # Put a physically repeatable patch inside one left face but make its
        # right window straddle that face's projected left boundary.
        region = z._regions(CAM, None, _box())["axis2"]
        x, y = z._lattice(region)
        i, j = int(x.min()), int(y.min())
        k = int(i-342)
        left, right, _ = _pair(float(k), 0., 0., 0., 0.)
        q = _independent_code(left[:, 5:16], right, k)
        self.assertEqual(q, 64*k)
        self.assertTrue(region.safe(np.array([i]), np.array([j]), 0)[0])
        self.assertFalse(region.safe(np.array([i-k]), np.array([j]), 1)[0])
        a = np.zeros(z.SIZE, DTYPE)
        a["left"][j-5:j+6, i-10:i+11] = left
        a["right"][j-5:j+6, i-k-6:i-k+7] = right
        a["disp_q"][j, i] = q
        a["conf"][j, i] = 0xc2
        a.flags.writeable = False
        plane = z.study(_burst(a), CAM, corners=_box())["planes"]["axis2"]
        self.assertEqual(plane["rows"], 0)
        self.assertEqual(plane["rejections"]["right_aperture"], 8)
        self.assertEqual(plane["status"], "insufficient_support")

    def test_one_stripe_has_no_plane_and_even_votes_do_not_round_up(self):
        x, y = np.meshgrid([-60., -20., 20., 60.], [-40., 0., 40.])
        n = x.size
        a = np.column_stack([np.ones(n), x.ravel(), y.ravel()])
        yes, zero = np.ones(n, bool), np.zeros(n)
        q = np.tile(18*64+np.array([-2, -1, 1, 2]), (n, 1))
        rows = z._Rows(np.arange(n), a, None, np.zeros((n, 2)), q, np.ones_like(q, bool))
        p, cells = z._fit(rows, a, zero, yes)
        self.assertEqual(cells, n)
        np.testing.assert_allclose(p, [18., 0., 0.], atol=1.e-12)
        a[:, 2] = 5.
        with self.assertRaisesRegex(z._Unresolved, "stripe_not_plane"):
            z._fit(rows, a, zero, yes)

    def test_spacing_in_both_dimensions_and_horizon(self):
        ground = _ground(1., 0., .03)
        region = z._regions(CAM, ground, None)["floor"]
        x, y = z._lattice(region)
        self.assertGreater(len(x), 100)
        self.assertGreaterEqual(y.min()-5.5, CAM["cy"]-(1.-CAM["d_cx"])/.03)
        self.assertGreaterEqual(np.diff(np.unique(y)).min(), 11)
        for row in np.unique(y):
            self.assertGreaterEqual(np.diff(x[y == row]).min(), 21)


class EndToEnd(unittest.TestCase):
    def test_synthetic_response_supported_in_opposite_blocks(self):
        frames, chart, d, n = _scene()
        before = frames[0].copy()
        result = z.study(frames, CAM, chart=chart)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["excludes_hull"])
        p = result["planes"]["floor"]
        self.assertEqual(p["rows"], n)
        self.assertEqual(p["exposures"], n*8)
        self.assertEqual(p["rejections"]["not_reproduced"], 0)
        self.assertEqual(p["status"], "consistent")
        self.assertEqual(len(p["validation"]), 4)
        center = p["fits"]["center"]
        rendered = p["fits"]["window"]
        self.assertLess(abs(rendered["d_center_px"]-d), abs(center["d_center_px"]-d))
        self.assertLess(abs(rendered["h_mm"]-chart.h), abs(center["h_mm"]-chart.h))
        for row in p["validation"]:
            self.assertNotEqual(row["train_parity"], row["test_parity"])
            self.assertNotEqual(row["train_half"], row["test_half"])
            self.assertEqual(row["train_rows"]+row["common"], n)
            self.assertEqual(row["common"], row["test_rows"])
            self.assertEqual(row["common"], row["gradient_pair"]["common"])
            self.assertGreater(row["sign"]["adjusted_px"], 0.)
            for variant in ("forward", "refit"):
                self.assertLess(row[variant]["window"]["mae_px"], row[variant]["center"]["mae_px"])
            self.assertLess(row["gradient_pair"]["gradient"]["mae_px"],
                            row["gradient_pair"]["reverse"]["mae_px"])
        self.assertFalse(frames[0].flags.writeable)
        np.testing.assert_array_equal(before, frames[0])

    def test_local_slopes_opposite_to_global_plane_must_fail(self):
        frames, chart, _, n = _scene(wrong_direction=True)
        p = z.study(frames, CAM, chart=chart)["planes"]["floor"]
        self.assertEqual(p["rows"], n)
        self.assertEqual(p["status"], "not_supported")
        for row in p["validation"]:
            self.assertLess(row["sign"]["observed_px"], 0.)
            self.assertLess(row["forward"]["reverse"]["mae_px"], row["forward"]["window"]["mae_px"])

    def test_sensor_mismatch_and_missing_half(self):
        frames, chart, _, _ = _scene(bad_word=True)
        p = z.study(frames, CAM, chart=chart)["planes"]["floor"]
        self.assertEqual(p["status"], "sensor_mismatch")
        self.assertEqual(p["rejections"]["not_reproduced"], 8)
        self.assertFalse(any(p["fits"].values()))
        del frames
        frames, chart, _, _ = _scene(one_half=True)
        p = z.study(frames, CAM, chart=chart)["planes"]["floor"]
        self.assertEqual(p["status"], "insufficient_support")
        self.assertEqual(p["rows"], 0)
        self.assertEqual(p["exposures"], 0)

    def test_flat_box_with_off_center_texture_is_not_evidence(self):
        region = z._regions(CAM, None, _box())["axis2"]
        x, y = z._lattice(region)
        frame = np.zeros(z.SIZE, DTYPE)
        d = CAM["fx"]*CAM["baseline_mm"]/750.+CAM["d_cx"]
        for i, j in zip(x, y):
            s = 1. if (i//42) % 2 else -1.
            left, right, k = _pair(d, 0., 0., s*2., s*1.5)
            q = _independent_code(left[:, 5:16], right, k)
            self.assertIsNotNone(q)
            frame["left"][j-5:j+6, i-10:i+11] = left
            frame["right"][j-5:j+6, i-k-6:i-k+7] = right
            frame["disp_q"][j, i] = q
            frame["conf"][j, i] = 0xc2
        result = z.study(_burst(frame), CAM, corners=_box())
        self.assertTrue(result["excludes_hull"])
        self.assertNotIn("floor", result["planes"])
        p = result["planes"]["axis2"]
        self.assertEqual(p["rows"], len(x))
        self.assertGreater(len(x), 12)
        self.assertIn(p["status"], ("one_sided_or_subcode", "not_supported"))
        self.assertEqual(len(p["validation"]), 4)

    def test_gradient_control_keeps_its_denominator_when_rendering_fails(self):
        # Internal diagnostic branch only. A slope of 0.75 cannot provide
        # enough synthetic right taps inside a 21-pixel modeling halo.
        xx, yy = np.meshgrid(np.arange(290, 355, 21), np.arange(200, 260, 11))
        x, y = xx.ravel(), yy.ravel()
        n = len(x)
        left, _, _ = _pair(40., 0., 0., 0., 0.)
        images = np.broadcast_to(left, (n, 2, 11, 21))
        q = np.broadcast_to((40*64+48*(x-320))[:, None, None], (n, 2, 4))
        cells = z._Cells(x, y, images, np.zeros((n, 2, 2)), q, np.ones_like(q, bool))
        rec = z._validate(cells, CAM, 0, 1)
        self.assertEqual(rec["status"], "training_censored")
        self.assertEqual(rec["common"], 0)
        self.assertEqual(rec["gradient_pair"]["common"], rec["test_rows"])

    def test_inputs_are_not_guessed(self):
        a = np.zeros(z.SIZE, DTYPE)
        ground = _ground(1., 0., .03)
        with self.assertRaisesRegex(ValueError, "eight_immutable"):
            z.study([a]*8, CAM, chart=ground)
        a.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "eight_immutable"):
            z.study([a]*7, CAM, chart=ground)
        with self.assertRaisesRegex(ValueError, "geometry_required"):
            z.study([a]*8, CAM)
        with self.assertRaisesRegex(ValueError, "invalid_camera"):
            z.study([a]*8, dict(CAM, fx=math.nan), chart=ground)
        with self.assertRaisesRegex(ValueError, "aliased_exposures"):
            z.study([a]*8, CAM, chart=ground)
        frames = _burst(a)
        p = _box()
        p[1] += .1
        with self.assertRaisesRegex(ValueError, "nonrectangular"):
            z.study(frames, CAM, corners=p)
        with self.assertRaisesRegex(ValueError, "invalid_ground"):
            z.study(frames, CAM, chart=SimpleNamespace(n=-ground.n, h=ground.h))


if __name__ == "__main__":
    unittest.main()
