"""Small, deterministic optical controls. No camera, archive or network.

python -s -B -X utf8 verification/v19_verify/test_vanishing_study.py -v
These are ideal analytic projections with simulated Q6 words. They do
not measure FPGA matching, real-world accuracy or throughput.
"""
from types import SimpleNamespace
import unittest

from dev_roll import cv2, np
from geometry_v11.joint import lines
from test_metric_alternative import CAM, geometry, render
from udp_contest_v9 import DTYPE
import vanishing_study as v


# The same coarse regions are used across both handednesses and the
# two-face view. No true angular coordinates go to solve().
ROI = [(96, 64, 416, 352), (64, 64, 416, 352)]


def polygon(xy):
    ids = cv2.convexHull(xy.astype("f"), returnPoints=False).ravel()
    return xy[ids]


def plane(uv):
    tangent = np.roll(uv, -1, axis=1)-uv
    n = tangent[:, :, ::-1]*[1., -1.]
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.concatenate([n, -np.sum(uv*n, axis=2)[:, :, None]], axis=2)


def seam_free(truth, eye):
    # One uniform coating, no radiometric fold. Only the moving exterior
    # is generated optically. No mask is ever exposed to the solver.
    xy = polygon(lines.projection(truth.points(), CAM)[eye])
    p = plane(xy[None])[0]
    y, x = np.ogrid[:480, :640]
    d = np.full((480, 640), -np.inf, "f")
    for a, b, c in p:
        np.maximum(d, a*x+b*y+c, out=d)
    return cv2.GaussianBlur(81.+108.*np.clip(.5+d, 0., 1.), (7, 7), .83)


def synthetic(truth, *, hide=False):
    rng = np.random.default_rng(74029)
    if hide:
        grey = [seam_free(truth, i) for i in range(2)]
    frames = []
    for _ in range(8):
        obs = render(truth, rng)
        frame = np.zeros((480, 640), DTYPE)
        for i, name in enumerate(("left", "right")):
            frame[name] = np.rint(grey[i]+rng.normal(0., .72, frame.shape)) if hide else obs[name]
            frame["raw_"+name] = frame[name]
        frame["disp_q"] = obs["disp_q"]
        frame["conf"] = np.where(obs["disp_q"] > 0, 194, 0)
        frame.flags.writeable = False
        frames.append(frame)
    return tuple(frames)


def evidence(frames):
    # All simulated valid pixels have the same masks in each half-window.
    # Only existing native-format upper medians are used. No native library.
    raw = np.stack([f["disp_q"] for f in frames])
    med = np.stack([np.sort(q, axis=0)[len(q)//2] for q in (raw, raw[:4], raw[4:])])
    return SimpleNamespace(items=(frames[7], frames[3], frames[7]), med=med, pairs=med > 0,
                           observed=(med[0], med[0] > 0))


def replace(frames, fn):
    copies = []
    for i, f in enumerate(frames):
        g = f.copy()
        fn(g, i)
        g.flags.writeable = False
        copies.append(g)
    return tuple(copies)


class Geometry(unittest.TestCase):
    def test_missing_lines_need_real_gradient(self):
        truth = geometry(yaw=.57, pitch=.46, z=703.)
        uv = polygon(lines.projection(truth.points(), CAM)[0])
        image = np.rint(seam_free(truth, 0)).astype("u1")
        g = np.stack([cv2.Sobel(image, cv2.CV_32F, i, 1-i, scale=.125) for i in (1, 0)], -1)
        segments = uv[v.PAIR]
        four = [v.refine(segments[k], g) for k in (0, 2, 3, 5)]
        self.assertNotIn(None, four)
        all_edges = v._bridge(four, image, uv.mean(0))
        for p in segments:
            self.assertLess(min(abs(edge.residual(p)).max() for edge in all_edges), .4)
        # Identical proposed endpoints on an unobserved coating cannot
        # complete either missing support.
        self.assertEqual(len(v._bridge(four, np.zeros_like(image), uv.mean(0))), 4)

    def test_infinite_direction_and_all_cyclic_origins(self):
        for yaw in (0., .57, -.52):
            truth = geometry(yaw=yaw, pitch=.46, z=703.)
            pixels = lines.projection(truth.points(), CAM)
            idx = cv2.convexHull(pixels[0].astype("f"), returnPoints=False).ravel()
            self.assertEqual(len(idx), 6)
            for i in range(6):
                uv = pixels[:, np.roll(idx, i)]
                eq = v._pencils(plane(uv), CAM)
                accepted = []
                for family in v.FAMILIES:
                    try:
                        pose, _, _ = v._optical(uv, eq, family, CAM)
                    except v.panels.Rejected:
                        continue
                    measured = pose.metric(CAM)
                    np.testing.assert_allclose(measured.mean(0), truth.points().mean(0), atol=1.e-6)
                    np.testing.assert_allclose(np.sort(lines.basis(measured)[1]), np.sort(truth.side),
                                               atol=1.e-6)
                    accepted.append(family)
                self.assertEqual(len(accepted), 1)

    def test_full_jacobian(self):
        truth = geometry(yaw=.54, pitch=.45, z=709.)
        uv = lines.projection(truth.points(), CAM)
        key = cv2.convexHull(uv[0].astype("f"), returnPoints=False).ravel()
        p = uv[:, key]
        eq = v._pencils(plane(p), CAM)
        pose, bits, _ = v._optical(p, eq, v.FAMILIES[0], CAM)
        pose = pose.shift(np.array([.02, .01, .01, -.02, .03, .01, -.01, .01, .003]))
        _, J = v._system(pose, bits, eq)
        for i, dx in enumerate(np.eye(9)*1.e-6):
            a = v._system(pose.shift(dx), bits, eq)[0]
            b = v._system(pose.shift(-dx), bits, eq)[0]
            np.testing.assert_allclose((a-b)*5.e5, J[:, i], atol=2.e-6)

    def test_coarse_discards_correspondences(self):
        uv = lines.projection(geometry().points(), CAM)
        rects = v.coarse(dict(left=uv[0], right=uv[1]))
        other = v.coarse(dict(left=uv[0, ::-1], right=np.roll(uv[1], 2, axis=0)))
        self.assertEqual(rects, other)
        self.assertTrue((np.asarray(rects) % 32 == 0).all())


class Optical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = geometry(yaw=.57, pitch=.46, z=703.)
        cls.raw = synthetic(cls.truth, hide=True)

    def check(self, truth, frames):
        t = {}
        result = v.solve(evidence(frames), CAM, frames, rects=ROI, trace=t)
        self.assertFalse(result["accuracy_verified"])
        self.assertTrue(result["diagnostic_only"] and result["hidden_inferred"])
        self.assertFalse(result["floor_observed"])
        self.assertTrue(all(not f.flags.writeable for f in frames))
        self.assertLess(abs(np.asarray(result["dims"])/truth.side[[1, 2, 0]]-1.).max(), .01)
        self.assertLess(abs(result["volume_cm3"]*1000./np.prod(truth.side)-1.), .01)
        self.assertLess(np.linalg.norm(result["xyz"]-truth.points().mean(0)), 2.)
        self.assertLess(t["fit"]["stress_fraction"], .03)
        self.assertTrue(all(h["flat_gain_px"] > .08 for h in t["fit"]["half"]))

    def test_lid_and_two_walls_no_fold(self):
        self.check(self.truth, self.raw)

    def test_front_only_with_visible_lid(self):
        truth = geometry(yaw=0., pitch=.46, z=703.)
        self.check(truth, synthetic(truth))

    def test_mirrored_and_rolled(self):
        truth = geometry(yaw=-.52, pitch=.46, z=703., roll=-.04)
        self.check(truth, synthetic(truth))

    def reject(self, frames, cause):
        t = {}
        with self.assertRaises(ValueError):
            v.solve(evidence(frames), CAM, frames, rects=ROI, trace=t)
        self.assertNotIn("fit", t)
        self.assertIn(cause, t["rejected"])

    def test_temporal_veto(self):
        def changed(f, k):
            if k >= 4:
                f["disp_q"][f["disp_q"] > 0] += 128
        self.reject(replace(self.raw, changed), "native_lid_conflict")

    def test_plane_with_painted_outline(self):
        def printed(f, k):
            f["disp_q"][f["disp_q"] > 0] = 1640
        self.reject(replace(self.raw, printed), "stereo_scale_conflict")

    def test_common_baseline_bias_is_unobservable(self):
        # Replay identical synthetic rays with a wrong baseline. Both the
        # optical triangulation and the Q6 anchor share this scale error.
        calibration = dict(CAM, baseline_mm=CAM["baseline_mm"]*1.2)
        a = v.solve(evidence(self.raw), CAM, self.raw, rects=ROI)
        b = v.solve(evidence(self.raw), calibration, self.raw, rects=ROI)
        np.testing.assert_allclose(b["dims"], np.array(a["dims"])*1.2)
        self.assertAlmostEqual(b["volume_cm3"]/a["volume_cm3"], 1.2**3)

    def test_no_scale_and_one_eye_only(self):
        def unknown(f, k):
            f["conf"] = 0
        self.reject(replace(self.raw, unknown), "no_scale_tiles")
        def one_eye(f, k):
            f["right"] = 0
        raw = replace(self.raw, one_eye)
        with self.assertRaisesRegex(ValueError, "missing_hexagon"):
            v.solve(evidence(raw), CAM, raw, rects=ROI)

    def test_last_exposure_must_still_support_measurement(self):
        def stale(f, k):
            if k == 7:
                f["conf"] = 0
        self.reject(replace(self.raw, stale), "unresolved_lid")

    def test_exterior_veto(self):
        def continues(f, k):
            outside = f["disp_q"] == 0
            f["disp_q"][outside] = 3200
            f["conf"][outside] = 194
        self.reject(replace(self.raw, continues), "object_continues")

    def test_identity_roi_and_motion(self):
        ev = evidence(self.raw)
        with self.assertRaisesRegex(ValueError, "invalid_region"):
            v.solve(ev, CAM, self.raw, rects=[(91, 64, 416, 352), ROI[1]])
        replay = self.raw[:4]*2
        with self.assertRaisesRegex(ValueError, "replayed_eye"):
            v.solve(evidence(replay), CAM, replay, rects=ROI)
        def move(f, k):
            if k == 3:
                f["raw_left"][200:232, 320:364] = 13
        raw = replace(self.raw, move)
        with self.assertRaisesRegex(ValueError, "unrelated_evidence"):
            v.solve(ev, CAM, raw, rects=ROI)
        with self.assertRaisesRegex(ValueError, "moved_surface"):
            v.solve(evidence(raw), CAM, raw, rects=ROI)


if __name__ == "__main__":
    unittest.main()
