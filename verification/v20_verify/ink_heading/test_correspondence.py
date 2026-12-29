"""In-memory stencilled walls and independent vetoes. No saved images."""
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
if __package__:
    from . import correspondence as cp
else:
    import correspondence as cp
cv2, np = cp.cv2, cp.np

CAM = dict(fx=620., fy=620., cx=320., cy=240., d_cx=.1, baseline_mm=30.)
DTYPE = np.dtype([(name, "u1") for name in ("raw_left", "raw_right", "left", "right")]
                 + [("disp_q", "<u2"), ("conf", "u1")])


def vertices(yaw):
    a = np.radians(yaw)
    axes = np.array([[0., -1., 0.], [np.cos(a), 0., np.sin(a)], [-np.sin(a), 0., np.cos(a)]])
    flags = (np.arange(8)[:, None] & [1, 2, 4]) > 0
    return [0., 0., 840.] + ((flags-[.5, .5, 0.])*[210., 350., 16.]) @ axes


def visit(yaw, seed_error, noise_seed):
    rng = np.random.default_rng(127)
    ink = cv2.GaussianBlur(rng.normal(0., 1., (210, 350)).astype("f"), (7, 7), 1.25)
    ink = np.clip(128.+ink*150., 10., 245.).astype("u1")
    source = np.float32([[0, 0], [349, 0], [349, 209], [0, 209]])
    corners = vertices(yaw)[[1, 3, 2, 0]]
    uv = corners[:, :2]/corners[:, 2, None]*620. + [320., 240.]
    images = []
    for eye in range(2):
        points = uv.copy()
        points[:, 0] -= eye*(620.*30./corners[:, 2]+.1)
        h = cv2.getPerspectiveTransform(source, points.astype("f"))
        images.append(cv2.warpPerspective(ink, h, (640, 480), borderValue=128))
    # The first eight-bit means are never identical to held exposures. All
    # disparity is absent. The detector can only use the observed prints.
    rng = np.random.default_rng(noise_seed)
    burst = np.zeros((8, 480, 640), DTYPE)
    burst["disp_q"] = 65535
    for frame in burst:
        for key, image in zip(("left", "right"), images, strict=True):
            frame[key] = image + rng.integers(-2, 3, image.shape, dtype="i2")
            frame["raw_"+key] = frame[key]
    burst.flags.writeable = False
    model = dict(corners=vertices(yaw+seed_error))
    forbidden = AssertionError("no cuboid-guided appearance resampling")
    with patch.object(cv2, "warpPerspective", side_effect=forbidden), \
            patch.object(cv2, "getPerspectiveTransform", side_effect=forbidden):
        return cp.prepare(tuple(burst), model, CAM)


class Correspondence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.a = visit(19., 3., 201)
        cls.b = visit(-22., -3., 202)

    def test_recover_heading_in_native_pixels_from_inaccurate_seed(self):
        with patch.object(cv2, "warpPerspective", side_effect=AssertionError("resampling")):
            report = cp.compare(self.a, self.b)
        self.assertEqual(report["faces"], [1, 1])
        self.assertEqual(len(report["results"]), 1, report["rejected"])
        item, = report["results"]
        self.assertEqual(item["axes"], [2, 2])
        self.assertEqual(item["sides"], [0, 0])
        info, fit = item["checks"], item["heading"]
        self.assertEqual(fit["matches"], info["train_points"])
        self.assertGreaterEqual(info["verified_points"], 16)
        self.assertGreaterEqual(2*info["verified_points"], fit["matches"])
        self.assertEqual(np.shape(item["xy"]), (2, info["verified_points"], 2))
        self.assertTrue(np.all(np.asarray(item["xy"])[:, :, 0] > 100.))  # Full image, not crop.
        self.assertLessEqual(info["verified_cycle_p90_px"], 1.5)
        np.testing.assert_allclose(fit["delta_deg"], [-3., 3.], atol=2.)
        for obj in (report, fit):
            self.assertTrue(obj["advisory_only"])
            for key in ("identity_verified", "accuracy_verified", "metric_authorized"):
                self.assertIs(obj[key], False)

    def test_holdout_can_only_veto(self):
        b, = self.b.walls
        unreadable = replace(b, later=np.full_like(b.later, 128))
        missing = replace(b, right=replace(b.right, xy=np.empty((0, 2))))
        wrong = replace(b, right=replace(b.right, origin=b.right.origin+[640, 0]))
        for altered, reason in ((unreadable, "held_stereo_cycle"), (missing, "held_right_registration"),
                                (wrong, "held_stereo_cycle")):
            with self.subTest(reason=reason), patch.object(cp.ink, "estimate", wraps=cp.ink.estimate) as fit:
                report = cp.compare(self.a, replace(self.b, walls=(altered,)))
                fit.assert_called_once()
                self.assertFalse(report["results"])
                self.assertEqual(report["rejected"][0]["reason"], reason)
                self.assertNotIn("xy", report["rejected"][0])

    def test_ambiguous_wall_is_never_selected(self):
        first, = self.a.walls
        duplicate = replace(self.a, walls=(first, replace(first, axis=1)))
        with patch.object(cp, "_solve", return_value={"xy": []}):
            report = cp.compare(duplicate, self.b)
        self.assertEqual(report["faces"], [2, 1])
        self.assertFalse(report["results"])
        self.assertEqual([r["reason"] for r in report["rejected"]], ["ambiguous_wall_pair"]*2)

    def test_refuse_replay_and_wrong_burst(self):
        with self.assertRaisesRegex(ValueError, "overlapping_visits"):
            cp.compare(self.a, self.a)
        f = np.zeros((480, 640), DTYPE)
        with self.assertRaisesRegex(ValueError, "readonly"):
            cp.prepare((f,)*8, {}, CAM)
        f.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "replayed_eye"):
            cp.prepare((f,)*8, {}, CAM)
        with self.assertRaisesRegex(TypeError, "local_ink_only"):
            self.a.__reduce__()


if __name__ == "__main__":
    unittest.main()
