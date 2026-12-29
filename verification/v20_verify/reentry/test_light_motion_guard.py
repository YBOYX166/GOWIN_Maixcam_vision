"""Synthetic row-light, projected motion and current-exposure release tests."""
from pathlib import Path
import site
import sys
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch

if sys.flags.no_user_site and site.getusersitepackages() not in sys.path:
    # OpenCV may be installed separately from the system NumPy/SciPy.
    sys.path.append(site.getusersitepackages())
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.v19 import session, tracked_motion as tm
from geometry_v11.v20.reentry import line_light as light


def box(dx=0.):
    left = np.array([[240., 180.], [240., 300.], [390., 180.], [390., 300.]]*2)
    left[:, 0] += dx
    return dict(left=left, right=left-[18., 0.], fresh=True, dims=[180., 145., 130.],
                rig_range_mm=1000., evidence=dict(registration_px=[0., 0.]))


def eyes(left=None, right=None):
    raw = {}
    for key, start in zip(tm.NAMES, (left, right)):
        plane = np.full(tm.SHAPE, 100, "u1")
        if start is not None:
            plane[234:246, start:start+10] = 160
        plane.flags.writeable = False
        raw[key] = plane
    return raw


class LightMotion(TestCase):
    @classmethod
    def setUpClass(cls):
        # Each rectified ray starts 64 pixels to the right in the raw plane.
        # A patch in the first few columns cannot affect either visible eye.
        y, x = np.ogrid[:480, :640]
        address = (y*640+x+64).astype("i4")
        valid = (x+65 < 640) & (y+1 < 480)
        rays = NS(index=np.broadcast_to(address[..., None], (*tm.SHAPE, 2)),
                  usable=np.broadcast_to(valid[..., None], (*tm.SHAPE, 2)))
        cls.guard = light.Guard(eyes(), rays, box(), NS(excluded=np.zeros(tm.SHAPE, bool)),
                                packed=False)

    def test_inside_row_obstruction_is_local_even_when_raw_threshold_misses_it(self):
        patch_rect = np.s_[96:110, 139:149]
        for sign in (-1, 1):
            for level in (-7, 0, 2, 25):
                for dtype in (bool, np.uint8):
                    with self.subTest(sign=sign, level=level, dtype=dtype):
                        delta = np.zeros((238, 318), "f")
                        delta[92:120] = sign*12
                        delta[patch_rect] = sign*level
                        hot = (abs(delta) > 9).astype(dtype)
                        frozen = delta.copy(), hot.copy()
                        kept = light.residual(delta, hot)
                        self.assertTrue(np.array_equal(delta, frozen[0]))
                        self.assertTrue(np.array_equal(hot, frozen[1]))
                        self.assertTrue(kept[patch_rect].any())
                        self.assertFalse(kept[:, :100].any() or kept[:, 190:].any())

    def test_five_or_six_obstructed_blocks_remain_visible(self):
        for sign in (-1, 1):
            for groups in (5, 6):
                with self.subTest(sign=sign, groups=groups):
                    delta = np.zeros((238, 318), "f")
                    delta[92:120] = sign*12
                    patch_rect = np.s_[96:110, 81:81+26*groups]
                    delta[patch_rect] = -sign*7
                    hot = abs(delta) > 9
                    self.assertFalse(hot[patch_rect].any())
                    kept = light.residual(delta, hot)
                    self.assertTrue(kept[patch_rect].any())
                    self.assertFalse(kept[92:96].any())

    def test_six_competing_votes_per_sign_cannot_erase_each_other(self):
        # The same-sign five outside each query block span the sensor.
        # Neither sign is a majority, even for non-alternating groups.
        for layout in ("+-+-+-+-+-+-", "++---+++---+"):
            with self.subTest(layout=layout):
                delta = np.zeros((238, 318), "f")
                for i, sign in enumerate(layout):
                    delta[92:120, 3+26*i:3+26*(i+1)] = 12. if sign == "+" else -12.
                hot = abs(delta) > 9
                kept = light.residual(delta, hot)
                self.assertTrue(np.array_equal(kept, hot))

    def test_one_obstructed_eye_survives_two_light_bands(self):
        # The packed threshold kernel supplies uint8 samples to filtered().
        # Only that threshold output is simulated. Projection and veto are real.
        for eye in (0, 1):
            with self.subTest(eye=eye):
                work = np.zeros((2, 238, 318), "f")
                work[:, 104:126] = 12.
                work[eye, 110:120, 178:190] = -7.
                saved = work.copy()
                marks = np.zeros((2, *tm.SHAPE), "u1")
                marks[:, 3:-2:2, 3:-2:2] = abs(work) > 9
                packed = NS(work=work, samples=lambda raw: (3, marks))
                with patch.object(self.guard, "packed", packed):
                    with self.assertRaisesRegex(ValueError, "^motion_at_object$"):
                        self.guard.before(None)
                self.assertFalse(marks[1-eye].any())
                self.assertTrue(np.array_equal(work, saved))

    def test_empty_projection_does_not_override_a_visible_eye_or_initial_mask(self):
        guard = self.guard
        outside = eyes(8, 12)
        self.assertTrue(tm.hot_samples(guard.original[0], outside["raw_left"]).any())
        self.assertIsNone(guard.before(outside))
        with patch.object(guard, "allow_empty_projection", tm.Guard.allow_empty_projection):
            with self.assertRaisesRegex(ValueError, "^broad_motion$"):
                guard.before(outside)
        for raw in (eyes(364, 12), eyes(8, 364)):
            with self.assertRaisesRegex(ValueError, "^motion_at_object$"):
                guard.before(raw)
        fixed = np.zeros(tm.SHAPE, "u1")
        fixed[240, 230] = 1  # Right projected body only.
        with patch.object(guard, "fixed", fixed):
            with self.assertRaisesRegex(ValueError, "^motion_at_object$"):
                guard.after(box(), guard.before(outside))

    def test_margin_boundary_and_reprojected_hull(self):
        protected = np.zeros(tm.SHAPE, "u1")
        with patch.object(self.guard, "changes", return_value=protected):
            protected[240, 419] = 1
            margin = self.guard.before(None)
            self.guard.after(box(), margin)
            with self.assertRaisesRegex(ValueError, "^motion_at_object$"):
                self.guard.after(box(1.), margin)
            protected[240, 418] = 1
            with self.assertRaisesRegex(ValueError, "^motion_near_object$"):
                self.guard.before(None)
            protected[240, 390] = 1
            with self.assertRaisesRegex(ValueError, "^motion_at_object$"):
                self.guard.before(None)

    def start_live(self):
        # Simulate the decoder and pose fit only. No worker or device is used.
        # The real session still checks IDs, timestamps, eye reuse and cadence.
        self.now = 0.
        self.enterContext(patch.object(session, "time", NS(perf_counter=lambda: self.now)))
        geom = NS(capture_class=42, wire=NS(epoch=99), identity=lambda frame: None)

        def scan(frame, data):
            k = frame["frame_id"]
            return NS(signal=(False, False, False, 100, 100), eyes=(k, k+100), attached=True)

        def challenge(data, frame):
            margin = self.guard.before(frame)
            fit = box(frame["dx"])
            self.guard.after(fit, margin)
            return fit

        with patch.object(session.native, "connect", return_value=True):
            auto = session.Automatic(geom, kernels=NS(scan=scan))
        # The portable input path takes over as soon as a lock is retired.
        self.enterContext(patch.object(session.acquire, "eye_keys", lambda f: scan(f, None).eyes))
        self.addCleanup(auto.close)
        auto.paired_floor = True
        auto.live = NS(eye_keys=((8, 108),), challenge=challenge)
        auto.stamp = session.Receipt((99, 1, 1, 1), 8, 8*642512, 8, (8, 108))
        auto.initial_ms = auto.first_time = auto.ready_time = 0.
        auto.first_report = True
        self.auto = auto
        self.emit(9, "checking")
        self.emit(10, "live")
        return auto

    def emit(self, k, state, *, raw=None, dx=0., reason=None):
        self.now = k/42.
        cert = dict(tick=k*642512, line_l=1306, line_r=1306, skew_lines=0.,
                    loc_ok=True, loc_error=False)
        frame = dict(raw or eyes(), frame_id=k, seconds=self.now, crc32=k,
                     certificate=cert, cfg_epoch=99, calib_id=1, generation=1,
                     left=None, dx=dx)
        meta = dict(frame=session.measure.identity(frame), dt=0., rx_generation=1,
                    loc_ok=True, loc_error=False, dark=False, dim=False)
        result = self.auto.update([frame], meta, None)
        self.assertEqual(result["state"], state, result)
        if reason is not None:
            self.assertEqual(result["reason"], reason)
        if state == "live":
            self.assertEqual((result["frame"], result["crc"]), (k, k))
        else:
            self.assertNotIn("box", result)
            self.assertIsNone(self.auto.published_at)
        return result

    def test_near_withdraws_now_and_requires_three_new_contiguous_checks(self):
        auto = self.start_live()
        lock = auto.live
        self.emit(11, "lost", raw=eyes(485), reason="motion_near_object")
        self.assertIs(auto.live, lock)
        self.assertEqual(auto.votes, 0)
        self.assertIsNone(auto.geometry)
        self.assertIsNone(auto.rest_origin)
        self.emit(12, "checking")
        self.emit(13, "checking")
        self.emit(15, "checking")  # A missing exposure restarts the votes.
        self.emit(16, "checking")
        self.assertEqual(self.emit(17, "live")["support"], 3)
        self.assertEqual((auto.stats["withdrawn"], auto.stats["reacquired"]), (1, 1))
        self.emit(18, "lost", raw=eyes(364), reason="motion_at_object")
        self.assertIsNone(auto.live)
        self.emit(19, "waiting")

    def test_small_cumulative_drift_prevents_third_vote_after_near_motion(self):
        self.start_live()
        self.emit(11, "lost", raw=eyes(485), reason="motion_near_object")
        for k, dx in ((12, 0.), (13, .08), (14, .16), (15, .16)):
            self.emit(k, "checking", dx=dx)
        self.assertEqual(self.emit(16, "live", dx=.16)["support"], 3)

    def test_three_consecutive_near_frames_retire_the_anchor(self):
        auto = self.start_live()
        for k in (11, 12, 13):
            self.emit(k, "lost", raw=eyes(485), reason="motion_near_object")
        self.assertIsNone(auto.live)
        self.emit(14, "waiting")

    def test_replayed_first_confirmation_cannot_reactivate_a_withdrawn_box(self):
        auto = self.start_live()
        self.emit(11, "lost", raw=eyes(485), reason="motion_near_object")
        self.emit(12, "checking")
        self.emit(12, "unavailable", reason="repeated_exposure")
        self.assertIsNone(auto.live)
        self.emit(13, "waiting")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
