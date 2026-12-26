"""After a quiet open-face seed, test both raw cameras on every exposure.

Only the same forced upstream rejection as test_flank.offer is used. Each
test constructs a new scene, an actual nomination and independent frames.
No mock at the point where a motion refusal or release is expected.
"""
import unittest
from unittest.mock import patch

from test_flank import make_controller, native, offer, np, cv2, keep, DTYPE
from geometry_v11.v19 import tracked_kernel


def brighten(raw, eye, *, all_pixels=False):
    image = np.frombuffer(raw, DTYPE).reshape(480, 640).copy()
    before = np.frombuffer(raw, DTYPE).reshape(480, 640)
    for name in (eye, "raw_"+eye):
        area = image[name] if all_pixels else image[name][235:245, 315:325]
        area[:] = np.minimum(255, area.astype("i4")+16)
    for name in ("disp_q", "conf"):
        np.testing.assert_array_equal(image[name], before[name])
    return image.tobytes()


class StaticStart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        if not native.connect():
            raise AssertionError("native optics unavailable")

    def setUp(self):
        self.rx, self.ctrl, self.samples, self.scene = make_controller()
        self.addCleanup(self.ctrl.close)
        self.index = 8

    def start(self):
        offer(self.rx, self.ctrl, self.samples, self.scene)
        probe = self.ctrl.pending.facets[0]
        self.assertIsNotNone(probe.guard)
        self.assertEqual(np.count_nonzero(probe.guard.fixed), 0)
        return probe

    def emit(self, eye=None, **kwargs):
        i = self.index
        self.index += 1
        raw = self.samples[i]
        if eye:
            raw = brighten(raw, eye, **kwargs)
        return self.ctrl.update(*self.rx.emit(raw, i))

    def pair(self):
        self.assertEqual(self.emit()["state"], "checking")
        keep(self.emit(), self.rx.ring[-1])

    def reject(self, eye):
        out = self.emit(eye)
        self.assertEqual(out, {"state": "waiting", "reason": "motion_at_object"})
        self.assertIsNone(self.ctrl.preview_uv)
        self.assertEqual(self.ctrl.stats["published"], 0)
        self.assertFalse(self.ctrl.shapes)

    def test_both_eyes_then_new_votes(self):
        self.start()
        self.pair()
        for side in ("left", "right"):
            self.reject(side)
            self.pair()
        self.assertEqual(self.ctrl.stats["facet_frames"], 3)

    def test_first_vote_blocked(self):
        self.start()
        self.reject("right")
        self.pair()

    def test_global_flash_retires(self):
        self.start()
        self.pair()
        out = self.emit("left", all_pixels=True)
        self.assertEqual(out, {"state": "waiting", "reason": "global_lighting_change"})
        self.assertIsNone(self.ctrl.preview)

    def test_portable_path(self):
        with patch.object(tracked_kernel, "library", return_value=None):
            probe = self.start()
            self.assertIsNone(probe.guard.packed)
            self.pair()
            self.reject("left")
            self.pair()
            self.reject("right")


if __name__ == "__main__":
    unittest.main()
