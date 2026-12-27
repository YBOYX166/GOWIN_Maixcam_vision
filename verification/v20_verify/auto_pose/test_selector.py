"""Causal request logic using fixture LIVE thumbnails, never a depth benchmark."""

import sys, unittest, zlib
from pathlib import Path
from dataclasses import replace
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20.auto_pose import Selector, WAIT, wire

cv2.setNumThreads(1)
CAM = dict(
    width=1280, height=720, cx=640.0, cy=360.0, fx=1110.0, fy=1110.0, baseline_mm=31.0, d_cx=0.1
)
PROFILE = wire.Profile(3, 4, 5, False, ("127.0.0.1", 6110))


def picture(i, offset=0, *, box=True, blank=False, depth=0, flat=False):
    # Explicit fixture. Shift rows or luma without supplying any camera files.
    h, w = 720, 1280
    g = np.random.default_rng(2000 + i)
    floor = np.rint(64 * ((np.arange(h) - 360.0) * 54.0 / 1110.0 + 19.0)).astype("u2")
    q = np.tile(floor[:, None], (1, w))
    co = np.full_like(q, 130, dtype="u1")
    image = np.full_like(co, 102)
    if box:
        x = 480 + offset
        roi = np.s_[250:450, x : x + 232]
        q[roi] = round(64 * (28 + depth))
        texture = np.random.default_rng(909).integers(2, 13, size=(25, 29), dtype="u1")
        if flat:
            texture.fill(6)
        image[roi] = cv2.resize(texture * 17, (232, 200), interpolation=cv2.INTER_NEAREST)
    if blank:
        q.fill(0)
        co.fill(0)
        image.fill(0)
    q[:2, 0] = [g.integers(101, 3500), i % 3000]
    for a in (q, co, image):
        a.flags.writeable = False
    return image, q, co, zlib.crc32(q)


def frame(i, **kwargs):
    y, q, co, crc = picture(i, **kwargs)
    return wire.Frame(
        PROFILE,
        i,
        648686 * i,
        0,
        865,
        865,
        crc,
        0,
        0,
        0,
        0.0,
        0.0,
        1,
        q,
        co,
        wire.reliable(q, co),
        y,
        None,
    )


class Test(unittest.TestCase):
    def setUp(self):
        self.s = Selector(CAM)

    def add(self, i, *a, available=True, **k):
        return self.s.feed(i, *picture(i, *a, **k), available=available)

    def test_still_one_per_stop(self):
        hits = [i for i in range(1, WAIT * 3 + 1) if self.add(i).pulse]
        self.assertEqual(hits, [WAIT])
        self.assertTrue(self.add(WAIT * 3 + 1).active)
        self.assertFalse(self.add(WAIT * 3 + 2, box=False).active)

    def test_camera_and_floor(self):
        self.assertEqual(self.add(1, blank=True).status, "search_support")
        self.assertEqual(self.add(2, box=False).status, "no_target")
        with self.assertRaisesRegex(ValueError, "support_lost"):
            self.add(3, blank=True)
        self.assertIsNone(self.s.locked)

    def test_no_texture(self):
        for i in range(1, 2 * WAIT):
            self.assertFalse(self.add(i, flat=True).pulse)

    def test_clipped(self):
        for i in range(1, 2 * WAIT):
            self.assertFalse(self.add(i, -480).pulse)

    def test_veto_subtle_move(self):
        for i in range(1, 30):
            self.assertFalse(self.add(i, i).pulse)

    def test_split_stops(self):
        for i in range(1, WAIT + 1):
            self.add(i)
        for j in range(1, 10):
            status = self.add(WAIT + j, j * 16)
            self.assertFalse(status.active or status.pulse)
        for k in range(WAIT + 10, 3 * WAIT + 12):
            self.add(k, 160)
        self.assertEqual(len(self.s.requests), 2)

    def test_blocked_history(self):
        for i in range(1, 2 * WAIT):
            self.assertFalse(self.add(i, available=False).pulse)
        self.assertTrue(self.add(2 * WAIT).pulse)

    def test_short_occlusion(self):
        for i in range(1, WAIT - 2):
            self.add(i)
        self.assertFalse(self.add(WAIT - 2, box=False).active)
        for i in range(WAIT - 1, WAIT * 2 - 2):
            self.assertFalse(self.add(i).pulse)
        self.assertTrue(self.add(WAIT * 2 - 2).pulse)

    def test_transport_and_replay(self):
        self.s.observe(frame(1))
        with self.assertRaisesRegex(ValueError, "live_cut"):
            self.s.observe(frame(3))
        self.assertIsNotNone(self.s.failure)
        s = Selector(CAM)
        s.observe(frame(1))
        with self.assertRaisesRegex(ValueError, "repeated_live"):
            s.observe(replace(frame(1), seq=2, tick=2 * 648686))
        s = Selector(CAM)
        s.observe(frame(1))
        with self.assertRaisesRegex(ValueError, "live_cut"):
            s.observe(replace(frame(2), segment=9))

    def test_raw_and_luma_refused(self):
        with self.assertRaisesRegex(ValueError, "only_live"):
            self.s.observe(replace(frame(1), pixels=True))
        y, q, c, crc = picture(1)
        with self.assertRaisesRegex(ValueError, "not_masked"):
            Selector(CAM).feed(1, y, q, c | 32, crc)
        with self.assertRaisesRegex(ValueError, "not_live_preview"):
            Selector(CAM).feed(1, y + 1, q, c, crc)

    def test_decoders_agree(self):
        other = Selector(CAM)
        for i in range(1, WAIT + 3):
            self.assertEqual(self.add(i), other.observe(frame(i)))

    def test_gap_expires(self):
        for i in range(1, WAIT + 1):
            self.add(i)
        self.assertIsNotNone(self.s.locked)
        with self.assertRaisesRegex(ValueError, "frame_gap"):
            self.add(WAIT + 2)
        self.assertIsNone(self.s.locked)
        with self.assertRaises(ValueError):
            self.add(WAIT + 3)


if __name__ == "__main__":
    unittest.main()
