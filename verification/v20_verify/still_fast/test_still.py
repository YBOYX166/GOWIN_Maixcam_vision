"""Bounded synthetic inputs. Never connect to a camera or receiver."""
import sys
from pathlib import Path
import unittest
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
import cv2
import numpy as np
from geometry_v11.v20 import hd_evidence as original, still_fast as fast


def frames():
    data = np.zeros((8, *fast.HD), dtype=fast.DTYPE)
    for i, f in enumerate(data):
        f["raw_left"].fill(80)
        f["raw_right"].fill(81)
        f["raw_left"][101, 102] = 80+i
        f["raw_right"][200, 300] = 81+i
    data.flags.writeable = False
    return data


class Readout(unittest.TestCase):
    def test_same_order_and_native_checks(self):
        data = frames()
        original.validate(data)
        self.assertEqual(fast.inspect(data),
            tuple(crc32(f[k].tobytes()) for f in data for k in ("raw_left", "raw_right")))
        for a in (data[:7], data[:, :-1], data[:, :, ::-1]):
            with self.assertRaisesRegex(ValueError, "read_only_hd_burst"):
                fast.inspect(a)
        data.flags.writeable = True
        with self.assertRaisesRegex(ValueError, "read_only_hd_burst"):
            fast.inspect(data)

    def test_conflicts(self):
        data = frames()
        for which, msg in enumerate(("repeated_eye", "aliased_exposures", "moved_surface")):
            data.flags.writeable = True
            data[2]["raw_left"].fill(80)
            data[2]["raw_left"][101, 102] = 82
            if which == 0:
                data[2]["raw_left"] = data[0]["raw_left"]
            elif which == 1:
                data[2]["raw_left"] = data[1]["raw_right"]
            else:
                data[2]["raw_left"][100:115, 200:220] = 252
            data.flags.writeable = False
            with self.assertRaisesRegex(ValueError, msg):
                fast.inspect(data)
            if which != 1:
                with self.assertRaisesRegex(ValueError, msg):
                    original.validate(data)

    def test_exact_coordinates_and_relative_scale(self):
        class Observation:
            def discrepancy(self, corners, fb):
                return np.array([corners[0, 0], fb])

        proxy = fast._Residuals(Observation())
        points = np.ones((8, 3))
        a = proxy.discrepancy(points, 100.)
        self.assertFalse(a.flags.writeable)
        self.assertIs(a, proxy.discrepancy(points.copy(), 100.))
        points[0, 0] = np.nextafter(1., 2.)
        b = proxy.discrepancy(points, 100.)
        self.assertNotEqual(a[0], b[0])
        for value in range(11):
            self.assertEqual(proxy.discrepancy(points, float(value))[1], value)
        self.assertEqual(proxy.hits, 1)
        self.assertEqual(proxy.misses, 13)
        self.assertEqual(len(proxy.recent), 4)

    def test_strict_cache_bound(self):
        class Huge:
            def discrepancy(self, corners, fb):
                return np.zeros(fast._Residuals.ENTRY_BYTES+1, np.uint8)

        proxy = fast._Residuals(Huge())
        proxy.discrepancy(np.zeros((8, 3)), 100.)
        self.assertFalse(proxy.recent)
        with self.assertRaisesRegex(ValueError, "witness_required"):
            fast.freeze([None]*3, confirmed=False, same_support=True)
        with self.assertRaisesRegex(ValueError, "three_static_visits_required"):
            fast.freeze([None]*2, confirmed=True, same_support=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
