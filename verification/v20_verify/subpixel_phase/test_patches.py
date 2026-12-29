"""Analytic tests only. No packet, image or measurement file access."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software"/"host_pc"))
if __package__:
    from . import patches as p
else:
    import patches as p


CAM = dict(fx=620., fy=620., cx=320., cy=240., baseline_mm=30., d_cx=1.25)


def box():
    bits = ((np.arange(8)[:, None] & [1, 2, 4]) > 0).astype(float)-.5
    axes = np.array([[0., -1., 0.], [-.8, 0., .6], [.6, 0., .8]])
    return dict(corners=([12., -10., 1050.]+(bits*[170., 240., 180.]) @ axes).tolist())


def walls(late=2085):
    data = np.zeros((8, 480, 640), p.DTYPE)
    # Each site has one eligible observation per half, in different frames.
    # All codes are deliberately far from the guide's expected disparity.
    for i in range(8):
        sub = data[i, 175:300, 224+i%4:420:4]
        sub["conf"] = 0xc2 | (i % 2)
        sub["disp_q"] = (1729 if i < 4 else late)+i%4
    data.flags.writeable = False
    return data


def check_samples(test, samples):
    x, y, q = samples
    test.assertEqual(x.shape, y.shape)
    test.assertEqual(x.shape, q.shape)
    for v in samples:
        test.assertEqual((v.ndim, v.dtype), (1, np.float64))
        test.assertFalse(v.flags.writeable)
    test.assertLessEqual(len(q), 6000)
    test.assertEqual(len(np.unique(640*y+x)), len(q))
    for v in (x, y, q*64):
        np.testing.assert_array_equal(v, v.round())


class Samples(unittest.TestCase):
    def test_native_codes_no_model_residual_or_temporal_agreement_gate(self):
        data = walls()
        result = p.sample(data, box(), CAM)
        self.assertEqual(set(result), {"wall_1", "wall_2"})
        for pair in result.values():
            for half, values in enumerate(pair):
                check_samples(self, values)
                self.assertGreater(len(values[0]), 100)
                x, y, q = (a.astype(int) for a in (*values[:2], values[2]*64))
                np.testing.assert_array_equal(q, (1729 if not half else 2085)+x%4)
                observed = data[4*half+x%4, y, x]["disp_q"]
                np.testing.assert_array_equal(q, observed)
        self.assertFalse(data.flags.writeable)

    def test_disjoint_halves_including_a_missing_half(self):
        first = p.sample(walls(), box(), CAM)
        other = walls(2345)
        second = p.sample(other, box(), CAM)
        invalid = other.copy()
        invalid["conf"][4:] = 0xd2
        invalid.flags.writeable = False
        third = p.sample(invalid, box(), CAM)
        for name, (early, late) in first.items():
            for i in range(3):
                np.testing.assert_array_equal(early[i], second[name][0][i])
                np.testing.assert_array_equal(early[i], third[name][0][i])
            self.assertNotEqual(late[2][0], second[name][1][2][0])
            self.assertEqual(third[name][1][0].size, 0)

    def test_measured_fractional_right_address_and_confidence(self):
        frame = np.zeros((480, 640), p.DTYPE)
        x = np.arange(60, 68)
        y = np.full(8, 100)
        frame["disp_q"][y, x] = [1952, 0, 6144, 65535, 128, 128, 64, 128]
        frame["conf"][y, x] = [194, 194, 194, 194, 2, 210, 194, 195]
        right = np.ones(frame.shape, bool)
        right[100, 30] = False  # x=60 maps to 29.5, so both 29 and 30 matter.
        _, eligible = p._usable(frame, x, y, right, CAM["d_cx"])
        np.testing.assert_array_equal(np.flatnonzero(eligible), [7])
        right[100, 30] = True
        _, eligible = p._usable(frame, x, y, right, CAM["d_cx"])
        np.testing.assert_array_equal(np.flatnonzero(eligible), [0, 7])

    def test_ground_pilots_never_censor_test_site_residuals(self):
        # Analytic support. Stub only the RANSAC fit, keeping pilot masks,
        # cell selection, held addresses and current-frame gates unchanged.
        data = np.zeros((8, 480, 640), p.DTYPE)
        codes = 848+4*(np.arange(160, 480)-240)
        data["disp_q"][:4, 160:] = codes[None, :, None]
        data["conf"][:4, 160:] = 194
        data.flags.writeable = False
        plane = np.array([0., 620./16., 12.])
        pilot_masks = []

        def fit(q, c, cam):
            pilot_masks.append(c.any(0))
            return plane, {}

        with patch.object(p.field_support, "one", side_effect=fit):
            result = p.sample(data, {"reason":"no_model"}, CAM)
            self.assertEqual(set(result), {"ground"})
            sample, empty = result["ground"]
            check_samples(self, sample)
            self.assertEqual(len(empty[2]), 0)
            x, y = (a.astype(int) for a in sample[:2])
            self.assertFalse(pilot_masks[0][y, x].any())
            self.assertFalse(((x >= 160) & (x < 480) & (y < 420)).any())
            selected = (y > 425) & (x > 90)
            self.assertGreater(selected.sum(), 30)
            changed = data.copy()
            changed["disp_q"][:4, y[selected], x[selected]] += 128
            changed.flags.writeable = False
            after = p.sample(changed, None, CAM)["ground"][0]
            np.testing.assert_array_equal(after[0], sample[0])
            np.testing.assert_array_equal(after[1], sample[1])
            np.testing.assert_array_equal(after[2], sample[2]+2.*selected)
            np.testing.assert_array_equal(pilot_masks[0], pilot_masks[1])

    def test_no_filled_surfaces_or_mutable_buffers(self):
        frames = np.zeros((8, 480, 640), p.DTYPE)
        with self.assertRaises(ValueError):
            p.sample(frames, box(), CAM)
        frames.flags.writeable = False
        self.assertEqual(p.sample(frames, box(), CAM), {})
        with self.assertRaises(ValueError):
            p.sample(frames[:7], box(), CAM)


if __name__ == "__main__":
    unittest.main()
