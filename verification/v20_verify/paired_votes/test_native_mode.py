"""Synthetic D96 controls. No image reader, calibration or geometry solver."""
import unittest

import numpy as np

if __package__:
    from .native_mode import restore
else:
    from native_mode import restore


def flat(value=1024):
    return np.full((31, 31), value, np.uint16), np.ones((31, 31), bool)


def center(q, valid):
    return int(restore(q, valid, np.array([15]), np.array([15]))[0])


class NativeMode(unittest.TestCase):
    def test_closed_far_block_corrected_even_at_its_corners(self):
        q, valid = flat()
        q[12:19, 12:19] = 384
        y, x = np.mgrid[10:21, 10:21].reshape(2, -1)
        before = q.copy()
        q.flags.writeable = valid.flags.writeable = False
        result = restore(q, valid, x, y)
        self.assertEqual(result.dtype, np.uint16)
        np.testing.assert_array_equal(result, np.full(len(x), 1024))
        np.testing.assert_array_equal(q, before)
        self.assertFalse(np.shares_memory(q, result))

    def test_real_word_even_when_median_would_interpolate(self):
        q, valid = flat()
        y, x = np.mgrid[:15, :15]
        q[8:23, 8:23] = 900+16*((x//3+y//3) % 2)
        q[15, 15] = 200
        # Eight blocks of each value. The arithmetic median 908 is absent.
        for turns in range(4):
            image, ok = np.rot90(q, turns), np.rot90(valid, turns)
            result = center(image, ok)
            self.assertEqual(result, 916)
            self.assertTrue(np.any((image == result) & ok))

    def test_nearer_singleton_and_supported_foreground_have_different_outcomes(self):
        q, valid = flat()
        q[15, 15] = 4510
        self.assertEqual(center(q, valid), 1024)
        valid[16, 16] = False
        self.assertEqual(center(q, valid), 4510)
        valid[16, 16] = True
        q[16, 16] = 4509
        self.assertEqual(center(q, valid), 4510)
        q[12:19, 12:19] = 4510
        self.assertEqual(center(q, valid), 4510)

    def test_thin_objects_diagonal_slits_and_depth_edges(self):
        q, valid = flat()
        q[:, 15] = 3100
        self.assertEqual(center(q, valid), 3100)
        q.fill(3100)
        np.fill_diagonal(q, 610)
        self.assertEqual(center(q, valid), 610)
        q.fill(850)
        q[:, 16:] = 3200
        y, x = np.indices(q.shape).reshape(2, -1)
        np.testing.assert_array_equal(restore(q, valid, x, y), q[y, x])

    def test_invalid_corridors_are_possible_exits(self):
        q, valid = flat()
        q[15, 15] = 231
        # The bad block ends just short of a diagonal chain of holes.
        i = np.arange(16, 23)
        valid[i, i] = False
        for filler in (0, 1024, 65535):
            q[i, i] = filler
            self.assertEqual(center(q, valid), 231)
        valid[:] = False
        valid[15, 15] = True
        self.assertEqual(center(q, valid), 231)

    def test_invalid_centres_reserved_codes_and_empty_scene(self):
        q, valid = flat()
        valid[15, 15] = False
        q[15, 15] = 315
        self.assertEqual(center(q, valid), 315)
        valid[15, 15] = True
        for word in (0, 6144, 65535):
            q[15, 15] = word
            self.assertEqual(center(q, valid), word)
        q.fill(65535)
        valid[:] = False
        self.assertEqual(center(q, valid), 65535)
        q.fill(4096)
        valid[:] = True
        self.assertEqual(center(q, valid), 4096)

    def test_two_competing_modes_or_mixed_island_must_abstain(self):
        q, valid = flat()
        q[:, 16:] = 2150
        q[15, 15] = 280
        self.assertEqual(center(q, valid), 280)
        q[:, 16:] = 1024
        q[15, 16] = 2060
        self.assertEqual(center(q, valid), 280)
        q[15, 16] = 998
        q[15, 15] = 1024-127
        self.assertEqual(center(q, valid), 1024-127)
        q[15, 15] = 1024-128
        self.assertEqual(center(q, valid), 1024)

    def test_known_limit_sealed_real_aperture_looks_like_a_far_error(self):
        # The same observation describes a background patch through a real
        # hole or a coherent mismatch. This diagnostic cannot distinguish them.
        q, valid = flat(1600)
        q[13:18, 13:18] = 780
        self.assertEqual(center(q, valid), 1600)
        # A large bad block spanning the local evidence is also unresolved.
        q[7:24, 7:24] = 780
        self.assertEqual(center(q, valid), 780)

    def test_batch_boundaries_order_and_repeated_addresses(self):
        q, valid = flat()
        q[15, 15], q[15, 6], q[15, 24] = 160, 260, 360
        x = np.resize(np.array([15, 6, 15, 24, 14], dtype=np.int16), 25000)
        y = np.full_like(x, 15)
        expected = np.resize(np.array([1024, 260, 1024, 360, 1024], np.uint16), len(x))
        np.testing.assert_array_equal(restore(q, valid, x, y), expected)
        np.testing.assert_array_equal(restore(q, valid, x[::-1], y[::-1]), expected[::-1])
        self.assertEqual(restore(q, valid, x[:0], y[:0]).shape, (0,))

    def test_reject_bad_masks_and_out_of_range_addresses(self):
        q, valid = flat()
        x = np.array([14, 15])
        for bad in (valid[:-1], valid.astype("u1")):
            with self.assertRaises(ValueError):
                restore(q, bad, x, x)
        for bad in (x[:1], x[None], x.astype("u2"), x.astype(float),
                    np.array([-1, 2]), np.array([0, 31])):
            with self.assertRaises(ValueError):
                restore(q, valid, bad, x)


if __name__ == "__main__":
    unittest.main()
