"""Small synthetic arrays. The sparse evaluator is independent of box labels."""
import unittest
import numpy as np
if __package__:
    from . import opposite as op
else:
    import opposite as op


def pixel(q, valid=None, x=17, y=17):
    if valid is None:
        valid = np.ones(q.shape, bool)
    return tuple(int(r[0]) for r in op.restore(q, valid, np.array([x]), np.array([y])))


class Opposite(unittest.TestCase):
    def test_constants_and_isolated_far_outliers(self):
        for code in (1, 120, 1082, 6117):
            q = np.full((35, 35), code, dtype='u2')
            self.assertEqual(pixel(q), (code,)*3)
            q[17, 17] = 20 if code > 200 else 6100
            self.assertEqual(pixel(q), (code,)*3)
            q.flags.writeable = False
            self.assertEqual(pixel(q), (code,)*3)

    def test_no_repair_of_missing_or_unreliable_samples(self):
        q = np.full((35, 35), 1300, dtype='u2')
        for v in (0, 6144, 65535):
            q[17, 17] = v
            self.assertEqual(pixel(q), (v,)*3)
        q[17, 17] = 300
        self.assertEqual(pixel(q, q != 300), (300,)*3)
        # Even if flagged "valid", saturated neighbours have no vote.
        q[q != 300] = 65535
        self.assertEqual(pixel(q), (300,)*3)

    def test_sloped_plane_does_not_write_a_fictional_midpoint(self):
        y, x = np.mgrid[:35, :35]
        q = (800+3*(x-17)+2*(y-17)).astype('u2')
        self.assertEqual(pixel(q), (800,)*3)
        q[17, 17] = 3200
        close, _, both = pixel(q)
        self.assertLessEqual(abs(close-800), 5)
        self.assertNotEqual(close, 800)  # no raw endpoint has this value
        self.assertEqual(both, close)
        available = {q[17+dy,17+dx] for dx,dy in op.OFFSETS.reshape(-1, 2)}
        available.update(q[17-dy,17-dx] for dx,dy in op.OFFSETS.reshape(-1, 2))
        self.assertIn(close, available)

    def test_single_wire_and_geometric_step(self):
        q = np.full((35,35), 500, 'u2')
        q[17, :] = 1600
        self.assertEqual(pixel(q), (1600,)*3)
        self.assertEqual(pixel(q.T), (1600,)*3)
        q[17:, :] = 1600
        self.assertEqual(pixel(q), (1600,)*3)
        self.assertEqual(pixel(q, y=16), (500,)*3)

    def test_no_large_hole_filled_and_no_wide_vote_for_close_only(self):
        q = np.full((35,35), 900, 'u2')
        q[17, 17] = 1888
        ok = np.zeros(q.shape, bool)
        ok[11:24,11:24] = True
        self.assertEqual(pixel(q, ok), (900,1888,1888))
        ok[:] = False
        ok[17,:] = True
        self.assertEqual(pixel(q, ok), (1888,)*3)
        q[16:19, 16:19] = 1888
        self.assertEqual(pixel(q), (900,)*3)
        # Fundamental ambiguity. The same 3x3 island might be a real
        # thin object end. No arm alone may authorize a measurement.

    def test_no_row_wrap_or_query_set_dependence(self):
        q = np.full((72,73), 590, 'u2')
        q[0, 0] = 2200
        q[34, 50] = 2100
        mask = np.ones(q.shape, bool)
        y, x = np.where(mask)
        result = op.restore(q, mask, x, y)
        for full, shuffled in zip(result, op.restore(q, mask, x[::-1], y[::-1]), strict=True):
            self.assertEqual(full.dtype, q.dtype)
            np.testing.assert_equal(full, shuffled[::-1])
            self.assertEqual(full[0], q[0,0])
            self.assertEqual(full[34*73+50], 590)
        empty = op.restore(q, mask, x[:0], y[:0])
        self.assertTrue(all(not r.size for r in empty))
        with self.assertRaisesRegex(ValueError, "coordinates"):
            op.restore(q, mask, [-1], [3])
        with self.assertRaisesRegex(ValueError, "native_map"):
            op.restore(q, mask.astype("u1"), [2], [3])

    def test_mixed_scales_and_no_interpolation_across_two_depths(self):
        q = np.full((35,35), 350, 'u2')
        q[11:24,11:24] = 1300
        q[17, 17] = 4000
        self.assertEqual(pixel(q), (1300,350,4000))
        q[:, :17] = 350
        q[:, 18:] = 1300
        q[:, 17] = 0
        q[17, 17] = 4000
        self.assertEqual(pixel(q), (4000,)*3)


if __name__ == "__main__":
    unittest.main()
