"""Synthetic array properties. Never contacts a camera."""
from types import SimpleNamespace
import unittest

from dev_roll import np
from geometry_v11.v19 import wall_fast
import wall_nominee_study as test


class MedianSample(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2323)
        self.cam = dict(fx=520., fy=513., cx=305., cy=226., d_cx=.5, baseline_mm=31.)
        self.q = self.rng.integers(1000, 1006, size=(480,640), dtype="u2")
        self.valid = self.rng.random(self.q.shape) > .32

    def test_native(self):
        orig = self.q.copy()
        expected = self.valid.copy()
        # Spurious raw codes, holes and two rows without representatives.
        self.q[::2, ::3] = 0
        self.q[::3, ::4] = 6144
        self.valid[-16:] = False
        orig[:] = self.q
        expected[:] = self.valid
        for policy in ("center", "medoid"):
            slots = test.representatives(self.q, self.valid, policy)
            self.assertTrue((slots//640 < 464).all())
            lookup = {(r//640//8,r%640//8): int(r) for r in slots}
            self.assertEqual(len(slots), len(lookup))
            for row, col in self.rng.integers([0,0], [60,80], size=(192,2)):
                y, x = np.indices((8,8)).reshape(2,64)
                flat = (row*8+y)*640 + col*8+x
                q = self.q.ravel()[flat]
                valid = self.valid.ravel()[flat] & (q>0) & (q<6144)
                values = sorted(q[valid])
                if len(values)<4:
                    self.assertNotIn((row,col),lookup)
                    continue
                up = values[len(values)//2]
                lo = values[(len(values)-1)//2] if policy == "medoid" else up
                n = valid.sum() if policy == "medoid" else 2
                sx = x[valid].sum() if policy == "medoid" else 7
                sy = y[valid].sum() if policy == "medoid" else 7
                ref = min(((n*x[i]-sx)**2 + (n*y[i]-sy)**2, int(q[i]!=up),flat[i])
                          for i in range(64) if valid[i] and q[i] in (lo,up))
                self.assertEqual(lookup[row,col],ref[-1])
        np.testing.assert_array_equal(orig,self.q)
        np.testing.assert_array_equal(expected,self.valid)

    def test_code(self):
        ev=SimpleNamespace(observed=(self.q,self.valid))
        old, _, d = wall_fast.tiles(ev,self.cam)
        current, _, got = test.tiles(ev,self.cam,"center")
        np.testing.assert_array_equal(old//8,current//8)
        np.testing.assert_array_equal(d,got)
        middle, _, _ = test.tiles(ev,self.cam,'medoid')
        np.testing.assert_array_equal(old//8,middle//8)
        self.assertTrue(np.any(current!=old))

    def test_flat_tie(self):
        self.valid.fill(True)
        self.q.fill(1000)
        for mode in ("center","medoid"):
            index = test.representatives(self.q,self.valid,mode)
            self.assertEqual(len(index),4800)
            self.assertTrue((index%8==3).all() and (index//640%8==3).all())

    def test_no_sample(self):
        for mode in ("center","medoid"):
            self.valid.fill(False)
            self.valid[::8,::8]=True
            self.assertFalse(len(test.representatives(self.q,self.valid,mode)))
            with self.assertRaises(ValueError):
                test.tiles(SimpleNamespace(observed=(self.q,self.valid)),self.cam,mode)
            self.valid.fill(False)
            with self.assertRaises(ValueError):
                test.representatives(self.q,self.valid,mode)
        for code, mask, mode in ((self.q.astype("f"),self.valid,"center"),
                                  (self.q,self.valid,"best"),
                                  (self.q[:2],self.valid,"center")):
            with self.assertRaises(ValueError):
                test.representatives(code,mask,mode)


if __name__=="__main__":
    unittest.main()
