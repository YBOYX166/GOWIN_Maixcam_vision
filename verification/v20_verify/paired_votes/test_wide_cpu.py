"""Numerical and ABI cases. Run wide_cpu.py --build beforehand."""
import ctypes as ct
import unittest

import numpy as np

if __package__:
    from . import wide_cpu as cpu
else:
    import wide_cpu as cpu


class Equivalence(unittest.TestCase):
    def compare(self, q, valid, x, y):
        before = cpu.sha256(q.tobytes()+valid.tobytes()).digest()
        actual = cpu.wide(q,valid,x,y)
        np.testing.assert_array_equal(actual,cpu.opposite.restore(q,valid,x,y)[1])
        self.assertEqual(before, cpu.sha256(q.tobytes()+valid.tobytes()).digest())
        return actual

    def test_random_anisotropic_slopes(self):
        rng = np.random.default_rng(981677)
        h, w = 77, 209
        y, x = np.indices((h,w))
        flips = 0
        for step in (0, 1, 2, 3, 5, 24, 48):
            valid = rng.random((h,w))>.03
            q = np.clip(120+step*x+y+rng.integers(-5,6,(h,w)),1,6143).astype(np.uint16)
            corrupt = rng.random((h,w))<.11
            q[corrupt] = rng.choice([0,1,80,150,6111,6143,6144,65535],size=corrupt.sum())
            u, v = rng.integers(0,w,4102),rng.integers(0,h,4102)
            q = q[:,::-1]
            valid = valid[:,::-1]
            got = self.compare(q,valid,u,v)
            flips += int((got != q[v,u]).sum())
        self.assertGreater(flips,50)

    def test_doubled_median_and_exact_cutoffs(self):
        q = np.full((43,55),501,np.uint16)
        valid = np.ones_like(q,bool)
        x, y = np.full(3,27), np.full(3,21)
        for code in (450,451,452,453,454,499,524,549,550,551):
            q[21,27] = code
            self.compare(q,valid,x,y)
        q[21,27] = 814
        self.assertTrue(np.all(self.compare(q,valid,x,y) == 501))
        self.assertEqual(cpu.wide(q,valid,x[:0],y[:0]).size,0)
        # One coherent direction can protect a physically thin wire.
        q[21,23:32] = 814
        self.assertTrue(np.all(self.compare(q,valid,x,y) == 814))

    def test_bad_address_and_alias_never_write(self):
        q = np.full((35,35),350,np.uint16)
        v = np.ones_like(q,bool)
        x = np.array([15,35], np.int32)
        y = np.array([15,16], np.int32)
        out = np.array([7,8],np.uint16)
        args = (q.ctypes.data,v.ctypes.data,35,35,x.ctypes.data,y.ctypes.data,2)
        self.assertEqual(cpu.connect()(*args,out.ctypes.data),2)
        np.testing.assert_array_equal(out,[7,8])
        x[-1] = 16
        for target in (q,v,x,y):
            self.assertEqual(cpu.connect()(*args,target.ctypes.data),1)
        self.assertEqual(cpu.connect()(*args,ct.c_void_p()),1)

    def test_small_images_and_unaligned_sources(self):
        rng = np.random.default_rng(7427)
        for h, w in [(1,1),(6,17),(20,20),(27,33)]:
            raw = bytearray(1+h*w*2)
            q = np.ndarray((h,w),np.uint16,buffer=raw,offset=1)
            q[:] = rng.integers(40,45,(h,w))
            y, x = np.indices(q.shape)
            self.compare(q,np.ones_like(q,bool),x.ravel(),y.ravel())


if __name__ == "__main__":
    unittest.main()
