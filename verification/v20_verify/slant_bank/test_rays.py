"""Independent checks for the score-only cuboid intersection."""
import unittest
import numpy as np
from ray_score import first_surface


class Cases(unittest.TestCase):
    def setUp(self):
        self.cam=dict(fx=600.,fy=550.,cx=310.,cy=240.,baseline_mm=30.,d_cx=.25)
        bits=((np.arange(8)[:,None]&[1,2,4])>0).astype(float)
        # top, front, right are at y=100, z=900, x=60.
        self.box=np.array([-60.,100.,900.])+bits@np.array([[0.,100.,0.],[0.,0.,120.],[120.,0.,0.]])

    def test_up_front_miss(self):
        x=np.array([310.,310.,310.,380.])
        y=240.+550.*np.array([100/960.,155/900.,0.,155/900.])
        a,d=first_surface(self.box,self.cam,x,y)
        self.assertEqual(a.tolist(),[0,1,-1,-1])
        np.testing.assert_allclose(d[:2],[19.,20.25],atol=1.e-10)
        self.assertTrue(np.isnan(d[2:]).all())

    def test_right_hidden(self):
        box=self.box+[70.,0.,0.]
        x=np.array([310.+600.*10/950.,310.+600.*90/900.])
        y=240.+550.*np.array([150./950.,150./900.])
        a,d=first_surface(box,self.cam,x,y)
        self.assertEqual(a.tolist(),[-1,1])
        self.assertAlmostEqual(d[1],20.25)

    def test_bad_axes(self):
        m=self.box.copy()
        m[2,0]+=4.
        with self.assertRaisesRegex(ValueError,"box_axes"):
            first_surface(m,self.cam,np.array([310.]),np.array([300.]))


if __name__=="__main__":
    unittest.main()
