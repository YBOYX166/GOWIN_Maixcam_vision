"""Projection-only checks for the B arm's front homography diagnostic."""
import unittest
import dev_roll as d
from geometry_v11.field_corner import Chart
import duel_bt as bt

np=d.np


class TestLid(unittest.TestCase):
    def setUp(self):
        self.cam=dict(fx=600.,fy=600.,cx=320.,cy=240.,d_cx=0.,baseline_mm=30.)
        self.chart=Chart(([0.,-1.,0.],240.),self.cam)
        self.front=np.array([[-135.,240.,900.],[-135.,50.,900.],
                             [135.,240.,900.],[135.,50.,900.]])
        self.axis=np.array([0.,0.,1.])

    def test_unseen_width_is_absent_from_front_homography(self):
        narrow=np.vstack([self.front,self.front+self.axis*100.])
        wide=np.vstack([self.front,self.front+self.axis*180.])
        a=bt.old._uv(narrow,self.cam)
        b=bt.old._uv(wide,self.cam)
        np.testing.assert_array_equal(a[:,:4],b[:,:4])
        self.assertTrue((abs(a[:,4:]-b[:,4:])>1.).any())

    def test_more_side_leverage_when_rotated(self):
        result=bt._pose_budget(self.chart,self.front,self.axis,[100.,180.])
        self.assertGreater(result["50"][0],result["30"][0])
        self.assertGreater(result["50"][1],result["30"][1])
        self.assertGreater(result["-50"][1],result["-30"][1])

    def test_flat_brightness_does_not_create_explicit_lid_depth(self):
        eyes=(np.full((480,640),128,np.uint8),)*2
        with self.assertRaises(ValueError):
            bt._contour(eyes,self.cam,self.front,self.axis)

    def test_no_replacement(self):
        model,trace=bt.solve(None,{},None,object(),None)
        self.assertNotIn("dims",model)
        self.assertFalse(trace["release"])


if __name__=="__main__":
    unittest.main()
