"""No camera or archive. Differential and identity tests for three poses."""
from pathlib import Path
import sys
import unittest

from fixture import np
sys.path.insert(0, str(Path(__file__).parent/"geometry"))
import hd_scene as sim
from geometry_v11.optics.projective import Pose
from geometry_v11.v20 import pivot


class Rotation(unittest.TestCase):
    def setUp(self):
        self.cam = sim.camera("hd_crop")

    def make(self, yaw, delta=(0.,0.,0.), reverse=False):
        item = sim.Scene(1200,yaw,"print","pilot",72)
        center, axes, _ = sim.placement(item)
        dims = sim.DIMS[item.form]
        order = [4,2,1] if reverse else [2,4,1]
        points = center + delta + ((((np.arange(8)[:,None] & order)>0)-.5)*dims) @ axes
        pose = Pose.read(points,self.cam)
        nominal,_ = pivot.coordinates(pose)
        note = dict(corners=points.tolist(),value=nominal.tolist(),correction=[0.]*8,
                    intrinsic=pivot.signature(self.cam),covariance=np.eye(8).tolist())
        return pose, pivot.Factors.restore(note,self.cam)

    def test_derivatives(self):
        for mirror in (True,False):
            pose,_ = self.make(-29.,reverse=mirror)
            value,jac = pivot.coordinates(pose)
            self.assertTrue(np.allclose(value[:3],sim.DIMS["pilot"]))
            for i,dx in enumerate(np.eye(9)*1.e-6):
                diff=(pivot.coordinates(pose.step(dx))[0]-pivot.coordinates(pose.step(-dx))[0])/2.e-6
                np.testing.assert_allclose(diff,jac[:,i],atol=3.e-6)

    def test_only_spans(self):
        group = [self.make(y,reverse=(y==45.))[1] for y in (17.,45.,72.)]
        for mode in ("shape","upright","pivot"):
            r=pivot.solve(group,self.cam,mode=mode,correct=True)
            self.assertTrue(r["compatible"])
            self.assertFalse(r["accuracy_verified"])
            self.assertTrue(r["diagnostic_only"])
            self.assertNotIn("xyz",r)
            self.assertNotIn("rig_range_mm",r)
            np.testing.assert_allclose(r["dims"],sim.DIMS["pilot"],atol=.00001)

    def test_incompatible_motion(self):
        group=[self.make(y)[1] for y in (17.,45.)]
        for delta,reason in [([15.,0.,0.],"pivot_moved"),([0.,0.,40.],"pivot_depth_changed")]:
            third=self.make(75.,delta)[1]
            with self.assertRaisesRegex(ValueError,reason):
                pivot.solve(group+[third],self.cam)
        with self.assertRaisesRegex(ValueError,"repeat_bearing"):
            pivot.solve(group+[self.make(-45.)[1]],self.cam)

    def test_changed_setup(self):
        group=[self.make(y)[1] for y in (17.,45.,71.)]
        with self.assertRaisesRegex(ValueError,"different_profile"):
            pivot.solve(group,dict(self.cam,cx=self.cam["cx"]+.1))
        wrong=group[1].portable()
        wrong["value"]=[999.,*wrong["value"][1:]]
        with self.assertRaises(ValueError):
            pivot.Factors.restore(wrong,self.cam)


if __name__=="__main__":
    unittest.main()
