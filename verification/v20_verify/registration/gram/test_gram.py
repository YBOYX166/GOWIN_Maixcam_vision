"""Analytic projection, scale and degeneracy checks. No images or ground-truth files."""
import unittest

from predict_gram import d, gram, measure

np = d.np
CAM = dict(fx=620., fy=615., cx=320., cy=240., baseline_mm=30., d_cx=.1)


def pose(yaw, pitch, z, unit=1.):
    a = np.radians(yaw)
    axes = np.array([[0.,-1.,0.],[np.cos(a),0.,np.sin(a)],[-np.sin(a),0.,np.cos(a)]])
    axes = axes @ d.cv2.Rodrigues(np.radians([pitch,0.,0.]))[0].T
    p = gram.Pose(np.array([8.,10.,z])*unit, axes, np.array([160.,270.,120.])*unit, CAM)
    return measure.geometry(p.side[[1,2,0]],p.points(),CAM)


class Closure(unittest.TestCase):
    def test_unknown_rigid_pose(self):
        models = [pose(26.,17.,750.), pose(-52.,6.,810.), pose(3.,9.,1170.)]
        data = [gram.Item.read(r,CAM) for r in models]
        for name in gram.ARMS:
            answer = gram.solve(data,name)
            np.testing.assert_allclose(answer, [270.,120.,160.], atol=1.e-7)
            self.assertLess(gram.support(models[0],answer,CAM)[1],1.e-6)

    def test_tracefree_removes_scale(self):
        group = [pose(28.,13.,750.,1.01), pose(-33.,7.,800.,.98), pose(10.,15.,980.)]
        answer = gram.solve([gram.Item.read(r,CAM) for r in group],"tracefree")
        np.testing.assert_allclose(answer/answer[1], np.array([270.,120.,160.])/120., atol=1.e-7)

    def test_unobservable_angular_rows(self):
        # Axes exactly aligned with the optical axis. No third direction.
        data = gram.Item(np.array([200.,125.,100.]),np.diag([4.e4,1.e4,0.]),np.eye(3))
        for name in gram.ARMS:
            with self.assertRaisesRegex(ValueError,"unobservable"):
                gram.solve([data]*3,name)

    def test_moved_shape_rejected(self):
        with self.assertRaises(ValueError):
            gram.support(pose(30.,15.,760.),np.array([292.,120.,160.]),CAM)


if __name__=="__main__":
    unittest.main(verbosity=2)
