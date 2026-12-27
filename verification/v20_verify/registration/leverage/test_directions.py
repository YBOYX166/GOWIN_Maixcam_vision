"""Check the complete derivative, pose elimination, and information controls."""
import unittest

from predict_directions import opt, d
from test_gram import pose, CAM

np = d.np


class Information(unittest.TestCase):
    def test_pixel_jacobian(self):
        p = opt.projective.Pose.read(pose(31.,16.,850.)["corners"], CAM)
        order = [1,2,0]
        j = opt.physical_jacobian(p,order)
        def projected(x):
            s = p.step(np.r_[x[:6],0.,0.,0.])
            s.side = p.side*np.exp(x[6:][np.argsort(order)])
            return opt.lines.projection(s.points(),CAM)
        for step, axis in zip(np.eye(9)*1.e-6, j.transpose(3,0,1,2)):
            numeric = (projected(step)-projected(-step))/2.e-6
            np.testing.assert_allclose(numeric,axis,atol=1.e-6)

    def test_schur_cost(self):
        rng = np.random.default_rng(42)
        j = rng.normal(size=(26,9))
        p = opt.precision(j)
        for shape in rng.normal(size=(4,3)):
            r = j[:,6:] @ shape
            nuisance = np.linalg.lstsq(j[:,:6],-r,rcond=None)[0]
            q = r+j[:,:6] @ nuisance
            np.testing.assert_allclose(shape @ p @ shape,q @ q)

    def test_weaker_has_no_claim(self):
        p = np.diag([2.,5.,3.])
        np.testing.assert_allclose(opt.excess(p,p),0.)
        np.testing.assert_allclose(opt.excess(p,p*.25),0.)
        np.testing.assert_allclose(opt.excess(p,np.diag([1.,8.,2.])),np.diag([0.,3.,0.]))

    def test_coordinate_invariant(self):
        rng = np.random.default_rng(13)
        u, v, t = rng.normal(size=(3,3,3))
        old = u.T @ u + np.eye(3)
        new = v.T @ v + np.eye(3)
        np.testing.assert_allclose(opt.excess(t.T@old@t,t.T@new@t),
                                   t.T@opt.excess(old,new)@t,atol=1.e-7)

    def test_aspect_leaves_volume(self):
        a = opt.Observation.read(pose(25.,15.,1240.),CAM)
        other = opt.Observation.read(pose(-52.,19.,790.),CAM)
        b = opt.Observation(other.spans * [1.01,.98,1.03],other.p)
        answer = opt.solve([a,b],"aspect")
        np.testing.assert_allclose(np.prod(answer),np.prod(a.spans))
        self.assertGreater(np.linalg.norm(answer-a.spans),.01)

    def test_scale_cancels_in_ratios(self):
        a = opt.Observation.read(pose(32.,23.,1360.),CAM)
        b = opt.Observation.read(pose(-61.,12.,670.,1.04),CAM)
        with self.assertRaisesRegex(ValueError,"no_new_direction"):
            opt.solve([a,b],"aspect")

    def test_rank_deficient(self):
        with self.assertRaisesRegex(ValueError,"ambiguous_rigid_pose"):
            opt.precision(np.ones((40,9)))


if __name__=="__main__":
    unittest.main(verbosity=2)
