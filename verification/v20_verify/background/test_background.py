"""Noise-free numerical checks, including the common-bias gauge."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import observability as obs
import landmarks as lm

CAM = dict(fx=620.,fy=614.,cx=318.,cy=242.,d_cx=1.3,baseline_mm=30.4)
BIAS = np.array([.15,-.10])


def fixture(n=160,seed=921):
    rng = np.random.default_rng(seed)
    cloud = rng.uniform([-.34,-.19,1.],[.36,.2,1.],(n,3))*rng.uniform(580.,2350.,(n,1))
    rotation = cv2.Rodrigues(np.array([.09,.02,-.04]))[0]
    return cloud,rotation,np.array([40.,-115.,-28.])


class Tests(unittest.TestCase):
    def test_projection_and_differentials(self):
        x,R,t = fixture(64)
        xy,g,p = obs.linearize(x,R,t,BIAS,CAM)
        np.testing.assert_allclose(obs.cloud(xy[:,:4],CAM,BIAS[0]),x,atol=1.e-8)
        def offset(d):
            return obs.linearize(x+d[8:],cv2.Rodrigues(d[:3])[0]@R,t+d[3:6],
                                 BIAS+d[6:8],CAM)[0]
        for change in np.eye(11):
            delta = 1.e-6*change
            exact = np.concatenate([g,p],2)@change
            np.testing.assert_allclose((offset(delta)-offset(-delta))/2.e-6,exact,atol=2.e-7)

    def test_static_pair_cannot_measure_absolute_bias(self):
        x,_,_ = fixture()
        _,g,p = obs.linearize(x,np.eye(3),np.zeros(3),BIAS,CAM)
        reduced,_ = obs.eliminate(g,p)
        s = obs.rank(reduced)
        self.assertFalse(s["ok"])
        self.assertEqual(s["reason"],"bias_gauge")
        np.testing.assert_allclose(reduced[:,:,6]+reduced[:,:,7],0.,atol=1.e-10)

    def test_analytic_elimination_matches_dense_reference(self):
        x,R,t = fixture(26)
        _,g,p = obs.linearize(x,R,t,BIAS,CAM)
        reduced,_ = obs.eliminate(g,p)
        a = np.zeros((8*len(x),3*len(x)+6))
        a[:,:6] = g[:,:,:6].reshape(-1,6)
        for i in range(len(x)):
            a[8*i:8*i+8,6+3*i:9+3*i] = p[i]
        b = g[:,:,6:].reshape(-1,2)
        ref = b-a@np.linalg.lstsq(a,b,rcond=None)[0]
        score = obs.rank(reduced)
        self.assertTrue(score["ok"])
        np.testing.assert_allclose(score["singular"],np.linalg.svd(ref,compute_uv=False),atol=1.e-9)

    def test_one_plane_is_not_sufficient(self):
        x,R,t = fixture(120)
        x[:,2] = 1300.
        image = obs.linearize(x,R,t,np.zeros(2),CAM)[0].reshape(-1,2,2,2)
        try:
            score,decision = obs.observable(image,CAM)
        except ValueError as exc:
            self.assertIn(str(exc),("not_rigid","insufficient_motion_witnesses","impossible_transform"))
        else:
            self.assertIsNone(decision)
            self.assertFalse(score["ok"])

    def test_reject_even_many_well_matched_points_if_depth_is_weak(self):
        x,R,t = fixture(340)
        image = obs.linearize(x,R,t,BIAS,CAM)[0].reshape(-1,2,2,2)
        verdict,model = obs.observable(image,CAM)
        self.assertIsNone(model)
        self.assertEqual(verdict["reason"],"weak_disparity")

    def test_recover_independent_bias_with_strong_parallax(self):
        x,R,t = fixture(340)
        t[2] = 540.
        image = obs.linearize(x,R,t,BIAS,CAM)[0].reshape(-1,2,2,2)
        verdict,model = obs.observable(image,CAM)
        self.assertTrue(verdict["ok"],verdict)
        fitted_R, fitted_t, b = obs.train(model,CAM)
        np.testing.assert_allclose(fitted_R,R,atol=1.e-7)
        np.testing.assert_allclose(fitted_t,t,atol=1.e-5)
        np.testing.assert_allclose(b,BIAS,atol=1.e-6)

    def test_train_validation_spatial_guard_in_all_four_eyes(self):
        import survey
        train = np.full((1,2,2,2),40.)
        test = np.full((5,2,2,2),152.)
        for i in range(4):
            test[i,i//2,i%2] = 63.
        keep,held = survey.independent(train,test)
        self.assertEqual(len(keep),1)
        self.assertEqual(len(held),1)
        np.testing.assert_array_equal(held,test[4:])

    def test_right_eye_challenge_has_no_access_to_right_depth(self):
        import survey
        x,R,t = fixture()
        t[2] = 300.
        image = obs.linearize(x,R,t,BIAS,CAM)[0].reshape(-1,2,2,2)
        zero = survey.challenge(image,(R,t,np.zeros(2)),CAM)
        known = survey.challenge(image,(R,t,BIAS),CAM)
        np.testing.assert_allclose(zero,[abs(BIAS)]*2,atol=1.e-8)
        np.testing.assert_allclose(known,0.,atol=1.e-8)
        image[:,:,1,0] += 1.
        np.testing.assert_allclose(survey.challenge(image,(R,t,BIAS),CAM),1.,atol=1.e-8)

    def test_descriptors_must_close_in_both_eyes(self):
        d = np.eye(8,128,dtype=np.float32)
        xy = np.arange(32).reshape(8,2,2).astype(float)
        a = lm.Eyes(xy,np.stack((d,d)))
        b = lm.Eyes(xy,np.stack((d,np.roll(d,2,axis=0))))
        self.assertEqual(len(lm.matches(a,a)),8)
        self.assertEqual(len(lm.matches(a,b)),0)

    def test_no_matches_on_untextured_or_box(self):
        image = np.full((480,640),128,np.uint8)
        area = lm.background(image.shape,None)
        self.assertEqual(area[180,300],0)
        self.assertEqual(area[24,24],255)
        area = lm.background(image.shape,np.array([[90.,40.],[130.,70.]]*4))
        self.assertEqual(area[39,111],0)
        empty = lm.pair(image,image,area,area,1.)
        self.assertEqual(len(lm.matches(empty,empty)),0)
        self.assertEqual(lm.quadrants(np.empty((0,2))),0)


if __name__=="__main__":
    cv2.setNumThreads(1)
    unittest.main()
