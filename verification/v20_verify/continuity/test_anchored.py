"""Projective parameterization and intervention tests for the diagnostic fit."""
import unittest
from test_diagonal import CAM, samples, np
from geometry_v11.v20.continuity import anchored as fit


class AnchorTest(unittest.TestCase):
    def test_exact_scale_chart(self):
        seed,frames=samples()
        p=fit.b.Pose.read(seed,CAM)
        eyes=fit.average([frames[4:]])[0]
        faces=list(fit.interior(p,CAM,frames[:4]))
        lines=fit.observations(p,CAM,eyes,"normalized")
        self.assertEqual(len(faces),2)
        z=np.zeros(9)
        z[2]=.19
        np.testing.assert_allclose(fit.b.projection(p.xyz(),CAM)[0],
                                   fit.b.projection(fit.apply(p,z).xyz(),CAM)[0],atol=1.e-8)
        def system(s):
            return fit.stack(s,CAM,lines,faces)
        j=system(p)[1]@fit.chart(p)
        for i,z in enumerate(np.eye(9)*1.e-6):
            diff=(system(fit.apply(p,z))[0]-system(fit.apply(p,-z))[0])/2.e-6
            np.testing.assert_allclose(diff,j[:,i],atol=2.e-5,rtol=1.e-6)

    def test_no_scale_lock(self):
        seed,frames=samples()
        actual=np.asarray(seed["corners"]).mean(0)
        for scale in (1.,1.04):
            altered=dict(corners=np.asarray(seed["corners"])*scale)
            _,rows=fit.inspect(frames,CAM,altered)
            for k in ("normalized_native","normalized_stereo"):
                _,m,stats=rows[k]
                self.assertIsNotNone(m,stats)
                self.assertLess(np.linalg.norm(actual-m["xyz"]),1.)
                self.assertIs(m["accuracy_verified"],False)
                self.assertGreaterEqual(stats["edges"],5)

    def test_partition_and_refusals(self):
        seed,frames=samples()
        _,ref=fit.inspect(frames,CAM,seed)
        for f in frames[:4]:
            f["left"][:]=0
            f["right"][:]=0
        for f in frames[4:]:
            f["conf"][:]=0
        _,same=fit.inspect(frames,CAM,seed)
        for key in ref:
            np.testing.assert_array_equal(ref[key][1]["corners"],same[key][1]["corners"])
        for f in frames[:4]:
            f["conf"][:]=0
        _,rows=fit.inspect(frames,CAM,seed)
        self.assertEqual(rows["normalized_native"][2]["reason"],"no_native_face")
        self.assertIsNotNone(rows["normalized_stereo"][1])
        self.assertIsNone(fit.inspect(frames,CAM,None)[1]["normalized_native"][1])
        with self.assertRaisesRegex(ValueError,"aliased_images"):
            fit.inspect([frames[0]]*8,CAM,seed)
        with self.assertRaisesRegex(ValueError,"invalid_frames"):
            fit.inspect(frames[:-1],CAM,seed)


if __name__=="__main__":
    unittest.main()
