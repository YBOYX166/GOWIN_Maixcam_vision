"""No station, real observations, private dimensions or images."""
import unittest

import bounds as b
from bounds import np
from geometry_v11.v20.registration import gram

CAM = dict(fx=623., fy=620., cx=319.5, cy=239.5, baseline_mm=30.4, d_cx=-.09)


def make(a=35., dims=(285.,132.,146.), order=(0,1,2), sign=(1,1,1), lean=15.):
    r,t=np.deg2rad([a,lean])
    vertical = np.array([0.,-np.cos(t),-np.sin(t)])
    ground = np.array([0.,-np.sin(t),np.cos(t)])
    x = np.array([1.,0.,0.])
    basis = np.array([vertical, x*np.cos(r)+ground*np.sin(r), ground*np.cos(r)-x*np.sin(r)])
    axes = (basis*np.array([dims[2],*dims[:2]])[:,None])[list(order)]*np.array(sign)[:,None]
    corners = [15.2, 10., 1100.] + (b.lines.COEFFICIENTS-.5) @ axes
    return b.measure.geometry(dims,corners,CAM)


class Bounds(unittest.TestCase):
    def test_basis_and_reprojection(self):
        rng = np.random.default_rng(45)
        for order in ((0,1,2),(0,2,1)):
            for sign in ((1,1,1),(-1,1,-1)):
                box = make(-32., order=order,sign=sign)
                p = b.Binding.read(box,CAM)
                cuts = b.constraints([p])
                lo,hi=p.spans*.9,p.spans*1.1
                band = b.range_band(p,lo,hi,cuts)
                for _ in range(24):
                    size = p.spans+rng.uniform(-2.,2.,3)
                    model,px = gram.support(box,size,CAM)
                    self.assertLessEqual(px,4.)
                    self.assertAlmostEqual(p.distance(size),model["rig_range_mm"],7)
                    self.assertGreaterEqual(model["rig_range_mm"],band[0])
                    self.assertLessEqual(model["rig_range_mm"],band[1])
                    self.assertTrue(np.all(p.a@size<=p.b+1.e-7))
                    self.assertLessEqual(abs(p.distance(size)-box["rig_range_mm"]),
                                         .5*np.linalg.norm(size-p.spans)+1.e-7)
                    # A singleton feasible at both the volume and angle boundary
                    # must never be discarded by interval contraction.
                    vol=np.prod(size)
                    a,z=b.contract(lo,hi,cuts,(vol,vol))
                    self.assertTrue(np.all((a<=size)&(size<=z)))

    def test_unseen_midplane_cannot_slide(self):
        p=b.Binding.read(make(0.,lean=0.),CAM)
        self.assertLess(np.linalg.norm(p.effect[[0,2]]),1.e-8)
        self.assertAlmostEqual(p.distance(p.spans+[15.,0.,-10.]), p.distance(p.spans),8)
        self.assertGreater(p.distance(p.spans+[0.,20.,0.]), p.distance(p.spans)+9.)

    def test_impossible_returns_none(self):
        ref=b.Binding.read(make(),CAM)
        bad=ref.spans*[1.3,1.,1.]
        self.assertIsNone(b.range_band(ref,bad,bad,b.constraints([ref])))
        vol=np.prod(ref.spans)*1.1
        self.assertIsNone(b.contract(ref.spans,ref.spans,b.constraints([]),(vol,vol)))
        self.assertIsNone(b.contract([10.,20.,30.],[11.,21.,31.],b.constraints([])))
        with self.assertRaisesRegex(ValueError,"positive_interval"):
            b.contract([0.,2.,1.],[9.,5.,1.],b.constraints([]))

    def test_conservative_support(self):
        p=b.Binding.read(make(50.),CAM)
        lo,hi=p.spans*.65,p.spans*1.4
        near,far=p.outer(lo,hi)
        samples=np.random.default_rng(1).uniform(lo,hi,(3000,3))
        distances=p.distance(samples)
        self.assertTrue(np.all((distances>=near)&(distances<=far)))
        self.assertAlmostEqual(p.distance(np.where(b.CUBE,hi,lo)).max(),far,5)
        self.assertEqual(b.simultaneous([make(i) for i in (19.,44.,68.)],CAM),"projection_witness")
        different=[make(20.),make(41.),make(65.,dims=(435.,182.,206.))]
        self.assertEqual(b.simultaneous(different,CAM),"projection_excluded")


if __name__=="__main__":
    unittest.main()
