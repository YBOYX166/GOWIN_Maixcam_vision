import unittest
import numpy as np
from offset import Surface,plane,equations,summarize,analyze,best,curve,GRID,SPLITS


CAM=dict(fx=610.,fy=605.,cx=319.,cy=238.,baseline_mm=30.4)


def family(shift,k,scale=1.,lid=True):
    a=np.deg2rad(13+3*k)
    b=np.deg2rad(26+4*k)
    u=[0.,-np.cos(a),-np.sin(a)]
    v=[np.cos(b),np.sin(a)*np.sin(b),-np.cos(a)*np.sin(b)]
    # Independent normals form three perpendicular axes. Select signed
    # coefficients, with the floor parallel to the lid.
    n=np.array([u,v,np.cross(u,v),u])
    surfaces={}
    for i,m in enumerate(n):
        if not lid and not i:
            continue
        coeff=m*np.array([-168.,-35.,-21.,-70.])[i]*scale
        coeff[2]+=shift
        surfaces[i]=Surface(coeff,60,.015)
    return equations(surfaces)


def poses(shift,scale=1.):
    return [dict.fromkeys(SPLITS,family(shift,i,scale)) for i in range(7)]


class Test(unittest.TestCase):
    def test_two_signs_and_common_scale(self):
        for s in [-.25,.1875]:
            for scale in [1.,1.4]:
                r=summarize(poses(s,scale),CAM)
                self.assertEqual(r["blocked"],[])
                self.assertEqual(r["suggested_audit_px"],s)
                self.assertFalse(r["calibration_change"] or r["authority"])
        for s in [0.,.015625]:
            r=summarize(poses(s),CAM)
            self.assertIsNone(r["suggested_audit_px"])

    def test_opposite_folds(self):
        groups=poses(.1875)
        for i,item in enumerate(groups):
            item["odd"]=family(-.1875,i)
        r=summarize(groups,CAM)
        self.assertIn("split_disagreement",r["blocked"])
        self.assertIsNone(r["suggested_audit_px"])

    def test_multiple_roots_weak_and_outside(self):
        # Two minima at +/-.25. Neither may be selected.
        row=np.abs(curve([.25,0.,0.],[-.25,1.,0.]))
        self.assertFalse(best(row,.06)[1])
        self.assertFalse(analyze([row]*4,.06)["accepted"])
        self.assertFalse(best(np.ones(len(GRID)),.06)[1])
        self.assertFalse(analyze([row]*3,.06)["accepted"])
        self.assertIsNone(summarize(poses(2.5),CAM)["suggested_audit_px"])

    def test_no_floor_lid_pair(self):
        f={i:Surface(np.array([1.,1.,1.]),80,.1) for i in [0,3]}
        self.assertFalse(equations(f))
        self.assertIsNone(summarize([],CAM)["suggested_audit_px"])

    def test_affine_fit_q6_and_outliers(self):
        xy=np.array([(x,y) for x in range(180,426) for y in range(90,205)])
        norm=(xy-[319,238])/[610,605]
        slope=np.array([4.5,-13.5])
        d=np.round((norm@slope+17.25)*64)/64.
        d[::13]+=4.
        p=plane(xy,d,CAM)
        np.testing.assert_allclose(p.coefficient,[4.5,-13.5,17.25],atol=.025,rtol=0)
        self.assertGreater(p.support,200)

    def test_narrow_strip(self):
        x=np.arange(200)
        with self.assertRaises(ValueError):
            plane(np.c_[x,3*x],np.full_like(x,30),CAM)


if __name__=="__main__":
    unittest.main()
