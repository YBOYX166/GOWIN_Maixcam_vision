from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"software"/"host_pc"))
import numpy as np
from geometry_v11.joint.bundle import Interior
from geometry_v11.v20.face_consensus import (WINDOW, splits, inspect, gather, weighted)


def case():
    y,x=np.mgrid[30:190:7,20:188:7]
    pts=np.column_stack((x.ravel(),y.ravel()))
    label=np.zeros(len(pts),int)
    q=(750+pts[:,0]+2*pts[:,1])/64.
    med=np.column_stack((q,q))
    valid=np.ones_like(med,dtype=bool)
    return pts,label,med,valid


class Faces(unittest.TestCase):
    def test_separate_guarded_footprints(self):
        pts=case()[0].astype("u2")
        used=np.zeros(len(pts),int)
        for test,learn in splits(pts):
            used+=test
            nearest=np.abs(pts[test,None].astype(int)-pts[None,learn]).max(axis=-1).min()
            self.assertGreater(nearest,WINDOW)
        np.testing.assert_array_equal(used,1)

    def test_two_sloping_walls_do_not_pull_each_other(self):
        pts,axis,m,v=case()
        axis[pts[:,0]>106]=2
        m[axis==2]=34.-.7*m[axis==2]
        a=inspect(pts,axis,m,v)
        self.assertTrue(a.checked.all())
        np.testing.assert_allclose(a.persistent,0.,atol=1e-9)

    def test_persistent_patch_and_common_shift(self):
        pts,axis,m,v=case()
        bad=((pts[:,0]//11)==9)&((pts[:,1]//11)==10)
        self.assertTrue(bad.any())
        m[bad]+=.5
        a=inspect(pts,axis,m,v)
        np.testing.assert_allclose(a.persistent[bad],.5,atol=1e-9)
        np.testing.assert_allclose(a.half,0.)
        self.assertTrue((a.factor("space")[bad]<.5).all())
        # Uniform disparity error belongs to the plane; it is unobservable.
        b=inspect(pts,axis,m+1.75,v)
        np.testing.assert_allclose(a.factor("space"),b.factor("space"),atol=1e-9)

    def test_one_half_and_missing_support(self):
        pts,axis,m,v=case()
        m[40,0]+=.5
        m[80,:]+=.5
        v[80,1]=False
        a=inspect(pts,axis,m,v)
        self.assertLess(a.factor("time")[40],.5)
        self.assertAlmostEqual(a.factor("space")[40],1.)
        self.assertFalse(a.checked[80])
        self.assertEqual(a.factor("space")[80],1.)
        self.assertEqual(a.factor("time")[80],1.)

    def test_singular_plane_has_no_vote(self):
        pts,axis,m,v=case()
        pts[:,1]=pts[:,0]+2
        a=inspect(pts,axis,m,v)
        self.assertFalse(a.checked.any())
        np.testing.assert_array_equal(a.factor("space"),1.)

    def test_original_code_ray_and_confidence_preserved(self):
        pts,axis,m,v=case()
        x,y=pts.T
        code=(m[:,0]*64).astype("u2")
        code[212]+=42
        grid=np.zeros((3,192,192),"u2")
        grid[:,y,x]=code
        evidence=SimpleNamespace(med=grid,pairs=grid>0,observed=(grid[0],grid[0]>0))
        cam=dict(fx=610.,fy=595.,cx=84.1,cy=89.3,d_cx=.375)
        rays=np.column_stack(((x-84.1)/610.,(y-89.3)/595.,np.ones(len(x)),axis))
        data=Interior(None,rays,code/64.-.375,np.full(len(x),8.),(len(x),0,0))
        a=gather(data,evidence,cam)
        new=weighted(data,a,"space")
        self.assertIs(new.code,data.code)
        self.assertIs(new.ray,data.ray)
        self.assertLess(new.inverse_sigma[212],data.inverse_sigma[212])
        self.assertTrue((new.inverse_sigma<=data.inverse_sigma).all())
        np.testing.assert_array_equal(data.inverse_sigma,8.)
        with self.assertRaisesRegex(ValueError,"not_native"):
            gather(replace(data,code=data.code+1/64),evidence,cam)


if __name__=="__main__":
    unittest.main()
