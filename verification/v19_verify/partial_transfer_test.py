"""Analytic controls only, no camera archives and no scoring imports."""
import unittest
import pickle
import dev_roll as d
from dev_roll import cv2, np
import partial_transfer as pg
from geometry_v11.joint import lines
from geometry_v11 import measure
import precision_scenes as synth


def pattern(seed):
    stamp = np.full((192,256),182,'u1')
    rng = np.random.default_rng(seed)
    for _ in range(95):
        xy = rng.integers([5,5],[251,187])
        cv2.circle(stamp,xy,int(rng.integers(2,9)),int(rng.integers(8,167)),-1)
    return stamp


def render(angle,distance,*,mark=212,right=212,flatten=False):
    scene=synth.Scene(distance,"print",angle,"regular",1841+angle)
    _,_,_,center,axes=synth.placement(scene)
    cam=dict(synth.CAM)
    dims=np.asarray(scene.dims)
    p=center + ((lines.COEFFICIENTS-.5)*dims[[2,0,1]]) @ axes[[2,0,1]]
    source=measure.geometry(dims,p,cam)
    _,quad=pg._windows((0,2),cam,p)
    layers=[]
    xyz=np.float32([[0.,0.],[255.,0.],[255.,191.],[0.,191.]])
    for plane,seed in zip(quad,[mark,right]):
        h=cv2.getPerspectiveTransform(xyz,plane.astype('f'))
        ink=cv2.warpPerspective(pattern(seed),h,(640,480))
        layers.append((ink,cv2.erode(np.uint8(ink>0),np.ones((3,3),'u1'))>0))
    if flatten:
        n=axes[1]
        flat=cam["fx"]*cam["baseline_mm"]*(synth.rays(0)@n)/(p[0]@n)+cam["d_cx"]
        region=np.zeros((480,640),'u1')
        cv2.fillConvexPoly(region,cv2.convexHull(np.float32(source["left"])).astype(int),1)
        hit=region>0
    frames=[]
    for f in synth.frames(scene):
        out=f.copy()
        for (ink,mask),name in zip(layers,("left","right")):
            out[name][mask]=ink[mask]
            out["raw_"+name]=out[name]
        if flatten:
            out["disp_q"][hit]=np.rint(64*flat[hit]).astype('u2')
            out["conf"][hit]=0xc2
        out.flags.writeable=False
        frames.append(out)
    return tuple(frames),source


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cam=dict(synth.CAM)
        frames,source=render(12,1000)
        cls.gallery=[pg.enroll(frames,cls.cam,source)]

    def test_turn_and_pose(self):
        f,target=render(29,1130)
        found,info=pg.solve(f,self.cam,self.gallery)
        self.assertIn("dims",found,str((found,info)))
        self.assertLess(max(abs(np.array(found["xyz"])-target["xyz"])),12.)
        self.assertFalse(found["accuracy_verified"])
        self.assertTrue(np.allclose(found["dims"],target["dims"]))

    def test_right_eye_conflict(self):
        f,_=render(29,1130,right=881)
        decision,info=pg.solve(f,self.cam,self.gallery)
        self.assertNotIn("dims",decision)
        self.assertIn("other_eye_print",info["rejected"])

    def test_printed_panel(self):
        f,_=render(29,1130,flatten=True)
        decision,info=pg.solve(f,self.cam,self.gallery)
        self.assertNotIn("dims",decision)
        self.assertGreaterEqual(info["primary_q6"],1)

    def test_nearly_flat(self):
        x,y=np.meshgrid(np.linspace(-.2,.2,7),np.linspace(-.1,.1,5))
        r=np.column_stack([x.ravel(),y.ravel(),np.ones(x.size)])
        d=r@np.array([.2,.4,12.])
        a=(r[:16],d[:16],d[:16])
        b=(r[16:],d[16:],d[16:])
        with self.assertRaisesRegex(ValueError,"single_plane_sufficient"):
            pg._reject_flat(a,b)

    def test_templates_in_memory(self):
        with self.assertRaises(TypeError):
            pickle.dumps(self.gallery)


if __name__=="__main__":
    unittest.main()
