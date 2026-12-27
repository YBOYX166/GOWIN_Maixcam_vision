"""Independent planar image renderer; no FPGA simulation or devices."""
from pathlib import Path
from unittest import TestCase, main
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.v20.roof_room import transfer as tr

CAM = dict(width=1280,height=720,fx=1110.,fy=1105.,cx=640.,cy=360.,d_cx=.8,baseline_mm=30.4)
cv2.setNumThreads(1)


def boxes(above=440., height=200.):
    out = []
    for i,yaw in enumerate((18,42,67)):
        theta = np.deg2rad(yaw)
        a,b = np.cos(theta),np.sin(theta)
        u = 320.*np.array([a,0,b])
        v = 190.*np.array([-b,0,a])
        base = np.array([-25.+17.*i,above,1810.+i*21.])
        corners = [base+(.5 if k&2 else -.5)*u+(.5 if k&4 else -.5)*v
                   -[0,height if k&1 else 0,0] for k in range(8)]
        out.append(dict(corners=np.asarray(corners)))
    return out


def render(true,seed,flat=False):
    rng = np.random.default_rng(seed)
    texture = np.random.default_rng(527).normal(130,42,(32,48)).clip(0,255).astype('u1')
    if flat:
        texture.fill(127)
    source = np.array([[0,0],[47,0],[47,31],[0,31]],'f')
    out = []
    for row in true:
        pair = []
        for eye in range(2):
            X = row["corners"][[1,3,7,5]]-[eye*CAM["baseline_mm"],0.,0.]
            target = X[:,:2]/X[:,2,None]*[CAM["fx"],CAM["fy"]]+[640.-eye*.8,360.]
            M = cv2.getPerspectiveTransform(source,target.astype("f"))
            img = cv2.warpPerspective(texture,M,(1280,720),borderValue=70)
            img = np.clip(img+rng.integers(-2,3,size=img.shape,dtype="i2"),0,255).astype("u1")
            img.flags.writeable = False
            pair.append(img)
        out.append(pair)
    return out


class Transfer(TestCase):
    def test_lid_height_and_fixed_footprint(self):
        for move in (2.5,-2.5):
            start = boxes()
            actual = boxes(height=200.+move)
            out = tr.propose(start,CAM,render(actual,1),render(actual,2))
            self.assertTrue(out["proposal"],out)
            self.assertFalse(out["release"] or out["metric_authorized"])
            self.assertLess(abs(out["fit"]["delta_mm"]-move),.8)
            changed = tr.raised(start,CAM,out["fit"]["delta_mm"])
            for old,new in zip(start,changed,strict=True):
                np.testing.assert_allclose(old["corners"][::2],np.asarray(new["corners"])[::2])

    def test_unprinted_and_repeated_eye_refused(self):
        blank = render(boxes(),7,flat=True)
        result = tr.propose(boxes(),CAM,blank,blank)
        self.assertEqual(result["reason"],"textureless_lid")
        data = render(boxes(),2)
        data[1][1] = data[2][0]
        self.assertEqual(tr.propose(boxes(),CAM,data,blank)["reason"],"reused_eye")

    def test_holdout_can_only_veto(self):
        a,b = render(boxes(height=202.5),7),render(boxes(height=197.5),8)
        result = tr.propose(boxes(),CAM,a,b)
        self.assertEqual(result["fit"]["reason"],"ok")
        self.assertEqual(result["fit"]["column"],result["verify"]["column"])
        self.assertFalse(result["proposal"] or result["release"])
        self.assertEqual(tr.propose(boxes(),CAM,a,a)["reason"],"reused_temporal_half")

    def test_hidden_face_and_same_yaw_fail(self):
        with self.assertRaisesRegex(ValueError,"roof_hidden"):
            tr.pose(boxes(above=120.),CAM)
        with self.assertRaisesRegex(ValueError,"ambiguous_turn"):
            tr.pose([boxes()[0]]*3,CAM)

    def test_competing_phase_and_unbounded_optimum(self):
        dummy = tr.STEPS,np.ones(200,bool),None
        hit = np.zeros((6,17))
        hit[:,7] = .94
        self.assertEqual(tr.stats(dummy,(hit,hit))["reason"],"competing_orientation")
        hit[:,0] = .98
        self.assertEqual(tr.stats(dummy,(hit,np.zeros_like(hit)))["reason"],"outside_search")


if __name__=="__main__":
    main()
