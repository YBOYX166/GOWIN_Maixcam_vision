"""Deterministic ray and segment checks. No imagery, field data or hardware."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"software"/"host_pc"))
from geometry_v11.v20 import ground_horizon as audit
from geometry_v11.v20.ground_horizon import optics

CAM = dict(fx=700.,fy=690.,cx=635.,cy=350.,width=1280,height=720,d_cx=1.25,baseline_mm=30.)
G = np.array([.018,1.,.32])
V = np.array([-1.35,-G[2]+1.35*G[0],1.])


def lines(eye=0):
    center = np.array([CAM["cx"]-eye*CAM["d_cx"],CAM["cy"]])
    focal = np.array([CAM["fx"],CAM["fy"]])
    vertical = center+focal*G[:2]/G[2]
    across = center+focal*V[:2]
    segments = []
    for x in (80,240,360,470,740,880,1030,1200):
        start = np.array([x,62.])
        end = start+(vertical-start)*(598./(vertical[1]-62.))
        segments.append([start,end])
    for y in (147,179,206,234,260,285,325,363):
        start = np.array([420.,y])
        end = start+(across-start)*(760./(across[0]-420.))
        segments.append([start,end])
    return np.asarray(segments)


def plane(bias=0.,quantize=False):
    y,x = np.mgrid[0:18,0:22]
    rays = np.column_stack((np.linspace(-.6,.6,22)[x.ravel()],
                           np.linspace(.01,.48,18)[y.ravel()],np.ones(x.size)))
    d = rays@(G*40.)+bias
    if quantize:
        d = np.rint((d+CAM["d_cx"])*64.)/64.-CAM["d_cx"]
    measured = np.linalg.lstsq(rays,d,rcond=None)[0]
    return audit.plane_from_points(rays,d,measured,.04,((x+y)%2).ravel())


def direction(eye=0):
    data = lines(eye)
    return tuple(optics.fit(data,CAM,eye,mode) for mode in audit.MODES)


class Ground(unittest.TestCase):
    def test_both_cameras_and_independent_orthogonal_families(self):
        for eye in (0,1):
            a,b = direction(eye)
            np.testing.assert_allclose(a.direction,G,atol=1.e-10)
            np.testing.assert_allclose(b.direction,V,atol=1.e-10)
            self.assertFalse(set(a.ids)&set(b.ids))
            self.assertEqual((len(a.ids),len(b.ids)),(8,8))
            audit.challenge(plane(),a,b)

    def test_known_offsets_no_height_input(self):
        for offset in (-.20,0.,.20):
            readings = []
            for quantized in (False,True):
                floor = plane(offset,quantized)
                for eye in (0,1):
                    a,b = direction(eye)
                    audit.challenge(floor,a,b)
                    item = {v.mode:audit.observe(floor,v) for v in (a,b)}
                    for v in item.values():
                        self.assertAlmostEqual(v.offset,offset,delta=.004)
                        self.assertLess(v.sensitivity,audit.LIMIT_PX)
                    readings.append(item)
            result = audit.consensus(readings)
            self.assertAlmostEqual(result["offset_px"],offset,delta=.004)
            self.assertFalse(result["accuracy_verified"] or result["metric_authorized"]
                             or result["publishable"])

    def test_insufficient_independent_segments_and_unobservable_shift(self):
        with self.assertRaisesRegex(ValueError,"sparse_background_lines"):
            optics.fit(lines()[:3],CAM,0,"vertical")
        parallel = lines()[8:]
        parallel[:,1,1] = parallel[:,0,1]
        with self.assertRaisesRegex(ValueError,"no_vanishing_consensus"):
            optics.fit(parallel,CAM,0,"horizontal")
        _,b = direction()
        with self.assertRaisesRegex(ValueError,"infinite_horizontal"):
            audit.observe(plane(),replace(b,direction=np.array([1.,0.,0.])))

    def test_exclude_contradictory_or_shared_witnesses(self):
        p = plane()
        a,b = direction()
        with self.assertRaisesRegex(ValueError,"overlapping_lines"):
            audit.challenge(p,a,replace(b,ids=a.ids))
        with self.assertRaisesRegex(ValueError,"incompatible_roll"):
            audit.challenge(p,replace(a,direction=a.direction+[.05,0.,0.]),b)
        with self.assertRaisesRegex(ValueError,"nonorthogonal_directions"):
            audit.challenge(p,a,replace(b,direction=b.direction+[0.,.06,0.]))

    def test_one_outlier_never_averaged_away(self):
        ok = {k:audit.Estimate(0.,.01,.01) for k in audit.MODES}
        with self.assertRaisesRegex(ValueError,"incomplete_readings"):
            audit.consensus([ok]*3)
        for change,reason in ((dict(offset=.2),"temporal_or_optical_disagreement"),
                              (dict(sensitivity=.11),"weak_leverage"),
                              (dict(split_delta=.11),"floor_split_disagreement")):
            other = dict(ok,vertical=replace(ok["vertical"],**change))
            with self.assertRaisesRegex(ValueError,reason):
                audit.consensus([ok,ok,ok,other])

    def test_degenerate_floor(self):
        with self.assertRaisesRegex(ValueError,"weak_ground"):
            audit.plane_from_points(np.ones((70,3)),np.ones(70),np.array([0.,1.,0.]),
                                    .1,np.arange(70)%2)

    def test_short_converging_lines_lack_leverage(self):
        strong = lines()[:8]
        weak = strong.copy()
        weak[:,:] = strong.mean(1)[:,None]+.18*(strong-strong.mean(1)[:,None])
        a = audit.observe(plane(),optics.fit(strong,CAM,0,"vertical"))
        b = audit.observe(plane(),optics.fit(weak,CAM,0,"vertical"))
        self.assertGreater(b.sensitivity,4.*a.sensitivity)


if __name__=="__main__":
    unittest.main()
