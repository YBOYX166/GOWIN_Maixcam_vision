"""Check the wide arc against independent, one-step projections at each stop."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"vantage"))
from test_vantage import VGA, HD, fixture
from geometry_v11.v20 import tour, vantage, multiview
from geometry_v11.optics.projective import Pose
from geometry_v11.quality import pose_advice as q, replicate


def sample(corners,cam):
    p = Pose.read(corners,cam)
    order = [1,2,0] if p.side[1]>=p.side[2] else [2,1,0]
    v = p.center - [cam["baseline_mm"]*.5,0.,0.]
    return replicate.Measurement(tuple(p.side[order]),tuple(abs(p.axes[order]@v)/np.linalg.norm(v)),
                                 np.linalg.norm(v))


def rotate(corners,cam,k):
    p = Pose.read(corners,cam)
    return p.center+q.turn(p.points()-p.center, p.axes[0])[q.LIMIT+k]


def index(cue):
    turn = cue["angle_deg"]*(1 if cue["away"]=="right" else -1)
    return tour.COMMANDS.tolist().index(turn)


class Angles(unittest.TestCase):
    def check_command(self, pts, cam, visits, command):
        safe,sign,span,*_ = q.sweep(pts,cam,visits)
        radius = tour.DELTA[command]+tour.HAND
        sel = radius+q.LIMIT
        self.assertTrue(safe[sel].all() and sign[sel].all())
        self.assertGreaterEqual(span[sel].min(),22.)
        pose = Pose.read(pts,cam)
        path = pose.center+q.turn(pose.points()-pose.center,pose.axes[0])
        for j in sel:
            p = path[j]
            multiview.novelty(visits,sample(p,cam))
            base = vantage.b.Pose.read(dict(corners=p),cam)
            for k in (0,1):
                row = vantage._extent(base,cam,k,pad=.5)
                self.assertTrue(row["sufficient"],row)
        return span[sel].min()

    def test_full_route_both_hand_errors(self):
        for cam, z in ((VGA,1100.),(HD,2200.)):
            pts = fixture(cam,15.,depth=z)["corners"]
            order = [sample(pts,cam)]
            arc = tour.Arc(pts,cam,order)
            cue = tour.plan(pts,cam,order)
            self.assertTrue(cue["future_opening"])
            first = index(cue)
            w = self.check_command(pts,cam,order,first)
            self.assertEqual(int(w),cue["min_face_px"])
            steps = tour.DELTA[first]+tour.HAND
            options, _ = arc.options(tour.ZERO+steps)
            lower = np.inf
            for step,row in zip(steps,options):
                now = rotate(pts,cam,step)
                new = order+[sample(now,cam)]
                a, b = cue["bearing_window_deg"]
                self.assertLessEqual(a-1.e-9,multiview.bearing(new[-1]))
                self.assertGreaterEqual(b+1.e-9,multiview.bearing(new[-1]))
                self.assertGreaterEqual(row.max(),22.)
                w = self.check_command(now,cam,new,int(row.argmax()))
                self.assertAlmostEqual(row.max(),w,places=6)
                lower = min(lower,w)
                if abs(step-tour.DELTA[first]) in (0,tour.R):
                    second = tour.plan(now,cam,new)
                    self.assertFalse(second["future_opening"])
                    self.assertEqual(second["min_face_px"],int(w))
            self.assertEqual(cue["third_min_face_px"],int(lower))

    def test_asymmetric_roll_and_depth_limits(self):
        for cam,z,angle,x,roll in ((VGA,920.,-38.,-61.,11.), (HD,1800.,46.,-210.,-6.),
                                  (VGA,1400.,40.,300.,-7.), (HD,3400.,-43.,77.,12.)):
            pts = fixture(cam,angle,depth=z,x=x,roll=roll)["corners"]
            previous = [sample(pts,cam)]
            arc = tour.Arc(pts,cam,previous)
            w = arc.choices()[0]
            for i in np.flatnonzero(w):
                self.assertAlmostEqual(w[i],self.check_command(pts,cam,previous,i),places=6)
            cue = tour.plan(pts,cam,previous)
            if cue:
                self.assertFalse(cue["accuracy_verified"])
                self.assertTrue(cue["simulated"] and cue["support_checked"])
                self.assertNotIn("dims",cue)
            else:
                self.assertFalse(w.any())
        pts = np.asarray(fixture(VGA,45.,depth=920.)["corners"])+[1200.,0.,0.]
        with self.assertRaisesRegex(ValueError,"clipped_stereo"):
            tour.plan(pts,VGA,[sample(pts,VGA)])
        close = dict(HD,baseline_mm=82.)
        pts = fixture(close,45.,depth=1100.)["corners"]
        self.assertIsNone(tour.plan(pts,close,[sample(pts,close)]))

    def test_square_not_relabelled_and_no_guarantee_on_partial(self):
        pts = fixture(HD,25.,depth=2200.,width=418.)["corners"]
        item = sample(pts,HD)
        arc = tour.Arc(pts,HD,[item])
        self.assertTrue(arc.nearly)
        self.assertLess(arc.gap(32.,58.),1.e-6)
        _,_,future = arc.choices()
        self.assertFalse(future.any())
        for prior in ([], [item,item], [item]*3):
            with self.assertRaises(ValueError):
                tour.plan(pts,HD,prior)
        with self.assertRaisesRegex(ValueError,"unsupported_size"):
            tour.plan(pts,dict(HD,width=960),[item])

    def test_cannot_confirm_by_footprint_alone(self):
        pts = fixture(VGA,31.,width=48.,depth=1600.)["corners"]
        meas = sample(pts,VGA)
        self.assertIsNone(tour.plan(pts,VGA,[meas]))

    def test_corridor_is_one_monotone_interval(self):
        yaw = np.linspace(32.,42.,len(tour.HAND))
        routes = np.full(len(yaw),40.)
        self.assertIsNone(tour._corridor(yaw,routes))
        routes[10] = 0.
        self.assertIsNone(tour._corridor(yaw,routes))
        routes[10:13] = 40.
        routes[13:] = 0.
        self.assertEqual(tour._corridor(yaw,routes)[1],[33,37])
        self.assertEqual(tour._corridor(yaw[::-1],routes[::-1])[1],[33,37])
        self.assertIsNone(tour._corridor(abs(yaw-38.),routes))

    def test_optional_aim_cannot_displace_a_wider_view(self):
        pts = fixture(HD,34.,depth=2100.)["corners"]
        arc = tour.Arc(pts,HD,[sample(pts,HD)])
        widths, sep, routes = arc.routes()
        # Isolate the ranking rule with one hospitable but narrow window.
        wide,thin = (tour.COMMANDS.tolist().index(a) for a in (29,23))
        widths[:] = 0.
        widths[wide],widths[thin] = 70.,26.
        sep[:] = 20.
        routes[:] = 0.
        routes[thin,:14] = 55.
        arc.routes = lambda: (widths,sep,routes)
        self.assertEqual(tour._recommend(arc)["angle_deg"],29)
        alt = tour._recommend(arc,prefer_corridor=True)
        self.assertEqual(alt["angle_deg"],23)
        self.assertIsNone(alt["third_min_face_px"])
        self.assertFalse(alt["future_opening"])
        self.assertIsNotNone(alt["aim_deg"])
        routes[thin,:] = 55.
        full = tour._recommend(arc)
        self.assertTrue(full["future_opening"])
        self.assertEqual(full["angle_deg"],23)
        self.assertIsNone(full["aim_deg"])


if __name__ == "__main__":
    unittest.main()
