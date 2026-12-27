"""Analytic projections only. No frame or calibration lookup."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"vantage"))
from test_vantage import VGA,HD,fixture,np
from geometry_v11.v20 import roof_room as room
from geometry_v11.v20.upright import window
from geometry_v11.optics.projective import Pose


def set_of(c, tilt, **kw):
    return [fixture(c,a,tilt=tilt,**kw)["corners"] for a in (32.,52.,72.)]


class Forecast(unittest.TestCase):
    def test_reproject_across_heights(self):
        for c in VGA,HD:
            boxes = set_of(c,8.,roll=1.25)
            poses = [Pose.read(p,c) for p in boxes]
            up = poses[0].axes[0]
            forecast = room.survey(boxes,c)
            self.assertFalse(forecast["metric_authorized"])
            self.assertEqual(forecast["status"],"next_setup")
            aim = forecast["suggested"]
            self.assertGreater(aim["lift_mm"],0)
            for i,p in enumerate(poses):
                xyz,a = room._setups(p.points(),up,p.center,c)
                for j,g in ((0,forecast["views"][i]),
                            (1+aim["lift_mm"]//50,aim["views"][i])):
                    # Independent exhaustive two-eye aperture enumeration.
                    scope,counts = window.support({"corners":xyz[j]},c)
                    self.assertLessEqual(g["roof_samples"],counts.get(0,0))
                    if j:
                        self.assertTrue(g["wall_samples"] and g["roof_spread"])
                        self.assertEqual(g["reason"],"covered")
                        self.assertLessEqual(g["max_delta_px"],.5)
                        self.assertAlmostEqual(aim["pitch_change_deg"],np.degrees(a[j]))
                        self.assertEqual({face.axis for face in scope.faces},{0,1,2})
                        t = Pose.read(xyz[j],c)
                        self.assertAlmostEqual(-t.points()[0]@t.axes[0],
                                                -p.points()[0]@up+aim["lift_mm"])
            self.assertEqual(boxes, set_of(c,8.,roll=1.25))

    def test_change_agrees_with_ray_intersection_in_each_eye(self):
        for c in VGA,HD:
            for roll in (0.,-3.,4.):
                p = Pose.read(fixture(c,40.,tilt=12.,roll=roll)["corners"],c)
                got = room.survey([p.points()],c)["views"][0]
                top = p.points()[1]
                n = p.axes[0]
                values = []
                for i,rx in enumerate((5.,6.)):
                    eye = np.array([i*c["baseline_mm"],0.,0.])
                    def disparity(x,y):
                        ray = np.array([x/c["fx"],y/c["fy"],1.])
                        z = (top-eye)@n / (ray@n)
                        return c["fx"]*c["baseline_mm"]/z+c["d_cx"]
                    d = disparity(0.,0.)
                    values.extend(abs(disparity(x,y)-d) for x in (-rx,rx) for y in (-5.,5.))
                self.assertAlmostEqual(got["max_delta_px"],max(values),places=10)

    def test_hidden_thin_and_covered_are_distinct(self):
        hidden = room.survey(set_of(HD,0.),HD)
        self.assertEqual({v["reason"] for v in hidden["views"]},{"hidden"})
        self.assertIsNone(hidden["views"][0]["max_delta_px"])
        json.dumps(hidden,allow_nan=False)
        self.assertIn("footprint",[v["reason"] for v in room.survey(set_of(VGA,6.),VGA)["views"]])
        self.assertIn("slope",[v["reason"] for v in room.survey(set_of(HD,8.),HD)["views"]])
        for c in VGA,HD:
            good = room.survey(set_of(c,15.),c)
            self.assertEqual(good["status"],"current")
            self.assertIsNone(good["suggested"])

    def test_unchanged_angle_does_not_imply_same_floor(self):
        x = set_of(VGA,8.)
        x[1] = np.asarray(x[1])+[0.,55.,0.]
        self.assertEqual(room.survey(x,VGA)["status"],"different_floor")

    def test_never_recommend_clipping_or_silently_scaled_calibration(self):
        p = set_of(HD,8.)
        out = room.survey([np.asarray(k)+[2000.,0.,0.] for k in p],HD)
        self.assertIsNone(out["suggested"])
        self.assertEqual(out["status"],"no_common_setup")
        for cam in (dict(HD, width=640),dict(HD,baseline_mm=0.),
                    {k:v for k,v in HD.items() if k!="height"}):
            with self.assertRaises(ValueError):
                room.survey(p,cam)
        with self.assertRaises(ValueError):
            room.survey([],HD)
        with self.assertRaises(ValueError):
            room.survey([np.asarray(p[0])[np.arange(8)^1]],HD)


if __name__=="__main__":
    unittest.main()
