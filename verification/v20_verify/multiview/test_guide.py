"""Guided, same-object three-view receipts. No device or recorded images."""
from copy import deepcopy
import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v19_verify"))
from test_repeat_projection import pose, report, CAM, DIMS, repeated, np
from geometry_v11.v20 import multiview as mv
from geometry_v11.quality import replicate
import estimators


def add(state, n, angle, **kwargs):
    return repeated.Series.add(state, "guided" if state is None else state.token,
                               report(n, pose(angle, **kwargs)), 1, float(n))


class Guided(unittest.TestCase):
    def test_controller(self):
        records, state = [], None
        for n, a in enumerate((15.,40.,65.),1):
            obs = report(n, pose(a))
            obs["request"] = "trial"+str(n)
            state, receipt = repeated.Series.add(state, "guided" if not state else state.token,
                                                  obs, 1, float(n))
            records.append(dict(m=obs,receipt=receipt))
        # Retain the original free-turn receipts for the legacy display.
        # For the feedback flow use three independently remeasured poses.
        guided, state = [], None
        for n, a in enumerate((27.,67.,47.),1):
            obs = report(n, pose(a,x=15.,swapped=n==2))
            obs["request"] = "aim"+str(n)
            state, receipt = repeated.Series.add(state, "aimed" if not state else state.token,
                                                obs, 1, float(n))
            guided.append(dict(m=obs,receipt=receipt))
        controls = [dict(m=report(4,pose(a,x=15.))) for a in (0.,43.,-67.,27.)]
        # A certified box cannot be clipped. Corrupt a browser fixture only.
        controls[-1]["m"]["box"]["corners"] = pose(27., x=-330.).tolist()
        data = dict(legacy=records, turns=guided, controls=controls)
        subprocess.run(["node", str(Path(__file__).with_name("test_turn_ui.cjs"))],
                       input=json.dumps(data,allow_nan=False).encode(), check=True, timeout=10)

    def test_complete(self):
        state = None
        for n, angle in enumerate((15.,40.,65.),1):
            state, info = add(state, n, angle, swapped=n==2)
            self.assertEqual(info["total"], n)
            self.assertTrue(info["guided"])
            self.assertEqual(len(info["wall_coverage"]), n)
            for diagnostic in info["wall_coverage"]:
                self.assertTrue(diagnostic["diagnostic_only"])
                self.assertFalse(diagnostic["verified_depth"])
                self.assertTrue(0. <= diagnostic["min_fraction"] <= 1.)
            self.assertNotIn("corners", json.dumps(info,allow_nan=False))
            self.assertFalse(info["accuracy_verified"])
            if n<3:
                self.assertNotIn("summary", info)
                self.assertNotIn("next_setup", info)
                self.assertTrue(info["next_view"]["simulated"])
                self.assertTrue(info["next_view"]["support_checked"])
                a, b = info["next_view"]["bearing_window_deg"]
                self.assertTrue(0 <= a < b <= 90)
                self.assertEqual(info["next_view"]["future_opening"], n == 1)
        self.assertIsNone(state)
        self.assertTrue(info["summary"]["show_model"])
        self.assertTrue(info["summary"]["aspect_check"]["diagnostic_only"])
        self.assertFalse(info["next_setup"]["metric_authorized"])
        self.assertFalse(info["next_setup"]["accuracy_verified"])
        self.assertEqual(len(info["next_setup"]["views"]),3)
        self.assertNotIn("xyz", info["summary"])
        self.assertNotIn("rig_range_mm", info["summary"])
        np.testing.assert_allclose(info["summary"]["median_mm"], DIMS)

    def test_identity_and_stale_evidence(self):
        s, _ = add(None, 1, 25.)
        for other in (24.,27.,-25.):
            with self.assertRaisesRegex(ValueError, "repeat_bearing"):
                add(s, 2, other)
        with self.assertRaisesRegex(ValueError,"different_shapes"):
            add(s, 2, 55., length=350.)
        for r in (report(1,pose(55.)),report(2,pose(55.),False)):
            with self.assertRaises(ValueError):
                repeated.Series.add(s,s.token,r,1,5.)
        r = report(2,pose(55.))
        for key in ("epoch","cal","generation","capture_class"):
            other = deepcopy(r)
            for f in other["frames"]:
                f[key]+=1
            with self.assertRaises(ValueError):
                repeated.Series.add(s,s.token,other,1,5.)
        with self.assertRaises(ValueError):
            repeated.Series.add(s,s.token,r,1,185.)
        s2, _ = add(s, 2, 55.)
        with self.assertRaisesRegex(ValueError,"expired_series"):
            repeated.Series.add(s2,s.token,report(3,pose(8.)),1,7.)

    def test_shape_and_nearly_square(self):
        def ray(angle):
            a=np.deg2rad(angle)
            return replicate.Measurement((150.,148.,80.),(np.sin(a),np.cos(a),0.),950.)
        with self.assertRaisesRegex(ValueError,"repeat_bearing"):
            mv.novelty([ray(30.)],ray(60.))
        x = np.array([[312.,130.,201.],[310.,126.,206.],[315.,132.,203.]])
        y = estimators.estimate(x, np.full_like(x,60.))["contrast"]
        np.testing.assert_allclose(mv.contrast(x), y)
        np.testing.assert_allclose(mv.contrast(x[::-1]*1.1), np.array(y)*1.1)

    def test_hd_aperture(self):
        high = dict(CAM, width=1280, height=720, fx=1040., fy=1050., cx=639., cy=359.)
        for a in (15.,35.,65.):
            corners=pose(a, x=130., z=1100.)
            source = repeated.Visit.from_report(report(1,corners), 1)
            plan = mv.plan(corners,high,[source.shape])
            self.assertTrue(plan and plan["min_face_px"]>=22)
            self.assertGreaterEqual(plan["separation_deg"],15)


if __name__=="__main__":
    unittest.main()
