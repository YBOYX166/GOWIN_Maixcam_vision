"""Check signed turns, exact landing bands, blind directions and server ownership."""

import json
from pathlib import Path
import sys
import unittest

VERIFY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VERIFY / "v19_verify"))
from test_repeat_projection import CAM, pose, report, repeated
from geometry_v11.v20 import aimed, tour
from geometry_v11.quality import pose_advice as q

sys.path.insert(0, str(VERIFY / "v20_verify" / "tour"))
from test_arc import sample, rotate


def take(before, n, angle, x=15.0, swapped=False):
    station = "aimed" if before is None else before.token
    return repeated.Series.add(before, station, report(n, pose(angle, x=x, swapped=swapped)), 1, float(n))


class Feedback(unittest.TestCase):
    def test_refuse_wrong_or_unreachable_stops(self):
        for yaw, why in ((0.0, "aim_two_walls"), (15.0, "aim_two_walls"), (40.0, "aim_no_route")):
            with self.assertRaisesRegex(ValueError, why):
                take(None, 1, yaw)
        old, ack = take(None, 1, 27.0)
        self.assertEqual((old.target.turn, old.target.tolerance), (40, 2))
        self.assertNotIn("corners", json.dumps(ack))
        self.assertIsNotNone(ack["next_view"]["third_min_face_px"])
        # Mutating the client's target does not change the server state.
        ack["next_view"].update(away="left", angle_deg=16, tolerance_deg=80)
        for wrong in (43.0, -67.0, 64.9, 69.1):
            with self.assertRaisesRegex(ValueError, "aim_turn"):
                take(old, 2, wrong)
        # A translation changes the observed side ratio, despite a correct turn.
        with self.assertRaisesRegex(ValueError, "aim_bearing"):
            take(old, 2, 67.0, x=100.0)
        mid, ack = take(old, 2, 67.0, swapped=True)
        self.assertEqual(ack["total"], 2)
        with self.assertRaisesRegex(ValueError, "expired_series"):
            repeated.Series.add(mid, old.token, report(3, pose(47.0, x=15.0)), 1, 3.0)
        end, ack = take(mid, 3, 47.0)
        self.assertIsNone(end)
        self.assertFalse(ack["accuracy_verified"])
        self.assertTrue(ack["feedback"] and ack["summary"]["show_model"])

    def test_axis_orientation_and_mirror(self):
        a = pose(27.0, x=15.0)
        b = pose(67.0, x=15.0, swapped=True)
        self.assertAlmostEqual(aimed.delta(a, b, CAM), 40.0)
        self.assertAlmostEqual(aimed.delta(b, a, CAM), -40.0)
        for corner in (2, 4, 6):
            self.assertAlmostEqual(aimed.delta(a, b[[i ^ corner for i in range(8)]], CAM), 40.0)
        self.assertNotEqual(aimed.delta(a, pose(-67.0, x=15.0), CAM), 40.0)
        # Signed long axes cannot distinguish 180-degree relabelling.
        self.assertAlmostEqual(aimed.delta(a, pose(207.0, x=15.0), CAM), 0.0)
        self.assertAlmostEqual(aimed.delta(pose(20.0, length=150.0), pose(110.0, length=150.0), CAM), 0.0)

    def test_all_feedback_grid_landings_are_admissible(self):
        # Independently rotate box corners, recompute image projections and
        # test the server gate at each landing. Do not reuse Arc's cached yaw.
        for cam, yaw, z in (
            (CAM, 27.0, 950.0),
            (dict(CAM, width=1280, height=720, fx=1230.0, fy=1220.0, cx=638.0, cy=362.0), 27.0, 1900.0),
        ):
            start = pose(yaw, x=15.0, z=z)
            history = [sample(start, cam)]
            aimed.check_view(start, cam, history[-1])
            first = aimed.plan(start, cam, history)
            self.assertIsNotNone(first)
            for p in self.landings(first, start, cam, history):
                second = history + [sample(p, cam)]
                target = aimed.plan(p, cam, second)
                self.assertIsNotNone(target)
                self.assertGreaterEqual(
                    target.face_px, first.final_px if target.tolerance == first.tolerance else 22
                )
                self.assertGreater(len(list(self.landings(target, p, cam, second))), 0)

    def landings(self, target, origin, cam, previous):
        low = round((target.turn - target.tolerance) / q.STEP)
        high = round((target.turn + target.tolerance) / q.STEP)
        for k in range(low, high + 1):
            p = rotate(origin, cam, k)
            observed = sample(p, cam)
            aimed.mv.novelty(previous, observed)
            target.check(origin, p, observed, cam)
            self.assertTrue(aimed.check_view(p, cam, observed)["sufficient"])
            yield p

    def test_legacy_manual_still_allows_single_wall(self):
        obs = report(1, pose(0.0))
        state, r = repeated.Series.add(None, "start", obs, 1, 0.0)
        self.assertIsNone(state.target)
        self.assertNotIn("feedback", r)
        self.assertFalse(r["accuracy_verified"])
        with self.assertRaisesRegex(ValueError, "invalid_turn_tolerance"):
            tour.Arc(obs["box"]["corners"], CAM, [state.visits[0].shape]).routes(radius=0)


if __name__ == "__main__":
    unittest.main()
