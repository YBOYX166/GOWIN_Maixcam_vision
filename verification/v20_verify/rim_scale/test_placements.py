"""Field setup with ideal cameras and mocked keyboard only."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from placements import ERR, OLD, best, camera, head_on, np, profile, q, sweep, tour

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"teammate_field_kit/v20"))
import record as form

VGA = camera("vga")
LARGE = (420, 210, 320)


class FieldAngles(unittest.TestCase):
    def test_common_stops_match_both_prompts(self):
        jobs = [(1000, (300, 150, 180))]+[(2000, (420, w, 320)) for w in (200, 210, 220)]
        widths = np.minimum.reduce([sweep(VGA, size, d) for d, size in jobs])
        self.assertEqual(best(widths), form.VIEWS)
        self.assertGreater(min(widths[list(form.VIEWS)]), 23.)
        self.assertEqual(widths[OLD[0]], 0.)
        for s in (-1, 1):
            for a, b, c in ((-ERR, ERR, -ERR), (ERR, -ERR, ERR)):
                history = []
                for y, e in zip(form.VIEWS, (a, b, c)):
                    form.angle_ok(s*(y+e), history)
                    history.append(s*(y+e))

    def test_distant_or_narrow_has_no_guarantee(self):
        self.assertIsNone(best(profile(head_on(VGA, LARGE, 3000.))))
        self.assertIsNone(best(profile(head_on(VGA, (420, 49, 320), 2000.))))
        self.assertEqual(int(np.sum(profile(head_on(VGA, LARGE, 3000.))[list(form.VIEWS)]
                                    >= q.MIN_SPAN)), 1)
        self.assertTrue(np.all(profile(head_on(camera("hd"), LARGE, 3000.))[list(form.VIEWS)]
                               >= q.MIN_SPAN))
        # Near-square fold would make 20 and 70 degrees equivalent.
        widths = np.zeros(90)
        widths[[20, 45, 70]] = 40.
        self.assertIsNotNone(best(widths))
        self.assertIsNone(best(widths, nearly=True))

    def test_negative_direction_and_path_are_binding(self):
        arc = head_on(VGA, LARGE, 2000.)
        self.assertGreater(profile(arc)[52], 22.)
        sample = tour.ZERO-int((52+ERR)/q.STEP)
        arc.witness[sample] = False
        self.assertEqual(profile(arc)[52], 0.)
        arc.witness[sample] = True
        # Lose just one half-degree position on the way to the first stop.
        arc.bad[tour.ZERO+6:] += 1
        self.assertFalse(np.any(profile(arc)[list(form.VIEWS)]))

    def test_survey_offsets_and_existing_records(self):
        for y in (*OLD, *form.VIEWS, -32, -52, -72):
            t = np.radians(y)
            read = form.parse_turn(f"xy {420*np.cos(t)} {420*np.sin(t)}", 420.)
            self.assertAlmostEqual(read, y)
        for bad in ("xy 2 3", "xy -340 240", "xy nan 42", "xy inf 34", "xy 0 420", "xy 20"):
            with self.assertRaises(ValueError):
                form.parse_turn(bad, 420.)
        for i, y in enumerate(OLD):
            form.angle_ok(y, OLD[:i])

    def test_only_accepted_observation_survives(self):
        p = {"item":"A", "tier_mm":2000, "dims_mm":LARGE}
        history = [-32.]
        with patch("builtins.input", side_effect=["52", "-40", "-76", "xy 259 -331",
                                                  "n", "xy 260 -330", "y"]), redirect_stdout(io.StringIO()):
            read = form.read_yaw(p, history)
        self.assertAlmostEqual(read, np.degrees(np.arctan2(-330, 260)))
        self.assertEqual(history, [-32.])
        with patch("builtins.input", side_effect=["60", "30.75"]), redirect_stdout(io.StringIO()):
            self.assertEqual(form.read_yaw(p, []), 30.75)
        with self.assertRaises(ValueError):
            form.read_yaw(p, [60.])


if __name__ == "__main__":
    unittest.main()
