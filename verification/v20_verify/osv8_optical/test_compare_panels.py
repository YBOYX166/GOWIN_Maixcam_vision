"""Small fixtures only. Never render the ten full sets or load calibration."""
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

if __package__:
    from . import compare_panels as run
    from .test_compare_prints import pixels, report
else:
    import compare_panels as run
    from test_compare_prints import pixels, report

base, walk = run.base, run.walk


class PanelComparison(unittest.TestCase):
    def test_panel_only_and_angular_denominators(self):
        rect, valid = pixels()
        calls = []

        def inspector(two_halves, mask):
            self.assertIs(two_halves, rect)
            self.assertIs(mask, valid)
            calls.append(True)
            return report((False, True, False))

        with patch.object(walk.grid, "_camera", return_value={}), \
             patch.object(walk.grid.cp, "validated_camera"), patch.object(walk, "Eye"), \
             patch.object(base, "_render", return_value=object()) as render, \
             patch.object(walk.intake.reader, "corrected", return_value=(rect, valid)), \
             patch.object(run.panel_links, "inspect_panels", inspector), \
             patch.object(base.prints, "inspect_prints", side_effect=AssertionError("native")), \
             patch.object(base.affine_loops, "inspect_affine", side_effect=AssertionError("affine")), \
             patch.object(walk.grid, "bind", side_effect=AssertionError("model")), \
             patch.object(run.gc, "collect") as release, redirect_stderr(StringIO()):
            result = run.main([])
        self.assertEqual([call.args[2:] for call in render.call_args_list],
                         [(tier, case) for tier in base.TIERS for case in base.CASES])
        self.assertEqual((len(calls), release.call_count), (10, 10))
        self.assertEqual(result["normal"]["by_turn"],
                         [dict(turn_deg=20., attempted_pairs=4, supported_pairs=0),
                          dict(turn_deg=40., attempted_pairs=2, supported_pairs=2)])
        self.assertEqual(result["identity_counterexamples"]["attempted_pairs"], 6)
        self.assertEqual(result["no_common_print"]["attempted_pairs"], 18)
        self.assertEqual(result["no_common_print"]["supported_pairs"], 6)
        self.assertFalse(result["model_replayed"] or result["identity_verified"])

    def test_mutating_even_one_pixel_rejects_the_comparison(self):
        rect, valid = pixels()

        def changed(x, _):
            x.flags.writeable = True
            x.flat[0] += 1
            x.flags.writeable = False
            return report()

        with patch.object(base, "_render", return_value=object()), \
             patch.object(walk.intake.reader, "corrected", return_value=(rect, valid)), \
             patch.object(run.panel_links, "inspect_panels", changed), \
             self.assertRaisesRegex(ValueError, "inspector_changed_pixels"):
            run._one({}, (), 1000, "normal")


if __name__ == "__main__":
    unittest.main()
