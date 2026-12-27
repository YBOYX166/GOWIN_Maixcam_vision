"""Competing plane counterexamples. Does not import the hardware receiver."""
import unittest
import dev_roll as d
from test_wall_groups import ScenePoints
import remote_eligibility as option
from geometry_v11.v19 import discover_planes as walls

np = d.np


def query(scene):
    uv, rays, depth, original, ev, cam = scene.build()
    return option.certify(walls.partition, (original, uv, rays, depth, ev, cam), {})


class Checks(unittest.TestCase):
    def test_distant_preserves_original_hypotheses(self):
        s = ScenePoints()
        s.fold(one=True)
        s.slab()
        (n, walls_), exclusions = query(s)
        self.assertEqual((n, len(walls_), len(exclusions)), (122, 2, 1))
        self.assertEqual(len(exclusions[0]), 10)

    def test_cannot_hide_a_feasible_pair(self):
        s = ScenePoints()
        s.fold()
        s.slab()
        with self.assertRaisesRegex(ValueError, "original_pair"):
            query(s)

    def test_valid_components_are_not_failure(self):
        s = ScenePoints()
        s.fold(one=True)
        s.slab(weak=False)
        with self.assertRaisesRegex(ValueError, "no_disjoint_failure"):
            query(s)

    def test_foreground_cannot_be_excluded(self):
        s = ScenePoints()
        s.fold(one=True)
        s.slab(z=560.)
        with self.assertRaisesRegex(ValueError, "unseparated_depth"):
            query(s)

    def test_final_extent_veto(self):
        s = ScenePoints()
        s.fold(one=True)
        s.slab()
        (_, original), hidden = query(s)
        option.verify_bounds(original[0].xyz[:8], hidden, s.cam)
        corners = original[0].xyz[:8].copy()
        corners[0] = hidden[0][0] / 3.
        with self.assertRaisesRegex(ValueError, "overlapping_context"):
            option.verify_bounds(corners, hidden, s.cam)

    def test_full_control_context(self):
        t = dict(floor_observed=False, floor_error="weak_floor_consensus",
                 walls_error="unstable_wall", motion=0.)
        for changes in (dict(motion=2.), dict(zones={}), dict(walls_error="unresolved_uprights"),
                        dict(floor_observed=True), dict(floor_error="wall_or_ceiling")):
            with self.assertRaisesRegex(ValueError, "not_static_wall_failure"):
                option.nominate(None, (), None, (), None, t | changes, [], None, {})


if __name__ == "__main__":
    unittest.main()
