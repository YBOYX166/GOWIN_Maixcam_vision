"""Registered stationary observations, including a first automatic visit."""
from copy import deepcopy
from unittest import main, TestCase
from unittest.mock import patch
import zlib

from test_stationary import burst, image, owner, exposure_trigger, repeated
from test_local_live import Rays, grid
from geometry_v11.studio import high_exposure


def changed(frames, region):
    head = frames[0]
    copy = image(head["raw"]).copy()
    for key in ("raw_left", "left"):
        copy[key][region] ^= 255
    raw = copy.tobytes()
    altered = dict(head, raw=raw, crc32=zlib.crc32(raw),
                   **{k: copy[k] for k in copy.dtype.names})
    return (altered, *frames[1:])


class Guided(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = tuple(burst())
        cls.remote = changed(cls.frames, (slice(44, 62), slice(45, 63)))

    def setUp(self):
        unit = owner()
        unit.auto.rays = Rays(grid())
        unit.auto.auto_scope = True
        self.desk = exposure_trigger.Trigger(unit)
        self.desk.recover_loss = True
        self.addCleanup(self.desk.close)

    def test_global_and_isolated_distractor(self):
        for frames, policy in [(self.frames, "whole_frame"), (self.remote, "two_walls")]:
            result = self.desk._evaluate("measure", 4, frames, "fresh")[0]
            self.assertEqual(result["outcome"], "solid", result["evidence"])
            self.assertEqual(result["evidence"]["support_policy"], policy)
            self.assertEqual(result["motion"] > 1., policy == "two_walls")
            visit = repeated.Visit.from_report(result, 4)
            self.assertEqual(visit.last["id"], 108)
            if policy == "two_walls":
                for k, val in (("exterior", []), ("support_policy", "whole_frame"),
                               ("floor_observed", False), ("motion", .1),
                               ("facets", "unobserved"), ("perimeter", {})):
                    bad = deepcopy(result)
                    bad["evidence"][k] = val
                    with self.subTest(key=k), self.assertRaises(ValueError):
                        repeated.Visit.from_report(bad, 4)

    def test_legacy_and_compare_do_not_gain_a_local_path(self):
        with self.assertRaisesRegex(ValueError, "moved_surface"):
            high_exposure.evaluate(self.desk, "measure", 3, self.remote, "compare", comparison=[])
        for mode in ("first", "reference"):
            with self.assertRaisesRegex(ValueError, "moved_surface"):
                self.desk._evaluate(mode, 4, self.remote, "old")
        self.desk.stream.auto.auto_scope = False
        with self.assertRaisesRegex(ValueError, "moved_surface"):
            self.desk._evaluate("measure", 4, self.remote, "old")

    def test_active_reference_requires_full_scene(self):
        with patch.object(self.desk.reference, "active", return_value=True):
            with self.assertRaisesRegex(ValueError, "moved_surface"):
                self.desk._evaluate("measure", 4, self.remote, "ref")

    def test_object_motion_cannot_offer_a_single_face(self):
        blocked = changed(self.frames, (slice(160, 330), slice(180, 430)))
        with patch.object(high_exposure, "face8", side_effect=AssertionError("retry")):
            with self.assertRaisesRegex(ValueError, "moved_surface"):
                self.desk._evaluate("measure", 4, blocked, "moving")


if __name__ == "__main__":
    main()
