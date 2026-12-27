"""Contract tests independent of camera images and development labels."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import np
from geometry_v11.v20 import roof, surface_policy as policy


class PolicyTests(unittest.TestCase):
    def test_secondary_cannot_silence_a_real_veto(self):
        for reason in [
            "q6_plane_conflict",
            "clipped_stereo",
            "occluding_layer",
            "repeated_eye",
            "moved_surface",
        ]:
            primary = dict(reason=reason, model=None)
            rescue = dict(reason="missing_views", model=None)
            self.assertEqual(policy.classify(primary, rescue), reason)
            with self.assertRaises(ValueError):
                policy.classify(primary, dict(reason="ok", model={"dims": [1, 2, 3]}))
            self.assertFalse(
                policy.eligible(
                    dict(reason=reason, source="measured_floor", facets="ok"), dict(method="facets")
                )
            )

    def test_conserve_original_missing_view(self):
        self.assertEqual(
            policy.classify(
                dict(reason="missing_views", model=None), dict(reason="no_complete_pair", model=None)
            ),
            "missing_views",
        )

    def test_independent_walls_only(self):
        failed = dict(
            reason="insufficient_q6_planes",
            source="measured_floor",
            top="ok",
            facets="no_complete_pair",
        )
        self.assertFalse(policy.eligible(failed, dict(method="top")))
        self.assertTrue(policy.eligible(failed, dict(method="facets")))
        for override in (
            {"top": "unsupported"},
            {"source": "free_wall"},
            {"facets": "single_plane_explains_corner"},
        ):
            self.assertFalse(policy.eligible(dict(failed, **override), dict(method="facets")))

    def test_single_cut_rejected(self):
        points = np.mgrid[0:150:3, 0:90:3].reshape(2, -1).T
        mag = np.ones(2)
        proof = roof.footprint(np.array([0.0, 0.0, 150.0, 90.0, 0.0, 50.0]), points, mag)
        self.assertEqual(proof["cells"], 25)
        with self.assertRaisesRegex(ValueError, "truncated_roof"):
            roof.footprint(np.array([0.0, 0.0, 110.0, 90.0, 0.0, 50.0]), points, mag)

    def test_sparse_and_narrow_are_not_closed(self):
        p = np.array([0.0, 0.0, 100.0, 80.0, 0.0, 50.0])
        points = np.c_[np.arange(100), np.ones(100)]
        for mag, reason in (([1.0, 1.0], "sparse_roof"), ([1.0, 0.1], "roof_too_small")):
            with self.assertRaisesRegex(ValueError, reason):
                roof.footprint(p, points, np.array(mag))

    def test_axis_exchange(self):
        points = np.mgrid[-120:121:3, -50:51:2].reshape(2, -1).T
        for angle in (-67.0, -35.0, 0.0, 40.0, 70.0):
            c = points @ roof.axes(np.radians(angle)) + [102.0, 890.0]
            p = roof.rectangle(c, 170.0)
            np.testing.assert_allclose(sorted(p[2:4] - p[:2]), [100.0, 240.0], atol=0.3)


if __name__ == "__main__":
    unittest.main()
