"""Operator-requested local inspection, entirely synthetic VGA/native fixtures."""
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch
import json
import zlib

from test_stationary import CAM, burst, image, d, owner, dashboard, exposure_trigger, repeated
from test_auto_v19 import grid
from geometry_v11.quality.scoped_motion import Rays, Zones
from geometry_v11.v20.reentry import exterior, ground, isolation, stationary
from geometry_v11.v20.turn_compare.station import CompareTrigger

np = d.np


def desk():
    t = CompareTrigger(owner())
    t.recover_loss = True
    t.stream.auto.rays = Rays(grid())
    return t


def change_eye(f, key, x, y, w=18, h=18):
    a = image(f["raw"]).copy()
    a[key][y:y+h, x:x+w] ^= 255
    payload = a.tobytes()
    return dict(f, raw=payload, crc32=zlib.crc32(payload), **{k: a[k] for k in a.dtype.names})


class Local(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = list(burst())

    def test_capability_requires_split_and_registration(self):
        t = desk()
        self.addCleanup(t.close)
        self.assertTrue(t.supports_target())
        for obj, field in ((t, "recover_loss"), (t.stream.auto, "temporal_guard"),
                           (t.stream.auto, "open_faces"), (t.stream, "_registered")):
            with patch.object(obj, field, False):
                self.assertFalse(t.supports_target())
                with self.assertRaisesRegex(ValueError, "local_measure_only"):
                    t._evaluate("target", 1, self.batch, "disabled")

    def test_verified_observation_has_no_series_or_live_privileges(self):
        t = desk()
        self.addCleanup(t.close)
        data = [image(f["raw"]) for f in self.batch]
        key = d.digest(data)
        out, first, ref = t._evaluate("target", 1, self.batch, "one")
        public = json.loads(dashboard.encode(out))
        self.assertIsNone(first)
        self.assertIsNone(ref)
        self.assertFalse(public["live"] or public["accuracy_verified"])
        self.assertEqual(public["outcome"], "solid", public["evidence"])
        self.assertTrue(np.allclose(public["box"]["dims"], [315, 137, 166], rtol=.05))
        self.assertEqual(key, d.digest(data))
        with self.assertRaisesRegex(ValueError, "static_measurement_required"):
            repeated.Visit.from_report(public, 1)

    def test_target_rejects_bad_identity_and_frozen_eye(self):
        t = desk()
        self.addCleanup(t.close)
        bad = list(self.batch)
        bad[-1] = dict(bad[-1], crc32=0)
        with self.assertRaisesRegex(ValueError, "invalid_frame"):
            t._evaluate("target", 1, bad, "bad")
        a = image(self.batch[-1]["raw"]).copy()
        a["raw_right"] = image(self.batch[0]["raw"])["raw_right"]
        payload = a.tobytes()
        bad[-1] = dict(bad[-1], raw=payload, crc32=zlib.crc32(payload))
        with self.assertRaisesRegex(ValueError, "repeated_eye"):
            t._evaluate("target", 1, bad, "bad")

    def test_remote_patch_is_excluded_not_synthesized(self):
        t = desk()
        self.addCleanup(t.close)
        changed = [change_eye(self.batch[0], "raw_left", 45, 44)] + self.batch[1:]
        with self.assertRaisesRegex(ValueError, "moved_surface"):
            t._evaluate("measure", 1, changed, "whole")
        out, _, _ = t._evaluate("target", 1, changed, "local")
        self.assertEqual(out["evidence"]["scope"], "local")
        self.assertGreater(out["evidence"]["exclusion"]["excluded"], 0)
        self.assertEqual(out["outcome"], "solid", out["evidence"])

    def test_motion_in_either_eye_is_a_veto(self):
        t = desk()
        self.addCleanup(t.close)
        for key in ("raw_left", "raw_right"):
            changed = [change_eye(self.batch[0], key, 310, 230)] + self.batch[1:]
            with self.assertRaisesRegex(ValueError, "moved_surface"):
                t._evaluate("target", 1, changed, "bad")

    def test_independent_regions_and_partial_overlap(self):
        mask = np.zeros((480, 640), dtype=bool)
        mask[120:150, 30:60] = True
        zones = Zones(8., 1., mask)

        def hull(x, disparity=12):
            p = np.array([[x, 100], [x+120, 100], [x+120, 240], [x, 240]]*2)
            return dict(left=p, right=p-[disparity, 0]), {}

        moving, still = hull(35), hull(250)
        fits = isolation.stationary_hits([moving, still], zones, {})
        self.assertIs(fits[0], still)
        self.assertEqual(len(fits), 1)
        with self.assertRaisesRegex(ValueError, "overlapping_motion"):
            isolation.stationary_hits([moving, hull(170, 60)], zones, {})
        with self.assertRaisesRegex(ValueError, "motion_at_object"):
            isolation.stationary_hits([moving], zones, {})
        with self.assertRaisesRegex(ValueError, "clipped_hull"):
            isolation.stationary_hits([hull(8)], Zones(6., 1., np.zeros_like(mask)), {})

    def test_inside_stripe_and_missing_returns_are_not_background(self):
        half = dict(covered=8, separated=8)
        ok = dict(halves=[half]*2)
        for bad, msg in [(dict(covered=8, separated=2), "unverified_contour"),
                         (dict(covered=0, separated=0), "unobserved_background")]:
            with self.assertRaisesRegex(ValueError, msg):
                exterior.verify([ok, dict(halves=[half, bad])])

    def test_split_ground_does_not_read_opposite_window(self):
        data = np.zeros((3, 480, 640), dtype="u2")
        mask = np.zeros_like(data, dtype=bool)
        mask[1, 300:470:2, 50:580:2] = True
        data[1] = 1024 + np.arange(480)[:, None]
        a, b, z, rng = ground.sample(NS(med=data, pairs=mask), 1, CAM)
        self.assertGreater(len(a), 75)
        self.assertTrue(np.allclose(z, (1024+b)/64.-CAM["d_cx"]))
        with self.assertRaisesRegex(ValueError, "sparse_confirmed_floor"):
            ground.sample(NS(med=data, pairs=mask), 2, CAM)


if __name__ == "__main__":
    main()
