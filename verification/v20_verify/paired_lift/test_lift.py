"""Small analytic and distorted-ray tests. No saved suite, grader or RTL run."""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import lift
else:
    import lift
import radiance

np = lift.np


class Sparse:
    """Subsample raw sensor coordinates, keeping both actual optical centres."""

    def __init__(self, eye):
        self.eye, self.c = eye, eye.c

    def unit_z(self, uv):
        return self.eye.unit_z((uv+.5)*8.-.5)


class LiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Isolated pinhole output chart. render.eyes still uses the two
        # different distorted synthetic lenses to generate physical rays.
        p = np.array([[1143., 0., 640., 0.], [0., 1143., 360., 0.], [0., 0., 1., 0.]])
        right = p.copy()
        right[0, 3] = -1143.*30.4
        cls.ref = SimpleNamespace(optics=dict(size=[1280, 720], R1=np.eye(3).tolist(),
                                             P1=p.tolist(), P2=right.tolist(), baseline_mm=30.4))
        cls.eyes = lift.eyes(cls.ref, "fitted")
        cls.small = tuple(Sparse(eye) for eye in cls.eyes)

    def plans(self):
        # Only predictable unit-test inputs. Never open the reference schedules.
        yield lift.shift_motion.build(0, self.eyes)
        yield lift.recipe.create(971, 2000, self.eyes)
        yield lift.recipe.create(712, 3000, self.eyes)

    def test_all_groups_and_per_stop_metric_invariants(self):
        for a in self.plans():
            snapshot = deepcopy(a)
            b = lift.transform(a, self.ref)
            self.assertEqual(a, snapshot)
            self.assertEqual(lift.transform(a, self.ref), b)
            self.assertEqual(set(b), set(a))
            for key in a.keys() - {"common", "slots"}:
                self.assertEqual(b[key], a[key])
            first, second = a["common"], b["common"]
            for key in first.keys() - {"rotation", "elevation"}:
                self.assertEqual(first[key], second[key])
            self.assertAlmostEqual(second["elevation"]-first["elevation"], 500.)
            mid = np.asarray(first["midpoint"])
            r0, r1 = (np.asarray(c["rotation"]) for c in (first, second))
            angle = np.arcsin(second["elevation"]/a["tier"]) - np.arcsin(first["elevation"]/a["tier"])
            np.testing.assert_allclose(r1[:, 0], r0[:, 0], atol=1.e-12)
            np.testing.assert_allclose(r1.T @ r1, np.eye(3), atol=1.e-12)
            self.assertAlmostEqual(np.linalg.det(r1), 1.)
            self.assertAlmostEqual(np.arctan2(r1[2, 1], r1[2, 2])
                                   - np.arctan2(r0[2, 1], r0[2, 2]), angle)
            for old, new in zip(a["slots"], b["slots"], strict=True):
                self.assertEqual(new["noise_key"], old["noise_key"])
                self.assertEqual(new["index"], old["index"])
                if old["object"] is None:
                    self.assertEqual(old, new)
                    continue
                p, q = old["object"], new["object"]
                for key in p.keys() - {"corners", "center_local", "xyz", "range_mm"}:
                    self.assertEqual(p[key], q[key])
                self.assertIsNot(p, q)
                a_xyz, b_xyz = np.asarray(p["corners"]), np.asarray(q["corners"])
                a_local, b_local = (a_xyz-mid)@r0, (b_xyz-mid)@r1
                np.testing.assert_allclose(b_local-b_local.mean(0), a_local-a_local.mean(0),
                                           rtol=0., atol=1.e-9)
                np.testing.assert_allclose(b_local[::2, 1], second["elevation"], atol=1.e-9)
                self.assertAlmostEqual(a_local[:, 0].mean(), b_local[:, 0].mean())
                self.assertLess(b_local[:, 2].mean(), a_local[:, 2].mean())
                self.assertAlmostEqual(np.linalg.norm(b_xyz.mean(0)-mid), p["rig_range_mm"])
                self.assertAlmostEqual(np.linalg.norm(b_xyz.mean(0)), q["range_mm"])
                self.assertAlmostEqual(q["rig_range_mm"], p["rig_range_mm"])

    def test_shift_range_negative_control_and_replacement(self):
        shift, *material = [lift.transform(p, self.ref) for p in self.plans()]
        self.assertTrue(lift.shift_motion.check(shift, self.ref))
        distances = [s["object"]["rig_range_mm"] for s in shift["slots"][:3]]
        self.assertLess(min(distances)*1.02, max(distances)*.98)
        for suite in material:
            self.assertEqual(len({s["noise_key"] for s in suite["slots"]}), 12)
            sets = {}
            for g in suite["groups"]:
                j = 4*g["group"]
                self.assertIsNone(suite["slots"][j+3]["object"])
                objects = [s["object"] for s in suite["slots"][j:j+3]]
                self.assertEqual(len({o["identity"] for o in objects}) == 1, g["same_object"])
                sets[g["material"]] = objects
            self.assertEqual(set(sets), {"A", "B", "C"})
            replaced = 0
            for a, b, c in zip(sets["A"], sets["B"], sets["C"], strict=True):
                self.assertEqual(a["corners"], b["corners"])
                self.assertTrue(b["repeated"] and not a["repeated"] and not c["repeated"])
                self.assertEqual(a["xyz"], c["xyz"])
                replaced += a["dims"] != c["dims"]
            self.assertEqual(replaced, 1)

    def test_distorted_rays_recover_contact_and_visible_roof(self):
        for a in self.plans():
            b = lift.transform(a, self.ref)
            for eye in self.eyes:
                for old, new in zip(a["slots"], b["slots"], strict=True):
                    if old["object"] is None:
                        continue
                    angles = []
                    for plan, slot in ((a, old), (b, new)):
                        c = plan["common"]
                        rot = np.asarray(c["rotation"])
                        org = (eye.c-c["midpoint"]) @ rot
                        xyz = np.asarray(slot["object"]["corners"])
                        uv = eye.native(xyz[:, :2], xyz[:, 2])
                        self.assertTrue((uv > 3.).all() and (uv < [1277., 717.]).all())
                        world_ray = np.column_stack((eye.unit_z(uv), np.ones(8))) @ rot
                        # Invert by intersection with the floor, not using measured depth.
                        floor = world_ray[::2]
                        recovered = org + floor*((c["elevation"]-org[1])/floor[:, 1:2])
                        actual = (xyz[::2]-c["midpoint"]) @ rot
                        np.testing.assert_allclose(recovered, actual, atol=.03, rtol=0.)
                        top = world_ray[1::2]
                        angles.append(np.degrees(np.arctan2(top[:, 1], np.hypot(top[:, 0], top[:, 2]))))
                    self.assertTrue((angles[1] > angles[0]).all())
                    self.assertGreater(angles[1].min(), 8.)
                    self.assertLess(angles[1].max(), 30.)

    def test_changed_optical_images_but_paired_random_draws(self):
        a = next(self.plans())
        b = lift.transform(a, self.ref)

        def frames(plan, i):
            return list(radiance.exposures(plan["common"], plan["slots"][i],
                                           self.small, shape=(90, 160)))

        codes = set()
        for index in (0, 3):  # carton and empty
            first, second = frames(a, index), frames(b, index)
            self.assertEqual(len(first), 11)
            self.assertEqual(len(second), 11)
            for image in first + second:
                self.assertEqual(image.dtype, np.uint8)
                self.assertEqual(image.shape, (90, 160, 2))
                codes.update(sha256(image[:, :, i].tobytes()).digest() for i in (0, 1))
            self.assertGreater(np.mean(abs(np.mean(first, 0)-np.mean(second, 0))), 2.)
        self.assertEqual(len(codes), 88)
        # Equal radiance must yield byte-identical exposures. Actual noise is
        # signal-dependent, so A and B pixels above should *not* be identical.
        with patch.object(radiance.Layout, "sensor", return_value=np.full((90, 160), 125., "f")):
            for index in (0, 3):
                np.testing.assert_array_equal(frames(a, index), frames(b, index))

    def test_reject_modified_or_recycled_input(self):
        a = next(self.plans())
        for key in ("elevation", "art"):
            bad = deepcopy(a)
            bad["common"][key] += 1
            with self.assertRaisesRegex(ValueError, "schedule_not_original"):
                lift.transform(bad, self.ref)
        bad = deepcopy(a)
        bad["slots"][2]["noise_key"] = bad["slots"][1]["noise_key"]
        with self.assertRaises(ValueError):
            lift.transform(bad, self.ref)
        with self.assertRaises(ValueError):
            lift.transform(lift.transform(a, self.ref), self.ref)

    def test_no_ad_hoc_schedule_or_path(self):
        self.assertEqual(lift.KEYS, ("shift_walk", "material_mid", "material_ready"))
        for key in (None, "", "../shift_walk", "material_test", "shift_walk/extra"):
            with self.assertRaisesRegex(ValueError, "unknown_source"):
                lift.original(key, None)


if __name__ == "__main__":
    unittest.main()
