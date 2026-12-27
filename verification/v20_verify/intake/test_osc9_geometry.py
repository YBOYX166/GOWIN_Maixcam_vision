"""Dependency-injection tests. Do not access a station, NIC, captures or labels."""
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import solve_osc9 as cli
from osc9_geometry import np
import osc9_geometry as g

CAM = dict(fx=623., fy=623., cx=319.5, cy=239.5, d_cx=0., baseline_mm=30.4)


def projected(yaw, *, dims=(315., 137., 166.), dx=0., tilt=15.):
    angle, pitch = np.deg2rad([yaw, tilt])
    f = np.array([0., -np.sin(pitch), np.cos(pitch)])
    u = np.array([0., -np.cos(pitch), -np.sin(pitch)])
    r = np.array([1., 0., 0.])
    axes = np.asarray([u, np.cos(angle)*r + np.sin(angle)*f, np.cos(angle)*f - np.sin(angle)*r])
    bits = ((np.arange(8)[:, None] & np.array([1, 2, 4])) > 0)-.5
    pts = [15.2+dx, 0., 1000.] + (bits*np.array([dims[2], *dims[:2]])) @ axes
    return dict(g.measure.geometry(dims, pts, CAM), method="facets")


def array():
    return np.frombuffer(bytes(640*480*7), g.DTYPE).reshape(480, 640)


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (array(),)*8
        cls.views = (cls.raw,)*4
        cls.blank = object()

    def injected(self, outcomes):
        # Stub only the expensive estimator. All accepted observations must
        # still pass binocular projection and the full V20 correspondence.
        with patch.object(g, "reference", return_value=self.blank), \
                patch.object(g, "change", return_value=(np.ones((480,640), bool), .23)), \
                patch.object(g, "fit", side_effect=outcomes), \
                patch.object(g.visibility, "check"), \
                patch.object(g.fixed_session, "depth_proof", return_value={"trusted":207}):
            return g.solve(self.views, CAM)

    def test_joint_measurement(self):
        result = self.injected([(projected(a), "mock") for a in (15.,40.,65.)])
        self.assertEqual(result["reason"], "ok")
        self.assertEqual(len(result["poses"]), 3)
        for item, angle in zip(result["poses"], (15, 40, 65), strict=True):
            self.assertAlmostEqual(item["bearing_deg"], angle)
            self.assertAlmostEqual(item["range_mm"], 1000.)
        common = result["common"]
        self.assertNotIn("range_mm", common)
        np.testing.assert_allclose(common["dims_mm"], [315.,137.,166.])
        self.assertTrue(common["repeat_only"])
        self.assertFalse(result["accuracy_verified"])
        json.dumps(result, allow_nan=False)


    def test_reject_repeat_shift_and_distinct_carton(self):
        for last, why in ((projected(-15.), "repeat_bearing"),
                          (projected(63., dims=(410., 137., 166.)), "different_shapes"),
                          (projected(63., dx=14.), "pivot_moved"),
                          (projected(63., tilt=24.), "different_vertical"),
                          (projected(63., dims=(334., 137., 166.)), "inconsistent_reprojection")):
            with self.subTest(why=why):
                r = self.injected([(projected(15.), "one"), (projected(40.), "two"), (last, "three")])
                self.assertIsNone(r["common"])
                self.assertEqual(r["reason"], why)
                self.assertTrue(all(p["ok"] for p in r["poses"]))

    def test_failed_pose_keeps_two_visits_and_no_fill(self):
        r = self.injected([(projected(15.), "a"), ValueError("occluding_layer"),
                           (projected(65.), "b")])
        self.assertEqual(r["poses"][1], dict(ok=False, reason="occluding_layer"))
        self.assertEqual([p["ok"] for p in r["poses"]], [True,False,True])
        self.assertEqual(r["reason"], "incomplete_views")
        self.assertIsNone(r["common"])

    def test_bad_camera_and_missing_group(self):
        for cam in (dict(CAM, baseline_mm=63.), dict(CAM, d_cx=.125), dict(CAM, yaw=30.)):
            with self.assertRaises(ValueError):
                g.inputs(self.views, cam)
        with self.assertRaises(ValueError):
            g.inputs(self.views[:3], CAM)

    def test_empty_rejected_before_pose(self):
        with patch.object(g.field_solve, "Background", return_value=self.blank), \
                patch.object(g.inspection, "reconstruct", return_value=(projected(15.), {})), \
                patch.object(g, "pose", side_effect=AssertionError("invalid blank passed")):
            r = g.solve(self.views, CAM)
        self.assertFalse(r["reference_ok"])
        self.assertEqual(r["reason"], "carton_in_empty_reference")
        self.assertFalse(any(p["ok"] for p in r["poses"]))

    def test_occlusion_veto_is_not_retried(self):
        with patch.object(g.inspection, "reconstruct", return_value=(None, {
                    "visibility":"not_confirmed", "combined":"occluding_layer"})) as sensor:
            with self.assertRaisesRegex(ValueError, "occluding_layer"):
                g.fit(self.raw, CAM, self.blank)
            sensor.assert_called_once()

    def test_absent_native_support_has_no_numbers(self):
        with patch.object(g, "change", return_value=(np.ones((480,640), bool), .1)), \
                patch.object(g, "fit", return_value=(projected(40.), "test")), \
                patch.object(g.visibility, "check"):
            with self.assertRaisesRegex(ValueError, "unconfirmed_planes"):
                g.pose(self.raw, CAM, self.blank)

    def test_static_gate_precedes_fit(self):
        with patch.object(g.floor, "estimate", return_value=(object(), {})), \
                patch.object(g.field_rim, "data8", return_value=(None,None)), \
                patch.object(g.background, "best_reference",
                             return_value=SimpleNamespace(proof={"max_shift_px":4.1})), \
                patch.object(g, "fit", side_effect=AssertionError("shift passed")):
            with self.assertRaisesRegex(ValueError, "camera_moved"):
                g.pose(self.raw, CAM, self.blank)

    def test_projection_only_recovery_keeps_first_result(self):
        poses = [(projected(15.), "a"), (projected(40.), "b"),
                 (projected(63., dims=(334., 137., 166.)), "c")]
        alternate = self.injected([(projected(y), "independent_outline") for y in (15.,40.,63.)])
        with patch.object(g, "independent_triad",
                          return_value=(alternate["poses"], alternate["common"])) as retry:
            r = self.injected(poses)
            retry.assert_called_once()
        self.assertEqual(r["reason"], "ok")
        self.assertEqual(r["first_pass"]["reason"], "inconsistent_reprojection")
        self.assertIsNone(r["first_pass"]["common"])
        self.assertFalse(any(t["route"] != "independent_outline" for t in r["poses"]))
        self.assertAlmostEqual(r["first_pass"]["poses"][2]["dims_mm"][0], 334.)
        self.assertAlmostEqual(r["common"]["dims_mm"][0], 315.)

    def test_no_retry_for_occlusion_or_repeat(self):
        for problem in (ValueError("occluding_layer"), (projected(15.), "repeat")):
            with patch.object(g, "independent_triad", side_effect=AssertionError("veto bypassed")):
                result = self.injected([(projected(15.), "first"), problem, (projected(65.), "last")])
            self.assertIsNone(result["common"])

    def test_outline_repeated_eye_and_bad_calibration_rejected(self):
        for cam, why in ((CAM, "repeated_eye"), (dict(CAM, actual_range=1000), "invalid_camera")):
            m, info = g.outline_once(self.raw, self.raw, cam)
            self.assertIsNone(m)
            self.assertEqual(info["stage"], "empty")
            self.assertEqual(info["reason"], why)
            self.assertFalse(info["station_verified"])

    def test_outline_reference_cannot_remember_a_box(self):
        expected = projected(40.)
        with patch.object(g, "fingerprints", side_effect=[{1}, {2}, {3}, {1}]), \
                patch.object(g, "reference", return_value=self.blank), \
                patch.object(g, "pose", side_effect=[(expected, {"ok":True}), ValueError("camera_moved")]):
            ref = g.OutlineReference(self.raw, CAM)
            b, result = ref.inspect(self.raw)
            self.assertIs(b, expected)
            self.assertEqual(result["route"], "independent_outline")
            for why in ("camera_moved", "reused_reference_eye"):
                b, result = ref.inspect(self.raw)
                self.assertIsNone(b)
                self.assertEqual(result["reason"], why)
                self.assertNotIn("dims_mm", result)


class Boundary(unittest.TestCase):
    @staticmethod
    def fake():
        return SimpleNamespace(geom=SimpleNamespace(cam=dict(CAM, stray="not an input")),
                tag=dict(scope=cli.LIVE, transport="OSC9", epoch=99, capture_class=42,
                         frac=6, camera=CAM, yaw=-31., distances=[401], item="sentinel"),
                watch=Mock())

    def test_nothing_from_label_or_path(self):
        pixels = tuple(tuple(range(8)) for _ in range(4))
        station = self.fake()
        unique = iter(range(64))

        def receives(*args, **kwargs):
            self.assertFalse(kwargs)
            self.assertEqual(len(args), 2)
            self.assertIs(args[0], pixels)
            self.assertEqual(args[1], CAM)
            self.assertIsNot(args[1], station.tag["camera"])
            return dict(reason="ok")

        with patch.object(cli, "native_views", return_value=pixels), \
                patch.object(cli, "eye_hashes", side_effect=lambda f:(next(unique), next(unique))), \
                patch.object(g, "solve", side_effect=receives) as prediction:
            self.assertEqual(cli.predict(Path("never_to_solver"), station, set())["reason"], "ok")
            prediction.assert_called_once()
            station.watch.assert_called_once()

    def test_station_or_seal_error_never_reaches_solver(self):
        station = self.fake()
        with patch.object(cli, "native_views", side_effect=ValueError("archive hash no longer matches")), \
                patch.object(g, "solve", side_effect=AssertionError("bad package entered solver")):
            result = cli.evaluate([Path("case")], station)
            self.assertEqual(result[0]["reason"], "invalid_collection")
            station.tag["transport"] = "OSV8"
            result = cli.evaluate([Path("case")], station)
            self.assertEqual(result[0]["reason"], "unverified_station")
            self.assertIsNone(result[0]["common"])

    def test_cli_refusal_is_read_only(self):
        message = io.StringIO()
        with patch.object(cli, "packages", return_value=[Path("private-name")]), \
                patch.object(cli.registry, "registered", side_effect=ValueError("secret")), \
                redirect_stdout(message):
            rc = cli.main(["--all", "--json"])
        self.assertEqual(rc, 2)
        self.assertNotIn("secret", message.getvalue())
        self.assertNotIn("private-name", message.getvalue())
        self.assertIsNone(json.loads(message.getvalue())["common"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
