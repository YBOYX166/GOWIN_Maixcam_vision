"""In-memory array and projection controls. No replay engine or data access."""
from contextlib import ExitStack
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

if __package__:
    from . import optical_solver as solver
else:
    import optical_solver as solver

g = solver.geometry
np = g.np
CAM = dict(fx=623., fy=623., cx=319.5, cy=239.5, d_cx=0., baseline_mm=30.4)
CAM_TUPLE = tuple(CAM[k] for k in solver.CAMERA)


def _arrays():
    # Thirty-two different read-only windows over one small allocation.
    # Only the raw-eye markers and structural checks use these synthetic
    # arrays. The expensive image estimators are dependency-injected.
    n = 480*640
    storage = np.zeros(n+31, g.DTYPE)
    storage["raw_left"][:32] = np.arange(1, 33)
    storage["raw_right"][:32] = np.arange(101, 133)
    frozen = np.frombuffer(storage.tobytes(), g.DTYPE)
    return tuple(tuple(frozen[i:i+n].reshape(480, 640) for i in range(k, k+8))
                 for k in range(0, 32, 8))


def _report(count=3, state="consistent"):
    pairs = []
    for i, stops in enumerate(([1, 2], [1, 3], [2, 3])):
        row = dict(stops=stops, supported=False, reason="weak_print")
        if i < count:
            row.update(supported=True, reason="repeatable_local_print", four_image_loops=16,
                       common_inliers=12, p90_px=.5, held_tiles_min=8)
        pairs.append(row)
    cycle = dict(state="not_tested" if count < 3 else state)
    if cycle["state"] in ("consistent", "inconsistent"):
        cycle["p90_px"] = .6 if state == "consistent" else 3.4
    return dict(scope="local_print_only", pairs=pairs, supported_pairs=count, cycle=cycle,
                advisory_only=True, metric_authorized=False, identity_verified=False,
                accuracy_verified=False)


def _box(angle, length=315.):
    yaw, down = np.radians([angle, 15.])
    up = np.array([0., -np.cos(down), -np.sin(down)])
    forward = np.array([0., -np.sin(down), np.cos(down)])
    right = np.array([1., 0., 0.])
    basis = np.stack((up, right*np.cos(yaw)+forward*np.sin(yaw),
                      forward*np.cos(yaw)-right*np.sin(yaw)))
    signs = ((np.arange(8)[:, None] & [1, 2, 4]) != 0).astype(float)-.5
    corners = [CAM["baseline_mm"]*.5, 0., 1000.] + (signs*[166., length, 137.]) @ basis
    return dict(g.measure.geometry([length, 137., 166.], corners, CAM), method="facets")


class TestOpticalSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = _arrays()

    def run_geometry(self, report, *, camera=CAM, cases=None, retry=None):
        if cases is None:
            cases = [_box(a) for a in (15., 40., 65.)]
        seen = []
        blank = object()

        def reference(raw, cam):
            self.assertEqual(int(raw[0]["raw_left"][0, 0]), 1)
            self.assertEqual(cam, CAM)
            return blank

        def estimate(raw, cam, ref):
            self.assertIs(ref, blank)
            self.assertEqual(cam, CAM)
            seen.append(int(raw[0]["raw_left"][0, 0]))
            value = cases[len(seen)-1]
            if isinstance(value, Exception):
                raise value
            return value, "fixture"

        with ExitStack() as stack:
            for obj, name, value in (
                (solver.support_profile, "verify_support", 0),
                (g, "change", (np.ones((480, 640), bool), .2)),
                (g.visibility, "check", None),
                (g.fixed_session, "depth_proof", dict(trusted=111, agree=100, cells=8, median_px=.2)),
            ):
                stack.enter_context(patch.object(obj, name, return_value=value))
            stack.enter_context(patch.object(g, "reference", side_effect=reference))
            stack.enter_context(patch.object(g, "fit", side_effect=estimate))
            if retry is None:
                stack.enter_context(patch.object(g, "independent_triad",
                                                 side_effect=AssertionError("unexpected_retry")))
            else:
                stack.enter_context(patch.object(g, "combine",
                                                 side_effect=ValueError("inconsistent_reprojection")))
                again = stack.enter_context(patch.object(g, "independent_triad", return_value=retry))
            result = solver.solve_optical(self.frames, camera, report)
            if retry is not None:
                again.assert_called_once()
        self.assertEqual(seen, [9, 17, 25])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        return result

    def test_simulated_candidate_never_promoted(self):
        result = self.run_geometry(_report(), camera=CAM_TUPLE)
        self.assertEqual(result["geometry_reason"], "ok")
        self.assertEqual(result["reason"], "offline_candidate_only")
        self.assertEqual(result["depth_source"], "E98_STOCK_VERILATOR")
        self.assertTrue(result["simulated"] and result["offline"] and result["reference_ok"])
        self.assertTrue(result["identity_requires_operator"])
        self.assertTrue(result["print_evidence"]["all_three_consistent"])
        self.assertFalse(result["continuity"]["evaluated"])
        self.assertEqual(result["continuity"]["status"], "unresolved")
        self.assertIsNone(result["common"])
        for k in ("accepted", "board", "hardware_depth", "transport_verified", "station_verified",
                  "metric_authorized", "identity_verified", "accuracy_verified"):
            self.assertIs(result[k], False)
        np.testing.assert_allclose(result["candidate_common"]["dims_mm"], [315., 137., 166.])
        self.assertTrue(result["candidate_common"]["repeat_only"])
        self.assertTrue(all(len(p["q6_endpoints"]) == 2 for p in result["poses"]))
        for token in ("osc9", "certificate", "station_id"):
            self.assertNotIn(token, json.dumps(result).lower())

    def test_print_changes_cannot_change_geometry(self):
        base = self.run_geometry(_report())
        for evidence in (_report(0), _report(2), _report(3, "inconsistent"), _report(3, "no_shared_area")):
            other = self.run_geometry(evidence)
            self.assertFalse(other["print_evidence"]["all_three_consistent"])
            self.assertEqual(dict(other, print_evidence=None), dict(base, print_evidence=None))

    def test_reference_failure_hides_all_numbers(self):
        with patch.object(solver.support_profile, "verify_support", return_value=0), \
                patch.object(g, "reference", side_effect=ValueError("carton_in_empty_reference")), \
                patch.object(g, "pose", side_effect=AssertionError("bad_reference")):
            result = solver.solve_optical(self.frames, CAM, _report())
        self.assertFalse(result["reference_ok"])
        self.assertEqual(result["reason"], "carton_in_empty_reference")
        self.assertIsNone(result["candidate_common"])
        self.assertTrue(all(not row["ok"] and "dims_mm" not in row for row in result["poses"]))

    def test_print_cannot_fill_or_retry_a_missing_pose(self):
        result = self.run_geometry(_report(), cases=[_box(15.), ValueError("occluding_layer"), _box(65.)])
        self.assertEqual(result["reason"], "incomplete_views")
        self.assertEqual([p["ok"] for p in result["poses"]], [True, False, True])
        self.assertNotIn("dims_mm", result["poses"][1])
        self.assertIsNone(result["candidate_common"])

    def test_perfect_print_cannot_override_shape_or_bearing_veto(self):
        for last, reason in ((_box(65., 410.), "different_shapes"), (_box(-15.), "repeat_bearing")):
            result = self.run_geometry(_report(), cases=[_box(15.), _box(40.), last])
            self.assertEqual(result["reason"], reason)
            self.assertTrue(all(row["ok"] for row in result["poses"]))
            self.assertIsNone(result["candidate_common"])

    def test_three_pose_retry_only_after_reprojection_and_with_competition_guard(self):
        first = self.run_geometry(_report(0))
        rows = deepcopy(first["poses"])
        for row in rows:
            row["route"] = "independent_outline"
        retry = (rows, first["candidate_common"])
        good = self.run_geometry(_report(0), retry=retry)
        self.assertEqual(good["first_pass"]["reason"], "inconsistent_reprojection")
        self.assertEqual(good["geometry_reason"], "ok")
        self.assertTrue(all(r["route"] == "independent_outline" for r in good["poses"]))
        self.assertIsNone(good["common"])
        rows[1]["dims_mm"][0] += 90.
        conflict = self.run_geometry(_report(), retry=retry)
        self.assertEqual(conflict["independent_rejection"], "competing_models")
        self.assertIsNone(conflict["candidate_common"])

    def test_rejects_reuse_mutable_layers_and_invalid_q6(self):
        with patch.object(g, "reference", side_effect=AssertionError("bad_input_reached_solver")):
            with self.assertRaisesRegex(ValueError, "four_eight"):
                solver.solve_optical(self.frames[:3], CAM, _report())
            with patch.object(solver.support_profile, "verify_support", return_value=0):
                with self.assertRaisesRegex(ValueError, "repeated_exposure"):
                    solver.solve_optical((self.frames[0],)*4, CAM, _report())
            layer = self.frames[0][0].copy()
            groups = ((layer, *self.frames[0][1:]), *self.frames[1:])
            with self.assertRaisesRegex(ValueError, "readonly"):
                solver.solve_optical(groups, CAM, _report())
            layer["disp_q"][0, 0] = 65534
            layer.flags.writeable = False
            with self.assertRaisesRegex(ValueError, "reserved code"):
                solver.solve_optical(groups, CAM, _report())

    def test_only_six_camera_numbers_and_unprivileged_print_summaries(self):
        for cam in (CAM_TUPLE[:5], (*CAM_TUPLE[:-2], 30.4, 0.), dict(CAM, target=12.)):
            with self.assertRaises(ValueError):
                solver.solve_optical(self.frames, cam, _report())
        wrong = _report()
        wrong["pairs"][1]["stops"] = [1, 2]
        for data in (wrong, dict(_report(), identity_verified=True), dict(_report(), supported_pairs=0),
                     dict(_report(), auxiliary=9), dict(_report(), metric_authorized=True),
                     dict(_report(), cycle=dict(state="consistent", p90_px=float("nan")))):
            with self.assertRaisesRegex(ValueError, "invalid_print_report"):
                solver.solve_optical(self.frames, CAM, data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
