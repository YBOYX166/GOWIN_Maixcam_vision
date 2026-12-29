"""Small synthetic ray, sensor and scoring checks. Never launch a model."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import synthetic_walk as walk
else:
    import synthetic_walk as walk

np = walk.np


class SparseEye:
    """Trace 1/64 of the sensor area while preserving pixel-centre convention."""
    def __init__(self, eye):
        self.eye = eye
        self.c = eye.c

    def unit_z(self, pixels):
        return self.eye.unit_z((pixels+.5)*8.-.5)


def fixture():
    # Scoring-only fixture. Neither a wire capture nor a model receipt.
    dims = [300., 150., 180.]
    shape = dict(dims_mm=dims, volume_cm3=math.prod(dims)*.001)
    result = dict(walk.FLAGS, schema="osv8_optical_candidates_v1", board=False,
                  simulated=True, common=None, reference_ok=True,
                  candidate_common=dict(shape, repeat_only=True),
                  poses=[dict(shape, ok=True, range_mm=1000.) for _ in range(3)])
    traces = [dict(frames=8, binding_sha256="fixture", depth_source="E98_STOCK_VERILATOR",
                   hardware_depth=False, transport_verified=False, accuracy_verified=False)
              for _ in range(4)]
    return dict(geometry=result, traces=traces, binding_sha256="fixture")


class SyntheticWalk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only the pinned optical calibration is read. No set or executable.
        cal = walk.grid._camera()
        cls.eyes = tuple(walk.Eye(cal, e) for e in range(2))
        cls.common, cls.bodies = walk.layout(cls.eyes)

    def setUp(self):
        for name in ("bind", "_execute"):
            guard = patch.object(walk.grid, name, side_effect=AssertionError("model_forbidden"))
            guard.start()
            self.addCleanup(guard.stop)

    def test_native_distortion_and_rectified_ray_agree(self):
        audit = walk.check_apertures(self.eyes, self.common, self.bodies)
        self.assertEqual(audit["raw_corner_projections"], 48)
        self.assertGreater(audit["min_border_px"], 3.)
        self.assertLess(audit["max_round_trip_px"], .01)
        points = walk.corners(self.common, self.bodies[1])
        for eye in self.eyes:
            native = eye.native(points)
            ray = eye.unit_z(native)
            expected = points-eye.c
            np.testing.assert_allclose(ray, expected[:, :2]/expected[:, 2:], atol=1.e-6)
        with self.assertRaisesRegex(ValueError, "wrong_eye_order"):
            walk.layout(self.eyes[::-1])
        with patch.object(walk.Eye, "native", return_value=np.zeros((8, 2))):
            with self.assertRaisesRegex(ValueError, "clipped_raw_corner"):
                walk.check_apertures(self.eyes, self.common, self.bodies)

    def test_same_supported_box_rotates_about_fixed_centre(self):
        self.assertIsNone(self.bodies[0])
        centre = np.asarray(self.common["midpoint"])
        rotation = np.asarray(self.common["rotation"])
        for heading, body in zip((32., 52., 72.), self.bodies[1:], strict=True):
            self.assertFalse(body["repeated"])
            xyz = walk.corners(self.common, body)
            local = (xyz-centre) @ rotation
            self.assertAlmostEqual(np.linalg.norm(xyz.mean(0)-centre), 1000.)
            np.testing.assert_allclose(local[::2, 1], 500.)
            np.testing.assert_allclose(local[1::2, 1], 320.)
            long_edge = local[2]-local[0]
            self.assertAlmostEqual(math.degrees(math.atan2(long_edge[2], long_edge[0])), heading)
            sides = np.linalg.norm(local[[2, 4, 1]]-local[0], axis=1)
            np.testing.assert_allclose(sides, [300., 150., 180.])

    def test_sparse_sensor_eight_distinct_repeatable_pairs(self):
        eyes = tuple(SparseEye(eye) for eye in self.eyes)

        def generate():
            return np.stack(list(walk.burst(self.common, self.bodies[1], eyes, walk.NOISE[1],
                                            shape=(60, 80), samples=((0., 0.),))))

        first = generate()
        self.assertEqual(first.shape, (8, 2, 60, 80))
        self.assertEqual(first.dtype, np.uint8)
        np.testing.assert_array_equal(first, generate())
        hashes = {sha256(im.tobytes()).digest() for pair in first for im in pair}
        self.assertEqual(len(hashes), 16)
        for e in (0, 1):
            _, motion, patch_motion = walk.stationary(first[:, e])
            self.assertLessEqual(motion, 2.5)
            self.assertLessEqual(patch_motion, 10.)

    def test_local_motion_does_not_hide_in_average(self):
        frames = np.full((8, 60, 80), 120, np.uint8)
        frames[-1, :10, :10] = 145
        with self.assertRaisesRegex(ValueError, "synthetic_motion"):
            walk.stationary(frames)

    def test_default_runs_prints_only_and_forbids_abbreviated_run(self):
        raw = np.zeros((4, 8, 2, 1, 1), np.uint8)
        raw.flags.writeable = False
        with patch.object(walk, "render", return_value=(raw, {})), \
                patch.object(walk.intake, "run_prints", return_value=({"supported_pairs": 1}, None)) as prints, \
                patch.object(walk.intake, "execute", side_effect=AssertionError("model_forbidden")):
            result = walk.main([])
            prints.assert_called_once_with(raw)
            self.assertFalse(result["replayed"] or result["accepted"])
            self.assertEqual(result["prints"]["supported_pairs"], 1)
            self.assertNotIn("scores", result)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                walk.main(["--r"])

    def test_only_planes_and_context_reach_solver_then_prediction_is_frozen(self):
        raw = np.zeros((4, 8, 2, 1, 1), np.uint8)
        raw.flags.writeable = False
        ctx = SimpleNamespace(seal="fixture")
        record = fixture()

        def numerical_only(data, context):
            self.assertIs(data, raw)
            self.assertIs(context, ctx)
            return record

        with patch.object(walk.intake, "execute", side_effect=numerical_only) as execute:
            frozen = walk._freeze(raw, ctx)
            execute.assert_called_once()
        record["geometry"]["candidate_common"] = None
        output = walk._compare(frozen)
        self.assertEqual(output["synthetic_joint"], dict(total=1, returned=1, passed=1, failed=0))
        self.assertEqual(json.loads(json.dumps(output, allow_nan=False)), output)
        self.assertNotIn("traces", output)

    def test_absent_candidate_is_a_failure_even_if_three_poses_pass(self):
        record = fixture()
        record["geometry"]["candidate_common"] = None
        result = walk._compare(walk.intake.dump(record))
        self.assertTrue(result["scores"]["all_stops_pass"])
        self.assertEqual(result["synthetic_joint"], dict(total=1, returned=0, passed=0, failed=1))
        record["geometry"]["poses"][1] = dict(ok=False, reason="missing_views")
        result = walk._compare(walk.intake.dump(record))
        self.assertEqual(result["scores"]["returned"], 2)
        self.assertEqual(result["synthetic_joint"]["failed"], 1)

    def test_pause_never_replays_and_keeps_upstream_admission(self):
        source = SimpleNamespace(seal="id", cam=object(), run=lambda data: data)
        with patch.object(walk.intake, "check_resources") as guard, \
             patch("psutil.virtual_memory", side_effect=[
                 SimpleNamespace(available=n*1024**2) for n in (3300, 3800, 3650)]), \
             patch.object(walk, "sleep") as wait, patch.object(source, "run", wraps=source.run) as call:
            engine = walk.SerialReplay(source)
            self.assertEqual(engine.run(b"one"), b"one")
            call.assert_called_once_with(b"one")
            self.assertEqual(guard.call_count, 2)
            wait.assert_called_once_with(2.)
            self.assertIs(engine.cam, source.cam)
            self.assertEqual(engine.seal, source.seal)

    def test_time_limit_and_competitor_stop_without_capture(self):
        source = SimpleNamespace(seal="id", cam=object(), run=self.fail)
        engine = walk.SerialReplay(source)
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=0)), \
             patch.object(walk, "monotonic", side_effect=[0., 181.]), \
             self.assertRaisesRegex(ValueError, "postpone_low_memory"):
            engine.run("cannot run")
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=4 << 30)), \
             patch.object(walk.intake, "check_resources", side_effect=ValueError("busy")), \
             self.assertRaisesRegex(ValueError, "busy"):
            engine.run("cannot run")

    def test_worst_pose_range_and_no_physical_authority(self):
        record = fixture()
        record["geometry"]["poses"][2]["range_mm"] = 1020.
        output = walk._compare(walk.intake.dump(record))
        self.assertFalse(output["scores"]["joint_pass"])
        self.assertEqual(output["synthetic_joint"]["returned"], 1)
        record["geometry"]["hardware_depth"] = True
        with self.assertRaisesRegex(ValueError, "non_synthetic_candidate"):
            walk._compare(walk.intake.dump(record))


if __name__ == "__main__":
    unittest.main(verbosity=2)
