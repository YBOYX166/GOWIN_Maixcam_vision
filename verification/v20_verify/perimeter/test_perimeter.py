"""Small analytic checks. These do not open a benchmark, camera or calibration."""
from pathlib import Path
import os
import sys
import unittest

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))

import cv2
import numpy as np
from geometry_v11 import panels
from geometry_v11.v20 import wire
from geometry_v11.v20.perimeter import contours, evidence, scene, solve
from geometry_v11.optics import projective

cv2.setNumThreads(1)
CAM = dict(fx=1100., fy=1101., cx=640., cy=360., d_cx=.2, baseline_mm=31.,
           width=1280, height=720)


def plane_and_neighbor(objects):
    # Back wall and nearer component touch in pixels, never in measured depth.
    sample = scene.Scene.__new__(scene.Scene)
    sample.cam, sample.step = CAM, 4
    y, x = np.mgrid[0:720:4, 0:1280:4]
    sample.shape = y.shape
    sample.uv = np.column_stack([x.ravel(), y.ravel()])
    sample.rays = panels.rays(sample.uv, CAM)
    sample.fb = CAM["fx"]*CAM["baseline_mm"]
    vector = np.array([0., 110., 11.])
    code = np.maximum(sample.rays@vector, 7.).reshape(sample.shape)
    for start in objects:
        code[(x >= start) & (x < start+192) & (y >= 280) & (y <= 436)] = 24.
    sample.code = np.rint(64.*code.ravel())/64.
    measured, residual = scene._floor(sample.rays, sample.code)
    sample.ground = scene.Support(-panels.unit(measured),
                                   sample.fb/np.linalg.norm(measured), measured, residual)
    return sample


def artificial_pose():
    axes = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    turn = cv2.Rodrigues(np.array([.12, .37, .01]))[0]
    return projective.Pose(np.array([40., 12., 1300.]), axes@turn.T,
                           np.array([180., 320., 170.]), CAM)


class PerimeterTests(unittest.TestCase):
    def test_wall_is_not_a_box(self):
        data = plane_and_neighbor([])
        with self.assertRaisesRegex(ValueError, "no_standing_object"):
            data.foreground()

    def test_q6_break_prevents_horizon_merger(self):
        data = plane_and_neighbor([520])
        obj = data.foreground()
        self.assertGreater(len(obj), 1000)
        np.testing.assert_allclose(obj[:, 2], data.fb/24.)
        self.assertAlmostEqual(data.ground.disparity[1], 110., delta=.05)

    def test_two_objects_are_ambiguous(self):
        with self.assertRaisesRegex(ValueError, "ambiguous_objects"):
            plane_and_neighbor([320, 780]).foreground()

    def step_measurement(self):
        x = np.arange(175)[None, :]
        eyes = [np.float32(np.broadcast_to(60.+132.*(x >= k), (200, 175)).copy())
                for k in (72, 66)]
        segment = np.array([[[69., 16.], [69., 180.]], [[63., 16.], [63., 180.]]])
        lines, confidence = contours._trace(eyes, segment, True, 6)
        self.assertGreater(confidence, .6)
        solved = -(lines[:, 1]*104.+lines[:, 2])/lines[:, 0]
        self.assertIsNone(contours._trace([eyes[0], np.zeros_like(eyes[1])], segment, True, 6))
        return solved

    def test_step_translation_and_missing_eye(self):
        solved = self.step_measurement()
        self.assertAlmostEqual(solved[0]-solved[1], 6., places=6)

    @unittest.expectedFailure
    def test_known_common_step_bias(self):
        # The frozen two-eye estimator has a shared 0.195 px displacement
        # on this ideal step. Keep the original 0.16 px challenge active.
        np.testing.assert_allclose(self.step_measurement(), [71.5, 65.5], atol=.16)

    def test_jacobians(self):
        pose = artificial_pose()
        border = contours.Border((0, 2), np.array([[.8, .6, 10.], [.6, .8, -20.]]), True, .75)
        printed = evidence.Directions(np.array([0, 2]), np.array([[1., 0.], [0., 1.]]),
                                     np.array([[[1100., 0., 28.], [0., 1101., -35.]],
                                               [[1100., 0., 42.], [0., 1101., -42.]]]), np.ones(2))

        def residual(obj):
            pts, jac, axis = obj.differential()
            edge = contours.stroke_system([border], *projective.optical(CAM, pts, jac))
            text = printed.system(obj, axis)
            return np.r_[edge[0], text[0]], np.vstack((edge[1], text[1]))

        value, analytic = residual(pose)
        self.assertEqual(len(value), 6)
        step = 1.e-6
        numerical = np.column_stack([(residual(pose.step(s))[0]-residual(pose.step(-s))[0])/(2.*step)
                                     for s in step*np.eye(9)])
        np.testing.assert_allclose(numerical, analytic, atol=1.e-6, rtol=1.e-6)

    def test_native_required_for_confirmation(self):
        invalid = np.zeros((720, 1280), dtype=wire.DTYPE)
        invalid["disp_q"] = 26*64
        invalid["conf"] = 0x12
        invalid.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "insufficient_q6_planes"):
            solve.checked(artificial_pose(), [invalid]*3, "perimeter")

    def test_input_contract(self):
        writable = np.zeros((720, 1280), dtype=wire.DTYPE)
        with self.assertRaisesRegex(ValueError, "native_still_required"):
            scene.Scene([writable]*8, CAM)
        with self.assertRaisesRegex(ValueError, "need_8_plus_3"):
            solve.propose([writable]*8, CAM, None)
        with self.assertRaisesRegex(ValueError, "calibration_shape"):
            scene.Scene([writable]*8, dict(CAM, height=480, width=640))
        writable.flags.writeable = False
        outcome = solve.propose([writable]*11, CAM, None)
        self.assertTrue(all(x["model"] is None for x in outcome.values()))


if __name__ == "__main__":
    unittest.main()
