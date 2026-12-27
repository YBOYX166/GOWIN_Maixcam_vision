"""Analytical support and roof fields in native pixel coordinates. No camera."""

from pathlib import Path
from dataclasses import replace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vantage"))
from test_vantage import fixture, VGA, HD, np
from geometry_v11.v20 import levels
from geometry_v11.v20.upright.window import within


def box(cam, yaw):
    return fixture(cam, yaw, depth=1300.0, tilt=26.0, roll=3.0)


def fields(cam, seed, *, tag=1, top=206.0, split=None, hide=False):
    """The nomination is 216 mm tall. Observed Q6 can independently disagree."""
    up = np.asarray(seed["corners"][1]) - seed["corners"][0]
    up /= np.linalg.norm(up)
    h = -up @ seed["corners"][0]
    y, x = np.ogrid[: cam["height"], : cam["width"]]
    area = np.asarray(seed["left"])
    roof = within(
        area[[1, 3, 7, 5]], *np.meshgrid(np.arange(cam["width"]), np.arange(cam["height"])), 0, 0
    )
    fb = cam["fx"] * cam["baseline_mm"]
    component = -fb * (up[0] * (x - cam["cx"]) / cam["fx"] + up[1] * (y - cam["cy"]) / cam["fy"] + up[2])
    output = []
    for k in range(8):
        frame = np.zeros(component.shape, dtype=levels.wire.DTYPE)
        height = top if split is None or k < 4 else split
        raw = component / np.where(roof, h - height, h) + cam["d_cx"]
        frame["disp_q"][:] = np.rint(np.clip(raw * 64.0, 0.0, 6143.0)).astype(np.uint16)
        frame["conf"][:] = 2
        if hide:
            frame["conf"][roof] = 0
        # Individuate both cameras. Luminance is not a metric input here.
        frame["raw_left"][0, 0] = 16 * tag + 2 * k
        frame["raw_right"][0, 0] = 16 * tag + 2 * k + 1
        frame.flags.writeable = False
        output.append(frame)
    return output


class Levels(unittest.TestCase):
    def test_observation_independent_of_seed_height(self):
        for cam in (VGA, HD):
            seed = box(cam, 30.0)
            frames = fields(cam, seed)
            obs, trace = levels.inspect(frames, cam, seed)
            self.assertEqual(trace["reason"], "ok")
            self.assertAlmostEqual(levels.single(obs), 206.0, delta=0.25)
            adjusted = levels.replace_height(seed, cam, trace["height"])
            self.assertFalse(adjusted["accuracy_verified"])
            np.testing.assert_allclose(adjusted["corners"][::2], seed["corners"][::2])
            np.testing.assert_allclose(adjusted["dims"][:2], seed["dims"][:2])
            del frames

    def test_holdout_is_not_fitted(self):
        views = []
        for i, a in enumerate((25.0, 45.0, 65.0), 1):
            seed = box(VGA, a)
            views.append(levels.observe(fields(VGA, seed, tag=i), VGA, seed))
        self.assertAlmostEqual(levels.shared(views), 206.0, delta=0.25)
        with self.assertRaisesRegex(ValueError, "repeated_or_changed"):
            levels.shared([views[0], replace(views[0]), views[-1]])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            levels.shared([views[0], views[1], None])
        bad = replace(views[-1], top_codes=views[-1].top_codes + 1.5)
        with self.assertRaisesRegex(ValueError, "top_disagreement"):
            levels.shared([views[0], views[1], bad])
        with self.assertRaisesRegex(ValueError, "ground_disagreement|cross_view_height|top_disagreement"):
            levels.shared([views[0], views[1], replace(views[-1], g=views[-1].g * 1.1)])

    def test_frozen_camera_missing_top_and_no_box(self):
        seed = box(VGA, 35.0)
        frames = fields(VGA, seed)
        self.assertEqual(levels.inspect(frames, VGA, None)[1]["reason"], "no_box")
        self.assertEqual(levels.inspect([frames[0]] * 8, VGA, seed)[1]["reason"], "repeated_eye")
        self.assertEqual(levels.inspect(frames[:-1], VGA, seed)[1]["reason"], "immutable_still")
        self.assertEqual(
            levels.inspect(fields(VGA, seed, hide=True), VGA, seed)[1]["reason"], "top_unsupported"
        )
        hidden = fixture(VGA, 35.0, depth=1300.0, tilt=1.0)
        self.assertEqual(levels.inspect(frames, VGA, hidden)[1]["reason"], "top_not_visible")

    def test_motion_between_halves(self):
        seed = box(VGA, 35.0)
        obs, info = levels.inspect(fields(VGA, seed, split=154.0), VGA, seed)
        self.assertIsNone(obs)
        self.assertEqual(info["reason"], "unstable_top")


if __name__ == "__main__":
    unittest.main()
