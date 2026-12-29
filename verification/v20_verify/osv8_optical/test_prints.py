"""Synthetic OSV8 pixel controls. No calibration, acquisition or dataset reader."""
import json
import unittest

import cv2 as cv
import numpy as np

if __package__:
    from . import prints
else:
    import prints


VALID = np.ones((2, 480, 640), bool)
VALID.flags.writeable = False
QUADS = np.float32([
    [[173, 137], [448, 144], [446, 341], [177, 342]],
    [[190, 135], [434, 153], [425, 328], [188, 348]],
    [[203, 128], [417, 160], [401, 319], [197, 354]],
])


def artwork(seed):
    rng = np.random.default_rng(seed)
    paper = rng.integers(104, 244, size=(192, 256), dtype=np.uint8)
    paper = cv.GaussianBlur(paper, (5, 5), .85)
    for _ in range(185):
        x, y = int(rng.integers(5, 251)), int(rng.integers(5, 187))
        ink = int(rng.choice([104, 238]))
        cv.circle(paper, (x, y), int(rng.integers(2, 7)), ink, int(rng.choice([1, 2, -1])))
    for y in (38, 83, 127, 170):
        text = str(rng.integers(10000000, 99999999))
        cv.putText(paper, text, (int(rng.integers(12, 85)), y), cv.FONT_HERSHEY_SIMPLEX,
                   .84, 108, 2, cv.LINE_AA)
    return paper


def roll(case="paper"):
    """The rig is static. Only the synthetic printed plane changes projection."""
    rng = np.random.default_rng(284)
    blank = rng.integers(28, 97, size=(480, 640), dtype=np.uint8)
    blank = cv.GaussianBlur(blank, (5, 5), .8)
    paper = artwork(21)
    if case == "periodic":
        paper = np.tile(paper[:24, :32], (8, 8))
    corners = np.float32([[0, 0], [255, 0], [255, 191], [0, 191]])
    result = np.empty((4, 8, 2, 480, 640), np.uint8)
    for visit in range(4):
        for eye in (0, 1):
            ground = np.roll(blank, -4*eye, axis=1)
            for half in (0, 4):
                field = ground.copy()
                if case == "moved_background":
                    field = np.roll(field, visit*10, axis=1)
                elif visit and case != "empty":
                    panel = paper
                    if case == "replacement":
                        panel = artwork(701+visit)
                    if case == "changed_challenge" and visit == 2 and half == 4 and eye == 1:
                        panel = artwork(831)
                    if case == "changed_together" and half == 4:
                        panel = artwork(831)
                    quad = QUADS[visit-1].copy()
                    if case == "translated":
                        quad = QUADS[0] + np.float32([12*visit, -3*visit])
                    quad[:, 0] -= 13*eye
                    if case == "row_error" and visit == 2 and eye == 1:
                        quad[:, 1] += 7.
                    warp = cv.getPerspectiveTransform(corners, quad)
                    placed = cv.warpPerspective(panel, warp, (640, 480))
                    field[placed >= 100] = placed[placed >= 100]
                # Fresh read noise in all eyes, exposures and stops.
                for t in range(half, half+4):
                    noise = rng.integers(0, 3, size=field.shape, dtype=np.uint8)
                    result[visit, t, eye] = field + 2*visit + noise - 1
    if case == "reused":
        result[2, 5, 0] = result[2, 1, 0]
    result.flags.writeable = False
    return result


class TestPrints(unittest.TestCase):
    def inspect(self, case, mask=VALID):
        pixels = roll(case)
        report = prints.inspect_prints(pixels, mask)
        self.assertFalse(pixels.flags.writeable)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual([p["stops"] for p in report["pairs"]], [[1, 2], [1, 3], [2, 3]])
        self.assertEqual(report["supported_pairs"], sum(p["supported"] for p in report["pairs"]))
        for key in ("metric_authorized", "accuracy_verified", "identity_verified"):
            self.assertIs(report[key], False)
        self.assertTrue(report["advisory_only"])
        return report

    def test_three_direct_pairs_perspective_noise_and_illumination(self):
        report = self.inspect("paper")
        self.assertEqual(report["supported_pairs"], 3, report)
        self.assertEqual(report["cycle"]["state"], "consistent", report)
        for p in report["pairs"]:
            self.assertGreaterEqual(p["common_inliers"], 8)
            self.assertGreaterEqual(p["held_tiles_min"], 4)
            self.assertLessEqual(p["p90_px"], 2.)

    def test_empty_and_moving_background(self):
        for case in ("empty", "moved_background"):
            with self.subTest(case=case):
                report = self.inspect(case)
                self.assertEqual(report["supported_pairs"], 0, report)

    def test_translation_is_not_a_new_view(self):
        report = self.inspect("translated")
        self.assertEqual(report["supported_pairs"], 0, report)
        self.assertIn("translation_only", [p["reason"] for p in report["pairs"]])

    def test_periodic_artwork(self):
        report = self.inspect("periodic")
        self.assertEqual(report["supported_pairs"], 0, report)

    def test_competing_patch_survives_even_a_perfect_first_match(self):
        band = prints._band(np.tile(artwork(5)[:24, :32], (4, 4)))
        search = prints._search(band, np.ones_like(band, np.uint8))
        patch = band[8:21, 10:23]
        self.assertGreater(prints._rival(search, patch, 16, 14), .99)

    def test_same_silhouette_replaced_print(self):
        report = self.inspect("replacement")
        self.assertEqual(report["supported_pairs"], 0, report)

    def test_right_eye_held_replacement_only_vetoes_incident_pairs(self):
        report = self.inspect("changed_challenge")
        self.assertEqual([p["supported"] for p in report["pairs"]], [False, True, False], report)
        self.assertTrue(all(p["four_image_loops"] >= 8 for p in report["pairs"]))
        self.assertEqual(report["cycle"]["state"], "not_tested")

    def test_simultaneous_replacement_cannot_confirm_the_same_mapping(self):
        report = self.inspect("changed_together")
        self.assertEqual(report["supported_pairs"], 0, report)
        self.assertTrue(all(p["reason"] == "changed_between_halves" for p in report["pairs"]))

    def test_nonrectified_second_eye_does_not_close(self):
        report = self.inspect("row_error")
        self.assertEqual([p["supported"] for p in report["pairs"]], [False, True, False], report)

    def test_reused_challenge_frame_cannot_confirm_a_pair(self):
        report = self.inspect("reused")
        self.assertEqual([p["reason"] for p in report["pairs"]],
                         ["reused_exposure", "repeatable_local_print", "reused_exposure"], report)

    def test_pixels_outside_valid_map_are_ineligible(self):
        mask = np.ones(VALID.shape, np.uint8)
        mask[:, 100:380, 120:490] = 0
        report = self.inspect("paper", mask)
        self.assertEqual(report["supported_pairs"], 0, report)

    def test_no_transitive_completion_and_inconsistent_cycle(self):
        hull = np.float32([[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]])
        centers = ((20, 20), (60, 20), (20, 60), (60, 60))

        def model(dx):
            m = np.eye(3)
            m[0, 2] = dx
            return (prints._Proposal(m, hull, np.zeros(2), centers, 0.),)*2

        models = {(1, 2): model(3), (2, 3): model(3)}
        self.assertEqual(prints._cycle(models)["state"], "not_tested")
        models[1, 3] = model(6)
        self.assertEqual(prints._cycle(models)["state"], "consistent")
        models[1, 3] = model(12)
        self.assertEqual(prints._cycle(models)["state"], "inconsistent")

    def test_strict_pixel_interface(self):
        a = np.broadcast_to(np.uint8(0), (4, 8, 2, 480, 640))
        for bad in (a[1:], a[:, :7], a[:, :, :1], a[:, :, :, 1:],
                    np.broadcast_to(np.float32(0), a.shape), a.copy()):
            with self.assertRaisesRegex(ValueError, "readonly"):
                prints.inspect_prints(bad, VALID)
        with self.assertRaisesRegex(ValueError, "validity"):
            prints.inspect_prints(a, VALID[0])
        with self.assertRaisesRegex(ValueError, "validity"):
            prints.inspect_prints(a, np.full(VALID.shape, 3, np.uint8))


if __name__ == "__main__":
    cv.setNumThreads(1)
    unittest.main(verbosity=2)
