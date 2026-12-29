"""Synthetic, in-memory pixel controls for the OSV8 stop advisory."""
import json
import unittest

import cv2
import numpy as np

if __package__:
    from .pose_check import compare, prefix
else:
    from pose_check import compare, prefix


def _background():
    random = np.random.default_rng(5517)
    texture = random.integers(50, 184, size=(240, 320), dtype=np.uint8)
    left = cv2.GaussianBlur(texture, (5, 5), .85)
    return left, np.roll(left, -4, axis=1)


def _view(empty, pose, exposure, *, x=103, y=75, plain=False, extra=False):
    """Different printed silhouettes with independent read noise in both eyes."""
    rng = np.random.default_rng(4700+exposure)
    pair = []
    for eye, blank in enumerate(empty):
        scene = blank.copy()
        width = (109, 90, 70)[pose]
        start = x - eye*10
        if extra:
            cv2.rectangle(scene, (223, 87), (293, 150), 215, -1)
        cv2.rectangle(scene, (start, y), (start+width, y+78), 215, -1)
        if not plain:
            cv2.line(scene, (start+width//3, y), (start+width//3, y+78), 32, 2)
            for k in range(8):
                row = y+8+8*k
                end = start+width-7-(7*k+pose*5) % 21
                cv2.line(scene, (start+width//3+6, row), (end, row), 35, 2)
        noisy = scene.astype(np.int16) + rng.integers(-1, 2, size=scene.shape)
        pair.append(noisy.astype(np.uint8))
    return tuple(pair)


class PoseCheck(unittest.TestCase):
    def setUp(self):
        self.empty = _background()
        self.stops = [_view(self.empty, i, i) for i in range(3)]

    def changed(self, view, code, state="retake"):
        self.stops[1] = view
        report = compare(self.empty, self.stops)
        self.assertEqual(report["state"], state, report)
        self.assertEqual(report["stops"][1]["state"], state, report)
        self.assertIn(code, report["stops"][1]["reasons"], report)
        return report

    def test_clean_pixels_read_only_and_no_image_in_output(self):
        for pair in (self.empty, *self.stops):
            for eye in pair:
                eye.flags.writeable = False
        report = compare(self.empty, self.stops)
        expected = dict(state="ok", reasons=[], repeat_of=None)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)),
                         dict(state="ok", stops=[expected]*3))

    def test_nothing_changed(self):
        self.changed(self.empty, "no_change")

    def test_one_eye_only(self):
        self.changed((self.stops[1][0], self.empty[1]), "one_eye_only")

    def test_only_right_eye_cut(self):
        self.changed(_view(self.empty, 1, 4, x=8), "cut_off")

    def test_pose_repeat_despite_fresh_noise_and_translation(self):
        repeated = _view(self.empty, 0, 11, x=110, y=78)
        self.assertFalse(np.array_equal(repeated[0], self.stops[0][0]))
        report = self.changed(repeated, "repeat_pose")
        self.assertEqual(report["stops"][1]["repeat_of"], 1)

    def test_nonconsecutive_repeat(self):
        self.stops[2] = _view(self.empty, 0, 99)
        report = compare(self.empty, self.stops)
        self.assertEqual(report["stops"][2],
                         dict(state="retake", reasons=["repeat_pose"], repeat_of=1))

    def test_rig_translation(self):
        self.changed(tuple(np.roll(im, 8, axis=1) for im in self.stops[1]), "camera_moved")

    def test_small_rig_shift(self):
        self.stops[1] = tuple(np.roll(im, 2, axis=1) for im in self.stops[1])
        # No wrapped data at the synthetic boundary.
        for image in self.stops[1]:
            image[:, :2] = image[:, 2:3]
        report = compare(self.empty, self.stops)
        self.assertEqual(report["state"], "ok", report)

    def test_new_objects_in_background(self):
        self.changed(_view(self.empty, 1, 55, extra=True), "mixed_changes", "review")

    def test_two_eyes_disagree(self):
        other = _view(self.empty, 1, 7, y=119)
        self.changed((self.stops[1][0], other[1]), "eyes_disagree", "review")

    def test_plain_surface_needs_review(self):
        self.changed(_view(self.empty, 1, 8, plain=True), "weak_object", "review")

    def test_weak_background(self):
        self.empty = tuple(np.full_like(im, 120) for im in self.empty)
        self.changed(_view(self.empty, 1, 4), "weak_background", "review")

    def test_light_jump(self):
        self.changed(tuple(cv2.add(im, 55) for im in self.stops[1]), "light_changed", "review")

    def test_broken_shape_dtype_and_count(self):
        with self.assertRaises(ValueError):
            compare(self.empty, self.stops[:-1])
        for bad in (self.empty[:1], (self.empty[0], self.empty[1][:-1]),
                    (self.empty[0].astype(np.float32), self.empty[1])):
            with self.assertRaises(ValueError):
                compare(self.empty, [bad, *self.stops[1:]])

    def test_before_save_matches_same_indices_after_save(self):
        self.stops[1] = _view(self.empty, 1, 44, plain=True)
        self.stops[2] = _view(self.empty, 0, 21)
        complete = compare(self.empty, self.stops)
        for n, state in enumerate(("ok", "review", "retake"), 1):
            self.assertEqual(prefix(self.empty, self.stops[:n]),
                             dict(state=state, stops=complete["stops"][:n]))
        self.assertEqual(complete["stops"][2]["repeat_of"], 1)

    def test_prefix_count_is_bounded(self):
        for bad in ([], self.stops + [self.stops[0]], None):
            with self.assertRaises(ValueError):
                prefix(self.empty, bad)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
