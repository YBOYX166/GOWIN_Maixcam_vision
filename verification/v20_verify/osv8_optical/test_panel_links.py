"""In-memory projective prisms. No camera file, depth planes or replay."""
import json
import unittest

import cv2 as cv
import numpy as np

if __package__:
    from . import panel_links as panel
    from .test_prints import VALID, artwork
else:
    import panel_links as panel
    from test_prints import VALID, artwork

p = panel.p


def vertices(visit, eye):
    """Independent projective camera. Its hidden junction is returned for tests."""
    left, right, front = (
        ((-154., -26., .085), (82., -46., .14), (28., 109., 1.)),
        ((-122., -43., .13), (110., -33., .10), (7., 109., 1.)),
        ((-88., -57., .17), (147., -20., .07), (-16., 109., 1.)),
    )[visit-1]
    l, r, e = (np.asarray(q) for q in (left, right, front))
    t = np.array([0., -120., -.018])
    xyz = np.stack((e+l+t, e+l+r+t, e+r+t, e+r, e, e+l, e+t))
    return (xyz[:, :2]-[eye*14., 0.])/xyz[:, 2:]+[320., 240.]


def roll(case="one_wall"):
    rng = np.random.default_rng(286)
    base = cv.GaussianBlur(rng.integers(25, 96, (480, 640), "u1"), (5, 5), .75)
    frames = np.empty((4, 8, 2, 480, 640), "u1")
    art = artwork(51)
    corners = np.float32([[0, 0], [255, 0], [255, 191], [0, 191]])
    for v in range(4):
        for eye in (0, 1):
            for half in (0, 4):
                field = np.roll(base, -4*eye, axis=1)
                if v and case != "empty":
                    q = vertices(v, eye)
                    if case == "translation":
                        q = vertices(1, eye)+[10.*v, 2.*v]
                    cv.fillConvexPoly(field, np.rint(q[:6]).astype("i"), 161)
                    cv.fillConvexPoly(field, np.rint(q[[0, 1, 2, 6]]).astype("i"), 211)
                    ink = art
                    if case == "different":
                        ink = artwork(134+v)
                    if case == "swap" and half == 4:
                        ink = artwork(738)
                    if case == "periodic":
                        ink = np.tile(art[:24, :32], (8, 8))
                    if case != "blank_faces":
                        matrix = cv.getPerspectiveTransform(corners, np.float32(q[[0, 6, 4, 5]]))
                        tex = cv.warpPerspective(ink, matrix, p.SIZE)
                        field[tex > 0] = tex[tex > 0]
                for k in range(half, half+4):
                    frames[v, k, eye] = field + rng.integers(0, 3, field.shape, "u1")-1
    if case == "reused":
        frames[2, 5, 0] = frames[2, 0, 0]
    frames.flags.writeable = False
    return frames


class PanelGeometry(unittest.TestCase):
    def test_stereo_projective_completion_from_six_outer_vertices(self):
        for v in (1, 2, 3):
            q = np.stack([vertices(v, e) for e in (0, 1)])
            actual = panel._walls(q[0, :6], q[1, :6])
            expected = q[:, [[0, 6, 4, 5], [6, 2, 3, 4]]]
            np.testing.assert_allclose(actual, expected, atol=1.e-7)
            with self.assertRaisesRegex(p._Insufficient, "eye_order"):
                panel._walls(q[1, :6], q[0, :6])
            q[1, 1, 1] += 40.
            with self.assertRaisesRegex(p._Insufficient, "silhouette"):
                panel._walls(q[0, :6], q[1, :6])

    def test_silhouette_requires_measured_bends_and_uprights(self):
        empty = np.zeros((480, 640), "u1")
        expected = vertices(2, 0)[:6]
        mask = cv.fillConvexPoly(empty.copy(), np.rint(expected).astype("i"), 1)
        xy = panel._hexagon(mask)
        self.assertLess(np.max(np.linalg.norm(xy-expected, axis=1)), 6.)
        empty[135:320, 155:415] = 1
        with self.assertRaisesRegex(p._Insufficient, "bend"):
            panel._hexagon(empty)

    def test_unresolved_compression_is_not_rescued_by_enlargement(self):
        q = vertices(1, 0)[[0, 6, 4, 5]]
        narrow = q.copy()
        narrow[:, 0] = 200.+.06*(narrow[:, 0]-200.)
        with self.assertRaisesRegex(p._Insufficient, "foreshortened"):
            panel._maps((q, narrow, q, narrow))

    def test_same_character_is_allowed_but_a_repeated_constellation_is_not(self):
        rng = np.random.default_rng(2)
        field = rng.standard_normal((64, 96)).astype("f")
        tiles = [(x, y, 9, 9) for x in (5, 27, 52, 74) for y in (5, 20, 36, 51)]
        field[5:14, 52:61] = field[5:14, 5:14]
        panel._unique(field, field, tiles, .1)
        repeated = np.tile(field[:, :24], (1, 4))
        with self.assertRaisesRegex(p._Insufficient, "repeating_panel"):
            panel._unique(repeated, repeated, tiles, .1)


class PrintEvidence(unittest.TestCase):
    def inspect(self, frames):
        result, matches = panel.inspect_matches(frames, VALID)
        self.assertEqual(result["supported_pairs"], len(matches))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertFalse(frames.flags.writeable)
        self.assertEqual([r["stops"] for r in result["pairs"]], [[1, 2], [1, 3], [2, 3]])
        self.assertTrue(result["advisory_only"])
        self.assertTrue(all(result[k] is False for k in
                            ("metric_authorized", "identity_verified", "accuracy_verified")))
        for row in result["pairs"]:
            self.assertNotIn("points", row)
            pair = tuple(row["stops"])
            self.assertEqual(row["supported"], pair in matches)
            if row["supported"]:
                self.assertGreaterEqual(row["held_tiles_min"], 4)
                self.assertGreaterEqual(row["common_inliers"], 8)
                self.assertLessEqual(row["p90_px"], 2.)
                points = matches[pair]["points"]
                self.assertEqual(points.shape, (row["common_inliers"], 4, 2))
                self.assertTrue((points[:, :2, 0] > points[:, 2:, 0]).all())
                self.assertLessEqual(abs(points[:, :2, 1]-points[:, 2:, 1]).max(), 1.5)
                self.assertFalse(points.flags.writeable)
                with self.assertRaises(ValueError):
                    points.flags.writeable = True
        return result, matches

    def test_measured_loops_match_the_printed_wall_in_both_eyes(self):
        report, matches = self.inspect(roll())
        self.assertGreaterEqual(report["supported_pairs"], 1, report)
        for (a, b), item in matches.items():
            self.assertEqual(item["faces"], (0, 0))
            for eye in (0, 1):
                source, target = [np.float32(vertices(v, eye)[[0, 6, 4, 5]]) for v in (a, b)]
                transform = cv.getPerspectiveTransform(source, target)
                rows = item["points"][:, 2*eye:2*eye+2]
                errors = p._project(transform, rows[:, 0])-rows[:, 1]
                self.assertLess(np.percentile(np.linalg.norm(errors, axis=1), 90), 2.)

    def test_temporal_replacement_and_reuse_only_veto(self):
        clean, _ = self.inspect(roll())
        swapped, _ = self.inspect(roll("swap"))
        self.assertEqual(swapped["supported_pairs"], 0, swapped)
        for a, b in zip(clean["pairs"], swapped["pairs"], strict=True):
            for key in ("common_inliers", "p90_px", "four_image_loops"):
                self.assertEqual(a.get(key), b.get(key))
        reused, _ = self.inspect(roll("reused"))
        for q in reused["pairs"]:
            if 2 in q["stops"]:
                self.assertFalse(q["supported"])
                if "common_inliers" in q:
                    self.assertEqual(q["reason"], "reused_exposure")

    def test_duplicate_within_half_or_across_visits_veto(self):
        sample = roll().copy()
        for other in ((1, 5, 0), (2, 6, 1)):
            trial = sample.copy()
            trial[other] = trial[1, 4, 0]
            trial.flags.writeable = False
            report, _ = self.inspect(trial)
            self.assertEqual(report["pairs"][0]["reason"], "reused_exposure")

    def test_non_evidence_controls(self):
        for case in ("empty", "blank_faces", "translation", "different", "periodic"):
            with self.subTest(case=case):
                result, _ = self.inspect(roll(case))
                self.assertEqual(result["supported_pairs"], 0, result)
        wrong, _ = self.inspect(roll()[:, :, ::-1])
        self.assertEqual(wrong["supported_pairs"], 0, wrong)

    def test_report_only_and_input_contract(self):
        frozen = np.broadcast_to(np.uint8(0), (4, 8, 2, 480, 640))
        result = panel.inspect_panels(frozen, VALID)
        self.assertEqual(result["supported_pairs"], 0)
        self.assertEqual(result["cycle"]["state"], "not_tested")
        with self.assertRaisesRegex(ValueError, "readonly"):
            panel.inspect_panels(frozen[:, :4], VALID)
        with self.assertRaisesRegex(ValueError, "validity"):
            panel.inspect_panels(frozen, np.full(VALID.shape, 7, "u1"))


if __name__ == "__main__":
    cv.setNumThreads(1)
    cv.setRNGSeed(0)
    unittest.main(verbosity=2)
