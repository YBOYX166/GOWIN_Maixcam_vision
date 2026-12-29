"""Synthetic controls for native stereo, affine discovery and held vetoes."""
import json
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if __package__:
    from . import affine_loops as affine
    from .test_prints import VALID, artwork, roll
else:
    import affine_loops as affine
    from test_prints import VALID, artwork, roll

p = affine.p


def sheet(tilted):
    """Two translated eyes with a known image-domain affine print only."""
    paper = artwork(113)
    matrix = np.float64([[1., 0., 0.], [0., 1., 0.]])
    if tilted:
        matrix[:, :2] = 1.5*np.array([[2.**-.5, 0.], [-.2, 1.]])
    images, views = [], []
    for eye in (0, 1):
        matrix[:, 2] = [178.-13.*eye, 140.]
        image = cv.warpAffine(paper, matrix, p.SIZE)
        mask = np.uint8(image > 0)
        bounds = cv.boundingRect(mask)
        region = mask, bounds, np.eye(2, 3), None
        images.append(image)
        views.append(p._view(image, region))
    return images, affine._ordered(tuple(views), p._mutual(*views))


def planar_rows():
    xy = np.float64([(x, y) for x in range(100, 205, 20) for y in range(100, 196, 21)])
    h = np.array([[.7, 0., 73.], [-.2, 1., 49.], [0., 0., 1.]])
    sa, sb = np.eye(3), np.eye(3)
    sa[0, 2], sb[0, 2] = -15., -12.
    target = p._project(h, xy)
    rows = np.stack((xy, target, p._project(sa, xy), p._project(sb, target)), axis=1)
    return np.float32(rows), (h, sb @ h @ np.linalg.inv(sa))


class TestGeometry(unittest.TestCase):
    def test_tilt_matches_are_measured_in_original_pixels(self):
        first, a = sheet(False)
        _, b = sheet(True)
        variant = affine._variant(first, a, 2.**-.5, -.2)
        links = affine._links(variant, b)
        self.assertGreaterEqual(len(links), 8)
        models, loops, inliers = affine._discover(a, b, first, [links])
        self.assertGreaterEqual(inliers, 8)
        self.assertGreaterEqual(loops, inliers)
        for eye, model in enumerate(models):
            origin = [178.-13.*eye, 140.]
            xy = np.array([[40., 40.], [90., 120.], [180., 90.], [211., 22.]])
            expect = xy @ (1.5*np.array([[2.**-.5, -.2], [0., 1.]])) + origin
            actual = p._project(model.matrix, xy+origin)
            self.assertLess(np.max(np.linalg.norm(actual-expect, axis=1)), 2.)

    def test_one_site_votes_once_across_every_virtual_view(self):
        rows, _ = planar_rows()
        repeated = [rows, rows+.9, rows-.4, rows+.25]
        conflict = rows[[0]].copy()
        conflict[0, 1:] += 100.
        unique = affine._unique([*repeated, conflict])
        self.assertEqual(len(unique), len(rows))
        np.testing.assert_array_equal(unique, rows)
        with self.assertRaisesRegex(p._Insufficient, "too_few_four_image_loops"):
            affine._discover(None, None, None, [batch[:7] for batch in repeated])

    def test_two_disjoint_planes_cannot_pool_their_inliers(self):
        left, _ = planar_rows()
        right = left.copy()
        right[:, (0, 2), 0] += 200.
        right[:, (1, 3), 0] += 260.
        rows = np.concatenate([left, right])
        planes = list(affine._planes(rows))
        self.assertTrue(any(m[:len(left)].all() and not m[len(left):].any() for m in planes))
        self.assertTrue(any(m[len(left):].all() and not m[:len(left)].any() for m in planes))

    def test_stereo_constraint_rejects_incompatible_temporal_models(self):
        rows, matrices = planar_rows()
        pair = tuple(p._Proposal(m, None, None, (), 0.) for m in matrices)
        affine._closure(rows, pair)
        pair[1].matrix[0, 2] += 5.
        with self.assertRaisesRegex(p._Insufficient, "inconsistent_stereo_transfer"):
            affine._closure(rows, pair)
        with self.assertRaisesRegex(p._Insufficient, "nonplanar_stereo"):
            affine._stereo_plane(rows[:, 2], rows[:, 0])


class TestWalk(unittest.TestCase):
    def inspect(self, pixels):
        report = affine.inspect_affine(pixels, VALID)
        self.assertFalse(pixels.flags.writeable)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        self.assertEqual(report["supported_pairs"], sum(r["supported"] for r in report["pairs"]))
        self.assertTrue(report["advisory_only"])
        for key in ("metric_authorized", "identity_verified", "accuracy_verified"):
            self.assertIs(report[key], False)
        for row in report["pairs"]:
            if row["supported"]:
                self.assertGreaterEqual(row["common_inliers"], 8)
                self.assertGreaterEqual(row["four_image_loops"], row["common_inliers"])
                self.assertGreaterEqual(row["held_tiles_min"], 4)
                self.assertLessEqual(row["p90_px"], 2.)
        return report

    def test_three_confirmations_and_cycle(self):
        report = self.inspect(roll())
        self.assertEqual(report["supported_pairs"], 3, report)
        self.assertEqual(report["cycle"]["state"], "consistent")

    def test_held_replacement_gets_one_veto_and_no_retry(self):
        with patch.object(affine, "_grow", wraps=affine._grow) as search:
            report = self.inspect(roll("changed_challenge"))
        search.assert_called_once()
        self.assertEqual([r["supported"] for r in report["pairs"]], [False, True, False])
        self.assertEqual(report["cycle"]["state"], "not_tested")
        self.assertTrue(all("common_inliers" in r for r in report["pairs"]))

    def test_negative_print_controls(self):
        for name in ("empty", "periodic", "translated", "replacement", "changed_together"):
            with self.subTest(case=name):
                report = self.inspect(roll(name))
                self.assertEqual(report["supported_pairs"], 0, report)

    def test_eye_order_row_and_reuse_are_hard_vetoes(self):
        report = self.inspect(roll()[:, :, ::-1])
        self.assertEqual(report["supported_pairs"], 0, report)
        for name in ("row_error", "reused"):
            with self.subTest(case=name):
                report = self.inspect(roll(name))
                self.assertEqual([r["supported"] for r in report["pairs"]],
                                 [False, True, False], report)

    def test_readonly_and_mask_contract(self):
        image = np.broadcast_to(np.uint8(0), (4, 8, 2, 480, 640))
        with self.assertRaisesRegex(ValueError, "readonly"):
            affine.inspect_affine(image.copy(), VALID)
        with self.assertRaisesRegex(ValueError, "validity"):
            affine.inspect_affine(image, np.full(VALID.shape, 3, np.uint8))


if __name__ == "__main__":
    cv.setNumThreads(1)
    cv.setRNGSeed(0)
    unittest.main(verbosity=2)
