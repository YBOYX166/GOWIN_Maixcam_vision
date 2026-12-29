"""Analytic cuboids only. Never call the archived-prediction reader."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("edge_switch_coverage", Path(__file__).with_name("coverage.py"))
cov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cov)

CAM = dict(fx=620., fy=615., cx=319.5, cy=239.5, d_cx=.25, baseline_mm=30.)
FRONT = frozenset(range(4))
IDENTITY = tuple(range(8))
DIRECT = {IDENTITY: {FRONT}}
PAIRS = [(0, 1), (1, 2), (2, 0)]


def make(yaw, depth=154., mapping=IDENTITY):
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.array([[0., -1., 0.], [c, 0., s], [-s, 0., c]])
    local = (cov.lines.COEFFICIENTS - [0., .5, 0.]) * [160., 280., depth]
    points = np.array([15., 100., 1000.]) + local @ axes
    return cov.view(points[np.argsort(mapping)], CAM)


class TestSwitch(unittest.TestCase):
    def test_same_wall_two_directed_edges_switch(self):
        views = [make(v) for v in (.48, -.48, 0.)]
        counts = cov.triangle(views, DIRECT, DIRECT, DIRECT)
        self.assertEqual(counts["forced_directed_edges"], 2)
        self.assertEqual(counts["rigid_both_switched"], 1)
        self.assertEqual(counts["unique_wall_given_closure"], 1)

    def test_quarter_turn_relabel_preserves_ordered_edges(self):
        turn = tuple(((i & 1) | ((i & 2) << 1) | ((i & 4) >> 1)) ^ 2 for i in range(8))
        a, b, c = make(.48), make(-.48, mapping=turn), make(0.)
        inverse = tuple(int(i) for i in np.argsort(turn))
        second = frozenset(turn[j] for j in FRONT)
        self.assertIn(FRONT, cov.possibilities(a, b)[turn])
        self.assertIn(second, cov.possibilities(b, c)[inverse])
        n = cov.triangle([a, b, c], {turn: {FRONT}}, DIRECT, {inverse: {second}})
        self.assertEqual(n["forced_directed_edges"], 2)
        self.assertEqual(n["rigid_both_switched"], 1)

    def test_nonclosing_maps_and_inconsistent_panels(self):
        views = [make(.48), make(.48), make(.48)]
        wrong = {tuple(i ^ 2 for i in range(8)): {FRONT}}
        bad = cov.triangle(views, DIRECT, DIRECT, wrong)
        self.assertEqual(bad["closed_maps"], 0)
        side = {IDENTITY: {frozenset((0, 1, 4, 5))}}
        partial = cov.triangle(views, DIRECT, DIRECT, side)
        self.assertEqual(partial["closed_maps"], 1)
        self.assertEqual(partial["common_wall"], 0)

    def test_ambiguous_matches_are_only_an_upper_bound(self):
        views = {i: make(yaw) for i, yaw in enumerate((.48, -.48, 0.))}
        stats = cov.analyze(views, PAIRS)
        self.assertEqual(stats["visits"]["rigid_both_switched"], 3)
        self.assertEqual(stats["triangles"]["forced_directed_edges"], 0)
        self.assertFalse(stats["signed_mapping_stored"] or stats["physical_identity"])
        self.assertEqual(stats["next_step"], "verify_signed_wall_links")

    def test_one_eye_only_is_not_a_fold_or_silhouette(self):
        v = make(np.arcsin(.14))
        self.assertEqual(cov.role(v, v.planes[FRONT][0], 0, 1), ("mixed", False))

    def test_small_face_and_size_conflict_are_separate_vetoes(self):
        thin = [make(yaw, depth=5.) for yaw in (.48, -.48, 0.)]
        result = cov.triangle(thin, DIRECT, DIRECT, DIRECT)
        self.assertEqual(result["switched"], 1)
        self.assertEqual(result["resolved"], 0)
        different = [make(.48), make(-.48), make(0., depth=210.)]
        counts = cov.triangle(different, DIRECT, DIRECT, DIRECT)
        self.assertEqual(counts["both_switched"], 1)
        self.assertEqual(counts["rigid_opposite_supported"], 0)

    def test_no_indirect_links_or_invented_visibility(self):
        views = {i: make(yaw) for i, yaw in enumerate((0., .01, -.01))}
        self.assertEqual(cov.analyze(views, PAIRS[:2])["triangles"]["triangle"], 0)
        self.assertEqual(cov.analyze(views, PAIRS)["next_step"], "stop")
        with self.assertRaisesRegex(ValueError, "invalid_direct_link"):
            cov.analyze(views, PAIRS + [(1, 0)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
