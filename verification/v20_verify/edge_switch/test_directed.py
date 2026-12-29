"""Synthetic cuboids and numeric textures. Never open a roll or a prediction."""
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import directed as d
from test_coverage import CAM, FRONT, IDENTITY, make

np, faces = d.np, d.faces
KEYS = (0, 1, 2)


def poses():
    return {i: make(yaw) for i, yaw in enumerate((.48, -.48, 0.))}


def link(views, i, j, x=FRONT, y=FRONT):
    m = faces.Match(views[i].planes[x][0], views[j].planes[y][0], .91, 8)
    return faces.Link(i, j, (m,), *faces.permutation(m))


def complete(views):
    return tuple(link(views, a, b) for a, b in combinations(KEYS, 2))


class TestDirected(unittest.TestCase):
    def test_original_matcher_opaque_order_and_right_veto(self):
        keys = ("visit_z", "refusal_slot", "visit_a", "visit_b")
        views = {keys[i]: v for i, v in zip((0, 2, 3), poses().values(), strict=True)}
        band = np.random.default_rng(20).standard_normal((80, 80)).astype("f")

        def chips(k, right):
            ids = views[keys[k]].planes[FRONT][0]
            return d._Prints((faces.Face(ids, False, band, right),))

        data = [chips(0, band), None, chips(2, band), chips(3, band)]
        edges = faces.links(data)
        expected = [[keys[i], keys[j]] for i, j in combinations((0, 2, 3), 2)]
        d._bind(keys, edges, expected)
        result = d.select(views, keys, edges)
        self.assertEqual(result.tracks[0].visits, (keys[0], keys[2], keys[3]))
        self.assertEqual(result.report["triangles"]["rigid_both_switched"], 1)
        self.assertNotIn("visit_z", json.dumps(result.report))
        with self.assertRaisesRegex(ValueError, "direct_graph_drift"):
            d._bind(keys, edges, expected[::-1])
        data[3] = chips(3, -band)
        with self.assertRaisesRegex(ValueError, "direct_graph_drift"):
            d._bind(keys, faces.links(data), expected)

    def test_matcher_only_uses_first_left_last_right(self):
        corners = d.cov.lines.COEFFICIENTS * [160., 280., 154.] + [0., 0., 1000.]
        frames = [dict(left=np.full((3, 4), i, np.uint8),
                       right=np.full((3, 4), 100 + i, np.uint8)) for i in range(8)]
        with patch.object(faces, "extract", return_value=()) as extract:
            d._prints(frames, {"corners": corners}, CAM)
        left, right, points, cam = extract.call_args.args
        self.assertTrue(np.all(left == .5) and np.all(right == 106.5))
        self.assertFalse(left.flags.writeable or right.flags.writeable)
        self.assertEqual(left.dtype, np.float32)
        np.testing.assert_allclose(points, corners)
        self.assertEqual(cam, CAM)

    def test_quarter_turn_maps_parallel_endpoints(self):
        turn = tuple(((i & 1) | ((i & 2) << 1) | ((i & 4) >> 1)) ^ 2 for i in range(8))
        other = frozenset(turn[i] for i in FRONT)
        vs = poses()
        vs[1] = make(-.48, mapping=turn)
        edges = (link(vs, 0, 1, FRONT, other), link(vs, 0, 2), link(vs, 1, 2, other, FRONT))
        result = d.select(vs, KEYS, edges)
        self.assertEqual(len(result.tracks), 2)
        self.assertEqual(result.report["distinct_opposite_pairs"], 1)
        self.assertEqual(result.report["exclusive_wall_edges"], 2)
        for t in result.tracks:
            self.assertEqual(t.maps, (IDENTITY, turn, IDENTITY))
            self.assertEqual(t.axis, (1, 2, 1))
            self.assertEqual(set(t.roles), {"fold", "outline"})
            self.assertEqual(set(t.opposite_roles), {"fold", "outline"})
            for pair in (t.edge, t.opposite, t.walls):
                self.assertEqual(pair[1], tuple(turn[i] for i in pair[0]))
            for (a, b), (c, e), axis in zip(t.edge, t.opposite, t.axis, strict=True):
                self.assertEqual((c, e), (a ^ (1 << axis), b ^ (1 << axis)))

    def test_one_switched_boundary_and_stable_opposite(self):
        vs = poses()
        vs[1] = make(.40)
        result = d.select(vs, KEYS, complete(vs))
        self.assertEqual(result.report["triangles"]["rigid_both_switched"], 0)
        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(len(set(result.tracks[0].opposite_roles)), 1)
        self.assertFalse(result.report["physical_identity"])

    def test_missing_direct_witness_and_mapping_drift(self):
        vs = poses()
        edges = complete(vs)
        self.assertEqual(d.select(vs, KEYS, edges[:2]).report["triangles"]["triangle"], 0)
        corrupt = replace(edges[0], mapping=tuple(i ^ 2 for i in range(8)))
        with self.assertRaisesRegex(ValueError, "invalid_direction"):
            d.select(vs, KEYS, (corrupt, *edges[1:]))
        with self.assertRaisesRegex(ValueError, "invalid_direct_link"):
            d.select(vs, KEYS, (*edges, edges[0]))

    def test_same_cycle_different_wall_and_nonclosing_cycle(self):
        vs = {i: make(.48) for i in KEYS}
        side = next(x for x, (_, roof) in vs[0].planes.items() if not roof and x != FRONT)
        ab, ac, _ = complete(vs)
        result = d.select(vs, KEYS, (ab, ac, link(vs, 1, 2, side, side)))
        self.assertEqual(result.report["triangles"]["closed_maps"], 1)
        self.assertEqual(result.report["triangles"]["common_wall"], 0)
        bad = d.select(vs, KEYS, (ab, ac, link(vs, 1, 2, FRONT, side)))
        self.assertEqual(bad.report["triangles"]["closed_maps"], 0)
        self.assertFalse(bad.tracks)

    def test_roof_only_cannot_certify_an_unmatched_wall(self):
        basis = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        coords = (d.cov.lines.COEFFICIENTS - [0., .5, 0.]) * [160., 280., 240.]
        v = d.cov.view([15., 350., 1000.] + coords @ basis, CAM)
        roof = next(x for x, (_, top) in v.planes.items() if top)
        vs = dict.fromkeys(KEYS, v)
        edges = tuple(link(vs, a, b, roof, roof) for a, b in combinations(KEYS, 2))
        result = d.select(vs, KEYS, edges)
        self.assertEqual(result.report["triangles"]["common_roof"], 1)
        self.assertEqual(result.report["triangles"]["common_wall"], 0)
        self.assertFalse(result.tracks)

    def test_size_and_resolution_vetoes(self):
        thin = {i: make(yaw, depth=5.) for i, yaw in enumerate((.48, -.48, 0.))}
        result = d.select(thin, KEYS, complete(thin))
        self.assertEqual(result.report["triangles"]["switched"], 1)
        self.assertFalse(result.tracks)
        vs = poses()
        vs[2] = make(0., depth=210.)
        result = d.select(vs, KEYS, complete(vs))
        self.assertEqual(result.report["triangles"]["both_switched"], 1)
        self.assertEqual(result.report["next_step"], "stop")

    def test_repeated_artwork_competitor_is_not_an_exclusive_wall(self):
        vs = poses()
        vs[3] = make(.31)
        result = d.select(vs, (*KEYS, 3), (*complete(vs), link(vs, 0, 3)))
        self.assertEqual(len(result.tracks), 2)
        self.assertEqual(result.report["visits"]["rigid_opposite_supported"], 3)
        self.assertEqual(result.report["visits"]["exclusive_wall_supported"], 0)
        self.assertFalse(any(t.exclusive_wall for t in result.tracks))


if __name__ == "__main__":
    unittest.main(verbosity=2)
