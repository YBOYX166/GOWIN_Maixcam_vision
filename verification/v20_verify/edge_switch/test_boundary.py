"""Analytic geometry and synthetic radiometry only. No replay or sealed inputs."""
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boundary as b
from test_directed import KEYS, complete, poses

np = b.np
SIDE = 120
QUAD = [[30., 20.], [150., 20.], [150., 140.], [30., 140.]]
FOLD = [[30., 20.], [30., 140.], [10., 140.], [10., 20.]]


def sticker(seed, *, fold=False, shift=0, symmetric=False, flat=False):
    """Same interior, independently textured exterior, strong step at x=30.5."""
    size = (161, 201)
    inside = np.random.default_rng(7).uniform(-20., 20., size)
    if symmetric:
        inside = (inside + inside[::-1]) * .5
    outside = np.random.default_rng(seed).uniform(-20., 20., size)
    if flat:
        outside.fill(0.)
    field = np.where(np.arange(size[1]) > 30, 190. + inside, 55. + outside)
    image = np.roll(field.astype("f"), shift, axis=1)
    return b.sample(b.chart(QUAD, FOLD if fold else None), SIDE, SIDE, (image, image))


def compare(a, c, shift=None):
    metrics = defaultdict(list)
    if shift is None:
        shift = b.register(a, c)
    b.termination(a, c, b.locate(a.profiles), b.locate(c.profiles), shift, metrics)
    return metrics


class TestBoundary(unittest.TestCase):
    def test_disjoint_middle_pair_means_widen_before_addition(self):
        def pair(i):
            return dict(left=np.full((2, 3), 250+i, "u1"), right=np.full((2, 3), i, "u1"))
        # Deliberately inaccessible appearance and challenge slots.
        frames = (None, None, pair(2), pair(3), pair(4), pair(5), None, None)
        lo, hi = b.middle(frames, "left")
        self.assertTrue((lo == 252.5).all() and (hi == 254.5).all())
        self.assertEqual(lo.dtype, np.float32)
        self.assertTrue((b.middle(frames, "right")[1] == 4.5).all())

    def test_directed_endpoints_and_projective_pixel_units(self):
        vs = poses()
        result = b.d.select(vs, KEYS, complete(vs))
        for track in result.tracks:
            charts, _, _ = b.geometry(track, vs)
            for (i, eye), chart in charts.items():
                uv = vs[track.visits[i]].uv[eye]
                v = np.array([0., 1.])
                np.testing.assert_allclose(chart.xy(0., v), uv[list(track.edge[i])], atol=.0001)
                np.testing.assert_allclose(chart.xy(1., v), uv[list(track.opposite[i])], atol=.0001)
                self.assertEqual(chart.adjacent is None, track.roles[i] == "outline")
                s, c = chart.scale(v)
                for delta in (-2.5, 1.75):
                    u = delta/(s-c*delta)
                    pixel = (chart.xy(u, v)-chart.xy(0., v)) @ chart.inward
                    np.testing.assert_allclose(pixel, delta, atol=1.e-6)

    def test_known_normal_offset_and_interior_registration(self):
        first, second = sticker(1), sticker(2, fold=True, shift=1)
        peak = b.locate(first.profiles)
        self.assertAlmostEqual(peak.offset, .5, delta=.1)
        self.assertTrue(.125 <= peak.radius <= 1.)
        shift = b.register(first, second)
        np.testing.assert_allclose(shift * SIDE, [1., 0.], atol=.1)
        metrics = compare(first, second, shift)
        self.assertLess(metrics["transfer_error_px"][0], .2)
        self.assertGreater(metrics["cc_drop"][0], .5)

    def test_same_print_continues_across_strong_step(self):
        with self.assertRaisesRegex(b.Veto, "print_continues"):
            compare(sticker(1), sticker(1, fold=True))

    def test_featureless_exterior_is_not_evidence_of_termination(self):
        with self.assertRaisesRegex(b.Veto, "flat_outer"):
            compare(sticker(1, flat=True), sticker(2, fold=True, flat=True))

    def test_symmetric_texture_fails_endpoint_negative_control(self):
        with self.assertRaisesRegex(b.Veto, "endpoint_ambiguous"):
            compare(sticker(1, symmetric=True), sticker(2, fold=True, symmetric=True), (0., 0.))

    def test_wrong_transfer_is_not_recentered_on_visible_gradient(self):
        with self.assertRaisesRegex(b.Veto, "transfer_mismatch"):
            compare(sticker(1), sticker(2, fold=True), (2./SIDE, 0.))

    def test_weak_double_and_temporally_reversed_steps(self):
        for signal in (np.zeros_like(b.NORMAL), 90.+8.*b.NORMAL,
                       np.where(abs(b.NORMAL) < 1., 180., 40.)):
            with self.assertRaises(b.Veto):
                b.locate(np.tile(signal, (2, 32, 1)))
        profiles = sticker(1).profiles.copy()
        profiles[1] = 255.-profiles[1]
        with self.assertRaisesRegex(b.Veto, "unstable_polarity"):
            b.locate(profiles)

    def test_validation_texture_cannot_choose_registration(self):
        a, c = sticker(1), sticker(2, fold=True)
        before = b.register(a, c)
        atlas = c.atlas.copy()
        atlas[1] = 100.
        changed = replace(c, atlas=atlas)
        np.testing.assert_array_equal(b.register(a, changed), before)
        with self.assertRaisesRegex(b.Veto, "flat_inner"):
            compare(a, changed)

    def test_both_switch_pairs_both_eyes_and_summary_only(self):
        a, c = sticker(1), sticker(2, fold=True)
        roles = ("outline", "fold", "outline")
        strips = {(i, eye): (c if i == 1 else a) for i in range(3) for eye in (0, 1)}
        good = b.Audit()
        good.add(roles, True, strips)
        report = good.report()
        self.assertEqual(report["tracks"]["exclusive_both_pairs"], 1)
        self.assertEqual(report["tracks"]["exclusive_resolved_offset"], 1)
        self.assertEqual(report["cross_pose_eye_slots"]["supported"], 4)
        self.assertFalse(report["accuracy_verified"] or report["physical_identity"])
        self.assertNotIn("visits", json.dumps(report, allow_nan=False))
        strips[1, 1] = sticker(1, fold=True)
        bad = b.Audit()
        bad.add(roles, True, strips)
        self.assertEqual(bad.pairs["supported"], 2)
        self.assertEqual(bad.tracks["any_bilateral_pair"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
