"""Sparse synthetic controls. No real sets, optical calibration or CPU replay."""
from contextlib import redirect_stderr
from io import StringIO
import json
import unittest
from unittest.mock import patch
import weakref

if __package__:
    from . import compare_prints as compare
else:
    import compare_prints as compare

np, walk = compare.np, compare.walk


class Eye:
    def __init__(self, i):
        self.c = np.array([30.*i, 0., 0.])

    def unit_z(self, pixels):
        return (pixels-[39.5, 29.5])/66.


EYES = (Eye(0), Eye(1))


def mock_paper(code, repeated):
    return np.full((8, 8), code % 251, np.float32)


def report(links=(True, False, False)):
    pairs = [dict(stops=list(pair), supported=ok,
                  reason="repeatable_local_print" if ok else "no_shared_plane")
             for pair, ok in zip(compare.prints.PAIRS, links, strict=True)]
    return dict(scope="local_print_only", supported_pairs=sum(links), pairs=pairs,
                cycle=dict(state="consistent" if all(links) else "not_tested"),
                advisory_only=True, identity_verified=False, accuracy_verified=False,
                metric_authorized=False)


def pixels():
    gray = np.zeros((4, 8, 2, 6, 8), "u1")
    valid = np.ones((2, 6, 8), bool)
    gray.flags.writeable = valid.flags.writeable = False
    return gray, valid


class Controls(unittest.TestCase):
    def test_nominal_schedule_and_supported_centres(self):
        self.assertEqual(compare._layout(EYES, 1000, "normal"), walk.layout(EYES))
        for tier in compare.TIERS:
            common, bodies = compare._layout(EYES, tier, "normal")
            self.assertIsNone(bodies[0])
            self.assertEqual(len(bodies), 4)
            for heading, b in zip((32., 52., 72.), bodies[1:], strict=True):
                self.assertAlmostEqual(np.linalg.norm(b["center_local"]), tier)
                self.assertEqual(b["dims"], [420., 210., 320.] if tier == 2000 else list(walk.DIMS))
                self.assertEqual(common["elevation"], 650. if tier == 2000 else 500.)
                self.assertEqual(b["center_local"][1]+.5*b["dims"][2], common["elevation"])
                np.testing.assert_allclose(b["axes_local"], walk.recipe.axes(np.deg2rad(heading)))
        with self.assertRaisesRegex(ValueError, "unknown_synthetic_control"):
            compare._layout(EYES, 2000, "arbitrary")

    @patch.object(compare.radiance, "_paper", mock_paper)
    def test_interventions_preserve_backdrop_and_separate_art(self):
        common, bodies = compare._layout(EYES, 1000, "same_print_other_boxes")
        self.assertEqual(len({tuple(b["dims"]) for b in bodies[1:]}), 3)
        reference = compare._Scene(common, bodies[1], "normal", 1)
        all_codes, exposed = set(), set()
        for i, body in enumerate(bodies[1:], 1):
            copy = compare._Scene(common, body, "same_print_other_boxes", i)
            np.testing.assert_array_equal(copy.paper, reference.paper)
            other = compare._Scene(common, body, "unrelated_prints", i)
            np.testing.assert_array_equal(other.floor, reference.floor)
            np.testing.assert_array_equal(other.paint, reference.paint)
            all_codes.update(int(p[0, 0]) for p in other.paper)
            partial = compare._Scene(common, body, "disjoint_printed_faces", i)
            active = {0, 1, 2} - set(partial.bare)
            self.assertEqual(len(active), 1)
            self.assertFalse(exposed.intersection(active))
            exposed.update(active)
        self.assertEqual(len(all_codes), 9)
        self.assertEqual(exposed, {0, 1, 2})

    @patch.object(compare.radiance, "_paper", mock_paper)
    def test_blank_removes_tape_and_ink_without_changing_background(self):
        common, bodies = compare._layout(EYES, 1000, "unprinted")
        body = dict(bodies[1], axes_local=walk.recipe.axes(0.).tolist())
        bare = compare._Scene(common, body, "unprinted", 1)
        normal = compare._Scene(common, body, "normal", 1)
        origin = np.zeros(3)
        rays = np.array([[0., .45, 1.], [.08, .45, 1.], [-.07, .45, 1.], [2., .45, 1.]])
        field = bare.shade(origin, rays)
        np.testing.assert_allclose(field[:3], 181.*.99, rtol=1.e-6)
        self.assertEqual(field[3], normal.shade(origin, rays)[3])

    @patch.object(compare.radiance, "_paper", mock_paper)
    def test_sparse_uncovered_sensor_matches_original_eight_exposures(self):
        common, bodies = compare._layout(EYES, 1000, "normal")
        settings = dict(shape=(60, 80), samples=((0., 0.),))
        scene = compare._Scene(common, bodies[1], "normal", 1)
        expected = np.stack(list(walk.burst(common, bodies[1], EYES, walk.NOISE[1], **settings)))
        observed = np.stack(list(compare._exposures(scene, EYES, walk.NOISE[1], **settings)))
        np.testing.assert_array_equal(observed, expected)
        self.assertEqual(observed.shape, (8, 2, 60, 80))
        self.assertEqual(len({a.tobytes() for pair in observed for a in pair}), 16)


class PairedEvaluation(unittest.TestCase):
    def test_pixel_only_same_input_seed_and_denominator(self):
        gray, valid = pixels()
        calls = []

        def inspect(x, v):
            self.assertIs(x, gray)
            self.assertIs(v, valid)
            self.assertEqual(x.shape[:3], (4, 8, 2))
            calls.append(True)
            return report((len(calls) == 1, len(calls) == 2, False))

        with patch.object(compare.prints, "inspect_prints", inspect), \
                patch.object(compare.affine_loops, "inspect_affine", inspect), \
                patch.object(compare.cv, "setRNGSeed") as reset:
            result = compare._compare(gray, valid)
        self.assertEqual([c.args for c in reset.call_args_list], [(0,), (0,)])
        self.assertEqual(len(calls), 2)
        self.assertEqual((result["affine_only"], result["native_only"]), (1, 1))
        self.assertEqual(compare._totals([result])["attempted_pairs"], 3)

    def test_changes_or_authority_abort_the_comparison(self):
        def change(x, _):
            x.flags.writeable = True
            x[0, 0, 0, 0, 0] = 5
            x.flags.writeable = False
            return report()

        with patch.object(compare.prints, "inspect_prints", change), \
                patch.object(compare.affine_loops, "inspect_affine") as second:
            with self.assertRaisesRegex(ValueError, "inspector_changed_pixels"):
                compare._compare(*pixels())
            second.assert_not_called()
        with self.assertRaisesRegex(ValueError, "non_advisory"):
            compare._summarize(dict(report(), identity_verified=True))
        with self.assertRaisesRegex(ValueError, "invalid_cycle"):
            compare._summarize(dict(report(), cycle=dict(state="consistent")))

    def test_memory_lifetime_ends_before_the_next_group(self):
        refs = []

        def render(*args):
            raw, _ = pixels()
            refs.append(weakref.ref(raw))
            return raw

        def correct(raw):
            self.assertIs(raw, refs[0]())
            data, valid = pixels()
            refs.extend([weakref.ref(data), weakref.ref(valid)])
            return data, valid

        def inspect(data, valid):
            self.assertIsNone(refs[0]())
            self.assertIs(data, refs[1]())
            self.assertIs(valid, refs[2]())
            return {}

        with patch.object(compare, "_render", render), \
                patch.object(walk.intake.reader, "corrected", correct), \
                patch.object(compare, "_compare", inspect):
            result = compare._one({}, EYES, 1000, "normal")
        self.assertEqual(result, dict(tier_mm=1000, case="normal"))
        self.assertTrue(all(r() is None for r in refs))

    def test_full_schedule_counts_identity_counterexample_separately(self):
        def one(cal, eyes, tier, case):
            positive = case in ("normal", "same_print_other_boxes")
            summary = compare._summarize(report((positive,)*3))
            return dict(tier_mm=tier, case=case, native=summary, affine=summary,
                        affine_only=0, native_only=0)

        with patch.object(walk.grid, "_camera", return_value={}), \
             patch.object(walk.grid.cp, "validated_camera"), \
             patch.object(walk, "Eye", side_effect=EYES), \
             patch.object(compare, "_one", one), \
             patch.object(walk.grid, "bind", side_effect=AssertionError("no_model")), \
             patch.object(walk.intake.reader, "load", side_effect=AssertionError("no_set")), \
             patch.object(walk.intake, "execute", side_effect=AssertionError("no_replay")), \
             patch.object(compare.gc, "collect") as collect, redirect_stderr(StringIO()):
            result = compare.main([])
            with self.assertRaises(SystemExit):
                compare.main(["--run"])
        self.assertEqual(collect.call_count, 10)
        self.assertEqual(len(result["results"]), 10)
        self.assertEqual(result["normal"]["attempted_pairs"], 6)
        self.assertEqual(result["normal"]["native"]["consistent_cycles"], 2)
        self.assertEqual(result["identity_counterexamples"]["affine"]["supported_pairs"], 6)
        self.assertEqual(result["no_common_print"]["attempted_pairs"], 18)
        self.assertEqual(result["no_common_print"]["native"]["supported_pairs"], 0)
        self.assertFalse(result["identity_verified"] or result["metric_authorized"]
                         or result["model_replayed"] or result["accuracy_verified"])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)


if __name__ == "__main__":
    compare.cv.setNumThreads(1)
    unittest.main(verbosity=2)
