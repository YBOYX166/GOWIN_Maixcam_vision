"""Tiny in-memory synthetic controls. No board, captures or native builds."""
import os
from functools import partial
from pathlib import Path
import site
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    if os.name == "nt":
        import ctypes as ct
        kernel = ct.windll.kernel32
        kernel.GetCurrentProcess.restype = ct.c_void_p
        process = ct.c_void_p(kernel.GetCurrentProcess())
        mask, system = ct.c_size_t(), ct.c_size_t()
        if not kernel.GetProcessAffinityMask(process, ct.byref(mask), ct.byref(system)):
            raise ct.WinError()
        if not kernel.SetProcessAffinityMask(process, ct.c_size_t(mask.value & -mask.value)):
            raise ct.WinError()
        kernel.SetPriorityClass(process, 0x40)  # IDLE_PRIORITY_CLASS, this test only.

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
if sys.flags.no_user_site and site.getusersitepackages() not in sys.path:
    # OpenCV may be installed separately from the system NumPy/SciPy.
    sys.path.append(site.getusersitepackages())
import cv2
import numpy as np

if __name__ == "__main__":
    cv2.setNumThreads(1)

from geometry_v11 import field_corner
from geometry_v11.joint import bundle, facets, uprights
from geometry_v11.optics import anchor, bootstrap, native
from geometry_v11.v19 import cold_groups, cold_seed, track_seed
from geometry_v11.v19.work_cut import Retired
from geometry_v11.v20.reentry import fast_rim, local, rim_seed


def fixture():
    cam = dict(fx=190., fy=190., cx=80., cy=64., d_cx=0., baseline_mm=18., width=160, height=128)
    chart = field_corner.Chart(([0., -1., 0.], 40.), cam)
    profile = field_corner.Profile(-42., 0., 42., 11.5, np.pi/4)
    x = np.arange(-39., 40., 3.)
    d = profile.at(x, chart.F)
    columns = uprights.Columns(x, d*chart.h/chart.B, d, np.full(x.shape, 80., "f"), np.full(x.shape, 75.))
    box = chart.box(profile, 75.)
    eyes = []
    for view in ("left", "right"):
        img = np.full((128, 160), 10, "u1")
        points = np.rint(box[view]).astype("i")
        cv2.fillConvexPoly(img, points[[0, 1, 3, 2]], 98)
        cv2.fillConvexPoly(img, points[[0, 1, 5, 4]], 203)
        img.flags.writeable = False
        eyes.append(img)
    code = np.rint(profile.at(np.arange(160)-80., chart.F)*64.).astype("u2")
    q = np.tile(code, (128, 1))
    return chart, tuple(eyes), columns, (1., profile, box, {}), q


def compare(test, a, b):
    test.assertIs(type(a), type(b))
    if isinstance(a, dict):
        test.assertEqual(list(a), list(b))
        for name in a:
            compare(test, a[name], b[name])
    elif isinstance(a, (tuple, list)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            compare(test, x, y)
    elif isinstance(a, (uprights.Mode, field_corner.Profile)):
        compare(test, vars(a), vars(b))
    elif isinstance(a, (np.ndarray, np.generic, float)):
        x, y = np.asarray(a), np.asarray(b)
        test.assertEqual((x.shape, x.dtype, x.tobytes()), (y.shape, y.dtype, y.tobytes()))
    else:
        test.assertEqual(a, b)


class FastRim(unittest.TestCase):
    def test_grouped_reduction_ties(self):
        chart, _, cols, _, _ = fixture()
        peaks = [(x, .8) for x in (-42., -29., -17., 0., 17., 29., 42.)]
        for c in (cols, uprights.Columns(*(np.repeat(a, 2) for a in vars(cols).values()))):
            reference = c.modes()
            self.assertTrue(reference)
            compare(self, reference, cold_groups.modes(c))
            direct = uprights.triples(chart, c, reference[0], peaks)
            self.assertTrue(direct)
            compare(self, direct, cold_groups.triples(chart, c, reference[0], peaks))

    def test_exact_optical_rows(self):
        chart, eyes, columns, _, _ = fixture()
        for views in (eyes, (eyes[0], np.zeros_like(eyes[1]))):
            old = list(rim_seed.candidates(chart, views, columns))
            if views is eyes:
                self.assertTrue(old)
            else:
                self.assertFalse(old)
            compare(self, old, list(fast_rim.candidates(chart, views, columns)))

    def test_cold_chart_and_fallback(self):
        # Use the real two-call rim cache. Replace only DLL samplers with
        # portable equivalents, so the small sensor stays entirely synthetic.
        chart, eyes, columns, _, _ = fixture()
        ordinary = native.Chart((chart.n, chart.h), chart.cam)
        cold = cold_seed.Nomination(ordinary)
        reference = list(rim_seed.candidates(ordinary, eyes, columns))
        self.assertTrue(reference)
        compare(self, reference, list(local.fast_rim.candidates(ordinary, eyes, columns)))
        transitions = rim_seed.transitions

        def sample(views, x, y, d, offset):
            for i, image in enumerate(views):
                a, valid_a = ordinary.sample(image, x, y + offset, d, i)
                b, valid_b = ordinary.sample(image, x, y - offset, d, i)
                yield (a-b)*valid_a*valid_b

        cold.cold_delta = sample
        with patch.object(rim_seed, "transitions", lambda _, *args: transitions(ordinary, *args)):
            compare(self, reference, list(rim_seed.candidates(cold, eyes, columns)))
            compare(self, reference, list(fast_rim.candidates(cold, eyes, columns)))

    def test_conservative_cut_and_stable_ties(self):
        chart, eyes, columns, row, _ = fixture()
        profile = row[1]
        # The first angle is already optimal. The second foot cannot
        # compete. The third ties and must not replace the original.
        seeds = [field_corner.Profile(-42., 0., 42., 11.5, a) for a in (.78, .79, .80)]
        calls = []

        def boundary(chart, eyes, seed, height, upper):
            calls.append((seed.angle, upper))
            return (.22 if seed.angle == .79 else 1.), (-35. if upper else 40.)

        with patch.object(rim_seed, "orientations", return_value=seeds), \
                patch.object(facets, "boundary", side_effect=boundary), \
                patch.object(facets, "outlines", return_value={"score": 1.}):
            old = [rim_seed.build(chart, eyes, s, 75., 1.) for s in seeds]
            calls.clear()
            best = fast_rim._best(chart, eyes, columns, None, 1., profile, 75., lambda _: None)
        compare(self, max(old, key=lambda r: r[0]), best)
        self.assertNotIn((.79, True), calls)
        self.assertIn((.80, True), calls)

    def test_support_veto_and_dispatch(self):
        chart, eyes, columns, row, q = fixture()
        valid = np.ones_like(q, bool)
        for side in (slice(None, 80), slice(80, None)):
            valid[:] = True
            valid[:, side] = False
            with patch.object(bundle, "quantized_observations", wraps=bundle.quantized_observations) as tiles, \
                    patch.object(anchor, "least_squares", side_effect=AssertionError("solver reached")) as fit:
                with self.assertRaisesRegex(ValueError, "unverified_short_side"):
                    bootstrap.evaluate(chart, q, valid, eyes, columns, row)
                self.assertEqual(tiles.call_count, 1)
                fit.assert_not_called()
                # A direct caller has no two-wall requirement.
                with self.assertRaisesRegex(AssertionError, "solver reached"):
                    anchor.adjust(chart, eyes, q, valid, row[2])
                self.assertEqual(fit.call_count, 1)

    def test_three_tiles_per_wall_inclusive(self):
        chart, eyes, columns, row, q = fixture()
        valid = np.ones_like(q, bool)
        for counts in ((0, 3, 3), (50, 2, 4), (50, 4, 2)):
            points = SimpleNamespace(counts=np.array(counts))
            with patch.object(bundle, "quantized_observations", return_value=points), \
                    patch.object(anchor, "least_squares", side_effect=AssertionError("solver reached")):
                expected = ((AssertionError, "solver reached") if min(counts[1:]) >= 3
                            else (ValueError, "unverified_short_side"))
                with self.assertRaisesRegex(*expected):
                    bootstrap.evaluate(chart, q, valid, eyes, columns, row)

    def test_supported_fit_reuses_original_tiles(self):
        chart, eyes, _, row, q = fixture()
        args = chart, eyes, q, np.ones_like(q, bool), row[2]
        old = anchor.adjust(*args)
        with patch.object(bundle, "quantized_observations", wraps=bundle.quantized_observations) as tiles:
            new = anchor.adjust(*args, require_two_walls=True)
        self.assertEqual(tiles.call_count, 1)
        self.assertGreaterEqual(min(old[1]["tiles"][1:]), 3)
        compare(self, old, new)

    def test_real_fit_and_native_witness(self):
        chart, eyes, columns, row, q = fixture()
        probes = SimpleNamespace(accumulate=lambda *args: columns, hypotheses=lambda *args: [row])
        frames = [dict(disp_q=q, conf=np.full(q.shape, 194, "u1")) for _ in range(8)]
        ev = SimpleNamespace(eyes=eyes, observed=(q, np.ones_like(q, bool)))
        old = track_seed.pairs(chart, ev, frames, probes=probes, extra=rim_seed.candidates)
        stages = []
        extra = partial(local.fast_rim.candidates, checkpoint=stages.append)
        new = track_seed.pairs(chart, ev, frames, probes=probes, extra=extra)
        compare(self, old, new)
        self.assertIn("rim_angle", stages)
        self.assertEqual(set(new[1]["observations"]), {"left", "right"})

    def test_retirement_is_not_geometry_failure(self):
        chart, eyes, columns, _, _ = fixture()

        def checkpoint(stage):
            if stage == "rim_angle":
                raise Retired(stage)

        with self.assertRaisesRegex(Retired, "rim_angle"):
            list(fast_rim.candidates(chart, eyes, columns, checkpoint=checkpoint))


def timing():
    """Compare adjust with late vs early tile veto and the two optical searches."""
    from statistics import median
    chart, eyes, columns, row, q = fixture()
    valid = np.ones_like(q, bool)
    for label in ("supported", "unsupported", "rim"):
        if label == "unsupported":
            valid[:, :80] = False
        stats = [[], []]
        for j in range(3):
            for k in (j%2, 1-j%2):
                start = perf_counter_ns()
                if label == "rim":
                    list((rim_seed, fast_rim)[k].candidates(chart, eyes, columns))
                else:
                    try:
                        _, m = anchor.adjust(chart, eyes, q, valid, row[2], require_two_walls=bool(k))
                    except ValueError:
                        if label != "unsupported":
                            raise
                    else:
                        if (min(m["tiles"][1:]) >= 3) != (label == "supported"):
                            raise AssertionError("tile guard differs")
                stats[k].append((perf_counter_ns()-start)*1.e-6)
        print(label, "elapsed ms, original / candidate", *[round(median(s), 3) for s in stats])


if __name__ == "__main__":
    if sys.argv[1:] == ["--timing"]:
        timing()
    else:
        unittest.main()
