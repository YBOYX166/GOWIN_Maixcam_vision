"""Single-process, synthetic-only exact comparisons for the measured-floor search."""
from dataclasses import fields, is_dataclass
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    # Same audited dependency paths as the A/B process, even with python -s.
    import dev_roll

import cv2
import numpy as np

import cold_speed_columns as fast
import cold_speed_tiles as tiles
from geometry_v11.joint import bundle, lines, uprights

PACKED = __name__ == "__main__" and "--packed" in sys.argv


def compare(a, b, label="answer"):
    if type(a) is not type(b):
        raise AssertionError((label, type(a), type(b)))
    if is_dataclass(a):
        for f in fields(a):
            compare(getattr(a, f.name), getattr(b, f.name), label+"."+f.name)
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise AssertionError((label, len(a), len(b)))
        for i in range(len(a)):
            compare(a[i], b[i], label+"[%s]" % i)
    elif isinstance(a, (np.generic, np.ndarray, float)):
        x, y = np.asarray(a), np.asarray(b)
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            raise AssertionError((label, x.shape, y.shape, x.dtype, y.dtype))
    elif a != b:
        raise AssertionError(label)


def call(fn, *args):
    try:
        return fn(*args)
    except (ValueError, ArithmeticError) as exc:
        return "rejected", type(exc).__name__, str(exc)


def columns(n, seed, groups=1, dtype="f"):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, groups, n)
    x = rng.integers(-42, 43, n)*3.+1.5+320.*g
    d = np.round(17.*(1.-abs(x-320.*g)/620.) + rng.normal(0., .045, n), 5)
    height = rng.choice([185., 186., 187.], size=n)+10.*g
    votes = rng.integers(8, 160, n).astype(dtype)
    return uprights.Columns(x, d*325./30., d, votes, height)


def example(n, seed, count, *, jitter=0.):
    rng = np.random.default_rng(seed+1)
    c = columns(n, seed)
    mode = uprights.Mode(16., 186., np.arange(n), (-126., 126.), 88.)
    centers = np.array([0., -121., 122., -80., 56., 90., -52., 33., -29., 105., 72., -108.])
    pts = centers[:count]+rng.normal(0., jitter, count)
    peaks = list(zip(pts.tolist(), rng.choice([.23, .44, .53, .89], size=count).tolist()))
    return SimpleNamespace(F=620.), c, mode, peaks


def wall(depth, angle, seed, fill=.82):
    """Rasterize the exact pinhole disparity of two or three visible planes."""
    fx, baseline = 620., 30.4
    cam = dict(fx=fx, fy=fx, baseline_mm=baseline, cx=312., cy=229., d_cx=0.)
    c, s = np.cos(angle), np.sin(angle)
    offset = np.array([0., 90.+(seed%2)*105., depth])
    vectors = np.array([[0., -162., 0.], [-243.*c, 0., 243.*s], [168.*s, 0., 168.*c]])
    vertices = offset+lines.COEFFICIENTS@vectors
    rng = np.random.default_rng(seed)
    q = np.full((480, 640), 65535, np.uint16)
    valid = rng.random(q.shape) < fill
    proj = lines.projection(vertices, cam)[0]
    for k, axis in enumerate(lines.BITS):
        norm = vectors[k]/np.linalg.norm(vectors[k])
        i = 1 if k == 0 else 0
        u, v = lines.BITS[lines.BITS != axis]
        mask = np.zeros_like(q, dtype=np.uint8)
        quad = proj[[i, i+u, i+u+v, i+v]]
        cv2.fillConvexPoly(mask, np.rint(quad*32).astype("i"), 1, shift=5)
        y, x = np.nonzero(mask)
        dip = (x-312.)/fx*norm[0]+(y-229.)/fx*norm[1]+norm[2]
        z = np.rint(64*fx*baseline*dip/(norm@vertices[i]))
        q[y, x] = np.clip(z+rng.integers(-4, 5, len(z)), 1, 6143).astype("u2")
    q.flags.writeable = valid.flags.writeable = False
    return cam, vertices, q, valid


class Checks(unittest.TestCase):
    @unittest.skipUnless(PACKED, "requires the installed and verified native libraries")
    def test_packed_setup(self):
        from cold_speed_trial import candidate
        from geometry_v11.v19 import acquire
        from udp_contest_v9 import DTYPE
        cam = dict(fx=620., fy=620., cx=312., cy=229., d_cx=0., baseline_mm=30.4)
        y, x = np.ogrid[:480, :640]
        for moved in (False, True):
            group = []
            for i in range(8):
                frame = np.empty((480,640), DTYPE)
                frame["raw_left"] = frame["left"] = (3*x+2*y)%256
                frame["raw_right"] = frame["right"] = (2*x+3*y)%256
                frame["raw_left"][10, i] = i
                offset = 1.25 if moved and i >= 4 else 0.
                frame["disp_q"] = np.clip(np.rint((18.+(y-229)*.081+offset)*64), 128, 6110)
                frame["conf"] = np.where((x%3==0)&(y%3==0), 194, 0)
                group.append(np.frombuffer(frame.tobytes(), DTYPE).reshape((480, 640)))
            frames = tuple(group)

            def prepare():
                score = acquire.burst.check([(f["raw_left"].copy(), f["raw_right"].copy())
                                             for f in frames])
                ev = acquire.native.Evidence(frames)
                result = call(acquire.support.fit, ev, cam, score)
                if result[0] != "rejected":
                    result = ("ok", result[1])
                return score, ev.med, ev.pairs, ev.observed, ev.eyes, ev.pool, result

            a = prepare()
            with candidate(frames, packed=True):
                b = prepare()
            compare(a[:-1], b[:-1], "evidence")
            self.assertEqual(a[-1], b[-1])
            self.assertEqual(a[-1][0], "rejected" if moved else "ok")

    def test_local_provider(self):
        from geometry_v11.v19 import cold_groups, cold_seed, cold_sides
        from unittest.mock import patch

        nominee = cold_seed.Nomination.__new__(cold_seed.Nomination)
        self.assertEqual(cold_seed.probes(object(), grouped=True), (None, None))
        self.assertIs(cold_seed.probes(nominee)[1], cold_sides)
        provider = cold_seed.probes(nominee, grouped=True)[1]
        self.assertIs(provider, cold_sides.Grouped)
        self.assertIs(cold_groups.modes, fast.modes)
        self.assertIs(cold_groups.triples, fast.triples)
        self.assertIsNot(uprights.Columns.modes, fast.modes)
        # No method on the shared class, provider or nomination is replaced.
        with patch.object(cold_groups, "modes", return_value=[]) as watch:
            cols = columns(30, 882)
            self.assertEqual(provider.hypotheses(nominee, None, cols), [])
            watch.assert_called_once_with(cols)
        self.assertIs(cold_seed.probes(nominee)[1], cold_sides)
        self.assertIsNot(uprights.triples, fast.triples)

    def test_trial_scope(self):
        from cold_speed_trial import candidate
        original = (uprights.Columns.modes, uprights.triples, bundle.quantized_observations)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with candidate():
                self.assertIs(uprights.Columns.modes, fast.modes)
                self.assertIs(uprights.triples, fast.triples)
                self.assertIs(bundle.quantized_observations, tiles.quantized_observations)
                raise RuntimeError("abort")
        self.assertEqual(original, (uprights.Columns.modes, uprights.triples, bundle.quantized_observations))

    def test_tiles_and_ties(self):
        for seed in range(15):
            rng = np.random.default_rng(seed)
            y, x = np.nonzero(rng.random((106, 135)) < (.02, .21, .9)[seed % 3])
            key = (y//7)*92+x//7
            residual = rng.choice([0., -0., .5, -.5, .5, .5], len(key))
            good = rng.random(len(key)) < (0., .32, 1.)[seed//5]
            compare(tiles.reference(key, residual, good), tiles.select(key, residual, good, x, y))

    def test_walls(self):
        accepted = 0
        for seed in range(18):
            args = wall((500., 960., 2450.)[seed%3], (.25, .55, 1.1)[seed//6],
                        seed, (.0, .08, .45, .98)[seed%4])
            a = call(bundle.quantized_observations, *args)
            b = call(tiles.quantized_observations, *args)
            compare(a, b, "tiles"+str(seed))
            accepted += int(isinstance(a, bundle.Interior))
        self.assertGreater(accepted, 7)

    def test_membership(self):
        accepted = 0
        for seed in range(48):
            n = (0, 7, 8, 31, 63, 65, 109, 201, 404, 527, 1601, 77)[seed % 12]
            c = columns(n, seed, groups=(seed//12)+1, dtype=("f", "d")[seed % 2])
            for limit in (1, 4):
                a = call(uprights.Columns.modes, c, limit)
                b = call(fast.modes, c, limit)
                compare(a, b, "membership"+str(seed))
                if isinstance(b, list):
                    accepted += len(b)
        self.assertGreater(accepted, 32)

    def test_ties_and_gaps(self):
        for gap in (54.999999, 55., 55.000001, 1000.):
            a = np.tile(np.arange(18)*3., 5)
            x = np.r_[a, a+gap+a.max()]
            n = len(x)
            d = np.ones(n)*18.
            h = np.ones(n)*180.
            for step in (1, -1):
                c = uprights.Columns(x[::step], d*8, d, d*4, h)
                compare(uprights.Columns.modes(c), fast.modes(c))
        for dh in (.135, .167):
            for dd in (.28, .29):
                p = np.linspace(-150, 150, 80)
                x = np.tile(p, 2)
                d = np.repeat([15., 15.*np.exp(dd)], 80)
                h = np.repeat([300., 300.*np.exp(dh)], 80)
                c = uprights.Columns(x, d*9, d, d*7, h)
                compare(uprights.Columns.modes(c), fast.modes(c))

    def test_candidate_geometry(self):
        accepted = 0
        for seed in range(25):
            count = (0, 2, 3, 6, 8, 10, 12)[seed%7]
            n = (6, 21, 43, 78, 151)[seed % 5]
            args = example(n, seed, count, jitter=(seed%3)*1.5)
            for limit in (3, 16):
                a, b = call(uprights.triples, *args, limit), call(fast.triples, *args, limit)
                compare(a, b, "candidate"+str(seed))
                if isinstance(b, list):
                    accepted += len(b)
        self.assertGreater(accepted, 10)

    def test_all_angle_scores(self):
        # Retained non-winners matter when later thresholds, ties or columns change.
        for n in (6, 29, 65, 153, 384):
            chart, c, _, _ = example(n, n+42, 8)
            rng = np.random.default_rng(912+n)
            x, d = c.x, c.disparity
            priority = rng.uniform(0., 1., size=n)
            xl, xm, xr = rng.uniform(-120., -50., 42), rng.choice([0., -0., 1.5, 12.5], 42), rng.uniform(52., 99., 42)
            a, b, end = xl[:, None, None], xm[:, None, None], xr[:, None, None]
            left, right = (x > a+2.) & (x <= b), (x > b) & (x < end-2.)
            inside = left|right
            phi = np.linspace(.13, 1.44, 19)[None, :, None]-np.arctan(b/chart.F)
            tan = np.tan(phi)
            slope = np.where(x < b, 1./(b+chart.F*tan), -tan/(chart.F-b*tan))
            factor = 1.+slope*(x-b)
            implied = d/np.maximum(factor, .10)
            idx = inside.sum(-1)//2
            peak = np.take_along_axis(np.sort(np.where(inside, implied, 1.e4), axis=-1),
                                      idx[..., None], axis=2)
            for _ in range(2):
                delta = peak*factor-d
                weights = inside*priority/(1.+(delta/.18)**2)
                peak = (implied*weights).sum(-1, keepdims=True)/np.maximum(.01, weights.sum(-1, keepdims=True))
            err = abs(peak*factor-d)
            votes = priority*np.maximum(0., 1.-(err/.43)**2)**2
            expected = (left*votes).sum(-1), (right*votes).sum(-1), peak[:, :, 0], phi
            compare(expected, fast._fit_groups(chart, x, d, priority, xl, xm, xr))


def timing(fn, candidate, args, n):
    times = [[], []]
    for i in range(n+1):
        values = [None, None]
        for j in (i%2, 1-i%2):
            before = perf_counter_ns()
            values[j] = (fn, candidate)[j](*args)
            elapsed = (perf_counter_ns()-before)/1e6
            if i:
                times[j].append(elapsed)
        compare(*values)
    a, b = map(np.median, times)
    return dict(a_ms=round(a, 4), b_ms=round(b, 4), paired_speed=round(a/b, 3), trials=n)


def bench():
    answer = {}
    for n, groups in ((49, 1), (190, 2), (511, 1)):
        answer["modes_%d"%n] = timing(uprights.Columns.modes, fast.modes,
                                      (columns(n, 309, groups),), 7)
    for n, k in ((45, 4), (89, 8), (141, 12), (196, 12)):
        answer["fan_%d_%d"%(n, k)] = timing(uprights.triples, fast.triples, example(n, 7331, k), 5)
    for depth in (530., 980., 1710.):
        answer["tiles_%d"%depth] = timing(bundle.quantized_observations, tiles.quantized_observations,
                                          wall(depth, .51, 378), 7)
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    profile = "--bench" in sys.argv
    results = unittest.main(argv=[x for x in sys.argv if x not in ("--bench","--packed")], exit=False)
    if not results.result.wasSuccessful():
        raise SystemExit(1)
    if profile:
        bench()
