"""Synthetic VGA only. Use --bench for alternating one-core discovery timings."""
from hashlib import sha256
from inspect import signature
import json
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import np
from geometry_v11 import panels
from geometry_v11.v19 import discover_planes as old, wall_fast as fast


CAM = dict(fx=609.606, fy=613.12, cx=308.51, cy=244.04, baseline_mm=30.296, d_cx=.414)
INJECT = "verify" in signature(old.partition).parameters


def scene(n=5, coverage=.55, noise=.092, outlier=.09, seed=8248):
    """Slanted Q6 walls with quantisation, holes, extraneous rays and ties."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((480, 640), dtype="i4")
    k = x*n//640
    d = 8+k*3+(x-320)*.002*(1-2*(k%2))+(y-240)*.00041+rng.normal(0., noise, x.shape)
    bad = rng.random(x.shape) < outlier
    d[bad] = rng.uniform(3.5, 13., bad.sum())
    q = np.rint(d*64).astype("u2")
    valid = rng.random(x.shape) < coverage
    return SimpleNamespace(observed=(q, valid), pairs=np.stack([valid]*3), med=np.stack([q]*3))


def result(fn, *args):
    try:
        return fn(*args)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return type(exc).__name__, str(exc)


def exact(value):
    """Compare ordered arrays, floating-point bytes and failure reasons."""
    if isinstance(value, old.Wall):
        return ("Wall", exact(value.normal), exact(value.distance), exact(value.xyz), exact(value.sigma))
    if isinstance(value, (float, np.floating, np.ndarray)):
        a = np.asarray(value)
        return type(value).__name__, a.dtype.str, a.shape, sha256(a.tobytes()).digest()
    if isinstance(value, (tuple, list)):
        return type(value).__name__, tuple(map(exact, value))
    return value


def assign(module, *args):
    if INJECT:
        return old.partition(*args, verify=module.confirm)
    if module is old:
        return old.partition(*args)
    # Only in this isolated comparison, before the explicit verify hook exists.
    with patch.object(old, "confirm", module.confirm):
        return old.partition(*args)


def pipeline(module, ev):
    t0 = perf_counter_ns()
    uv, rays, d = module.tiles(ev, CAM)
    t1 = perf_counter_ns()
    groups = list(module.candidates(uv, rays, d))
    t2 = perf_counter_ns()
    checked, hy = [], []
    for ids in groups:
        face = result(module.confirm, ids, uv, rays, d, ev, CAM)
        checked.append(face)
        if isinstance(face, old.Wall):
            hy.append((ids, face))
    t3 = perf_counter_ns()
    faces = result(assign, module, hy, uv, rays, d, ev, CAM) if 2 <= len(hy) <= 12 else None
    t4 = perf_counter_ns()
    elapsed = np.diff([t0, t1, t2, t3, t4])*1.e-6
    return (uv, rays, d, groups, checked, faces), np.r_[elapsed, (t4-t0)*1.e-6]


class Comparison(unittest.TestCase):
    def test_flat_addresses_and_ties(self):
        self.assertEqual(fast._cells().dtype, np.intp)
        with self.assertRaises(ValueError):
            fast._cells().flags.writeable = True
        base = scene(1)
        q, usable = base.observed
        for count in (3, 4, 5, 6, 63, 64):
            q.fill(1024)
            usable.fill(False)
            pattern = np.arange(64).reshape(8, 8) < count
            usable[:] = np.tile(pattern, (60, 80))
            for direction in (1, -1):
                ev = SimpleNamespace(observed=(q[:, ::direction], usable[:, ::direction]))
                a, b = (result(m.tiles, ev, CAM) for m in (old, fast))
                self.assertEqual(exact(a), exact(b))
                if count == 3:
                    self.assertEqual(b[1], "too_few_planar_cells")
        for value in (0, 6144, 65535):
            q.fill(value)
            self.assertEqual(result(fast.tiles, base, CAM), ("Rejected", "no_native_pair"))
        q.fill(6143)
        self.assertEqual(exact(fast.tiles(base, CAM)), exact(old.tiles(base, CAM)))
        usable.fill(False)
        usable.ravel()[:255] = True
        self.assertEqual(result(fast.tiles, base, CAM), ("Rejected", "no_native_pair"))

    def test_f32_rounding_block_tail_and_top22(self):
        rng = np.random.default_rng(61)
        for rows, width in [(1, 12), (22, 420), (127, 41), (128, 420), (129, 419), (805, 420)]:
            p = rng.standard_normal((rows, 3))
            test = rng.standard_normal((width, 3)).astype("f")
            offsets = rng.standard_normal(width).astype("f")
            test[0] = 0., 0., 1.
            offsets[0] = 0.
            if rows >= 22:
                p[0:20] = p[-1]  # order-sensitive equal scores
                cutoff = np.float32(.28)
                p[-3:, 2] = [np.nextafter(cutoff, np.float32(0.)), cutoff,
                             np.nextafter(cutoff, np.float32(1.))]
            ref = []
            for j in range(0, len(p), 128):
                e = (p[j:j+128].astype("f") @ test.T - offsets)/.28
                ref.append(np.maximum(0., 1.-e*e).sum(1))
            a, b = np.concatenate(ref), fast._merits(p, test, offsets)
            self.assertEqual(exact(a), exact(b))
            self.assertEqual(exact(np.argsort(-a)[:22]), exact(np.argsort(-b)[:22]))

    def test_small_and_wide_peeling(self):
        y, x = np.indices((60, 80))
        uv = np.column_stack((x.ravel()*8+4, y.ravel()*8+4))
        np.random.default_rng(606).shuffle(uv)
        rays = panels.rays(uv, CAM)
        d = np.rint((9.5+rays[:, 0]*3.)*64.)/64.
        for n in (11, 12, 13, 419, 420, 421, 585, 586, 4800):
            seq = [list(m.candidates(uv[:n], rays[:n], d[:n])) for m in (old, fast)]
            self.assertEqual(exact(seq[0]), exact(seq[1]))
        line = uv[uv[:, 1] == 4]
        self.assertEqual(list(fast.candidates(line, panels.rays(line, CAM), np.ones(len(line)))), [])

    def test_pencil_and_both_temporal_halves(self):
        rng = np.random.default_rng(451)
        for n in (10, 11, 73, 128, 519):
            for sigma in (.001, .065, .22, 1.):
                uv = rng.integers([61, 3], [637, 478], (n, 2))
                rays = panels.rays(uv, CAM)
                d = rays @ [2., -.7, 17.] + rng.normal(0., sigma, len(uv))
                xyd = np.column_stack([uv, d+CAM["d_cx"]])
                self.assertEqual(exact(result(panels.pencil, xyd, CAM)),
                                 exact(result(fast._pencil, xyd, CAM)))
        cam = dict(CAM, d_cx=0.)
        uv = np.array([(155+8*x, 90+8*y) for y in range(4) for x in range(7)])
        ev = scene(1)
        ev.med.fill(640)
        ev.pairs.fill(True)
        ids = np.arange(len(uv))
        args = (ids, uv, panels.rays(uv, cam), np.full(len(uv), 10.), ev, cam)
        for half in (1, 2):
            for delta in (14, 15):
                ev.med.fill(640)
                ev.med[half] += delta
                a, b = (result(m.confirm, *args) for m in (old, fast))
                self.assertEqual(exact(a), exact(b))
                if delta == 15:
                    self.assertEqual(b[1], "unstable_wall")
                else:
                    self.assertIsInstance(b, old.Wall)
            ev.med.fill(640)
            ev.pairs[half] = False
            self.assertEqual(result(fast.confirm, *args), ("Rejected", "unstable_wall"))
            ev.pairs[half] = True

    def test_full_order_and_no_input_mutation(self):
        count = 0
        for n, density, noise in [(1, .55, .092), (2, .55, .092), (3, .05, .12),
                                  (5, .55, .092), (7, .65, .02), (9, .65, .35)]:
            ev = scene(n, density, noise)
            planes = *ev.observed, ev.pairs, ev.med
            for plane in planes:
                plane.flags.writeable = False
            before = exact(planes)
            a, _ = pipeline(old, ev)
            b, _ = pipeline(fast, ev)
            self.assertEqual(exact(a), exact(b))
            self.assertEqual(before, exact(planes))
            count += int(isinstance(b[-1], list))
        self.assertGreaterEqual(count, 2)

    def test_geometric_refusals_and_secondary_support(self):
        uv = np.array([(80+8*x, 140+8*y) for y in range(4) for x in range(6)])
        cam = dict(CAM, d_cx=0.)
        rays = panels.rays(uv, cam)
        ev = scene(1)
        ev.pairs.fill(True)
        ids = np.arange(len(uv))
        for model, why in (([-100., 0., 10.], "grazing"), ([0., 18., 15.], "weak_wall")):
            args = ids, uv, rays, rays @ model, ev, cam
            for module in (old, fast):
                self.assertEqual(result(module.confirm, *args), ("Rejected", why))
        # Nine points can pass both eight-vote half checks but cannot pass
        # the partitioner's minimum ten observations per recovered plane.
        a, b = ids[:-9], ids[-9:]
        depth = np.full(len(uv), 10.)
        depth[b] = 13.
        ev.med[:, uv[:, 1], uv[:, 0]] = np.rint(depth*64).astype("u2")
        for module in (old, fast):
            hy = [(g, module.confirm(g, uv, rays, depth, ev, cam)) for g in (a, b)]
            self.assertEqual(result(assign, module, hy, uv, rays, depth, ev, cam),
                             ("Rejected", "unsupported_secondary"))


def bench(rounds=8):
    comparison = []
    for n, density in [(2, .55), (3, .05), (5, .55)]:
        ev = scene(n, density)
        samples = np.empty((2, rounds, 5))
        for i in range(-1, rounds):
            outputs = [None, None]
            for index in (i & 1, 1-(i & 1)):
                outputs[index], cost = pipeline((old, fast)[index], ev)
                if i >= 0:
                    samples[index, i] = cost
            if exact(outputs[0]) != exact(outputs[1]):
                raise ValueError("wall benchmark mismatch")
        comparison.append(dict(planes=n, density=density, cells=len(outputs[0][0]),
                               support=len(outputs[0][3]), pairs=rounds,
                               old_ms=np.median(samples[0], axis=0).round(3).tolist(),
                               new_ms=np.median(samples[1], axis=0).round(3).tolist()))
    return comparison


if __name__ == "__main__":
    benchmark = "--bench" in sys.argv
    if benchmark:
        sys.argv.remove("--bench")
    run = unittest.main(exit=False).result
    if not run.wasSuccessful():
        raise SystemExit(1)
    if benchmark:
        print(json.dumps(dict(cpu=cpu, metric="median_ms",
                              columns=["tiles", "candidates", "confirm", "partition", "total"],
                              paired=bench())))
