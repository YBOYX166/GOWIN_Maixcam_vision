"""Synthetic differential tests. Pass --build --bench for a local one-CPU report."""
from copy import deepcopy
import json
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import cv2, np
from geometry_v11 import measure
from geometry_v11.v19 import change_kernel as ck
from geometry_v11.v19.lock import LocalChange, Lock
from udp_contest_v9 import reliable


def scene(kernel, w=100, h=70, stable=True, n=8, *, textured=False):
    x, y = (640-w)//2, (480-h)//2
    uv = np.array([[x, y], [x+w-1, y], [x+w-1, y+h-1], [x, y+h-1]]*2, float)[:n]
    engine = SimpleNamespace(cam=dict(fx=600., baseline_mm=30., d_cx=0.),
                             nominal=np.stack([uv, uv-[15., 0.]]))
    box = dict(left=uv.tolist(), right=engine.nominal[1].tolist(),
               corners=[[0., 0., 1000.]]*n, evidence=dict(measured=[17, 23]))
    rng = np.random.default_rng(452)
    eyes = tuple(rng.integers(20, 220, ck.VGA, dtype="u1") if textured
                 else np.full(ck.VGA, 100, "u1") for _ in range(2))
    rays = None if stable is None else np.full(ck.VGA, stable, bool)
    ref = LocalChange(engine, eyes, rays)
    owner = SimpleNamespace(engine=engine, change=ref)
    stats = {}
    if not ck.install(owner, kernel, stats):
        raise AssertionError("native kernel not installed")
    if textured:
        for plane in eyes:
            plane += rng.integers(0, 7, ck.VGA, dtype="u1")
    q = np.full(ck.VGA, 700, "u2")
    c = np.full(ck.VGA, 0xc3, "u1")
    return SimpleNamespace(ref=ref, fast=owner.change, engine=engine, owner=owner,
                           eyes=eyes, q=q, c=c, box=box, stats=stats, x=x, y=y)


def verdict(obj, sample):
    try:
        return obj.check(sample.eyes, sample.q, sample.c, sample.box)
    except ValueError as exc:
        return type(exc), str(exc)


class Portable(unittest.TestCase):
    def test_no_implicit_build_or_load(self):
        with patch.object(ck.ct, "CDLL", side_effect=AssertionError), \
                patch.object(ck.subprocess, "run", side_effect=AssertionError):
            with patch.object(ck, "supported", return_value=False):
                self.assertIsNone(ck.connect.__wrapped__())
                with self.assertRaises(RuntimeError):
                    ck.build()
            with patch.object(ck, "supported", return_value=True), \
                    patch.object(ck, "MODULE", ck.OUTPUT/"absent_change.dll"), \
                    patch.object(ck, "STAMP", ck.OUTPUT/"absent_change.sha256"):
                self.assertIsNone(ck.connect.__wrapped__())
                with patch.object(ck, "STAMP", ck.SOURCE):
                    with self.assertRaisesRegex(ValueError, "change_kernel_incomplete"):
                        ck.connect.__wrapped__()
                with patch.object(ck, "SOURCE_SHA", "different"):
                    with self.assertRaisesRegex(ValueError, "change_kernel_source_changed"):
                        ck.connect.__wrapped__()


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = ck.connect()
        if cls.kernel is None:
            raise unittest.SkipTest("no optional DLL, run --build on Windows x64 AVX2")

    def compare(self, s, expected):
        old = verdict(s.ref, s)
        self.assertEqual(verdict(s.fast, s), old)
        self.assertEqual(old[1] if isinstance(old, tuple) else old, expected)

    def test_incorrect_library_and_abi_fail_closed(self):
        with patch.object(ck.ct, "CDLL", side_effect=AssertionError):
            for library, digest in [(ck.MODULE, "0"*64), (ck.SOURCE, self.kernel.digest)]:
                with self.assertRaisesRegex(ValueError, "change_kernel_path_or_hash"):
                    ck.Kernel(library, digest)
        self.assertLess(self.kernel.peak(640, 0, 1, 1, 0, 0, *([None]*6)), 0)
        s = scene(self.kernel)
        for values, text in [([-1], "luma"), ([37], "luma"), ([255*64, -1], "depth")]:
            with patch.object(s.fast, "_peak", side_effect=values):
                with self.assertRaisesRegex(ValueError, "change_kernel_"+text):
                    s.fast.check(s.eyes, s.q, s.c, s.box)

    def test_all_shapes_and_signed_subsets(self):
        # Independent comparison of *both* peaks including values beyond
        # rejection thresholds, with nonrectangular masks and border pixels.
        rng = np.random.default_rng(19)
        image = rng.integers(0, 256, ck.VGA, dtype="u1")
        q = rng.choice(np.array([0, 1, 1215, 1216, 1217, 6143, 6144, 65535], "u2"), ck.VGA)
        c = rng.integers(0, 256, ck.VGA, dtype="u1")
        sizes = [(w, h) for w in range(1, 9) for h in range(1, 9)]
        sizes += [(31, 17), (32, 32), (33, 49), (640, 480), (639, 9)]
        sizes += list(rng.integers(6, 211, (128, 2)))
        for i, (w, h) in enumerate(sizes):
            x = int(rng.choice([0, 640-w]))
            y = int(rng.choice([0, 480-h]))
            roi = np.s_[y:y+h, x:x+w]
            anchor = rng.integers(0, 256, (h, w), dtype="u1")
            inside = rng.random((h, w)) < [0., .18, .85, 1.][i % 4]
            stable = rng.random((h, w)) < .5
            level = [0, 1215, 1216, 6142, 6143][i % 5]
            args = tuple(a.ctypes.data for a in (image, anchor, inside))
            score = self.kernel.peak(x, y, int(w), int(h), 0, 0, *args, None, None, None)
            m, local = divmod(score, 64)
            delta = cv2.subtract(image[roi], anchor, dtype=cv2.CV_16S)
            sampled = delta[::4, ::4][inside[::4, ::4]]
            offset = int(np.median(sampled)) if sampled.size else 0
            self.assertEqual(m-255, offset)
            change = abs(delta-offset)
            self.assertEqual(local, LocalChange.patch((change > 28) & inside))
            depth = self.kernel.peak(x, y, int(w), int(h), offset, level, *args,
                                     q.ctypes.data, c.ctypes.data, stable.ctypes.data)
            values = ((q[roi] > level) & reliable(q[roi], c[roi]) & ((c[roi] & 192) == 192)
                      & inside & (stable | (change > 9)))
            self.assertEqual(depth, LocalChange.patch(values))

    def test_extreme_luma(self):
        # Residual 510 cannot be represented by an unsigned byte. Keep the
        # minority island in the last six columns and rows to exercise borders.
        inside = np.ones((17, 33), bool)
        for start, end in [(0, 255), (255, 0)]:
            image = np.full(ck.VGA, end, np.uint8)
            anchor = np.full(inside.shape, start, np.uint8)
            image[-6:, -6:] = start
            anchor[-6:, -6:] = end
            score = self.kernel.peak(607, 463, 33, 17, 0, 0, image.ctypes.data,
                                     anchor.ctypes.data, inside.ctypes.data, None, None, None)
            self.assertEqual(score, (end-start+255)*64+36)

    def test_rotated_cuboid_moving_two_eye_projection(self):
        rng = np.random.default_rng(241)
        cam = dict(fx=619., fy=618., cx=319.5, cy=239.5, baseline_mm=30.4, d_cx=.52)
        co, si = np.cos(.52), np.sin(.52)
        axes = np.array([[0., -165., 0.], [232.*co, 0., 232.*si], [-108.*si, 0., 108.*co]])
        corners = np.column_stack([(np.arange(8)&b)>0 for b in (1, 2, 4)])@axes
        corners += [10., 0., 1025.]-corners.mean(axis=0)
        base = measure.geometry([232., 108., 165.], corners, cam)
        engine = SimpleNamespace(cam=cam, nominal=np.array([base["left"], base["right"]]))
        eyes = tuple(rng.integers(30, 226, ck.VGA, "u1") for _ in range(2))
        ref = LocalChange(engine, eyes, np.ones(ck.VGA, bool))
        owner = SimpleNamespace(engine=engine, change=ref)
        self.assertTrue(ck.install(owner, self.kernel))
        s = SimpleNamespace(eyes=eyes, ref=ref, fast=owner.change, q=np.zeros(ck.VGA, "u2"),
                            c=np.full(ck.VGA, 0xc3, "u1"))
        seen = set()
        for i in range(90):
            shift = rng.uniform([-98., -109., -29.], [98., 109., 29.])
            s.box = measure.geometry([232., 108., 165.], corners+shift, cam)
            s.q.fill(700)
            for k, (key, (uv, x, y, anchor, inside)) in enumerate(zip(("left", "right"), ref.bank)):
                dx, dy = np.rint(np.median(np.array(s.box[key])-uv, axis=0)).astype(int)
                h, w = inside.shape
                row, col = y+dy, x+dx
                roi = s.eyes[k][row:row+h, col:col+w]
                delta = rng.integers(-3, 4, (h, w), dtype="i2")+int(rng.integers(-21, 22))
                roi[:] = anchor+delta
                a, b = h//2, w//2
                if i % 5 == k:
                    roi[a:a+6, b:b+6] = 255
                if k == 0 and i % 5 == 2:
                    s.q[row+a:row+a+4, col+b:col+b+6] = 5400
                if i % 5 == 3:
                    roi[a:a+3, b:b+5] = 255
            expected = verdict(ref, s)
            self.assertEqual(verdict(s.fast, s), expected)
            seen.add(expected[1] if isinstance(expected, tuple) else expected)
        self.assertTrue({0, "local_occlusion", "nearer_occlusion"} <= seen)

    def test_clipping_two_eyes_and_priority(self):
        s = scene(self.kernel, n=6)
        # Opposite shifts, distinct half-integer median ties in each direction.
        for i, (key, shift) in enumerate([("left", [3.5, -2.5]), ("right", [-1.5, 1.5])]):
            s.box[key] = (s.engine.nominal[i]+shift).tolist()
        self.compare(s, 0)
        # Right interior starts at x-15+2-2 and y+2+2 after registration.
        roi = np.s_[s.y+4:s.y+10, s.x-15:s.x-9]
        s.eyes[1][roi] = 128
        self.compare(s, 0)
        s.eyes[1][roi] = 129
        s.eyes[1][roi][0, :5] = 100
        self.compare(s, 31)
        s.eyes[1][roi][0, 4] = 129
        self.compare(s, "local_occlusion")
        s.box["right"] = (s.engine.nominal[1]+[640, 0]).tolist()
        self.compare(s, "clipped_change")
        s.q[:] = 6000
        self.compare(s, "nearer_occlusion")
        s.eyes[0][s.y+20:s.y+26, s.x+20:s.x+26] = 0
        self.compare(s, "local_occlusion")
        for shift in [(-s.x-1, 0), (0, -s.y-1), (640-s.x-99, 0), (0, 480-s.y-69)]:
            s.box["left"] = (s.engine.nominal[0]+shift).tolist()
            self.compare(s, "clipped_change")

    def test_confidence_depth_and_stability(self):
        s = scene(self.kernel)
        roi = np.s_[220:224, 300:306]
        for value in (0, 1215, 1216, 1217, 6143, 6144, 65535):
            s.q[roi] = value
            self.compare(s, "nearer_occlusion" if 1216 < value < 6144 else 0)
        s.q[roi] = 1217
        for value in range(256):
            s.c[roi] = value
            self.compare(s, "nearer_occlusion" if value & 0xd2 == 0xc2 else 0)
        s.c[roi] = 0xc2
        s.q[220, 300] = 0
        self.compare(s, 0)  # 23
        s.q[220, 300] = 1217
        self.compare(s, "nearer_occlusion")  # 24
        s.q[roi] = 1216
        for z in (999.999999, 1000., 1000.000001):
            s.box["corners"] = [[0., 0., z]]*8
            self.compare(s, "nearer_occlusion" if z > 1000. else 0)
        for stable in (None, False):
            s = scene(self.kernel, stable=stable)
            s.q[roi] = 1300
            for delta in (-10, -9, 0, 9, 10):
                s.eyes[0][roi] = 100+delta
                self.compare(s, "nearer_occlusion" if abs(delta) > 9 else 0)

    def test_mutation_layout_and_portable_view(self):
        s = scene(self.kernel, textured=True)
        self.assertFalse(ck.install(s.owner, self.kernel))
        self.assertIs(s.fast.patch, LocalChange.patch)
        planes = (*s.eyes, s.q, s.c, s.engine.nominal)
        for a in planes:
            a.flags.writeable = False
        snapshots = [a.tobytes() for a in planes]
        before = deepcopy(s.box)
        self.compare(s, 0)
        self.assertEqual(s.stats, {"fast_change": 1})
        self.assertEqual(s.box, before)
        self.assertEqual([a.tobytes() for a in planes], snapshots)
        self.assertFalse(any(a.flags.writeable for a in planes))
        for array in (s.fast.bank[0][0], s.fast.bank[1][3], s.fast.bank[0][4], s.fast.stable):
            with self.assertRaises(ValueError):
                array.flags.writeable = True
        s.q = s.q[:, ::-1]
        self.compare(s, 0)
        self.assertEqual(s.stats["portable_change"], 1)
        s.engine.cam["fx"] += .01
        with self.assertRaisesRegex(ValueError, "change_kernel_anchor_changed"):
            s.fast.check(s.eyes, s.q, s.c, s.box)
        s.engine.cam["fx"] = 600.
        s.engine.nominal = s.engine.nominal.copy()
        s.engine.nominal[1, 0, 1] += 1.
        with self.assertRaisesRegex(ValueError, "change_kernel_anchor_changed"):
            s.fast.check(s.eyes, s.q, s.c, s.box)
        t = scene(self.kernel)
        t.fast.bank[0][3].shape = (100, 70)
        with self.assertRaisesRegex(ValueError, "change_kernel_layout"):
            t.fast.check(t.eyes, t.q, t.c, t.box)

    def test_lock_evidence(self):
        s = scene(self.kernel)
        s.engine.update = lambda *args: deepcopy(s.box)
        lock = Lock(s.engine, s.eyes)
        s.eyes[1][222:226, 300:306] = 0
        args = s.eyes, s.q, s.c
        baseline = lock.update(*args)
        self.assertEqual(baseline["evidence"]["peak_change"], 24)
        self.assertTrue(ck.install(lock, self.kernel))
        self.assertEqual(lock.update(*args), baseline)


def bench(kernel, rounds=180):
    """One logical processor, paired samples, alternating order, no device."""
    records = []
    for w, h in [(60, 40), (127, 96), (200, 130), (320, 210), (510, 310)]:
        s = scene(kernel, w, h, textured=True)
        for a in (*s.eyes, s.q, s.c):
            a.flags.writeable = False
        costs = np.empty((2, rounds), float)
        checks = s.ref.check, s.fast.check
        for i in range(-20, rounds):
            for k in (i & 1, 1-(i & 1)):
                t0 = perf_counter_ns()
                score = checks[k](s.eyes, s.q, s.c, s.box)
                elapsed = perf_counter_ns()-t0
                if score != 0:
                    raise AssertionError("benchmark mismatch")
                if i >= 0:
                    costs[k, i] = elapsed*.001
        if s.stats != {"fast_change": 20+rounds}:
            raise AssertionError("unexpected fallback")
        records.append(dict(roi=[w, h], rounds=rounds,
                            portable_us=np.percentile(costs[0], [50, 95]).round(2).tolist(),
                            native_us=np.percentile(costs[1], [50, 95]).round(2).tolist()))
    return records


if __name__ == "__main__":
    if "--build" in sys.argv:
        sys.argv.remove("--build")
        loaded = ck.build()
        print(json.dumps(dict(cpu=cpu, module=ck.MODULE.name, source_sha=ck.SOURCE_SHA,
                              lib_sha=loaded.digest)), flush=True)
    benchmark = "--bench" in sys.argv
    if benchmark:
        sys.argv.remove("--bench")
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        raise SystemExit(1)
    if benchmark:
        if ck.connect() is None:
            raise RuntimeError("use --build before benchmarking")
        print(json.dumps(dict(cpu=cpu, percentiles=[50, 95], paired=bench(ck.connect()))))
