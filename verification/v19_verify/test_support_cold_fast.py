"""Deterministic support-plane comparison. Only synthesised VGA frames."""
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import np
from udp_contest_v9 import DTYPE
from geometry_v11 import field_support as fs
from geometry_v11.area_worker import Binding, decode
from geometry_v11.optics import native, support
from geometry_v11.panels import need
from geometry_v11.v19 import acquire, support_cold_fast as fast
from geometry_v11.v19.work_cut import Retired


CAM = dict(fx=610.6, fy=608.25, cx=315.1, cy=236.7, d_cx=0., baseline_mm=30.43)


def headers():
    """Eight immutable synthetic receipts spanning both hardware counters."""
    wire = SimpleNamespace(epoch=99, calib_id=321, flags=0x40)
    geom = Binding(SimpleNamespace(cam=CAM, wire=wire))
    geom.capture_class = 42
    frames = []
    im = np.zeros((480, 640), DTYPE)
    im["raw_left"] = 126
    im["raw_right"] = 128
    for i in range(8):
        im["raw_left"][0, 0] = i
        im["raw_right"][0, 0] = 64 + i
        blob = im.tobytes()
        cert = dict(tick=((i - 3) * 642512) % (1 << 64), line_l=1306, line_r=1306,
                    loc_ok=True, loc_error=False, skew_lines=.01, excluded=0, invalid=0,
                    alert_ms=.2, location_ms=20., found=False)
        record = dict(frame_id=(i - 3) % (1 << 32), crc32=zlib.crc32(blob), generation=8,
                      width=640, height=480, cfg_epoch=99, calib_id=321, flags=65, frac=6,
                      certificate=cert)
        frames.append(decode(blob, record))
    return geom, frames


def evidence(mode="scatter", density=.52, seed=57):
    rng = np.random.default_rng(seed)
    shape = 480, 640
    y, x = np.ogrid[:480, :640]
    mask = rng.random(shape) < density
    if mode == "scatter":
        q = rng.integers(212, 5200, shape, dtype="u2")
    else:
        d = 17. + .047 * (y - 240) + .002 * (x - 320)
        q = np.rint((d + rng.normal(0., .016, shape)) * 64.).astype("u2")
        if mode == "thin":
            mask &= (x > 232) & (x < 400)
        elif mode == "top":
            mask &= y < 230
        elif mode == "wall":
            q[:] = np.rint((27. + .008 * x) * 64.)
        elif mode == "sparse":
            mask &= (x < 36) & (y < 48)
    frames, votes = [], []
    med = np.stack([q] * 3)
    for slot in range(3):
        if slot == 2 and mode == "conflict":
            med[2] += 128
        plane = np.zeros(shape, DTYPE)
        plane["disp_q"] = med[slot]
        plane["conf"] = 194 * mask
        plane.flags.writeable = False
        frames.append(plane)
        votes.append(mask * rng.integers(3, 9 if slot == 0 else 5, shape, dtype="u1"))
    return SimpleNamespace(items=tuple(frames), med=med, pairs=np.stack([mask] * 3),
                           pool=np.stack(votes))


def baseline(evidence, slot, cam):
    fb = cam["fx"] * cam["baseline_mm"]
    h, w = evidence.med.shape[1:]
    last = evidence.items[slot]["disp_q"].astype("f") / 64. - cam["d_cx"]
    scores = evidence.pool[slot]
    y, x = np.nonzero((scores > 0) & fs.measurable(last, fb))
    cell = (y // 12) * ((w + 11) // 12) + x // 12
    rng = np.random.default_rng(44013)
    values = scores[y, x].astype(float) + rng.random(len(y))
    best = np.zeros(((w + 11) // 12) * ((h + 11) // 12))
    np.maximum.at(best, cell, values)
    tops = np.flatnonzero(values == best[cell])
    need(len(tops) >= 75, "sparse_confirmed_floor")
    keys = tops[np.unique(cell[tops], return_index=True)[1]]
    y, x = y[keys], x[keys]
    d = last[y, x].astype(float)
    return x, y, d, rng


def reference_score(r, pv, cols, errs, wt):
    err = (r @ pv.T.astype("f") - cols) / errs
    return np.maximum(0., 1. - err * err).T @ wt


def outcome(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return type(exc).__name__, str(exc)


class Comparison(unittest.TestCase):
    def identical(self, a, b):
        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        self.assertTrue(a.tobytes() == b.tobytes())

    def compare_sample(self, ev, slot=0, cam=CAM):
        original = outcome(baseline, ev, slot, cam)
        result = outcome(fast.sample, ev, slot, cam)
        if len(original) == 2:
            self.assertEqual(original, result)
            return
        for old, new in zip(original[:3], result[:3], strict=True):
            self.identical(old, new)
        # The first 5200 triples must be unchanged, including the RNG state.
        self.identical(*(trial[3].integers(len(trial[0]), size=(5200, 3))
                         for trial in (original, result)))

    def test_order_and_ties(self):
        with self.assertRaises(ValueError):
            fast._cells().flags.writeable = True
        for density in (0., .015, .28, 1.):
            ev = evidence(density=density)
            for slot in range(3):
                self.compare_sample(ev, slot)
        ev = evidence("floor", density=1.)
        ev.pool.fill(4)
        fake = SimpleNamespace(random=lambda n: np.full(n, .25),
                               integers=lambda n, size: np.zeros(size, dtype=np.intp))
        with patch.object(np.random, "default_rng", return_value=fake):
            self.compare_sample(ev)
        for occupied in (74, 75):
            ev.pool.fill(0)
            u = np.arange(occupied)
            ev.pool[0, (u // 54) * 12, (u % 54) * 12] = 4
            self.compare_sample(ev)

    def test_all_q6_cutoffs(self):
        ev = evidence("floor", density=1.)
        frame = ev.items[0].copy()
        frame["disp_q"] = np.arange(frame.size, dtype=np.intp).reshape(frame.shape).astype("u2")
        frame.flags.writeable = False
        ev.items = (frame, *ev.items[1:])
        for fb in (30.43 * 610.6, 18000., 13500., 0.):
            for cx in (0., .125, -.125, .015625000001):
                low, high = fast._limits(fb, cx)
                q = np.arange(65536, dtype="u2")
                expected = fs.measurable(q.astype("f") / 64. - cx, fb)
                self.identical(expected, (q >= low) & (q <= high))
                self.compare_sample(ev, cam=dict(CAM, baseline_mm=30., fx=fb / 30., d_cx=cx))

    def test_exact_f32_scoring(self):
        rng = np.random.default_rng(6849)
        for count, candidates in ((75, 1), (127, 128), (129, 191), (2160, 192)):
            r = rng.uniform(-1., 1., (count, 3)).astype("f")
            normals = rng.uniform(-1., 1., (candidates, 3))
            normals[::3] = normals[0]
            cols = rng.uniform(-.1, .1, (count, 1)).astype("f")
            errs = rng.uniform(.12, .5, (count, 1)).astype("f")
            wt = rng.uniform(.65, 1.45, count).astype("f")
            # Adjacent float32 values around the unit-residual cutoff.
            normals[0] = 1., 0., 0.
            cols[:3] = 0.
            errs[:3] = .25
            r[:3, 0] = [np.nextafter(np.float32(.25), np.float32(0)), .25,
                         np.nextafter(np.float32(.25), np.float32(1))]
            args = (r, normals, cols, errs, wt)
            self.identical(reference_score(*args), fast.score(*args))

    def test_seed_and_vetoes(self):
        for mode in ("scatter", "floor", "wall", "sparse", "thin", "top", "conflict"):
            ev = evidence(mode, density=.36)
            for slot in range(3):
                ref = outcome(support.seed, ev, slot, CAM)
                got = outcome(support.seed, ev, slot, CAM, numeric=fast)
                if isinstance(ref, np.ndarray):
                    self.identical(ref, got)
                else:
                    self.assertEqual(ref, got)
            if mode == "scatter":
                self.assertEqual(got, ("Rejected", "weak_floor_consensus"))
            if mode == "floor":
                self.assertIsInstance(got, np.ndarray)
        ev.pool = ev.pool.astype(np.int32)
        with patch.object(support, "_sample", wraps=support._sample) as draw:
            self.compare_sample(ev)
            self.assertEqual(draw.call_count, 1)

    def test_complete_split_and_motion(self):
        if not native.connect():
            self.skipTest("requires the existing verified native equations library")
        for mode, moving, reason in (("scatter", .1, "weak_floor_consensus"),
                                     ("floor", 1., ""), ("conflict", .5, "inconsistent_floor"),
                                     ("floor", 1.01, "moved_surface")):
            ev = evidence(mode, density=.08)
            ref = outcome(support.fit, ev, CAM, moving)
            with patch.object(fast, "sample", wraps=fast.sample) as draw:
                got = outcome(support.fit, ev, CAM, moving, numeric=fast)
            if reason:
                self.assertEqual(ref, ("Rejected", reason))
                self.assertEqual(got, ref)
            else:
                self.assertEqual(ref[1], got[1])
                for name in ("n", "u", "t"):
                    self.identical(getattr(ref[0], name), getattr(got[0], name))
                self.identical(np.asarray(ref[0].scan), np.asarray(got[0].scan))
            expected = [] if moving > 1. else ([0] if mode == "scatter" else [0, 1, 2])
            self.assertEqual([c.args[1] for c in draw.call_args_list], expected)

    def test_open_faces_only(self):
        if not native.connect():
            self.skipTest("requires the existing verified evidence library")
        geom, frames = headers()
        native_frames, _ = acquire.verified(geom, frames)
        for slot in (None, []):
            with patch.object(acquire.support, "fit", wraps=acquire.support.fit) as fit:
                result = outcome(acquire.cold, native_frames, CAM, facet_slot=slot)
            self.assertEqual(result, ("Rejected", "sparse_confirmed_floor"))
            self.assertEqual(fit.call_count, 1)
            self.assertEqual(fit.call_args.kwargs, {} if slot is None else dict(numeric=fast))

    def test_provenance_order_and_withdrawal(self):
        geom, frames = headers()
        raw, keys = acquire.verified(geom, frames)
        self.assertEqual(keys, tuple(tuple(zlib.crc32(f["raw"][i::7]) for i in (0, 1)) for f in frames))
        for a, f in zip(raw, frames, strict=True):
            self.assertFalse(a.flags.writeable)
            self.assertEqual(a.ctypes.data, f["raw_left"].ctypes.data)
        original = frames[-1]
        for patch_, reason in [
            (dict(generation=9), "profile_change"),
            (dict(frame_id=5), "discontinuity"),
            (dict(crc32=frames[0]["crc32"]), "repeated_exposure"),
            (dict(raw=frames[0]["raw"]), "invalid raw frame"),
            (dict(left=original["left"].copy()), "detached plane"),
            (dict(certificate=dict(original["certificate"], skew_lines=1.01)), "unsynchronized"),
            (dict(certificate=dict(original["certificate"], loc_error=True)), "unverified_locator"),
        ]:
            suspect = [*frames[:-1], dict(original, **patch_)]
            with self.assertRaisesRegex(ValueError, reason):
                acquire.verified(geom, suspect)
        for eye in (0, 1):
            # A distinct frame CRC and an advancing second eye cannot turn
            # a repeated raw channel into a fresh exposure.
            blob = bytearray(original["raw"])
            blob[eye] = frames[0]["raw"][eye]
            blob = bytes(blob)
            plane = np.frombuffer(blob, DTYPE).reshape(480, 640)
            frozen = dict(original, raw=blob, crc32=zlib.crc32(blob),
                          **{name: plane[name] for name in DTYPE.names})
            with self.assertRaisesRegex(ValueError, "repeated_eye"):
                acquire.verified(geom, [*frames[:-1], frozen])

        stages = []

        def retire(stage):
            stages.append(stage)
            if stage == "verified":
                raise Retired(stage)

        with patch.object(acquire, "cold", side_effect=AssertionError("obsolete computation")):
            result = acquire.initialize(geom, frames, checkpoint=retire)
        self.assertEqual(stages, ["queue", "verified"])
        self.assertEqual(result[:2], (None, "withdrawn"))


def timing(old, new, *args):
    rows = [[], []]
    for i in range(9):
        for j in (i % 2, 1 - i % 2):
            t = perf_counter_ns()
            outcome((old, new)[j], *args)
            if i:
                rows[j].append((perf_counter_ns() - t) * 1.e-6)
    return np.round(np.percentile(rows, [50, 95], axis=1).T, 3).tolist()


def bench():
    print("Synthetic CPU", cpu, "ms [original p50, p95], [candidate p50, p95]")
    geom, frames = headers()
    print("unchanged verified", timing(acquire.verified, acquire.verified, geom, frames))
    del frames
    for coverage in (.12, .46, .81):
        ev = evidence(density=coverage)
        print("seed sampling", coverage, timing(baseline, fast.sample, ev, 0, CAM))
    for mode in ("scatter", "floor"):
        ev = evidence(mode, density=.36)
        print("seed", mode, timing(support.seed, lambda *a: support.seed(*a, numeric=fast), ev, 0, CAM))


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    else:
        unittest.main()
