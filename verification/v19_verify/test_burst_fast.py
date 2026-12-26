"""Synthetic VGA bursts. No frame files, devices, or startup of a workstation."""
from hashlib import sha256
import json
import sys
from time import perf_counter_ns
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import np, cv2
from geometry_v11 import field_solve, panels
from geometry_v11.optics import native
from geometry_v11.quality.scoped_motion import Zones
from geometry_v11.v19 import burst_fast as fast
from udp_contest_v9 import DTYPE


ALL = ("left", "right", "top")
CAM = dict(fx=600., fy=600., cx=320., cy=240., baseline_mm=30., d_cx=0.)
COEFF = np.column_stack([(np.arange(8)&b)>0 for b in (1, 2, 4)])
FRONT = COEFF @ np.array([[0., -160., 0.], [180., 0., 0.], [0., 0., 90.]]) + [-90., 80., 900.]


def empty():
    return np.zeros((8, *fast.SHAPE), DTYPE)


def analytic(z=700.):
    """Project the three visible faces and quantize every depth sample."""
    cam = dict(CAM, fx=609.606, fy=613.12, cx=308.51, cy=244.04, baseline_mm=30.296, d_cx=.414)
    c, s = np.cos(.73), np.sin(.73)
    a, b = np.cos(.22), np.sin(.22)
    rotation = np.array([[1., 0., 0.], [0., a, -b], [0., b, a]])
    axes = np.array([[0., -167., 0.], [226.*c, 0., 226.*s], [-112.*s, 0., 112.*c]]) @ rotation.T
    corners = COEFF @ axes
    corners += np.array([0., 0., z])-corners.mean(axis=0)
    frames = empty()
    rng = np.random.default_rng(67)
    frames["conf"] = 0xc3
    for ids, opposite in [([0, 1, 3, 2], 4), ([0, 1, 5, 4], 2), ([1, 3, 7, 5], 1)]:
        normal = panels.unit(corners[opposite]-corners[0])
        pts = corners[ids]
        mask = np.zeros(fast.SHAPE, "u1")
        cv2.fillConvexPoly(mask, np.rint(panels.project(pts, cam)).astype("i"), 1)
        y, x = np.nonzero(mask)
        iz = panels.rays(np.column_stack((x, y)), cam)@normal/(pts[0]@normal)
        q = np.rint((cam["fx"]*cam["baseline_mm"]*iz+cam["d_cx"])*64.).astype("i4")
        frames["disp_q"][:, y, x] = q+rng.integers(-4, 5, (8, len(x)))
    frames.flags.writeable = False
    return corners, frames, cam


def pattern():
    """Mix every Q6 word, all flag bytes, all 3**8 strength patterns and luma ties."""
    frames = empty()
    rng = np.random.default_rng(245)
    flat = frames.reshape(8, -1)
    all_sums = np.arange(2041)
    for i, plane in enumerate(flat):
        plane["disp_q"] = rng.integers(0, 6200, plane.shape, "u2")
        for name in ("raw_left", "raw_right", "left", "right", "conf"):
            plane[name] = rng.integers(0, 256, plane.shape, "u1")
        plane["left"][:2041] = all_sums//8 + (i < all_sums%8)
        plane["right"][:2041] = 255-plane["left"][:2041]
        plane["disp_q"][:65536] = np.arange(65536, dtype="u2")
        plane["conf"][:65536] = 0xc2
        plane["disp_q"][65536:65792] = 510
        plane["conf"][65536:65792] = np.arange(256, dtype="u1")
        state = np.arange(3**8)//(3**i) % 3
        for j, delta in enumerate((15, 16, 17, 23, 24, 25)):
            start = 66560 + j*len(state)
            strip = plane[start:start+len(state)]
            strip["conf"] = np.take([0xd2, 0x82, 0xc3], state)
            strip["disp_q"] = 2048 + (i%3-1)*delta
    frames.flags.writeable = False
    return frames


def equal_evidence(a, b, frames):
    if type(a) is not type(b) or vars(a).keys() != vars(b).keys():
        raise AssertionError("evidence API mismatch")
    for name in ("med", "pool", "pairs", "observed", "eyes"):
        x, y = getattr(a, name), getattr(b, name)
        if type(x) is not type(y):
            raise AssertionError(name)
        for p, q in zip((x,) if type(x) is np.ndarray else x,
                        (y,) if type(y) is np.ndarray else y, strict=True):
            if (p.dtype != q.dtype or p.shape != q.shape or p.strides != q.strides
                    or p.flags.writeable != q.flags.writeable or p.tobytes() != q.tobytes()):
                raise AssertionError(name)
    if not np.shares_memory(b.observed[0], b.med):
        raise AssertionError("lost full-window median")
    for v, index in zip(b.items, (-1, 3, 7), strict=True):
        if v.ctypes.data != frames[index].ctypes.data or v.flags.writeable:
            raise AssertionError("misidentified native exposure")


class Fallback(unittest.TestCase):
    def test_missing_unsupported_or_incomplete(self):
        with patch.object(fast.ct, "CDLL", side_effect=AssertionError), \
                patch.object(fast.subprocess, "run", side_effect=AssertionError):
            with patch.object(fast, "supported", return_value=False):
                self.assertIsNone(fast.connect.__wrapped__())
                with self.assertRaises(RuntimeError):
                    fast.build()
            with patch.object(fast, "supported", return_value=True), \
                    patch.object(fast, "MODULE", fast.OUTPUT/"not_present.dll"), \
                    patch.object(fast, "STAMP", fast.OUTPUT/"not_present.sha256"):
                self.assertIsNone(fast.connect.__wrapped__())
                with patch.object(fast, "STAMP", fast.SOURCE):
                    with self.assertRaisesRegex(ValueError, "burst_fast_incomplete"):
                        fast.connect.__wrapped__()
                with patch.object(fast, "SOURCE_SHA", "different"):
                    with self.assertRaisesRegex(ValueError, "burst_fast_source_changed"):
                        fast.connect.__wrapped__()

    def test_portable_delegation(self):
        corners, frames, cam = analytic()
        trace = {}
        with patch.object(fast, "connect", return_value=None), \
                patch.object(native, "Evidence", return_value="historical"):
            self.assertEqual(fast.evidence(frames, trace=trace), "historical")
            self.assertEqual(fast.witness(corners, frames, cam, trace=trace),
                             field_solve.witness(corners, frames, cam))
            self.assertEqual(trace, {"evidence_backend": "reference", "witness_backend": "reference"})
        with patch.object(fast, "connect", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "eight_native_frames_required"):
                fast.witness(corners, frames[:7], cam)
            with self.assertRaisesRegex(ValueError, "vga_burst"):
                fast.evidence(frames[:, ::-1, :])
            frames.flags.writeable = True
            self.assertEqual(fast.witness(corners, frames, cam), field_solve.witness(corners, frames, cam))


class Packed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = fast.connect()
        if cls.kernel is None:
            raise unittest.SkipTest("optional DLL absent; run --build on Windows x64 with AVX2")
        if not native.connect():
            raise RuntimeError("original native evidence library required for comparison")

    def test_all_codes_flags_masks_and_ties(self):
        frames = pattern()
        before = sha256(frames).digest()
        reference = native.Evidence(frames)
        trace = {}
        result = fast.evidence(frames, trace=trace)
        self.assertEqual(trace["evidence_backend"], "avx2")
        equal_evidence(reference, result, frames)
        expected = np.rint(np.arange(2041)/8.).astype("u1")
        self.assertTrue(np.array_equal(result.eyes[0].ravel()[:2041], expected))
        self.assertEqual(result.med[0].ravel()[6143], 6143)
        self.assertEqual(result.med[0].ravel()[6144], 65535)
        self.assertEqual(result.med[0].ravel()[0], 65535)
        excluded = np.zeros(fast.SHAPE, bool)
        excluded[::2, ::3] = True
        zones = Zones(2., .7, excluded)
        protected = fast.evidence(frames, zones)
        equal_evidence(zones.evidence(frames), protected, frames)
        self.assertTrue(np.array_equal(protected.med, result.med))
        self.assertFalse(protected.pairs[:, excluded].any() or protected.pool[:, excluded].any()
                         or protected.observed[1][excluded].any())
        self.assertEqual(sha256(frames).digest(), before)

    def test_multiple_visible_faces_and_exact_report(self):
        for z in (500., 700., 1050.):
            corners, frames, cam = analytic(z)
            before = sha256(frames).digest()
            trace = {}
            ref = field_solve.witness(corners, frames, cam, ALL)
            out = fast.witness(corners, frames, cam, ALL, trace=trace)
            self.assertEqual(trace["witness_backend"], "avx2")
            self.assertEqual(json.dumps(out, allow_nan=False), json.dumps(ref, allow_nan=False))
            self.assertEqual(sha256(frames).digest(), before)

    def test_half_windows_cell_limits_and_strict_thresholds(self):
        frames = empty()
        cols = (275 + np.arange(4)[:, None]*11 + np.arange(6)).ravel()

        def check(reason=None):
            frames.flags.writeable = False
            seen = []
            for fn in (field_solve.witness, fast.witness):
                try:
                    value = fn(FRONT, frames, CAM, ("left",))
                except ValueError as exc:
                    value = str(exc)
                seen.append(value)
            self.assertEqual(*seen)
            if reason is None:
                self.assertIsInstance(seen[0], dict)
            else:
                self.assertEqual(seen[0], reason)
            frames.flags.writeable = True

        frames["disp_q"].fill(1280)
        frames["conf"][:, 220, 275:299] = 0xc2
        check("left_native_sparse")  # 24 hits, only three spatial cells
        frames["conf"].fill(0)
        for t in (0, 1, 4, 5):
            frames["conf"][t, 220, cols] = 0xc2
        check()  # 24 hits, four cells
        for t in (0, 5):
            for conf in (0xd2, 0x82, 0xc0):
                frames["conf"][t, 220, cols[-1]] = conf
                check("left_native_sparse")
            frames["conf"][t, 220, cols[-1]] = 0xc2
        for half in (slice(4), slice(4, 8)):
            for delta, reason in ((31, None), (32, "left_native_conflict"),
                                  (47, "left_native_conflict"), (48, "left_native_sparse")):
                frames["disp_q"][half, 220, cols] = 1280+delta
                check(reason)
            frames["disp_q"][half, 220, cols] = 1280
            # Four good returns per matching ray, only two per other ray:
            # median=0, so the exact 0.5 rejection is solely the fraction.
            frames["conf"][half, 220, cols] = 0xc2
            first_two = slice(half.start or 0, (half.start or 0)+2)
            frames["conf"][first_two, 226, cols] = 0xc2
            frames["disp_q"][half, 226, cols] = 1328
            check("left_native_conflict")  # exactly half of the eligible rays
            frames["conf"][half, 226, cols[-1]] = 0
            check()
            # Reverse the vote counts. The fraction now passes but the
            # median still includes every strong ray on eligible sites.
            frames["conf"][half, 220, cols] = 0
            frames["conf"][first_two, 220, cols] = 0xc2
            frames["conf"][half, 226, cols[:-1]] = 0xc2
            check("left_native_conflict")
            frames["conf"][half, 226, cols] = 0
            check()

    def test_bad_geometry_and_abi(self):
        frames = empty()
        with self.assertRaisesRegex(ValueError, "burst_fast_layout"):
            self.kernel.votes(frames)
        frames.flags.writeable = False
        for fn in (fast.witness, field_solve.witness):
            with self.assertRaisesRegex(ValueError, "invalid_vertices"):
                fn(FRONT[:4], frames, CAM)
            with self.assertRaisesRegex(ValueError, "right_face_unresolved"):
                fn(FRONT*.002 + (0., 0., 800.), frames, CAM, ("right", "left"))
        for p, target in [(-1, 1.), (fast.PIXELS, 1.), (0, np.nan)]:
            with self.assertRaisesRegex(ValueError, "burst_fast_face"):
                self.kernel.face(frames, np.array([p], dtype=np.intp), np.array([target]))
        with patch.object(fast.ct, "CDLL", side_effect=AssertionError):
            for path, digest in [(fast.MODULE, "0"*64), (fast.SOURCE, self.kernel.digest)]:
                with self.assertRaisesRegex(ValueError, "burst_fast_path_or_hash"):
                    fast.Kernel(path, digest)
        self.assertLess(self.kernel.lib.burst_votes(None, 8, 0, None, 0, None, 0), 0)


def timed(pair, rounds=12):
    costs = np.empty((2, rounds))
    for i in range(-2, rounds):
        for k in (i & 1, 1-(i & 1)):
            start = perf_counter_ns()
            pair[k]()
            elapsed = perf_counter_ns()-start
            if i >= 0:
                costs[k, i] = elapsed*1.e-6
    ref, new = np.percentile(costs, [50, 95], axis=1).T.round(3).tolist()
    return dict(rounds=rounds, reference_ms=ref, native_ms=new)


def bench():
    if fast.connect() is None:
        raise RuntimeError("use --build before benchmarking")
    results = {}
    frames = pattern()
    equal_evidence(native.Evidence(frames), fast.evidence(frames), frames)
    results["mixed_votes"] = timed((lambda: native.Evidence(frames), lambda: fast.evidence(frames)))
    del frames
    for z in (500, 700, 1050):
        corners, frames, cam = analytic(z)
        if z == 700:
            equal_evidence(native.Evidence(frames), fast.evidence(frames), frames)
            results["scene_votes"] = timed((lambda: native.Evidence(frames), lambda: fast.evidence(frames)))
        pair = (lambda: field_solve.witness(corners, frames, cam), lambda: fast.witness(corners, frames, cam))
        if pair[0]() != pair[1]():
            raise AssertionError("witness benchmark mismatch")
        results[f"two_faces_{z}"] = timed(pair)
        del frames
    return results


if __name__ == "__main__":
    if "--build" in sys.argv:
        sys.argv.remove("--build")
        module = fast.build()
        print(json.dumps(dict(cpu=cpu, module=fast.MODULE.name, source_sha=fast.SOURCE_SHA,
                              lib_sha=module.digest)), flush=True)
    benchmark = "--bench" in sys.argv
    if benchmark:
        sys.argv.remove("--bench")
    run = unittest.main(exit=False).result
    if not run.wasSuccessful():
        raise SystemExit(1)
    if benchmark:
        print(json.dumps(dict(cpu=cpu, percentiles=[50, 95], paired=bench())))
