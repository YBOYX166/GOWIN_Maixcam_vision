"""Offline VGA motion tests. --build --bench creates only the optional local DLL."""
from hashlib import sha256
import json
import sys
from time import perf_counter_ns
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import np
from udp_contest_v9 import DTYPE
from geometry_v11 import burst
from geometry_v11.quality import scoped_motion as sm
from geometry_v11.v19 import cold_extra as ce


def mapping():
    """Flat integer ray indices like the reference, no camera or grid file."""
    rays = sm.Rays.__new__(sm.Rays)
    indices = np.arange(480*640, dtype="i4").reshape(480, 640)
    domain = (indices < 479*640-1) & (indices % 640 < 639)
    rays.usable = np.stack((domain, domain), axis=2)
    rays.index = np.where(rays.usable, indices[..., None], 0).astype(np.int32)
    return rays


def synthetic(seed=42, noise=3):
    rng = np.random.default_rng(seed)
    frames = np.zeros((8, 480, 640), DTYPE)
    for field in ("raw_left", "raw_right"):
        frames[field] = rng.integers(100-noise, 101+noise, frames.shape, dtype="u1")
    frames["conf"] = 0xc3
    frames["disp_q"] = 1280
    return frames


def old_score(frames):
    return burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames])


def trial(frames, rays, fast):
    scan = ce.motion(frames) if fast else None
    score = scan.score if fast else old_score(frames)
    if score <= 1.:
        return score, None
    if rays is None:
        return score, "moved_surface"
    try:
        zones = scan.inspect(rays) if fast else sm.inspect(frames, rays)
    except ValueError as exc:
        return score, str(exc)
    return score, zones


def same(old, new):
    score, zones = old
    other, found = new
    if score.hex() != other.hex() or type(zones) is not type(found):
        raise AssertionError(("decision mismatch", score, other, type(zones), type(found)))
    if isinstance(zones, sm.Zones):
        if (zones.maximum.hex() != found.maximum.hex()
                or zones.retained.hex() != found.retained.hex()
                or zones.excluded.dtype != found.excluded.dtype
                or not np.array_equal(zones.excluded, found.excluded)
                or zones.trace() != found.trace()):
            raise AssertionError("motion or protected footprint mismatch")
    elif zones != found:
        raise AssertionError((zones, found))


class Portable(unittest.TestCase):
    def test_no_implicit_build_or_installation_bypass(self):
        with patch.object(ce.ct, "CDLL", side_effect=AssertionError), \
                patch.object(ce.subprocess, "run", side_effect=AssertionError):
            with patch.object(ce, "supported", return_value=False):
                self.assertIsNone(ce.connect.__wrapped__())
                with self.assertRaises(RuntimeError):
                    ce.build()
            with patch.object(ce, "supported", return_value=True), \
                    patch.object(ce, "MODULE", ce.OUTPUT/"absent.dll"), \
                    patch.object(ce, "STAMP", ce.OUTPUT/"absent.sha256"):
                self.assertIsNone(ce.connect.__wrapped__())
                with patch.object(ce, "STAMP", ce.SOURCE):
                    with self.assertRaisesRegex(ValueError, "cold_extra_incomplete"):
                        ce.connect.__wrapped__()
                with patch.object(ce, "SOURCE_SHA", "wrong"):
                    with self.assertRaisesRegex(ValueError, "cold_extra_source_changed"):
                        ce.connect.__wrapped__()

    def test_immutable_inputs_and_portable_fallback(self):
        frames, rays = synthetic(), mapping()
        frames[3]["raw_right"][50:72, 46:66] = 24
        with self.assertRaisesRegex(ValueError, "read_only_burst"):
            ce.motion(frames)
        frames.flags.writeable = False
        for invalid in (frames[:7], frames[:, 1:], frames["disp_q"]):
            with self.assertRaisesRegex(ValueError, "read_only_burst"):
                ce.motion(invalid)
        with patch.object(ce, "connect", return_value=None):
            same(trial(frames, rays, False), trial(frames, rays, True))
        with patch.object(ce, "connect", side_effect=AssertionError):
            flipped = frames[:, :, ::-1]
            same(trial(flipped, rays, False), trial(flipped, rays, True))


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = ce.connect()
        if cls.kernel is None:
            raise unittest.SkipTest("build the optional cold kernel first")
        cls.rays = mapping()

    def compare(self, frames, expected=None, *, rays=True):
        frames.flags.writeable = False
        snapshot = sha256(frames).digest()
        rays = self.rays if rays is True else rays
        ref = trial(frames, rays, False)
        found = trial(frames, rays, True)
        same(ref, found)
        self.assertEqual(sha256(frames).digest(), snapshot)
        if expected == "scoped":
            self.assertIsInstance(found[1], sm.Zones)
        else:
            self.assertEqual(found[1], expected)
        return found

    def test_statistics_and_boundaries(self):
        frames = synthetic(noise=0)
        frames[0]["raw_left"] += 4
        frames[3]["raw_right"] -= 4
        # A single 6x6 patch at exactly the normalized boundary must stay.
        frames[1]["raw_left"][:6, :6] = 109
        frames[6]["raw_right"][-6:, -6:] = 91
        self.assertEqual(self.compare(frames)[0], 1.)
        with self.assertRaisesRegex(ValueError, "globally_static"):
            ce.motion(frames).inspect(self.rays)
        frames.flags.writeable = True
        frames[1]["raw_left"][0, 0] += 1
        frames[6]["raw_right"][-1, -1] -= 1
        _, zones = self.compare(frames, "scoped")
        self.assertTrue(zones.excluded[0, 0] and zones.excluded[-1, -1])
        frames.flags.writeable = True
        frames[5]["raw_right"] += 5
        self.compare(frames, "global_lighting_change")
        self.compare(frames, "moved_surface", rays=None)
        with self.assertRaisesRegex(ValueError, "motion_inputs"):
            ce.motion(frames).inspect(None)

    def test_all_exposures_and_exact_retained_maxima(self):
        for seed, noise in enumerate([0, 1, 3, 6, 12, 20, 35]):
            frames = synthetic(124+seed, noise)
            frames[seed]["raw_left"][60:70, 220:231] = 255
            frames[(seed+3) % 7]["raw_right"][330:345, 409:416] = 0
            self.compare(frames, "scoped")
            scan = ce.motion(frames)
            self.assertIs(scan._kernel, self.kernel)
            for eye, name in enumerate(("raw_left", "raw_right")):
                union = np.zeros(ce.SMALL, bool)
                endpoint = frames[-1][name].copy()
                for frame in frames[:-1]:
                    _, _, hot = sm.footprint(frame[name].copy(), endpoint)
                    union |= hot
                self.assertTrue(np.array_equal(scan._hits[eye], union))
            self.assertFalse(scan._hits.flags.writeable)

    def test_both_broad_motion_guards_and_global_priority(self):
        frames = synthetic()
        frames[0]["raw_right"][:, 80:84] = 0
        frames[1]["raw_right"][:, 380:384] = 255
        self.compare(frames, "broad_motion")
        # The first footprint is narrow. Its D96 + bilateral halos are not.
        right = sm.union(frames, "raw_right")[2]
        self.assertLess(self.rays.project(right, 1).mean(), .08)
        frames.flags.writeable = True
        frames[3]["raw_left"][20:200, 350:560] = 240
        self.compare(frames, "broad_motion")
        frames.flags.writeable = True
        frames[2]["raw_right"] = 0
        frames[7]["raw_right"] = 255
        self.compare(frames, "global_lighting_change")

    def test_projection_and_empty_usable_grid(self):
        frames = synthetic()
        frames[2]["raw_left"][215:229, 352:370] = 244
        frames[6]["raw_right"][73:86, 286:301] = 4
        rays = mapping()
        # Include legal flattened four-tap lookups crossing a row boundary.
        rng = np.random.default_rng(192)
        rays.index[:] = rng.integers(0, 479*640-1, rays.index.shape, dtype=np.int32)
        rays.usable[:] = rng.integers(0, 2, rays.index.shape, dtype=np.uint8)
        frames.flags.writeable = False
        scan = ce.motion(frames)
        areas = self.kernel.project(scan._hits, rays)
        for eye, name in enumerate(("raw_left", "raw_right")):
            raw = sm.union(frames, name)[2]
            self.assertTrue(np.array_equal(rays.project(raw, eye), areas[eye]))
        rays = mapping()
        rays.usable.fill(False)
        self.compare(frames, "broad_motion", rays=rays)
        rays.index[0, 0, 1] = 479*640-1
        with self.assertRaisesRegex(ValueError, "grid_address"):
            scan.inspect(rays)

    def test_motion_cache_scope_and_no_reclassification(self):
        frames = synthetic()
        frames[0]["raw_right"][148:169, 173:197] = 255
        expected = self.compare(frames, "scoped")
        with patch.object(ce.burst, "check", side_effect=AssertionError), \
                patch.object(sm, "inspect", side_effect=AssertionError):
            actual = trial(frames, self.rays, True)
            same(actual, expected)
        for key in ("left", "right"):
            self.assertTrue(actual[1].excluded[155, 257])
            model = {k: [[410., 300.], [430., 300.], [430., 330.], [410., 330.]]*2
                     for k in ("left", "right")}
            actual[1].disjoint(model)
            model[key] = [[255., 150.], [270., 150.], [270., 162.], [255., 162.]]*2
            with self.assertRaisesRegex(ValueError, "motion_at_object"):
                actual[1].disjoint(model)
        frames.flags.writeable = True
        frames["raw_right"][:] = 100
        self.compare(frames)

    def test_bad_abi_digest_or_packed_sum(self):
        with patch.object(ce.ct, "CDLL", side_effect=AssertionError):
            for library, digest in [(ce.MODULE, "0"*64), (ce.SOURCE, self.kernel.digest)]:
                with self.assertRaisesRegex(ValueError, "cold_extra_path_or_hash"):
                    ce.Kernel(library, digest)
        for fn in (self.kernel.lib.cold_motion, self.kernel.lib.cold_project):
            self.assertLess(fn(None, 0, None, 0, None, 0, None, 0), 0)
        sums = np.zeros((8, *ce.SMALL), "<u4")
        hits = np.empty((2, *ce.SMALL), "u1")
        scores = np.empty(2)
        for value in (9181, 9181 << 16):
            sums[7, -1, -1] = value
            status = self.kernel.lib.cold_motion(*ce._args(sums, self.kernel.scale, hits, scores))
            self.assertEqual(status, -2)


def bench(rounds=16):
    records = []
    rays = mapping()
    for dynamic in (False, True):
        frames = synthetic()
        if dynamic:
            frames[0]["raw_right"][50:70, 325:346] = 0
            frames[3]["raw_left"][69:75, 306:331] = 255
        frames.flags.writeable = False
        if ce.motion(frames)._kernel is None:
            raise AssertionError("benchmark requires native motion")
        costs = np.empty((2, rounds))
        result = [None, None]
        for i in range(-2, rounds):
            for k in (i & 1, 1-(i & 1)):
                start = perf_counter_ns()
                result[k] = trial(frames, rays, bool(k))
                elapsed = perf_counter_ns()-start
                if i >= 0:
                    costs[k, i] = elapsed*1.e-6
            same(*result)
            if isinstance(result[1][1], sm.Zones) != dynamic:
                raise AssertionError("wrong branch timed")
        records.append(dict(scoped=dynamic, pairs=rounds,
                            portable_ms=np.percentile(costs[0], [50, 95]).round(2).tolist(),
                            native_ms=np.percentile(costs[1], [50, 95]).round(2).tolist()))
    return records


if __name__ == "__main__":
    if "--build" in sys.argv:
        sys.argv.remove("--build")
        loaded = ce.build()
        print(json.dumps(dict(cpu=cpu, module=ce.MODULE.name, source_sha=ce.SOURCE_SHA,
                              lib_sha=loaded.digest)), flush=True)
    benchmark = "--bench" in sys.argv
    if benchmark:
        sys.argv.remove("--bench")
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        raise SystemExit(1)
    if benchmark:
        print(json.dumps(dict(cpu=cpu, percentiles=[50, 95], paired=bench())))
