"""Synthetic rectification maps. No captures, board I/O or calibration files."""
from hashlib import sha256
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import ref

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import cv2, np
from geometry_v11 import grid_cache
from geometry_v11.quality import scoped_motion
from geometry_v11.v19 import calibration_only as cache, cold_extra, flank, tracked_motion as tm


H, W = tm.SHAPE
Rays = scoped_motion.Rays
Address = tm.Address
Coverage = flank.TapCoverage


def grid(dx=43, right=57):
    y, x = np.mgrid[:31, :41]
    return np.stack([x*256 + dx*16, y*256, x*256 + right*16, y*256], axis=-1).astype("<i2").tobytes()


def synthetic(words):
    """Inject unusual flat cases which the normal Q4 grid builder omits."""
    rays = Rays.__new__(Rays)
    data = words.astype("<u4").tobytes()
    rays.signature = sha256(data).hexdigest()
    rays.words = np.frombuffer(data, "<u4").reshape(H, W, 2)
    rays.usable = rays.words != 0xffffffff
    rays.index = np.where(rays.usable, rays.words >> 8, 0).astype("i4")
    return rays


def single(column=225, row=156):
    return synthetic(np.full((H, W, 2), (row*W + column) << 8, dtype="<u4"))


def frozen(instance):
    return Address(instance), Coverage(instance)


class Comparison(unittest.TestCase):
    def identical(self, first, second):
        old, coverage = first
        new, taps = second
        self.assertEqual(coverage.max_samples, taps.max_samples)
        for a, b in zip(old.maps + coverage.mask, new.maps + taps.mask, strict=True):
            if a is None:
                self.assertIsNone(b)
            else:
                self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
                self.assertTrue(np.array_equal(a, b))
                self.assertFalse(b.flags.writeable)
                with self.assertRaises(ValueError):
                    b.flags.writeable = True

    def test_native_grid_full_address_and_coverage(self):
        if not grid_cache.attach():
            self.skipTest("verified Q4 plan library unavailable")
        rays = Rays(grid())
        before = frozen(rays)
        old_index, old_usable = rays.index, rays.usable
        self.assertTrue(cache.prepare(rays))
        entry = cache.lookup(rays)
        self.assertTrue(cache.prepare(rays))
        self.assertIs(cache.lookup(rays), entry)
        self.assertIs(type(rays), Rays)
        self.assertNotIn("project", vars(rays))
        for a, b in ((old_index, rays.index), (old_usable, rays.usable)):
            self.assertTrue(np.array_equal(a, b))
            self.assertFalse(np.shares_memory(a, b))
            self.assertTrue(b.flags.c_contiguous and b.flags.aligned)
            self.assertIs(type(b.base), bytes)
            with self.assertRaises(ValueError):
                b.flags.writeable = True
        old_index.fill(0)
        old_usable.fill(False)
        address, coverage = frozen(rays)
        self.identical(before, (address, coverage))
        rng = np.random.default_rng(1827)
        for eye in (0, 1):
            hot = (rng.random((H, W)) < .003).astype("u1")
            self.assertTrue(np.array_equal(address.project(hot, eye), rays.project(hot, eye)))
            for x in (0, 20, 38, 39, 42, 43, 51, 52, 53, 56, 57, 639):
                masks = np.zeros((2, H, W), "u1")
                masks[eye, 210, x] = 1
                blocked = rays.project(cv2.dilate(masks[eye], tm.HALO), eye)
                self.assertEqual(coverage.isolated(masks), not blocked.any())
        empty = np.zeros((2, H, W), "u1")
        self.assertFalse(coverage.isolated(empty))
        empty[0, :310, 0] = 1
        self.assertFalse(coverage.isolated(empty))

    def test_zero_weight_and_row_wrap(self):
        for column in (225, 639):
            rays = single(column)
            original = frozen(rays)
            self.assertTrue(cache.prepare(rays))
            a, c = frozen(rays)
            self.identical(original, (a, c))
            self.assertEqual(a.maps[0] is None, column == 639)
            for eye in range(2):
                for shift in (0, 1, W, W + 1):
                    masks = np.zeros((2, H, W), "u1")
                    masks[eye].ravel()[156*W + column + shift] = 1
                    self.assertTrue(a.project(masks[eye], eye).all())
                    self.assertFalse(c.isolated(masks))
            if column == 225:
                # Just the fourth zero-weight tap's halo reaches (+5,+5).
                self.assertTrue(c.mask[0][161, 230])
                self.assertFalse(c.mask[0][161, 231])

    def test_incomplete_or_changed_before_install(self):
        words = np.zeros((H, W, 2), "<u4")
        words.reshape(-1, 2)[H*W//2-1:, 0] = 0xffffffff
        rays = synthetic(words)
        prior = rays.index
        self.assertFalse(cache.prepare(rays))
        self.assertIs(rays.index, prior)
        self.assertTrue(Address(rays).maps[0].flags.writeable)
        with self.assertRaisesRegex(ValueError, "incomplete_aperture"):
            Coverage(rays)
        words.reshape(-1, 2)[H*W//2-1, 0] = 0
        self.assertTrue(cache.prepare(synthetic(words)))
        bad = single()
        bad.index[1, 1] = 0
        self.assertFalse(cache.prepare(bad))
        bad = single()
        bad.words = bad.words.copy()
        bad.words.flags.writeable = False
        self.assertFalse(cache.prepare(bad))
        bad = synthetic(np.full_like(words, ((H-1)*W-1) << 8))
        self.assertFalse(cache.prepare(bad))
        with self.assertRaises(IndexError):
            Coverage(bad)

    def test_replacement_and_metadata(self):
        with patch.object(tm, "HALO", tm.HALO.copy()):
            rays = single()
            self.assertTrue(cache.prepare(rays))
            for key in ("index", "usable", "words", "signature"):
                old = getattr(rays, key)
                value = old.view() if key != "signature" else "8" * 64
                setattr(rays, key, value)
                self.assertIsNone(cache.lookup(rays))
                self.assertFalse(cache.prepare(rays))
                self.assertTrue(Address(rays).maps[0].flags.writeable)
                self.assertTrue(Coverage(rays).mask[0].flags.writeable)
                setattr(rays, key, old)
            rays.index.dtype = np.uint32
            self.assertIsNone(cache.lookup(rays))
            rays.index.dtype = np.int32
            rays.index.shape = (H*W, 2)
            self.assertIsNone(cache.lookup(rays))
            rays.index.shape = (H, W, 2)
            with patch.object(tm, "HALO", tm.HALO.copy()):
                self.assertIsNone(cache.lookup(rays))
            tm.HALO[0, 0] = 0
            self.assertIsNone(cache.lookup(rays))
            tm.HALO[0, 0] = 1
            self.assertIsNotNone(cache.lookup(rays))
            rays.index = rays.index.copy()
            rays.index[..., 0] = 0
            self.assertTrue((Address(rays).maps[0] == 0).all())

    def test_owner_and_header_isolation(self):
        a, b = single(128), single(290)
        self.assertTrue(cache.prepare(a) and cache.prepare(b))
        work, guard = frozen(a)
        work.maps[0].shape = (H*W, 2)
        guard.mask[1].dtype = np.uint16
        work.maps.clear()
        guard.mask.clear()
        self.assertEqual(Address(a).maps[0].shape, (H, W, 2))
        self.assertEqual(Coverage(a).mask[1].shape, (H, W))
        self.assertTrue(Coverage(a).mask[0][156, 128])
        self.assertFalse(Coverage(b).mask[0][156, 128])
        self.assertFalse(np.shares_memory(Address(a).maps[0], Address(b).maps[0]))
        borrowed = single()
        borrowed._calibration_only = a._calibration_only
        self.assertIsNone(cache.lookup(borrowed))
        self.assertTrue(Address(borrowed).maps[0].flags.writeable)
        record = ref(a)
        del work, guard, a
        self.assertIsNone(record())
        self.assertIsNone(cache.lookup(borrowed))

    def test_custom_and_portable_paths(self):
        class Other(Rays):
            pass

        rays = single()
        self.assertTrue(cache.prepare(rays))
        other = Other.__new__(Other)
        vars(other).update(vars(rays))
        for item in (other, SimpleNamespace(**vars(rays))):
            self.assertFalse(cache.prepare(item))
            self.assertIsNone(cache.lookup(item))
            self.assertTrue(Address(item).maps[0].flags.writeable)
            self.assertTrue(Coverage(item).mask[0].flags.writeable)
        with patch.object(Rays, "project", lambda *_: None):
            self.assertIsNone(cache.lookup(rays))
        rays.project = lambda *_: None
        self.assertIsNone(cache.lookup(rays))
        self.assertFalse(cache.prepare(rays))
        self.assertTrue(Address(rays).maps[0].flags.writeable)
        plain = single()
        self.assertTrue(Address(plain).maps[0].flags.writeable)
        self.assertTrue(Coverage(plain).mask[0].flags.writeable)
        self.assertTrue(plain.index.flags.writeable)

    def test_packed_motion_path(self):
        if not grid_cache.attach():
            self.skipTest("verified Q4 plan library unavailable")
        kernel = cold_extra.connect()
        if kernel is None:
            self.skipTest("optional packed motion library unavailable")
        rays = Rays(grid())
        hot = np.zeros((2, *cold_extra.SMALL), "u1")
        hot[:, 82, 171] = 1
        before = kernel.project(hot, rays)
        self.assertTrue(cache.prepare(rays))
        probe = cold_extra.Motion.__new__(cold_extra.Motion)
        probe._kernel, probe._hits = kernel, hot
        probe._retained, probe.score = .25, 2.
        with patch.object(Rays, "project", side_effect=AssertionError("unexpected portable mapping")):
            after = kernel.project(hot, rays)
        self.assertTrue(np.array_equal(before, after))
        with patch.object(scoped_motion, "inspect", side_effect=AssertionError("unexpected motion fallback")):
            self.assertTrue(probe.inspect(rays).excluded.any())


def bench():
    if not grid_cache.attach():
        raise RuntimeError("verified Q4 plan library required for benchmark")
    plain, updated = Rays(grid()), Rays(grid())
    start = perf_counter_ns()
    if not cache.prepare(updated):
        raise RuntimeError("did not install calibration")
    print("Synthetic VGA CPU", cpu, "preparation ms", (perf_counter_ns() - start) * 1.e-6)
    times = [[], []]
    for i in range(11):
        for j in (i % 2, 1-i % 2):
            instance = (plain, updated)[j]
            t0 = perf_counter_ns()
            a = Address(instance)
            t1 = perf_counter_ns()
            c = Coverage(instance)
            t2 = perf_counter_ns()
            if i:
                times[j].append([t1 - t0, t2 - t1, t2 - t0])
            del a, c
    for name, samples in zip(("original", "prepared"), times):
        print(name, "Address, TapCoverage, total p50/p95 ms",
              np.round(np.percentile(samples, [50, 95], axis=0) * 1.e-6, 5).tolist())


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    else:
        unittest.main()
