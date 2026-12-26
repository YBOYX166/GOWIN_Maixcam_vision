"""Small deterministic synthetic checks only. No replay or I/O."""
import os
from pathlib import Path
import site
import sys
import unittest


def _budget():
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    if os.name == "nt":
        import ctypes as ct

        class Memory(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("load", ct.c_uint32), ("memory", ct.c_uint64*7)]
        mem = Memory()
        mem.size = ct.sizeof(mem)
        api = ct.windll.kernel32
        if (not api.GlobalMemoryStatusEx(ct.byref(mem)) or mem.memory[1] <= 1.25*2**30
                or mem.memory[3] <= 3*2**30):
            raise SystemExit("deferred: insufficient free memory")
        api.GetCurrentProcess.restype = ct.c_void_p
        api.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        api.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
        p = api.GetCurrentProcess()
        if not api.SetProcessAffinityMask(p, 1 << 4) or not api.SetPriorityClass(p, 0x4000):
            raise SystemExit("deferred: could not select CPU4 at low priority")


if __name__ == "__main__":
    _budget()

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"software/host_pc"))
import numpy as np
sys.path.append(site.getusersitepackages())
import cv2
from types import SimpleNamespace
from geometry_v11 import measure
from geometry_v11.joint import current
from geometry_v11.quality import scoped_motion as reference
from geometry_v11.v19 import flank, probe_backend, tracked_motion as motion
from udp_contest_v9 import DTYPE
from test_solid_ray_study import cuboid, fixture
from probe_failure_study import diagnostics


def _frame(image, number=42):
    raw = image.tobytes()
    a = np.frombuffer(raw, DTYPE).reshape(480, 640)
    return dict(raw=raw, frame_id=number, crc32=1234, certificate=dict(tick=56),
                cfg_epoch=3, calib_id=4, generation=5, **{k: a[k] for k in DTYPE.names})


def _identity():
    rays = reference.Rays.__new__(reference.Rays)
    indices = np.arange(480*640, dtype="i").reshape(480, 640)
    rays.index = np.stack((indices, indices), axis=2)
    rays.usable = np.ones_like(rays.index, bool)
    rays.usable[-1] = False
    rays.usable[:, -1] = False
    rays.index[~rays.usable] = 0
    return rays


def _change(a, rect, delta, eye="left"):
    for name in (eye, "raw_"+eye):
        a[name][rect] = np.clip(a[name][rect].astype("i")+delta, 0, 255)


class SyntheticProbe(unittest.TestCase):
    """The real challenge, refit, radiometric gates and visible() on a renderer.

    A nominal fixture supplies a synthetic seed, not evidence that a cold
    detector, the board or a native DLL has been tested.
    """
    @classmethod
    def setUpClass(cls):
        pose = cuboid(pitch=.05, yaw=.55, roll=.02, z=740., lengths=(138., 260., 158.))
        state, frames, cls.cam = fixture(pose, nomination=pose, family="facets", texture=False)
        cls.state, cls.anchor = state, frames[-1]
        cls.eyes = flank.lightcurve(state.evidence.eyes)
        rays = _identity()
        # Remote activity in an earlier exposure enables a production-style
        # guard. Cold constructor and native DLL dispatch deliberately omitted.
        previous = cls.anchor.copy()
        _change(previous, np.s_[20:32, 20:32], 22)
        zones = reference.exclusions([previous, cls.anchor], rays)
        zones.disjoint(state.proposal)
        cls.guard = flank.PreviewGuard.__new__(flank.PreviewGuard)
        motion.Guard.__init__(cls.guard, cls.anchor, rays, state.proposal, zones, packed=False)
        cls.guard.coverage = None
        cls.guard.outside_changes = 0

    def make(self, guarded=False):
        ev = self.state.evidence
        e = current.Refit(self.state.chart, self.eyes, *ev.observed, self.state.proposal)
        return flank.Probe(e, self.eyes, ev.observed[1], self.guard if guarded else None, self.cam)

    def compare(self, probe, frame):
        data, stats = measure.planes(frame), {}
        def call():
            try:
                return probe.challenge(data, frame)
            except ValueError as exc:
                return str(exc)
        before = call()
        with diagnostics(probe, stats):
            result = call()
        self.assertEqual(before, result)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(stats["challenge.attempts"], 1)
        self.assertNotIn("diagnostics.errors", stats)
        self.assertTrue(all(type(v) is int for v in stats.values()))
        self.assertFalse(any("disagreement" in k for k in stats))
        return result, stats

    def test_guard_divergence(self):
        probe, guarded = self.make(), self.make(True)
        original = _frame(self.anchor)
        expected, stats = self.compare(guarded, original)
        self.assertIsInstance(expected, dict)
        self.assertEqual(stats["motion.after_fixed.success"], 1)
        patch = probe.lock.engine.patch
        ids = patch.by_face[-1]
        x, y = (int(np.median(v[ids])) for v in (patch.x, patch.y))
        changed = self.anchor.copy()
        _change(changed, np.s_[y-5:y+5, x-5:x+5], 16)
        frame = _frame(changed, 43)
        # Identical synthetic optical perturbation and native Q6 in both
        # challenges. This isolates a policy difference, not object motion.
        plain, stats = self.compare(probe, frame)
        self.assertEqual(plain["frame"]["id"], 43)
        self.assertEqual(stats["guard.absent"], 1)
        result, stats = self.compare(guarded, frame)
        self.assertEqual(result, "motion_at_object")
        self.assertEqual(stats["motion.before_seed.reject.motion_at_object"], 1)
        self.assertGreater(stats["hot.left.samples"], 0)
        self.assertEqual(stats["hot.right.samples"], 0)
        self.assertNotIn("fit.initial.attempts", stats)
        self.assertEqual(expected, self.compare(guarded, original)[0])

    def test_remote_and_global(self):
        guarded = self.make(True)
        changed = self.anchor.copy()
        _change(changed, np.s_[405:421, 520:552], 18, "right")
        result, stats = self.compare(guarded, _frame(changed))
        self.assertIsInstance(result, dict)
        self.assertEqual(stats["motion.after_current.success"], 1)
        self.assertGreater(stats["hot.right.samples"], 0)
        _change(changed, np.s_[:, :], 12)
        result, stats = self.compare(guarded, _frame(changed))
        self.assertEqual(result, "global_lighting_change")
        self.assertEqual(stats["hot.left.reject.global_lighting_change"], 1)
        changed = self.anchor.copy()
        _change(changed, np.s_[100:300, 130:330], 20)
        result, stats = self.compare(guarded, _frame(changed))
        self.assertEqual(result, "broad_motion")
        self.assertEqual(stats["motion.broad.projected_area"], 1)

    def test_disparity_halo_is_not_a_direct_hit(self):
        # Outside both silhouettes, the same raw pixel location in the
        # right camera can affect a left Q6 candidate up to D95 away.
        # Distinguish the hot *source* eye from the protected projection.
        probe = self.make(True)
        xy = probe.lock.engine.nominal
        x = int(xy[..., 0].min())-90
        y = int(xy[..., 1].mean())
        self.assertGreater(x, 10)
        for eye in ("left", "right"):
            changed = self.anchor.copy()
            _change(changed, np.s_[y-5:y+5, x-5:x+5], 16, eye)
            outcome, stats = self.compare(probe, _frame(changed))
            self.assertGreater(stats["hot."+eye+".samples"], 0)
            if eye == "left":
                self.assertIsInstance(outcome, dict)
                self.assertEqual(stats["motion.before_seed.success"], 1)
            else:
                self.assertEqual(outcome, "motion_at_object")
                self.assertEqual(stats["motion.before_seed.reject.motion_at_object"], 1)
                self.assertEqual(stats["motion.before_seed.hot_input.right"], 1)

    def test_surface_rejection_and_retry(self):
        probe = self.make()
        # Synthetic vote only, to isolate actual translated() and its copy.
        probe.lock.warp.propose = lambda eyes: (1, 0)
        image = self.anchor.copy()
        image["conf"] = 0
        result, stats = self.compare(probe, _frame(image))
        self.assertEqual(result, "lost_second_surface")
        for branch in ("initial", "translated"):
            self.assertEqual(stats["fit."+branch+".reject.lost_second_surface"], 1)
            self.assertEqual(stats["surface."+branch+".axis1.first.minimum8"], 1)
            self.assertEqual(stats["surface."+branch+".axis2.strong"], 0)
        self.assertEqual(stats["challenge.reject.lost_second_surface"], 1)

    def test_recovered_second_attempt_is_one_success(self):
        # Directed image-space translation in both eyes and Q6 together.
        # Uncovered background is filled from the nearest background column.
        pose = cuboid(pitch=.05, yaw=.55, roll=.02, z=740., lengths=(138., 260., 158.))
        state, frames, cam = fixture(pose, nomination=pose, family="facets", texture=True)
        ev = state.evidence
        eyes = flank.lightcurve(ev.eyes)
        engine = current.Refit(state.chart, eyes, *ev.observed, state.proposal)
        probe = flank.Probe(engine, eyes, ev.observed[1], None, cam)
        translated = frames[0].copy()
        translated[:, 4:] = frames[0][:, :-4]
        translated[:, :4] = frames[0][:, :1]
        result, stats = self.compare(probe, _frame(translated, 44))
        self.assertIsInstance(result, dict)
        self.assertEqual(result["frame"]["id"], 44)
        self.assertEqual(stats["challenge.success"], 1)
        self.assertEqual(stats["warp.nonzero"], 1)
        self.assertEqual(stats["fit.translated.success"], 1)
        self.assertEqual(stats["surface.translated.success"], 1)
        self.assertTrue(any(key.startswith("fit.initial.reject.") for key in stats))
        self.assertFalse(any(key.startswith("challenge.reject.") for key in stats))

    def test_band_drift_and_fallback(self):
        probe = self.make()
        probe.lock.warp.propose = lambda eyes: (0, 0)
        counts = dict(portable_patches=0, fast_patches=0)
        probe_backend.install(probe.lock.engine, SimpleNamespace(surface=lambda *a: None), counts)
        patch = probe.lock.engine.patch
        i = patch.supported.index(1)
        for key in ("xband", "yband", "drift"):
            image = self.anchor.copy()
            ids = patch.by_face[i]
            if key == "drift":
                pos = (patch.y[ids], patch.x[ids])
                image["disp_q"][pos] = np.rint(64*patch.reference[ids]+16)
                image["conf"][pos] = 194
            else:
                group = patch.regions[i][0 if key == "xband" else 4]
                image["conf"][patch.y[group], patch.x[group]] = 0
            result, stats = self.compare(probe, _frame(image))
            self.assertEqual(result, "lost_second_surface")
            self.assertEqual(stats["surface.initial.axis1.fail."+key], 1)
            self.assertEqual(stats["surface.accelerator_fallback"], 1)
        self.assertEqual(counts, dict(portable_patches=6, fast_patches=0))

    def test_scope_and_redaction(self):
        probe, other = self.make(), self.make()
        f = _frame(self.anchor)
        stats = {}
        with diagnostics(probe, stats):
            other.challenge(measure.planes(f), f)
            for _ in range(2):
                probe.challenge(measure.planes(f), f)
        self.assertEqual(stats["challenge.success"], 2)
        class Private(Exception):
            pass
        error = Private("confidential details")
        def faulty(*a):
            raise error
        probe.lock.update = faulty
        with self.assertRaises(Private) as caught:
            with diagnostics(probe, stats):
                probe.challenge(measure.planes(f), f)
        self.assertIs(caught.exception, error)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(stats["challenge.reject.other"], 1)
        self.assertNotIn("confidential", str(stats))

    def test_preserve_existing_trace(self):
        def external(frame, event, arg):
            return None
        stats = {}
        start = sys.gettrace()
        try:
            sys.settrace(external)
            with diagnostics(object(), stats):
                self.assertIs(sys.gettrace(), external)
            self.assertIs(sys.gettrace(), external)
        finally:
            sys.settrace(start)
        self.assertEqual(stats, {"diagnostics.skipped_trace": 1})

    def test_post_fit_intersections(self):
        # Directed boundary case; only proposed and fitted geometry are
        # synthetic stubs. before(), after() and disjoint() are unchanged.
        hot = np.zeros((480, 640), "u1")
        hot[240, 200] = 1
        def views(start):
            hull = np.array([[start, 220], [start+30, 220], [start, 260], [start+30, 260]]*2)
            return dict(left=hull, right=hull+np.array([16, 0]))
        for fixed in (True, False):
            guard = motion.Guard.__new__(motion.Guard)
            guard.fixed = motion.expanded(hot) if fixed else np.zeros_like(hot)
            guard.changes = lambda raw: None if fixed else hot
            guard.outline = motion.regions(views(229))
            probe = flank.Probe.__new__(flank.Probe)
            probe.guard = guard
            probe.lock = SimpleNamespace(update=lambda *a: views(228))
            result, stats = self.compare(probe, _frame(self.anchor))
            self.assertEqual(result, "motion_at_object")
            key = "motion.after_fixed" if fixed else "motion.after_current"
            self.assertEqual(stats[key+".left_only"], 1)
            self.assertEqual(stats[key+".reject.motion_at_object"], 1)
            self.assertNotIn("motion.before_seed.reject.motion_at_object", stats)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main(verbosity=2)
