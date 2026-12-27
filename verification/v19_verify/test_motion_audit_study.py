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
import json
import zlib

from geometry_v11 import measure
from geometry_v11.v19 import flank, tracked_motion as tm
from udp_contest_v9 import DTYPE
import motion_audit_study as audit


def _frame(a, number):
    b = a.copy()
    # Each new exposure has a subthreshold, independent raw sensor change.
    for name in ("left", "right", "raw_left", "raw_right"):
        b[name][19, 11] = 80+(number % 7)
    raw = b.tobytes()
    view = np.frombuffer(raw, DTYPE).reshape(a.shape)
    return dict(raw=raw, crc32=zlib.crc32(raw), frame_id=number, generation=2,
                calib_id=4, rx_epoch=12, cfg_epoch=99, certificate={"tick": 42},
                **{name: view[name] for name in DTYPE.names})


def _keys(f):
    return tuple(zlib.crc32(f["raw"][i::7]) for i in range(2))


def _solid():
    a = np.zeros(audit.SHAPE, DTYPE)
    for name in ("raw_left", "raw_right", "left", "right"):
        a[name] = 80
    a["disp_q"] = 25*64
    a["conf"] = 0xc2
    return a


def _illuminate(a, eye, rect, step):
    for key in (eye, "raw_"+eye):
        a[key][rect] = np.clip(a[key][rect].astype(int)+step, 0, 255)


def _rays():
    rays = tm.reference.Rays.__new__(tm.reference.Rays)
    i = np.arange(480*640, dtype="i").reshape(audit.SHAPE)
    rays.index = np.stack((i, i), axis=2)
    rays.usable = np.ones_like(rays.index, bool)
    rays.usable[-1] = rays.usable[:, -1] = False
    rays.index[~rays.usable] = 0
    rays.words = rays.index.astype("u4") << 8
    rays.words[~rays.usable] = 0xffffffff
    return rays


def _patch():
    x = np.r_[np.arange(310, 326), np.arange(346, 362)]
    y = np.full(len(x), 240)
    face = np.split(np.arange(len(x)), 2)
    regions = [np.array_split(i, 4)*2 for i in face]
    return SimpleNamespace(x=x, y=y, by_face=face, regions=regions, supported=[1, 2],
                           seed=np.full(len(x), 25.), reference=np.full(len(x), 25.))


def _model(end=399):
    # Rectangular gate outlines isolate the dilation radii. A synthetic open
    # fold is used only to exercise the normal success and frame-binding path.
    xy = np.array([[300, 200], [end, 200], [end, 279], [300, 279]]*2)
    c = np.array([[0., 0., 0.], [0., -130., 0.], [140., 0., 90.], [-60., 0., 100.]])
    xyz = np.array([0., 65., 740.])+((np.arange(8)[:, None] & [1, 2, 4]) > 0) @ c[1:]
    return dict(left=xy, right=xy-[25, 0], corners=xyz, method="facets", fresh=True,
                evidence=dict(lines=12, measured=[16, 16]))


class Synthetic(unittest.TestCase):
    """Real Probe.challenge, Guard and projection. Only its fitted pose is a stub."""
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def setUp(self):
        self.a = _solid()
        self.anchor = _frame(self.a, 41)
        self.model = _model()
        probe = self.probe = flank.Probe.__new__(flank.Probe)
        probe.cam = dict(fx=600., fy=610., cx=320., cy=240., baseline_mm=30., d_cx=0.)
        probe.eye_keys = tuple((i, i+10) for i in range(7))+(_keys(self.anchor),)
        seed = np.frombuffer(self.anchor["raw"], DTYPE).reshape(audit.SHAPE)
        probe.guard = tm.Guard(seed, _rays(), self.model,
                               SimpleNamespace(excluded=np.zeros(audit.SHAPE, bool)), packed=False)
        # Do not retain self in a closure across test methods.
        model = self.model
        probe.lock = SimpleNamespace(engine=SimpleNamespace(patch=_patch()), update=lambda *a: model)

    def compare(self, outcome, *, previous=None, number=42):
        frame = _frame(self.a, number)
        probe, stats = self.probe, {}

        def call():
            return probe.challenge(measure.planes(frame), frame)

        def observed():
            with audit.observe(probe, self.anchor, frame, stats, previous=previous):
                return call()

        if outcome is None:
            self.assertEqual(call(), observed())
        else:
            for func in (call, observed):
                with self.assertRaises(ValueError) as err:
                    func()
                self.assertEqual(str(err.exception), outcome)
        self.assertEqual(stats.get("audit.complete"), 1, stats)
        self.assertEqual(stats["audit.calls"], 1)
        self.assertFalse(any(k.endswith("disagreement") for k in stats), stats)
        self.assertTrue(all(type(v) is int for v in stats.values()))
        self.assertEqual(json.loads(json.dumps(stats)), stats)
        return stats

    def test_both_eyes_mandatory_and_static_q6_not_a_release(self):
        for eye in audit.EYES:
            self.a = _solid()
            _illuminate(self.a, eye, np.s_[235:245, 315:325], 16)
            counts = self.compare("motion_at_object", previous=self.anchor)
            self.assertEqual(counts["motion.hot."+eye], 1)
            self.assertEqual(counts["motion.seed.first.same_eye6"], 1)
            self.assertGreater(counts["motion."+eye+".body_hot"], 0)
            self.assertEqual(counts["motion.native.shared_abs_q6_sum"], 0)
            self.assertEqual(counts["motion.patch.two_seed_supports"], 1)
            self.assertEqual(counts["motion."+eye+".body_anchor_hot_adjacent_cold"], 0)

    def test_alias_free_q6_pairs_and_different_photometric_signs(self):
        rect = np.s_[235:245, 315:325]
        _illuminate(self.a, "left", rect, 16)
        _illuminate(self.a, "right", np.s_[235:245, 290:300], -16)
        self.a["disp_q"][rect] += 128
        self.a["conf"][235:238, 315:325] = 0x42
        p = self.compare("motion_at_object")
        self.assertGreater(p["motion.native.anchor.both"], 0)
        self.assertGreater(p["motion.native.anchor.opposite_direction"], 0)
        self.assertEqual(p["motion.native.anchor.same_direction"], 0)
        self.assertEqual(p["motion.native.anchor.direct_nearer_1px"], 70)
        self.assertEqual(p["motion.native.anchor.direct_missing_pair_q"], 30)
        self.assertEqual(p["motion.patch.axis1.support"], 1)

    def test_equality_below_and_single_dn_above(self):
        for delta in (-1, 0, 1):
            self.a = _solid()
            _illuminate(self.a, "left", np.s_[236:242, 318:324], 9)
            _illuminate(self.a, "left", np.s_[239, 321], delta)
            tag = "motion" if delta > 0 else "ok"
            counts = self.compare("motion_at_object" if delta > 0 else None)
            bucket = ("near_below", "equal", "just_over")[delta+1]
            self.assertEqual(counts[tag+".left.body_"+bucket], 1)
            self.assertEqual(counts[tag+".left.hot"], int(delta > 0))

    def test_separate_source_eye_and_all_expansion_stages(self):
        for eye, center, end, stage in (
                ("left", 283, 399, "cross_eye6"), ("left", 403, 399, "zero_weight6"),
                ("left", 405, 400, "halo9"), ("right", 201, 399, "span96"),
                ("left", 415, 399, "window29"), ("left", 435, 399, "outline57"),
                ("left", 201, 399, "clear")):
            with self.subTest(stage=stage):
                self.a = _solid()
                self.probe.guard.outline = tm.regions(_model(end))
                _illuminate(self.a, eye, np.s_[236:242, center-3:center+3], 10)
                passed = stage == "clear"
                stats = self.compare(None if passed else "motion_at_object")
                pre = "ok." if passed else "motion."
                self.assertEqual(stats[pre+"seed.first."+stage], 1)
                self.assertEqual(stats[pre+eye+".hot"], 1)
                self.assertEqual(stats[pre+eye+".body_hot"], 0)

    def test_prior_not_a_new_anchor(self):
        _illuminate(self.a, "left", np.s_[235:245, 315:325], 16)
        previous = _frame(self.a, 42)
        p = self.compare("motion_at_object", previous=previous, number=43)
        hot = p["motion.left.body_hot"]
        self.assertGreater(hot, 0)
        self.assertEqual(p["motion.left.body_anchor_hot_adjacent_cold"], hot)

    def test_global_row_and_broad_changes(self):
        _illuminate(self.a, "right", np.s_[:, :], 5)
        p = self.compare("global_lighting_change")
        self.assertEqual(p["global.right.global_veto"], 1)
        self.a = _solid()
        _illuminate(self.a, "left", np.s_[232:244, :], 18)
        p = self.compare("motion_at_object")
        self.assertGreater(p["motion.left.row_tested"], 0)
        self.assertEqual(p["motion.left.row_tested"], p["motion.left.row_below"])
        self.a = _solid()
        _illuminate(self.a, "left", np.s_[80:280, 140:360], 20)
        p = self.compare("broad_motion")
        self.assertEqual(p["broad.hot.left"], 1)

    def test_seed_surface_support_lost_with_unchanged_images(self):
        error = ValueError("lost_second_surface")
        def lost(*args):
            raise error
        self.probe.lock.update = lost
        self.a["conf"] = 0
        stats = self.compare("lost_second_surface")
        self.assertEqual(stats["lost.patch.two_seed_supports"], 0)
        self.assertEqual(stats["lost.hot.none"], 1)
        self.assertEqual(stats["lost.native.lost"], stats["lost.native.anchor"])

    def test_no_hidden_anchor_zone_attribution(self):
        self.probe.guard.fixed[240, 320] = 1
        p = self.compare("motion_at_object")
        self.assertEqual(p["motion.seed.first.clear"], 1)
        self.assertEqual(p["motion.seed.possible_post_fit"], 1)

    def test_rejections_never_replace_production_exception_or_emit_metadata(self):
        good = _frame(self.a, 42)
        secret = ValueError("private-exception-details")
        for key, frame in (("crc", dict(good, crc32=1)),
                           ("epoch", dict(good, generation=12)),
                           ("planes", dict(good, left=np.zeros(audit.SHAPE, "u1"))),
                           ("order", dict(good, frame_id=41)),
                           ("repeated", dict(self.anchor, frame_id=42))):
            p = {}
            with self.assertRaises(ValueError) as err:
                with audit.observe(self.probe, self.anchor, frame, p):
                    raise secret
            self.assertIs(err.exception, secret)
            self.assertEqual(p, {"audit.calls": 1, "outcome.other": 1, "audit.invalid."+key: 1})
        p = {}
        with audit.observe(self.probe, self.anchor, good, p, previous=dict(good, frame_id=39)):
            pass
        self.assertEqual(p["audit.invalid.previous"], 1)
        self.probe.eye_keys = ()
        p = {}
        with audit.observe(self.probe, self.anchor, good, p):
            pass
        self.assertEqual(p["audit.invalid.anchor"], 1)

    def test_identity_grid_versus_nonzero_fraction(self):
        # Same hot sample. Left neighbor of raw x=400 only sees it if the
        # horizontal interpolation weight is nonzero.
        _illuminate(self.a, "left", np.s_[236:242, 400:406], 10)
        p = self.compare("motion_at_object")
        self.assertEqual(p["motion.seed.first.zero_weight6"], 1)
        self.probe.guard.address.rays.words[..., 0] |= 8
        p = self.compare("motion_at_object")
        self.assertEqual(p["motion.seed.first.same_eye6"], 1)

    def test_independent_background_checks_every_target_and_not_its_neighbours(self):
        # A known per-pixel affine illumination step. Bright areas are
        # deliberately sparse and span the bulk of the background range.
        y, x = np.indices(audit.SHAPE, dtype="i2")
        a = (65+((x//32+y//32) % 3)*8 + 80*((x%64 < 12) & (y%64 < 12))).astype("u1")
        body = np.zeros_like(a)
        body[215:296, 290:394] = 1
        b = (a.astype(int)+np.rint(.18*(a.astype(float)-73))).astype("u1")
        field = audit._field(a, b)
        touch = cv2.dilate(body, audit.K6, anchor=(3, 3))[audit.SAMPLES].astype(bool)
        stats = audit.Counter()
        audit._background(a, field, None, body, touch, stats)
        self.assertEqual(stats["tone.improved_control"], 1)
        self.assertGreater(stats["tone.tested"], 0)
        self.assertEqual(stats["tone.below_and_improved"], stats["tone.tested"])
        self.assertLess(stats["tone.control_after_milli_dn_sum"],
                        stats["tone.control_base_milli_dn_sum"])

    def test_packed_observation_independent_of_decision(self):
        # An interface double for the in-memory C++ evidence buffers. No
        # acceleration claim or external library dependency in this test.
        original = self.probe.guard.original
        packed = SimpleNamespace()
        sums = [cv2.boxFilter(a, cv2.CV_32F, (6, 6), normalize=False)[audit.SAMPLES].astype("u4")
                for a in original]
        packed.baseline = sums[0] | (sums[1] << 16)
        packed.work = np.empty((2, 238, 318), "f")
        packed.masks = np.zeros((2, *audit.SHAPE), "u1")
        def samples(frame):
            packed.masks.fill(0)
            flag = 0
            for i, name in enumerate(tm.NAMES):
                a = np.ascontiguousarray(frame[name])
                d = cv2.subtract(original[i], a, dtype=cv2.CV_16S)
                packed.work[i] = cv2.boxFilter(d, cv2.CV_32F, (6, 6))[audit.SAMPLES]
                hot = tm.hot_samples(original[i], a)
                packed.masks[i][audit.SAMPLES] = hot
                flag |= int(hot.any()) << i
            return flag, packed.masks
        packed.samples = samples
        self.probe.guard.packed = packed
        _illuminate(self.a, "right", np.s_[235:245, 315:325], 16)
        p = self.compare("motion_at_object")
        self.assertEqual(p["motion.packed"], 1)
        # Show that the audit catches a stale witness without modifying it.
        packed.masks[0, 30, 50] = 1
        frame = _frame(self.a, 42)
        stats = {}
        with self.assertRaisesRegex(ValueError, "motion_at_object"):
            with audit.observe(self.probe, self.anchor, frame, stats):
                raise ValueError("motion_at_object")
        self.assertEqual(stats["motion.left.packed_mask.disagreement"], 1)
        self.assertEqual(int(packed.masks[0, 30, 50]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
