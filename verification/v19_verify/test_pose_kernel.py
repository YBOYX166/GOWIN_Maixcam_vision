"""Fast step integration. Synthetic data only. Pass --build to prepare a DLL."""
from collections import Counter
from contextlib import ExitStack
from copy import copy
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import np
from fast_pose_trial import synthetic
from geometry_v11.v19 import pose_kernel as pk
from geometry_v11.v19.tracked_fit import Differential, POSE


def owner(differential):
    return SimpleNamespace(engine=differential.engine, calibration=differential)


class Portable(unittest.TestCase):
    def test_two_planes_do_not_require_an_invisible_third_span(self):
        from test_flank import make_controller, offer, keep
        with patch.object(pk, "install", side_effect=AssertionError("metric solve on an open face")):
            driver, ctrl, pixels, scene = make_controller()
            try:
                # This is the actual controller path with the metric kernel
                # available. Never pass a preview to its nine-parameter check.
                ctrl.pose_kernel = object()
                offer(driver, ctrl, pixels, scene)
                result = ctrl.update(*driver.emit(pixels[8], 8))
                self.assertEqual(result["state"], "checking")
                keep(ctrl.update(*driver.emit(pixels[9], 9)), driver.ring[-1])
                self.assertEqual(ctrl.stats["published"], 0)
                self.assertEqual(ctrl.stats["rejected_pose_steps"], 0)
            finally:
                ctrl.close()

    def test_unsupported_never_loads_or_builds(self):
        with patch.object(pk, "supported", return_value=False), \
                patch.object(pk.ct, "CDLL", side_effect=AssertionError), \
                patch.object(pk.subprocess, "run", side_effect=AssertionError):
            self.assertIsNone(pk.connect.__wrapped__())
            with self.assertRaises(RuntimeError):
                pk.build()

    def test_missing_pair_keeps_reference(self):
        with patch.object(pk, "supported", return_value=True), \
                patch.object(pk, "MODULE", pk.OUTPUT/"deliberately_missing_pose.dll"), \
                patch.object(pk, "STAMP", pk.OUTPUT/"deliberately_missing_pose.sha256"), \
                patch.object(pk.ct, "CDLL", side_effect=AssertionError), \
                patch.object(pk.subprocess, "run", side_effect=AssertionError):
            self.assertIsNone(pk.connect.__wrapped__())
        d, args = synthetic(31, 5)
        lock = owner(d)
        self.assertFalse(pk.install(lock, None))
        self.assertIs(lock.calibration, d)
        np.testing.assert_array_equal(lock.calibration.step(*args), d.step(*args))

    def test_incomplete_or_changed_artifact_never_loads(self):
        with patch.object(pk, "supported", return_value=True), \
                patch.object(pk.ct, "CDLL", side_effect=AssertionError):
            with patch.object(pk, "MODULE", pk.SOURCE), \
                    patch.object(pk, "STAMP", pk.OUTPUT/"deliberately_missing_pose.sha256"):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    pk.connect.__wrapped__()
            with patch.object(pk, "SOURCE_SHA", "0"*64):
                with self.assertRaisesRegex(ValueError, "source_changed"):
                    pk.connect.__wrapped__()


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = pk.connect()
        if cls.kernel is None:
            raise unittest.SkipTest("requires an explicitly built local AVX2 DLL")

    def setUp(self):
        self.ref, self.args = synthetic(93, 1431)
        self.lock, self.counts = owner(self.ref), Counter()
        self.assertTrue(pk.install(self.lock, self.kernel, self.counts))
        self.d = self.lock.calibration

    def test_version_and_no_replace(self):
        target = sha256((pk.SOURCE_SHA+" "+" ".join(pk.FLAGS)).encode("ascii")).hexdigest()[:20]
        self.assertEqual(pk.MODULE.name, "pose_kernel_"+target+".dll")
        self.assertIn("-mavx2", pk.FLAGS)
        self.assertEqual(pk.STAMP.read_text("ascii").strip(), self.kernel.digest)
        self.assertIs(pk.connect(), self.kernel)
        with self.assertRaises(ValueError):
            pk.Kernel(pk.MODULE, "0"*64)
        with self.assertRaises(ValueError):
            pk.Kernel(pk.SOURCE, self.kernel.digest)
        before = pk.MODULE.stat().st_mtime_ns
        with patch.object(pk.subprocess, "run", side_effect=AssertionError):
            self.assertEqual(pk.build().digest, self.kernel.digest)
        self.assertEqual(pk.MODULE.stat().st_mtime_ns, before)

    def test_per_lock_scope(self):
        self.assertIs(type(self.ref), Differential)
        self.assertIsNot(self.ref, self.d)
        self.assertIs(type(self.d).update, Differential.update)
        self.assertIs(self.d.engine, self.ref.engine)
        self.assertFalse(pk.install(self.lock, self.kernel))
        self.assertIs(self.lock.calibration, self.d)
        self.assertFalse(pk.install(SimpleNamespace(calibration=None), self.kernel))
        self.assertIs(type(owner(self.ref).calibration), Differential)

    def test_fresh_and_dynamic_columns(self):
        j, e, w = self.args
        first = self.d.step(j, e, w)
        np.testing.assert_allclose(first, self.ref.step(j, e, w), rtol=1.e-9, atol=1.e-10)
        for matrix in (j.copy(), j):
            matrix[:, 3] *= .75
            e[5:16] += .2
            current = self.d.step(matrix, e, w)
            self.assertGreater(np.max(abs(first-current)), 1.e-4)
            np.testing.assert_allclose(current, self.ref.step(matrix, e, w), rtol=1.e-9, atol=1.e-10)
        self.assertEqual(self.counts, Counter(fast_pose_steps=3))

    def test_rejection_never_retried_on_numpy(self):
        j, e, w = self.args
        invalid = j.copy()
        invalid[0, 4] = np.nan
        with patch.object(Differential, "step", side_effect=AssertionError):
            for bad in ((j, e, 0.*w), (j, e, -w), (j, e, w[:-1]), (j, e, w.astype("f")),
                        (j*0., e, w), (invalid, e, w), (j, np.full_like(e, np.inf), w)):
                with self.assertRaises(ValueError):
                    self.d.step(*bad)
            self.ref.engine.soft[0] += .25
            with self.assertRaisesRegex(ValueError, "anchor_changed"):
                self.d.step(j, e, w)
        self.assertEqual(self.counts, Counter(rejected_pose_steps=8))

    def test_cutoff_delegates_decision_to_reference(self):
        ref, (j, e, w) = synthetic(9, 2026)
        j[:] = np.eye(9)
        w[:] = 1.
        ref.calibration[:] = 0.
        ref.engine.reg = 1.e-11*np.eye(9)
        ref.orientation = ref.engine.reg[np.ix_(POSE, POSE)]
        lock = owner(ref)
        self.assertTrue(pk.install(lock, self.kernel, self.counts))
        for index, value in ((2, .31), (6, -3.), (8, 3.)):
            e[:] = 0.
            e[index] = value
            np.testing.assert_array_equal(lock.calibration.step(j, e, w), ref.step(j, e, w))
        self.assertEqual(self.counts, Counter(portable_pose_steps=3))

    def test_missing_extent_cannot_pass_metric_entry(self):
        j, e, w = self.args
        narrow = j.copy()
        narrow[:, 8] = 0.
        preview = pk._OpenCalibration(self.ref, self.kernel, self.counts)
        self.assertFalse(pk.install_open(self.lock, self.kernel))
        with self.assertRaisesRegex(ValueError, "rejected_5"):
            self.d.step(narrow, e, w)
        np.testing.assert_allclose(preview.step(narrow,e,w), self.ref.step(narrow,e,w),
                                   rtol=1.e-9, atol=1.e-10)
        with patch.object(Differential, "step", side_effect=AssertionError):
            for bad in (narrow*0., np.full_like(narrow, np.nan)):
                with self.assertRaises(ValueError):
                    preview.step(bad, e, w)
            with self.assertRaisesRegex(ValueError, "rejected_4"):
                preview.step(narrow, e, np.zeros_like(w))
            # No orientation evidence is a hard stop even for an open fold.
            narrow[:, 1] = narrow[:, 0]
            with self.assertRaisesRegex(ValueError, "rejected_6"):
                preview.step(narrow, e, w)
        self.assertEqual(self.counts, Counter(rejected_pose_steps=1,
                                              fast_open_steps=1, rejected_open_steps=4))

    def test_controller_uses_only_open_entry_for_a_probe(self):
        from test_flank import make_controller, offer, keep
        driver, ctrl, pixels, scene = make_controller()
        try:
            ctrl.pose_kernel = self.kernel
            with patch.object(pk, "install", side_effect=AssertionError("metric init")):
                offer(driver, ctrl, pixels, scene)
                self.assertEqual(ctrl.update(*driver.emit(pixels[8], 8))["state"], "checking")
                keep(ctrl.update(*driver.emit(pixels[9], 9)), driver.ring[-1])
                self.assertIs(type(ctrl.preview.lock.calibration), pk._OpenCalibration)
                self.assertEqual(ctrl.stats["published"], 0)
                self.assertEqual(ctrl.stats["fast_pose_steps"], 0)
                self.assertEqual(ctrl.stats["fast_open_steps"], 2)
        finally:
            ctrl.close()

    def test_two_faces_stay_nonmetric(self):
        from test_flank import LowView, generate, native, flank, Receiver, sample, PUBLIC, measure
        scene = LowView(yaw=30., roll=4.)
        frames = generate(scene)
        ev = native.Evidence(frames)
        _, _, engine = flank.solve(ev, scene.cam, frames)
        reference = flank.Probe(engine, flank.lightcurve(ev.eyes), ev.observed[1], None, scene.cam)
        probe = copy(reference)
        probe.lock = copy(reference.lock)
        self.assertTrue(pk.install_open(probe, self.kernel, self.counts))
        self.assertFalse(pk.install_open(probe, self.kernel))
        self.assertFalse(pk.install(probe.lock, self.kernel))
        driver = Receiver(scene.cam, 42)
        render = scene.render()
        for number in (8, 9):
            ring, _, data = driver.emit(sample(render, number), number)
            current = ring[-1]
            original, result = (p.challenge(data, current) for p in (reference, probe))
            self.assertEqual(set(result), PUBLIC)
            self.assertEqual(result["method"], "observed_facets")
            self.assertFalse(result["accuracy_verified"])
            self.assertEqual(result["frame"], measure.identity(current))
            self.assertEqual(result["measured"], original["measured"])
            self.assertEqual(len(result["corners"]), 6)
            for key in ("corners", "left", "right", "uncertainty_mm"):
                np.testing.assert_allclose(result[key], original[key], rtol=1.e-9, atol=1.e-7)
        self.assertEqual(self.counts, Counter(fast_open_steps=2))

    def test_legacy_sessions_do_not_load_kernel(self):
        from test_auto_v19 import Scene, Receiver, grid
        from geometry_v11.v19.track_session import Automatic
        scene = Scene()
        with patch.object(pk, "connect", side_effect=AssertionError):
            for rate in (30, 42):
                ctrl = Automatic(Receiver(scene.cam, rate).geom, grid(), refinement="refine",
                                 temporal_guard=True)
                try:
                    self.assertIsNone(ctrl.pose_kernel)
                    self.assertNotIn("pose_kernel_sha256", ctrl.report())
                finally:
                    ctrl.close()

    def test_follow_uses_same_lock_for_motion_and_withdrawal(self):
        from test_track_motion import Inputs, arm, check_pose, read
        src = Inputs(42)
        original = src.key[0].lock
        clone = copy(original)
        src.key[0].lock = clone
        prepared = src.prepared
        def opt_in(cls, stack):
            return prepared(lambda *a, **kw: cls(*a, **kw, open_faces=True), stack)
        with ExitStack() as stack, patch.object(src, "prepared", side_effect=opt_in):
            driver, (ctrl,) = arm(src, stack, False)
            self.assertEqual(ctrl.report()["pose_kernel_sha256"], self.kernel.digest)
            self.assertIs(ctrl.live.fixed.lock, clone)
            self.assertIs(ctrl.live.measure.lock, clone)
            self.assertIsNot(clone.calibration, original.calibration)
            before = ctrl.stats["fast_pose_steps"]
            self.assertGreaterEqual(before, 3)
            # Cross the integer motion search radius so the actual reprojected
            # Measure path must run, not only the local translated lock.
            shifts = (5, 10, 15, 20, 25)
            for number, shift in enumerate(shifts, 11):
                args = driver.emit(src.emit(src.scene.render(shift)), number)
                result = ctrl.update(*args)
                self.assertTrue(check_pose(result, args))
                self.assertNotIn("box", result)
            self.assertGreaterEqual(ctrl.stats["fast_pose_steps"]-before, len(shifts))
            self.assertGreater(ctrl.stats["reproject_measured"], 0)
            result = ctrl.update(*driver.emit(src.emit(src.scene.empty), 11+len(shifts)))
            self.assertNotIn("pose", result)
            self.assertNotIn("box", result)

        for fault in ("right", "occlusion", "no_confidence", "no_depth", "nearer",
                      "local", "close_patch", "flat"):
            raw = read(src.emit(src.fixed, fault))
            eyes = tuple(np.ascontiguousarray(raw[k]) for k in ("left", "right"))
            reasons = []
            for lock in (original, clone):
                with self.assertRaises(ValueError) as failure:
                    lock.update(eyes, raw["disp_q"], raw["conf"])
                reasons.append(str(failure.exception))
            self.assertEqual(*reasons, msg=fault)


if __name__ == "__main__":
    if "--build" in sys.argv:
        sys.argv.remove("--build")
        loaded = pk.build()
        print(json.dumps(dict(cpu=cpu, module=pk.MODULE.name, flags=pk.FLAGS,
                              source_sha=pk.SOURCE_SHA, lib_sha=loaded.digest)), flush=True)
    unittest.main()
