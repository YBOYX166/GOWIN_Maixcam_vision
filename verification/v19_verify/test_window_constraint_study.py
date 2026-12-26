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
import json
from types import SimpleNamespace
from unittest.mock import patch

from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.v19 import acquire
import window_constraint_study as study
import zncc_window_model as z
from test_zncc_window_model import _pair, _independent_code, _burst, DTYPE


CAM = dict(fx=600., fy=610., cx=315., cy=240., baseline_mm=30., d_cx=.125)


def _fixture(*, slope=1., no_offset=False, bad_word=False, swap=False, bias=.04,
             periodic=False):
    """Analytic oblique wall and independently formed three-candidate Q6.

    The front-facing wall has a horizontal disparity ramp of one pixel per
    21 columns. Inject an optical-depth bias into a parallel seed plane.
    There is no shape oracle in the estimator. The seed is supplied by a
    fixture as already reviewed. No claim of cold optical admission.
    """
    d, du = 42., 1./21.
    cam = dict(CAM)
    def endpoint(u):
        depth = 18000./(d+du*(u-cam["cx"])-cam["d_cx"])
        scale = (d-cam["d_cx"])/(d+bias-cam["d_cx"])
        return np.array([(u-cam["cx"])*depth*scale/cam["fx"], 60., depth*scale])
    corner = endpoint(195.)
    wide = endpoint(438.)-corner
    recess = np.array([-wide[2], 0., wide[0]])*65./np.linalg.norm(wide)
    points = corner+lines.COEFFICIENTS @ np.stack(([0., -120., 0.], wide, recess))
    region = z._regions(cam, None, points)["axis2"]
    x, y = z._lattice(region)
    frame = np.zeros(z.SIZE, DTYPE)
    target = d+du*(x-cam["cx"])
    k = np.floor(target+.5).astype(int)
    keep = np.ones(len(x), bool)
    for a in (-2, 2):
        for b in (-2, 2):
            keep &= region.safe(x+a, y+b, 0) & region.safe(x-k+a, y+b, 1)
    for i, j, value in zip(x[keep], y[keep], target[keep], strict=True):
        # Smooth spatially varied positions sample the whole signed response.
        # Keep the original two-position sequence as an explicit ambiguous case.
        u = 1.+2.*np.cos(2.*np.pi*(3*(i//21)+5*(j//11))/13.)
        if periodic:
            u = 2.3 if j//22 % 2 else -.8
        if no_offset:
            u = 0.
        left, right, seed = _pair(value, slope*du, 0., u, .3)
        code = _independent_code(left[:, 5:16], right, seed)
        if code is None:
            raise AssertionError("malformed synthetic exposure")
        frame["left"][j-5:j+6, i-10:i+11] = left
        frame["right"][j-5:j+6, i-seed-6:i-seed+7] = right
        frame["disp_q"][j, i] = code
        frame["conf"][j, i] = 0xc2
    if bad_word:
        frame["disp_q"][y[keep][0], x[keep][0]] += 1
    if swap:
        # Same geometry, different span order and opposite endpoint of
        # the visible face. No solver policy may change with either.
        i = np.arange(8)
        points = points[((i & 1) | ((i & 2) << 1) | ((i & 4) >> 1)) ^ 4]
    frames = _burst(frame)
    stable = frame["conf"] == 0xc2
    med = np.where(stable, frame["disp_q"], 65535).astype("u2")
    ev = SimpleNamespace(eyes=(frame["left"], frame["right"]), observed=(med, stable),
                         items=(frames[-1], frames[3], frames[7]))
    chart = SimpleNamespace(n=np.array([0., -1., 0.]), h=60., cam=cam)
    dims = lines.basis(points)[1][[1, 2, 0]]
    box = dict(measure.geometry(dims, points, cam), method="walls",
               review=dict(applied=True, path="upright"))
    engine = SimpleNamespace(start=points, family="walls", cam=dict(cam))
    state = acquire.Initial(chart, ev, box, engine, dict(
        floor_observed=True, review="upright", refinement="refine"))
    return frames, state


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_normal_shift_sign_and_principal_point(self):
        center = np.array([42., 1./21., 0.])
        n = np.array([-CAM["fx"]*center[1], 0., -(42.-CAM["d_cx"])])
        n /= np.linalg.norm(n)
        point = np.array([14., -8.])
        for shift in (-.125, .125):
            s, past, revised = study._difference((center, center+[shift, 0., 0.]), point, CAM, n)
            self.assertAlmostEqual(past, 42.+14./21.-CAM["d_cx"])
            self.assertAlmostEqual(revised, past+shift)
            self.assertGreater(shift*s, 0.)
            r = np.r_[point[0]/600., point[1]/610., 1.]
            self.assertAlmostEqual(s, (n@r)*(18000./revised-18000./past))

    def test_degenerate_across_grazing_and_overlarge(self):
        p = np.array([42., 1./21., 0.])
        for n, change, reason in [([-1., 0., 0.], .1, "grazing"),
                                  ([0., 0., -1.], .51, "nonlocal_peak"),
                                  ([0., 0., 1.], .1, "grazing")]:
            with self.assertRaisesRegex(study._Conflict, reason):
                study._difference((p, p+[change, 0., 0.]), np.zeros(2), CAM, np.asarray(n))
        with self.assertRaisesRegex(study._Conflict, "flipped_normal"):
            study._difference((p, -p), np.zeros(2), CAM, np.array([0., 0., -1.]))
        with self.assertRaisesRegex(study._Conflict, "grazing_right"):
            n = np.array([-1., 0., -.07])
            study._difference((p, p), np.zeros(2), CAM, n/np.linalg.norm(n))
        self.assertFalse(study._inside(np.array([[2, 3], [0, 3], [0, 4], [2, 4]]), [1, 2]))

    def test_analytic_positive_and_reverse_preserve_opposite_and_floor(self):
        frames, state = _fixture()
        seed = state.engine.start.copy()
        before = json.dumps(state.proposal)
        for mode in ("window", "gradient"):
            with self.subTest(mode=mode):
                candidate, log = study.propose(frames, state, mode=mode)
                control, negative = study.propose(frames, state, mode="reverse_"+mode)
                self.assertTrue(log["applied"], log)
                self.assertTrue(negative["applied"], negative)
                self.assertEqual(log["faces"], negative["faces"])
                self.assertEqual(log["faces"]["axis2"]["supported_folds"], 4)
                self.assertEqual(log["moved"], 1)
                self.assertLess(log["faces"]["axis2"]["normal_delta_mm"], 0.)
                p, q = (np.asarray(box["corners"]) for box in (candidate, control))
                np.testing.assert_allclose((p+q)/2., seed, atol=1.e-10)
                np.testing.assert_allclose(p[4:], seed[4:], atol=1.e-10)
                np.testing.assert_allclose(p[::2]@state.chart.n+state.chart.h, 0., atol=1.e-10)
                np.testing.assert_allclose(lines.basis(p)[0], lines.basis(seed)[0], atol=1.e-10)
                # Independent analytic plane in millimetres. The estimator
                # never sees its generating equation or the injected bias.
                normal = -lines.basis(seed)[0][2]
                target = normal[2]*18000./(42.-CAM["d_cx"])
                errors = [abs(c[0]@normal-target) for c in (seed, p, q)]
                self.assertLess(errors[1], errors[0])
                self.assertGreater(errors[2], errors[0])
                self.assertLess(candidate["volume_cm3"], state.proposal["volume_cm3"])
                self.assertNotIn("review", candidate)
                self.assertGreater(log["forward"]["max_shift_px"], 0.)
                self.assertLessEqual(log["forward"]["max_shift_px"], 1.)
                self.assertEqual(json.dumps(state.proposal), before)
                self.assertTrue(all(not f.flags.writeable for f in frames))
                json.dumps(log, allow_nan=False)

    def test_measured_two_wall_solid_is_not_a_preview(self):
        frames, state = _fixture()
        state.engine.family = state.proposal["method"] = "facets"
        self.held(frames, state, "unconfirmed_facets")
        state.trace.update(source="measured_floor", half_check={})
        candidate, log = study.propose(frames, state)
        self.assertTrue(log["applied"], log)
        self.assertEqual(candidate["method"], "facets")
        state.proposal["corners"] = state.proposal["corners"][:6]
        self.held(frames, state, "unconfirmed_facets")

    def test_same_support_rule_after_reordered_or_reversed_axis(self):
        frames, state = _fixture()
        before, log = study.propose(frames, state)
        self.assertTrue(log["applied"], log)
        del frames, state
        frames, state = _fixture(swap=True)
        alternate, log = study.propose(frames, state)
        self.assertTrue(log["applied"], log)
        self.assertEqual(log["faces"]["axis1"]["status"], "supported")
        np.testing.assert_allclose(before["dims"], alternate["dims"])
        np.testing.assert_allclose(before["xyz"], alternate["xyz"])
        self.assertAlmostEqual(before["volume_cm3"], alternate["volume_cm3"])

    def held(self, frames, state, reason=None, mode="window"):
        proposal, summary = study.propose(frames, state, mode=mode)
        self.assertFalse(summary["applied"], summary)
        self.assertIs(proposal, state.proposal)
        if reason:
            self.assertEqual(reason, summary["reason"], summary)

    def test_no_double_count_bad_word_and_negative_local_slope(self):
        for settings, why in ((dict(bad_word=True), "sensor_mismatch"),
                              (dict(slope=-1.), "no_supported_change"),
                              (dict(no_offset=True), "no_supported_change"),
                              (dict(bias=-.05), "already_corrected")):
            for mode in ("window", "gradient"):
                with self.subTest(mode=mode, reason=why):
                    frames, state = _fixture(**settings)
                    self.held(frames, state, why, mode)
                    del frames, state

    def test_two_position_texture_can_improve_error_without_stable_metric_change(self):
        frames, state = _fixture(periodic=True)
        for mode in ("window", "gradient"):
            same, log = study.propose(frames, state, mode=mode)
            self.assertIs(same, state.proposal)
            face = log["faces"]["axis2"]
            self.assertEqual(face["supported_folds"], 4)
            self.assertLess(face["min_fold_mm"], 0.)
            self.assertGreater(face["max_fold_mm"], 0.)
            self.assertLessEqual(abs(face["center_delta_px"]), study.HALF_CODE)
            self.assertFalse(log["applied"])

    def test_disagreement_among_folds_is_not_voted_away(self):
        frames, state = _fixture()
        real = study._fold
        def inverted(cells, cam, model, t, parity):
            pair = real(cells, cam, model, t, parity)
            return pair[::-1] if (t, parity) == (0, 1) else pair
        with patch.object(study, "_fold", inverted):
            self.held(frames, state, "fold_conflict")

    def test_bad_motion_mask_or_projection_aborts_entire_correction(self):
        frames, state = _fixture()
        def veto(p):
            if p is not state.proposal:
                raise ValueError("zone refuses proposed hull")
        state.zones = SimpleNamespace(excluded=np.zeros(z.SIZE, bool), disjoint=veto)
        self.held(frames, state, "geometry_veto")
        state.zones = None
        with patch.object(study, "_same_support", return_value=False):
            self.held(frames, state, "crossed_aperture")
        with patch.object(study, "_inside", return_value=False):
            self.held(frames, state, "no_supported_change")

    def test_unbound_refit_and_refused_inputs_never_produce_a_box(self):
        q, log = study.propose([], None)
        self.assertIsNone(q)
        self.assertFalse(log["applied"])
        with self.assertRaisesRegex(ValueError, "unknown_window_constraint_mode"):
            study.propose([], None, mode="auto")
        frames, state = _fixture()
        self.held(frames[:-1], state, "burst_layout")
        state.trace["floor_observed"] = False
        self.held(frames, state, "unobserved_floor")
        state.trace["floor_observed"] = True
        state.trace["refinement"] = "seed"
        self.held(frames, state, "not_reviewed")
        state.trace["refinement"] = "refine"
        state.engine.start += [1., 0., 0.]
        self.held(frames, state, "unrelated_refit")
        state.engine.start -= [1., 0., 0.]
        state.engine.start = np.array(state.proposal["corners"])
        state.evidence.observed[1][:] = False
        self.held(frames, state, "unrelated_votes")
        state.evidence.eyes[0][:] = 0
        self.held(frames, state, "burst_luma")


if __name__ == "__main__":
    unittest.main(verbosity=2)
