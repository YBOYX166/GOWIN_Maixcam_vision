"""Synthetic stereo and isolated veto tests for the optional third-stop fit."""
from dataclasses import replace
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"software/host_pc"), str(ROOT/"verification/sim_python")]

import cv2
import numpy as np

from geometry_v11.v20.turn_compare import fit


CAM = dict(fx=600., fy=595., cx=320., cy=240., baseline_mm=30., d_cx=.25)
AXES = np.array([[0., -1., 0.], [.8, 0., .6], [-.6, 0., .8]])
GRAPH = {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}


def box(length, z=1200.):
    corners = [15., 100., z] + ((fit.lines.COEFFICIENTS - .5) * [120., length, 110.]) @ AXES
    return dict(fit.measure.geometry([length, 110., 120.], corners, CAM), method="facets")


class Summary(unittest.TestCase):
    def test_native_sites_only_and_no_retained_image(self):
        # Analytic rays hitting one visible wall. Replace only DLL reduction.
        base = box(220.)
        xyz = np.array(base["corners"])
        mask = np.zeros((480, 640), np.uint8)
        quad = np.array(base["left"])[[0, 1, 3, 2]]
        cv2.fillConvexPoly(mask, np.rint(quad).astype("i"), 1)
        y, x = np.nonzero(mask)
        normal = AXES[2]
        inv_z = (normal[0] * (x-CAM["cx"]) / CAM["fx"] + normal[2]) / (normal @ xyz[0])
        code = np.zeros(mask.shape, np.uint16)
        code[y, x] = np.rint(64 * (CAM["d_cx"] + CAM["fx"]*CAM["baseline_mm"]*inv_z))
        valid = mask.astype(bool)
        raw = np.zeros((8, 480, 640), fit.DTYPE)
        raw["raw_left"][:, 0, 0] = np.arange(8)
        raw["raw_right"][:, 0, 0] = np.arange(8) + 8
        raw["disp_q"] = code
        raw["conf"] = mask * 0xc3
        with self.assertRaisesRegex(ValueError, "vga_burst"):
            fit.observe(raw, base, CAM)
        raw.flags.writeable = False
        actual = fit.fi.observations(base, CAM, code, valid)["slope"].p
        with patch.object(fit.native, "Evidence", return_value=NS(observed=(code, valid))):
            info = fit.observe(raw, base, CAM)
            self.assertLessEqual(info.nbytes, 384)
            self.assertFalse(info.p.flags.writeable)
            np.testing.assert_allclose(info.p, actual)
            with self.assertRaises(TypeError):
                pickle.dumps(info)
            with self.assertRaisesRegex(ValueError, "repeated_exposure"):
                fit.observe([raw[0]] * 8, base, CAM)
            with self.assertRaisesRegex(ValueError, "unchecked_model"):
                fit.observe(raw, dict(base, accuracy_verified=True), CAM)
            valid[:] = False
            with self.assertRaisesRegex(ValueError, "unsupported_volume"):
                fit.observe(raw, base, CAM)

    def test_no_indefinite_information(self):
        for p in (np.zeros((3, 3)), np.eye(2), -np.eye(3), np.eye(3)*np.nan,
                  np.triu(np.ones((3, 3)))):
            with self.assertRaisesRegex(ValueError, "invalid_matrix"):
                fit._precision(p)


class ThirdPose(unittest.TestCase):
    """The full metric transfer runs. Pixel-dependent vetoes are isolated."""

    def stub(self, target, name, **kw):
        layer = patch.object(target, name, **kw)
        self.addCleanup(layer.stop)
        return layer.start()

    def setUp(self):
        self.models = (box(222., 980.), box(224., 1070.), box(220.))
        self.ev = NS(eyes=(object(), object()), observed=(object(), object()))
        self.stub(fit.native, "Evidence", return_value=self.ev)
        self.marks = [tuple(bytes([8*i+j])*32 for j in range(8)) for i in range(3)]
        self.stub(fit, "_exposures", side_effect=lambda raw: self.marks[raw])
        matrices = [{"slope": NS(p=np.eye(3)*scale)} for scale in (2, 2, 1)]
        self.stub(fit.fi, "observations", side_effect=matrices)
        self.infos = tuple(fit.observe(i, model, CAM) for i, model in enumerate(self.models))

        # The internal candidate need only have the fields used by the
        # workstation before it publishes measure.geometry.
        minimal = {key: self.models[2][key] for key in ("method", "dims", "corners", "xyz")}
        self.state = NS(chart=NS(n=AXES[0], cam=CAM), evidence=self.ev, proposal=minimal, zones=None)
        self.measured = True

        def search(raw, cam, trace, *, compact):
            self.assertTrue(compact)
            self.assertEqual(raw, 2)
            trace.update(floor_observed=self.measured)
            self.state.trace = trace
            return self.state

        self.search = self.stub(fit.stationary, "_search", side_effect=search)
        self.reviewed = self.stub(fit.acquire, "reviewed", return_value=self.state)
        self.before, self.after = .08, .09

        def predict(corners):
            same = np.array_equal(corners, self.models[2]["corners"])
            return np.full(5, self.before if same else self.after)

        self.engine = NS(patch=NS(predict=predict, reference=np.zeros(5)))
        self.refit = self.stub(fit.current, "Refit", return_value=self.engine)
        self.sight = self.stub(fit.visibility, "check")
        self.solid = self.stub(fit.solid_evidence, "check")
        self.halves = self.stub(fit.acquire, "half_check")

    def run_fit(self, graph=GRAPH, index=2):
        return fit.solve(index, self.models, self.infos, CAM, graph)

    def test_only_third_pose_new_direction_and_no_authorization(self):
        output, shift = self.run_fit()
        # Both neighbours have twice the information. Each contributes
        # only its excess, exactly the current precision, in log space.
        self.assertAlmostEqual(output["dims"][0], (222.*224.*220.)**(1./3.))
        self.assertEqual(self.models[2], box(220.))
        self.assertGreater(shift, 0.)
        self.assertLessEqual(shift, 4.)
        self.assertFalse(output["accuracy_verified"])
        self.assertNotIn("method", output)
        self.reviewed.assert_called_once_with(self.state, 2, "refine")
        checked = dict(output, method="facets")
        self.refit.assert_called_once_with(self.state.chart, self.ev.eyes, *self.ev.observed, checked)
        self.sight.assert_called_once_with(2, CAM, checked)
        self.solid.assert_called_once_with(checked, CAM, self.ev.eyes, self.ev.observed,
                                           refit=self.engine)
        self.halves.assert_called_once_with({}, self.ev, self.engine, review=True)

    def test_all_six_direct_edges_required(self):
        for i in GRAPH:
            for j in GRAPH[i]:
                broken = {k: set(v) for k, v in GRAPH.items()}
                broken[i].remove(j)
                with self.assertRaisesRegex(ValueError, "no_direct_cycle"):
                    self.run_fit(broken)
        for graph in (True, {**GRAPH, 3: set()}, {**GRAPH, 0: [True, 2]}):
            with self.assertRaisesRegex(ValueError, "no_direct_cycle"):
                self.run_fit(graph)
        self.search.assert_not_called()

    def test_no_spliced_or_overlapping_views(self):
        with self.assertRaisesRegex(ValueError, "current_burst_changed"):
            self.run_fit(index=1)
        first, second, last = self.infos
        self.infos = (first, first, last)
        with self.assertRaisesRegex(ValueError, "shared_exposure"):
            self.run_fit()
        for other in (second, replace(first, matrix=last.matrix)):
            self.infos = (other, second, last)
            with self.assertRaisesRegex(ValueError, "observation_changed"):
                self.run_fit()
        self.search.assert_not_called()

    def test_measured_floor_and_recovered_anchor_required(self):
        self.measured = False
        with self.assertRaisesRegex(ValueError, "unobserved_floor"):
            self.run_fit()
        self.measured = True
        self.state.proposal = self.models[1]
        with self.assertRaisesRegex(ValueError, "anchor_changed"):
            self.run_fit()
        self.refit.assert_not_called()

    def test_all_independent_vetoes_are_terminal(self):
        for guard in (self.sight, self.solid, self.halves):
            guard.side_effect = ValueError("synthetic_conflict")
            with self.assertRaisesRegex(ValueError, "synthetic_conflict"):
                self.run_fit()
            guard.side_effect = None
        for self.before, self.after in ((.08, .126), (.27, .281), (np.nan, .1), (.08, np.nan)):
            with self.assertRaisesRegex(ValueError, "new_depth_conflict"):
                self.run_fit()

    def test_projection_recomputed_even_with_small_reported_shift(self):
        proposed = box(220., 1100.)
        self.stub(fit.fi, "propose", return_value=(proposed, .1))
        with self.assertRaisesRegex(ValueError, "projection_guard"):
            self.run_fit()
        self.refit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
