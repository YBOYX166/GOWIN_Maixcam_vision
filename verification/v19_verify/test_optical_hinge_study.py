"""Single-core synthetic falsification tests for the optical hinge study.

Run from verification/v19_verify:
python -s -B -X utf8 -m unittest -v test_optical_hinge_study

No capture, hardware, labels, external images or downloads. The optical
raster control represents known illumination and Q6 availability separately,
not the accuracy of a particular FPGA matching algorithm.
"""
import json
import unittest

from test_base_hinge_study import LowView, shaded, change
import cv2
import numpy as np
import optical_hinge_study as study
from geometry_v11.joint import lines
from geometry_v11.optics import native


def project_free_fold(turn=0., thickness=49., mirror=False):
    """Ideal synthetic light from a free (possibly skew) pair of rectangles.

    Only measured line equations, image windows and the scale plane are
    supplied to the estimator. The analytic evaluator retains the shape.
    """
    fixture = LowView(z=610., yaw=34., down=2., roll=3., offset=-41., mirror=mirror)
    cam = dict(fixture.cam, d_cx=-.42, fy=627.)
    xyz = fixture.center - fixture.axes.sum(0)/2.
    up, tangent, normal = fixture.axes / np.linalg.norm(fixture.axes, axis=1)[:, None]
    theta = np.deg2rad(turn)
    side = thickness*(np.cos(theta)*normal + np.sin(theta)*tangent)
    steps = np.stack([*fixture.axes[:2], side])
    p = xyz + lines.COEFFICIENTS[:6]@steps
    uv = lines.projection(p, cam)
    optical = {}
    for eye in (0, 1):
        for i, pair in enumerate(study.cb.EDGES):
            a, b = uv[eye, pair]
            span = np.linalg.norm(b-a)
            n = (b-a)[[1, 0]]*[1., -1.] / span
            optical[eye, i] = study.Line(n, float(a@n), .30, (a+b)/2., float(span))
    alpha = cam["fx"]*cam["baseline_mm"]*normal/(xyz@normal)
    return cam, optical, alpha, uv, np.linalg.norm(steps, axis=1)


class Analytic(unittest.TestCase):
    def test_both_handedness_nonzero_principal_shift(self):
        for mirror in (True, False):
            cam, optical, alpha, uv, truth = project_free_fold(mirror=mirror)
            report = {}
            result = study._reconstruct(alpha, optical, cam, uv, report)
            np.testing.assert_allclose(result.lengths, truth, atol=1.e-8)
            self.assertLess(report["hinge_loo_px"], 1.e-8)
            self.assertEqual(study._observability(result, optical, cam, report), [])

    def test_real_turn_before_assuming_a_cuboid(self):
        for offset in (-22., 0., 26.):
            cam, optical, alpha, uv, _ = project_free_fold(turn=offset)
            axes, _, _ = study._axis(alpha, optical, cam, uv)
            measured, sigma, _ = study._free_turn(optical, *axes, cam)
            self.assertAlmostEqual(measured, offset, places=7)
            if offset:
                self.assertGreater(abs(measured)+2.*sigma, 12.)

    def test_invisible_outer_and_single_eye_diagnostic_only(self):
        cam, optical, alpha, uv, truth = project_free_fold()
        # No exterior on the broad face. Only the right camera measures
        # the other outer vertical. The left fold and short top are absent.
        keep = {0: (3,4,5), 1: (0,2,3,4,5,6)}
        visible = {key:e for key,e in optical.items() if key[1] in keep[key[0]]}
        result = study._reconstruct(alpha, visible, cam, uv)
        self.assertTrue(np.isnan(result.lengths[1]))
        self.assertAlmostEqual(result.lengths[2], truth[2], places=8)
        audit = {}
        reasons = study._observability(result, visible, cam, audit)
        self.assertIn("missing_broad_endpoint", reasons)
        self.assertIn("missing_narrow_endpoint", reasons)
        self.assertEqual(audit["narrow"]["base_eyes"], [False, True])
        with self.assertRaisesRegex(ValueError, "no_endpoints"):
            result.state()
        json.dumps(audit, allow_nan=False)

    def test_competing_external_vertical(self):
        cam, optical, alpha, uv, _ = project_free_fold()
        optical[1, 2] = optical[1, 2].shift(10.)
        result = study._reconstruct(alpha, optical, cam, uv)
        reasons = study._observability(result, optical, cam, {})
        self.assertIn("binocular_narrow_disagreement", reasons)

    def test_narrow_endpoint_information_is_not_a_size_prior(self):
        cam, optical, alpha, uv, _ = project_free_fold()
        visible = {k:e for k,e in optical.items() if k[1] != 2}
        a = study._reconstruct(alpha, visible, cam, uv)
        self.assertFalse(np.isfinite(a.lengths[2]))
        changed = uv.copy()
        changed[:, 4:, 0] += 4.
        b = study._reconstruct(alpha, visible, cam, changed)
        self.assertFalse(np.isfinite(b.lengths[2]))
        self.assertIn("missing_narrow_endpoint", study._observability(b, visible, cam, {}))

    def test_scale_and_observability_limit(self):
        cam, optical, alpha, uv, _ = project_free_fold()
        r1 = study._reconstruct(alpha, optical, cam, uv)
        other = dict(cam, baseline_mm=cam["baseline_mm"]*1.1)
        r2 = study._reconstruct(alpha, optical, other, uv)
        np.testing.assert_allclose(r2.lengths/r1.lengths, 1.1, atol=1.e-8)
        cam, optical, alpha, uv, _ = project_free_fold(thickness=8.)
        small = study._reconstruct(alpha, optical, cam, uv)
        sensitivity = study._budget(small, alpha, alpha, optical, cam, uv, {})
        self.assertGreater(sensitivity[2], study.cb.MAX_RELATIVE)


class OpticalRaster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = LowView(yaw=38., roll=-3., offset=-55.)
        cls.cam = cls.scene.cam
        cls.frames = shaded(cls.scene)
        cls.ev = native.Evidence(cls.frames)
        _, box, _ = study.flank.solve(cls.ev, cls.cam, cls.frames)
        cls.uv = lines.projection(np.asarray(box["corners"][:6]), cls.cam)

    def test_dark_vertical_reconstruction(self):
        t = {}
        result = study.solve(self.ev, self.cam, self.frames, trace=t)
        self.assertFalse(result["accuracy_verified"])
        self.assertTrue(result["hidden_inferred"])
        self.assertFalse(result["floor_observed"])
        self.assertNotIn("dims", result)
        self.assertIn("no_step", t["half_1"]["optical"]["L0"])
        dims = np.asarray(result["rectangular_hypothesis"]["dims_mm"])
        self.assertLess(abs(dims / self.scene.truth - 1.).max(), .01)

    def test_narrow_wall_q_has_zero_weight_in_reconstruction(self):
        # Same checked nomination. Change even the narrow wall's Q6 halo.
        # These perturbations may still hit production nomination/vetoes,
        # which are intentionally not bypassed by the public solve().
        masked = np.zeros((480, 640), "u1")
        uv = study._canonical(self.uv)
        polygon = np.rint(uv[0, list(study.cb.FACES[1])]).astype("i")
        cv2.fillConvexPoly(masked, polygon, 1)
        masked = cv2.dilate(masked, np.ones((13,13), "u1")).astype(bool)
        def contaminate(f, k):
            f["disp_q"][masked] = 64*(18+3*k)
            f["conf"][masked] = 194
        dirty = change(self.frames, contaminate)
        before = study._fit(self.ev, self.frames, self.cam, self.uv, {})
        after = study._fit(native.Evidence(dirty), dirty, self.cam, self.uv, {})
        np.testing.assert_allclose(after.vertices(), before.vertices(), atol=1.e-9, rtol=0.)

    def test_disappearing_broad_plane_is_a_veto(self):
        def erase(f, k):
            if k >= 4:
                f["conf"][:] = 0
        dark = change(self.frames, erase)
        t = {}
        with self.assertRaisesRegex(ValueError, "insufficient_q_wide"):
            study._fit(native.Evidence(dark), dark, self.cam, self.uv, t)
        self.assertIn("failure", t["half_2"])
        self.assertIn("conditional_hbt_mm", t["half_1"])

    def test_replay_is_not_active_support(self):
        frames = self.frames[:4]*2
        with self.assertRaisesRegex(ValueError, "replayed_eye"):
            study.solve(native.Evidence(frames), self.cam, frames)


if __name__ == "__main__":
    unittest.main()
