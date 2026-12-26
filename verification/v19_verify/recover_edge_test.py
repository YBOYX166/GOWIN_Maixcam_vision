"""Synthetic and in-memory only. No model is fit from labels or prior samples.

python -s -B -X utf8 verification/v19_verify/recover_edge_test.py -v
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dev_roll import np
from scipy.special import ndtr
from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.v19 import acquire
from test_boundary_solve import measured_floor, static_eight
from test_metric_alternative import geometry
from udp_contest_v9 import DTYPE
import recover_edge as r


def _blank():
    frame = np.zeros((480, 640), DTYPE)
    frame.setflags(write=False)
    return (frame,)*8


def _bands(pose, frames):
    xyz = pose.points()
    projected = lines.projection(xyz, pose.cam)
    out = []
    for edge in lines.visible(xyz, pose.cam):
        try:
            out.append(r._ribbon((pose, xyz, projected), frames, edge))
        except r.panels.Rejected:
            continue
    return out


def _scene():
    truth = geometry(z=820., yaw=.4, pitch=.39, sizes=(160., 226., 130.))
    chart = measured_floor(truth)
    ev, frames = static_eight(truth)
    seed = r._translated(truth, np.array([1.3, .15, 0., 0., -.85, 1.2]))
    proposal = dict(measure.geometry(seed.side[[1, 2, 0]], seed.points(), truth.cam), method="top")
    start = acquire.Initial(chart, ev, proposal, None, dict(floor_observed=True, review="seed"))
    return truth, frames, start


class Optical(unittest.TestCase):
    def test_signed_subpixel_step(self):
        positions = np.array([-2.15, -.42, .36, 1.51, 2.4])
        slope = np.array([.7, -.18, .36, .15, -.61])
        amplitude = np.array([29., -54., 16., -16., 28.])
        residual = (r.SAMPLES-positions[:, None])/r.BLUR[1]
        y = 98.+slope[:, None]*r.SAMPLES+amplitude[:, None]*ndtr(residual)
        values = r._fit(y)
        np.testing.assert_allclose(values.offset, positions, atol=.02)
        self.assertTrue((np.sign(values.contrast) == np.sign(amplitude)).all())
        self.assertTrue((values.confidence > .6).all())

    def test_plain_slope_is_not_an_edge(self):
        y = np.stack([np.full(15, 67.), 97.+8.*r.SAMPLES])
        self.assertEqual(r._fit(y, crease=True).confidence.sum(), 0.)

    def test_shadow_needs_measured_ground(self):
        x = (r.SAMPLES-.64)/r.BLUR[1]
        y = 150.-45.*np.exp(-.5*x*x)+3.*ndtr(x)
        data = np.broadcast_to(y, (2, 2, 26, 15)).copy()
        fit = r._fit(data, crease=True)
        self.assertTrue(fit.shadow.all())
        np.testing.assert_allclose(fit.offset, .64, atol=.04)
        where = np.zeros((2, 26, 2))
        normals = np.array([[0., 1.], [0., 1.]])
        jac = np.zeros((2, 26, 6))
        jac[..., 0] = -1.
        band = r.Ribbon((0, 2), True, True, where, normals, jac, 85., data, np.ones(26, bool))
        self.assertEqual(r._groups(band, True, None), [])
        self.assertEqual(r._groups(band, True, np.array([1.5, 1.5])), [])
        self.assertTrue(r._groups(band, True, np.array([-.7, -.7])))

    def test_exposure_shift_veto(self):
        y = 81.+32.*ndtr((r.SAMPLES-1.)/r.BLUR[1])
        data = np.broadcast_to(y, (2, 2, 20, 15)).copy()
        band = r.Ribbon((0, 1), False, True, np.zeros((2, 20, 2)),
                        np.array([[1., 0.], [1., 0.]]), np.zeros((2, 20, 6)),
                        82., data, np.ones(20, bool))
        self.assertTrue(r._groups(band, False, None))
        data[1] = 81.+32.*ndtr((r.SAMPLES+1.)/r.BLUR[1])
        self.assertEqual(r._groups(band, False, None), [])

    def test_jacobian_of_every_visible_edge(self):
        frames = _blank()
        for z in (500., 1000., 2000., 3000.):
            with self.subTest(z=z):
                t = geometry(z=z, sizes=(z*.17, z*.27, z*.14))
                bands = _bands(t, frames)
                self.assertGreaterEqual(len(bands), 5)
                step = 1.e-5
                for band in bands:
                    a, b = band.edge
                    u = np.linspace(.11, .89, band.anchor.shape[1])[:, None]
                    def project(delta):
                        xyz = r._translated(t, delta).points()
                        p = xyz[a]+u*(xyz[b]-xyz[a])
                        return lines.projection(p, t.cam)
                    for k, d in enumerate(np.eye(6)*step):
                        numeric = (project(d)-project(-d))/(2.*step)
                        normal = np.sum(numeric*band.normal[:, None], axis=-1)
                        np.testing.assert_allclose(normal, band.jac[..., k], atol=1.e-6)


class Constraints(unittest.TestCase):
    def test_synthetic_ground_and_conflict(self):
        t = geometry()
        chart = measured_floor(t)
        seed = r._translated(t, np.array([.88, 0., 0., 0., 0., 0.]))
        bands = _bands(seed, _blank())
        cam = chart.cam
        y, x = np.ogrid[:480, :640]
        value = chart.n[0]*(x-cam["cx"])/cam["fx"]+chart.n[1]*(y-cam["cy"])/cam["fy"]+chart.n[2]
        code = np.rint(64.*(cam["d_cx"]-chart.F*chart.B*value/chart.h))
        med = np.repeat(np.clip(code, 0, 6143).astype("u2")[None], 3, axis=0)
        ev = SimpleNamespace(med=med, pairs=med > 0, observed=(med[0], med[0] > 0))
        computed = r._contact(chart, ev, seed, bands)
        np.testing.assert_allclose(computed, -.88, atol=.08)
        med[2] += 128
        with self.assertRaisesRegex(ValueError, "unconfirmed_floor"):
            r._contact(chart, ev, seed, bands)

    def test_no_new_model(self):
        import recover_edge_compare as compare
        with patch.object(compare.acquire, "cold", side_effect=ValueError("missing_views")):
            result, _ = compare.solve((), {})
        self.assertEqual(set(result), set(compare.METHODS))
        self.assertTrue(all(row == dict(reason="missing_views") for row in result.values()))

    def test_programming_error_is_not_a_refusal(self):
        with self.assertRaisesRegex(ValueError, "broadcast"):
            r.reason(ValueError("could not broadcast input"))


class Calibrated(unittest.TestCase):
    def test_joint_correction_and_safe_retention(self):
        truth, frames, original = _scene()
        obs = r.collect(original, frames)
        change = np.array(original.proposal["dims"])-truth.side[[1, 2, 0]]
        for joint in (False, True):
            issued = r.install(original, original, frames, obs, joint=joint)
            self.assertTrue(issued.trace["recover_edge"]["applied"], issued.trace)
            updated = np.array(issued.proposal["dims"])-truth.side[[1, 2, 0]]
            self.assertLess(np.max(abs(updated)), np.max(abs(change)))
            self.assertFalse(issued.proposal["accuracy_verified"])
        with patch.object(r.visibility, "check", side_effect=ValueError("projection_conflict")):
            held = r.install(original, original, frames, obs, joint=True)
            self.assertIs(original.proposal, held.proposal)
            self.assertFalse(held.trace["recover_edge"]["applied"])
            self.assertEqual(held.trace["recover_edge"]["reason"], "projection_conflict")
        sparse = replace(obs, ribbons=[])
        held = r.install(original, original, frames, sparse, joint=True)
        self.assertIs(original.proposal, held.proposal)
        self.assertFalse(held.trace["recover_edge"]["applied"])


if __name__ == "__main__":
    unittest.main()
