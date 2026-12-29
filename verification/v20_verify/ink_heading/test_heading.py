"""Analytic and synthetic pixel checks. No frames, labels, OpenCV or solver DLL."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import unittest

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))

import numpy as np
from geometry_v11.v20 import ink_heading as ink


def ink_sites():
    # No printed row or column is required to align with an edge of a box.
    x, y = np.meshgrid(np.linspace(-116., 116., 12), np.linspace(-85., 85., 10))
    xy = np.column_stack((x.ravel(), y.ravel()))
    xy += np.random.default_rng(318).uniform(-5., 5., xy.shape)
    return xy @ np.array([[1., .17], [-.13, .96]])


def project(sites, yaw, pitch, roll, camera, position, seed_error):
    """Independently pose a rigid plane and project its material points."""
    yaw, pitch, roll, error = np.deg2rad([yaw, pitch, roll, seed_error])
    spin = np.array([[np.cos(roll), -np.sin(roll), 0.],
                     [np.sin(roll), np.cos(roll), 0.], [0., 0., 1.]])
    up = spin @ np.array([0., -np.cos(pitch), -np.sin(pitch)])
    normal = spin @ np.array([-np.sin(yaw), -np.sin(pitch)*np.cos(yaw),
                              np.cos(pitch)*np.cos(yaw)])
    tangent = np.cross(up, normal)
    xyz = position + sites @ np.stack((tangent, up))
    uv = xyz[:, :2]/xyz[:, 2:] * camera[:2] + camera[2:]
    # The initial normal even contains an irrelevant vertical component.
    seed = np.cos(error)*normal + np.sin(error)*tangent + .03*up
    cam = dict(zip(("fx", "fy", "cx", "cy"), camera, strict=True))
    uv.flags.writeable = up.flags.writeable = seed.flags.writeable = False
    return ink.View(uv, cam, up, seed), normal


def first(sites, yaw=25., error=8.):
    return project(sites, yaw, 26., 3., (557., 543., 312.7, 241.3),
                   np.array([-65., -16., 860.]), error)


def second(sites, error=-6.):
    return project(sites, 60., 18., -6., (628., 612., 327.1, 235.8),
                   np.array([25., 12., 1370.]), error)


def noisy_pair():
    a, _ = first(ink_sites())
    b, _ = second(ink_sites())
    rng = np.random.default_rng(911)
    return tuple(replace(v, xy=v.xy+rng.normal(0., .075, v.xy.shape)) for v in (a, b))


class Analytic(unittest.TestCase):
    def test_profiled_cost_and_jacobian_away_from_truth(self):
        a, b = noisy_pair()
        x = np.deg2rad([-2., 3.])
        r, jac = ink.linearize(a, b, x)
        for k, step in enumerate(np.eye(2)*1.e-6):
            delta = (ink.linearize(a, b, x+step)[0]-ink.linearize(a, b, x-step)[0])/2.e-6
            np.testing.assert_allclose(jac[:, k], delta, rtol=2.e-6, atol=1.e-8)
        # Compare to a separate least-squares solve for translation and scale.
        u, v = (ink._coordinates(q, angle)[0] for q, angle in zip(ink._pair(a, b), x, strict=True))
        design = np.column_stack((u.ravel(), np.tile(np.eye(2), (len(u), 1))))
        coef = np.linalg.lstsq(design, v.ravel(), rcond=None)[0]
        self.assertGreater(coef[0], 0.)
        err = v.ravel()-design @ coef
        self.assertAlmostEqual(r @ r, (err @ err)/np.sum((v-v.mean(axis=0))**2), places=12)

    def test_angular_covariance_from_independent_pixel_perturbations(self):
        sites = ink_sites()[::7]
        a, _ = first(sites)
        b, _ = second(sites)
        angles = np.deg2rad([-8., 6.])
        views = ink._pair(a, b)
        state = ink._linearize(*views, angles)
        analytic = ink._covariance(views, angles, state, .2)
        columns = []
        for k, v in enumerate((a, b)):
            for i in range(v.xy.size):
                step = np.zeros_like(v.xy)
                step.flat[i] = 1.e-4
                res = []
                for sign in (1., -1.):
                    pair = [a, b]
                    pair[k] = replace(v, xy=v.xy+sign*step)
                    res.append(ink.linearize(*pair, angles)[0])
                columns.append((res[0]-res[1])/2.e-4)
        responses = .2*np.linalg.pinv(state[1]) @ np.stack(columns, axis=1)
        np.testing.assert_allclose(analytic, responses @ responses.T, rtol=1.e-6, atol=1.e-11)


class Heading(unittest.TestCase):
    def test_recover_independent_normals_and_signed_corrections(self):
        xy = ink_sites()
        a, na = first(xy)
        b, nb = second(xy)
        result = ink.estimate(a, b)
        np.testing.assert_allclose(result["normal_xyz"], [na, nb], atol=1.e-8)
        np.testing.assert_allclose(result["delta_deg"], [-8., 6.], atol=1.e-6)
        self.assertLess(result["worst_held_p90_px"], 1.e-5)
        self.assertEqual(result["held_fits"], 8)
        self.assertTrue(result["advisory_only"])
        for key in ("identity_verified", "metric_authorized", "accuracy_verified"):
            self.assertIs(result[key], False)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertFalse(a.xy.flags.writeable or b.xy.flags.writeable)

    def test_unknown_print_origin_and_uniform_magnification_are_unobservable(self):
        xy = ink_sites()
        a, na = first(xy, error=-4.)
        b, nb = second(xy*1.23+[28., -42.], error=5.)
        result = ink.estimate(a, b)
        np.testing.assert_allclose(result["normal_xyz"], [na, nb], atol=1.e-8)
        self.assertFalse(result["identity_verified"])

    def test_normal_sign_and_up_convention(self):
        a, na = first(ink_sites())
        b, nb = second(ink_sites())
        flip = ink.estimate(replace(a, normal=-a.normal), b)
        np.testing.assert_allclose(flip["normal_xyz"], [na, nb], atol=1.e-8)
        reverse = ink.estimate(replace(a, up=-a.up), replace(b, up=-b.up))
        np.testing.assert_allclose(reverse["delta_deg"], [8., -6.], atol=1.e-6)
        with self.assertRaisesRegex(ValueError, "nonpositive_scale"):
            ink.estimate(a, replace(b, up=-b.up))

    def test_noise_uncertainty_and_inverse_consistency(self):
        a, b = noisy_pair()
        result = ink.estimate(a, b, sigma_px=.15)
        reverse = ink.estimate(b, a, sigma_px=.15)
        for key in ("delta_deg", "normal_xyz", "propagated_deg", "jackknife_deg",
                    "sigma_deg", "foreshortening_pct"):
            np.testing.assert_allclose(result[key], reverse[key][::-1], atol=1.e-6)
        self.assertLess(result["worst_held_p90_px"], 1.)
        self.assertLess(np.max(abs(np.array(result["delta_deg"])-[-8., 6.])), 1.)
        doubled = ink.estimate(a, b, sigma_px=.30)
        np.testing.assert_allclose(doubled["propagated_deg"],
                                   2.*np.array(result["propagated_deg"]))
        with self.assertRaisesRegex(ValueError, "weak_heading_precision"):
            ink.estimate(a, b, sigma_px=.15, max_sigma_deg=1.e-6)

    def test_repeat_and_near_repeated_orientation_have_no_precision(self):
        a, _ = first(ink_sites(), error=0.)
        with self.assertRaisesRegex(ValueError, "rank_deficient"):
            ink.estimate(a, a)
        nearby, _ = first(ink_sites(), yaw=25.000001, error=0.)
        with self.assertRaisesRegex(ValueError, "rank_deficient|weak_heading_precision"):
            ink.estimate(a, nearby)

    def test_duplicate_and_collinear_points_do_not_establish_extent(self):
        a, b = noisy_pair()
        xy = a.xy.copy()
        xy[9] = xy[8]
        with self.assertRaisesRegex(ValueError, "repeated_pixel"):
            ink.estimate(replace(a, xy=xy), b)
        xy[:, 0] = np.arange(len(xy))
        xy[:, 1] = 150.+.05*xy[:, 0]
        with self.assertRaisesRegex(ValueError, "collinear"):
            ink.estimate(replace(a, xy=xy), b)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            ink.estimate(replace(a, xy=a.xy[:22]), b)
        with self.assertRaisesRegex(ValueError, "too_few_matches"):
            ink.estimate(replace(a, xy=a.xy[:8]), replace(b, xy=b.xy[:8]))

    def test_spatial_holdout_cannot_refit_its_own_displacement(self):
        a, b = noisy_pair()
        views = ink._pair(a, b)
        partitions = tuple(ink._quadrants(v, .15) for v in views)
        moved = b.xy.copy()
        moved[partitions[0] == 0] += [4., -3.]
        changed = ink._pair(a, replace(b, xy=moved))
        with self.assertRaisesRegex(ValueError, "held_print_mismatch"):
            ink._held(changed, partitions, .15)
        with self.assertRaises(ValueError):
            ink.estimate(a, replace(b, xy=moved), sigma_px=.15)

    def test_isolated_false_correspondence_and_invalid_inputs(self):
        a, b = noisy_pair()
        xy = b.xy.copy()
        xy[[1, -2]] = xy[[-2, 1]]
        with self.assertRaises(ValueError):
            ink.estimate(a, replace(b, xy=xy))
        for bad in (replace(a, cam=dict(a.cam, fx=0.)), replace(a, normal=a.up),
                    replace(a, up=[0., np.nan, 1.]), replace(a, xy=a.xy*np.nan)):
            with self.assertRaises(ValueError):
                ink.estimate(bad, b)
        with self.assertRaisesRegex(ValueError, "invalid_uncertainty"):
            ink.estimate(a, b, sigma_px=0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
