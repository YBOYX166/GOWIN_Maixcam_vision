"""Analytic pinhole controls only. No station files, captures or engine."""
import json
import unittest

import numpy as np

if __package__:
    from . import shape_witness as shape
else:
    import shape_witness as shape


def view(ratios=(1.65, .8), *, yaw=43., pitch=24., roll=0., size=.18,
         shift=.031, x=.045):
    # A separate direct construction. Near bottom is b. Traverse the six
    # actual silhouette vertices without importing the implementation's cube.
    y, p, r = np.radians([yaw, pitch, roll])
    tilt = np.array([[1., 0., 0.], [0., np.cos(p), -np.sin(p)], [0., np.sin(p), np.cos(p)]])
    spin = np.array([[np.cos(r), -np.sin(r), 0.], [np.sin(r), np.cos(r), 0.], [0., 0., 1.]])
    t = size*(spin @ tilt)
    l = ratios[0]*t @ [-np.sin(y), 0., np.cos(y)]
    w = ratios[1]*t @ [np.cos(y), 0., np.sin(y)]
    h = t @ [0., -1., 0.]
    b = np.array([x, .03, 1.]) - .5*(l+w+h)
    xyz = np.stack((b+l+h, b+l+w+h, b+w+h, b+w, b, b+l))
    cal, pair = {}, []
    for i, (fx, fy, cx) in enumerate(((611., 618., 318.), (623., 618., 324.))):
        v = xyz + [(0.5-i)*shift, 0., 0.]
        xy = v[:, :2]/v[:, 2:]*[fx, fy]+[cx, 239.]
        xy.flags.writeable = False
        pair.append(xy)
        # Only the sign of this fourth-column offset matters to the witness.
        cal["P"+str(i+1)] = [[fx, 0., cx, -i*fx], [0., fy, 239., 0.], [0., 0., 1., 0.]]
    return *pair, cal


class ShapeWitness(unittest.TestCase):
    def test_soft_l1_curvature_matches_finite_differences(self):
        rng = np.random.default_rng(148)
        d = rng.standard_normal((24, 9))
        r = rng.standard_normal((12, 2))*5.
        r[3] = 0.
        def gradient(x):
            u = r + (d @ x).reshape(-1, 2)
            w = np.sqrt(1.+np.sum(u*u, axis=1)/4.)
            return d.T @ (u/w[:, None]).ravel()
        eps = 1.e-5
        fd = np.stack([(gradient(b*eps)-gradient(-b*eps))/(2*eps)
                       for b in np.eye(9)], axis=1)
        w = (1.+np.sum(r*r, axis=1)/4.)**-.25
        got = shape._normal(d*np.repeat(w, 2)[:, None], r)
        np.testing.assert_allclose(got, fd, atol=1.e-8, rtol=1.e-8)
        self.assertGreater(np.linalg.eigvalsh(got).min(), 0.)
    def diagnostic(self, item):
        self.assertEqual(item, json.loads(json.dumps(item, allow_nan=False)))
        self.assertTrue(item["advisory_only"])
        for key in ("metric_authorized", "identity_verified", "accuracy_verified"):
            self.assertIs(item[key], False)
        self.assertFalse(set(item) & {"range_mm", "distance", "depth", "shift", "pose", "translation"})
        return item

    def observed(self, arguments):
        item = self.diagnostic(shape.estimate(*arguments))
        self.assertEqual(item["status"], "observed", item)
        self.assertTrue((np.linalg.eigvalsh(item["log_cov"]) > 0.).all())
        return item

    def compare(self, first, second, faces, expected):
        item = self.diagnostic(shape.compare(first, second, faces))
        self.assertEqual(item["status"], expected, item)
        self.assertIs(item["veto"], expected == "conflict")
        return item

    def test_off_axis_roll_and_unrelated_horizontal_shift(self):
        for yaw, roll, shift in ((32., -4., .008), (52., 7., .052), (66., 0., .024)):
            pair = view(yaw=yaw, roll=roll, shift=shift, x=-.075)
            before = [a.tobytes() for a in pair[:2]]
            out = self.observed(pair)
            np.testing.assert_allclose(out["ratios"], [1.65, .8], atol=3.e-6)
            self.assertLess(out["rms_px"], 1.e-4)
            self.assertEqual([a.tobytes() for a in pair[:2]], before)
            self.assertFalse(any(a.flags.writeable for a in pair[:2]))

    def test_coherent_view_change_and_corner_noise(self):
        first = self.observed(view())
        l, r, cal = view(yaw=54., pitch=31., roll=-3.)
        a, b = l.copy(), r.copy()
        a[1, 0] += 2.
        b[4, 1] -= 1.5
        second = self.observed((a, b, cal))
        np.testing.assert_allclose(second["ratios"], first["ratios"], rtol=.05)
        self.compare(first, second, [0, 0], "no_conflict")

    def test_panel_order_is_frozen_and_a_print_cannot_override_conflict(self):
        first = self.observed(view())
        swapped = self.observed(view((.8, 1.65), yaw=49.))
        self.compare(first, swapped, (0, 1), "no_conflict")
        self.compare(swapped, first, (1, 0), "no_conflict")
        self.compare(first, swapped, (0, 0), "conflict")
        # Same printed side ratio, different unprinted side ratio.
        other = self.observed(view((1.65, 1.58), yaw=47.))
        self.compare(first, other, (0, 0), "conflict")

    def test_identical_proportions_never_prove_identity(self):
        first = self.observed(view())
        other = self.observed(view(size=.133, x=.065, shift=.02))
        self.compare(first, other, (1, 1), "no_conflict")
        for faces in (None, (1,), (2, 0), (False, 1), ("1", 1)):
            self.compare(first, other, faces, "inconclusive")
        for fake in (None, {}, dict(other, log_cov=[[1., 0.], [0., 1.]]),
                     dict(other, ratios=[-1., 1.]), dict(other, log_cov=[[1., 1.], [1., 0.]])):
            self.compare(first, fake, (0, 0), "inconclusive")

    def test_unresolved_sides_and_bad_geometry_cannot_veto(self):
        l, r, cal = view()
        good = self.observed((l, r, cal))
        broken = r.copy()
        broken[1, 1] -= 27.
        for case in (view((.016, 1.)), view(pitch=0.), (r, l, cal), (l[:5], r[:5], cal),
                     (l, broken, cal), (l, r[::-1], cal), (l, r, {}),
                     (l, r, dict(cal, P2=cal["P1"])), (l, np.full_like(r, np.nan), cal)):
            out = self.diagnostic(shape.estimate(*case))
            self.assertEqual(out["status"], "insufficient", out)
            self.assertIsNone(out["ratios"])
            self.compare(good, out, (0, 0), "inconclusive")


if __name__ == "__main__":
    unittest.main()
