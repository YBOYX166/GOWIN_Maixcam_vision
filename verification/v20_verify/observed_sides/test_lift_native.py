"""Analytic units: native scale versus apparent outline and viewpoint."""
import unittest
from unittest.mock import patch
import numpy as np

if __package__:
    from . import lift_native as job
else:
    import lift_native as job

CAM = dict(fx=614., fy=618., cx=317., cy=238., baseline_mm=30.4, d_cx=1.25)
DIMS = [275., 147., 165.]


def design(yaw=41., tilt=22., z=1050.):
    # Independent reference. Axis 0 points up, then the two receding axes.
    a, p = np.radians([yaw, tilt])
    pitch = np.array([[1.,0.,0.],[0.,np.cos(p),-np.sin(p)],[0.,np.sin(p),np.cos(p)]])
    directions = np.stack(([0.,-1.,0.], [-np.cos(a),0.,np.sin(a)],
                           [np.sin(a),0.,np.cos(a)])) @ pitch.T
    span = np.asarray(DIMS)[[2,0,1]]
    center = np.array([22., -15., z])
    v = center+(job.CORNERS*span) @ directions
    return v, center, directions, span


def samples(scene, faces=(0,1,2), extra=None):
    # Independent closest ray-box hit. No projected polygon or fitted z.
    _, center, axes, lengths = scene
    yy, xx = np.mgrid[10:470:2, 10:630:2]
    rays = np.column_stack(((xx.ravel()-CAM["cx"])/CAM["fx"],
                            (yy.ravel()-CAM["cy"])/CAM["fy"], np.ones(xx.size)))
    pos = center @ axes.T
    d = rays @ axes.T
    with np.errstate(divide="ignore"):
        a, b = (pos-.5*lengths)/d, (pos+.5*lengths)/d
    near, far = np.minimum(a,b), np.maximum(a,b)
    z, side = near.max(1), near.argmax(1)
    hit = (z > 0.) & (z < far.min(1)) & np.isin(side, faces)
    uv = (yy.ravel()[hit], xx.ravel()[hit])
    disp = np.zeros((480,640), "u2")
    mask = np.zeros_like(disp, bool)
    noise = np.asarray(extra if extra is not None else [0.,0.,0.])
    native = CAM["fx"]*CAM["baseline_mm"]/z[hit]+CAM["d_cx"]+noise[side[hit]]
    disp[uv] = np.rint(native*64).astype("u2")
    mask[uv] = True
    return disp, mask


def estimate(vertices):
    contour, order = job.silhouette(vertices, CAM)
    return job.reconstruct(contour, order, CAM)


class TestNative(unittest.TestCase):
    def test_scale_from_nonconstant_q6(self):
        for z in (760., 1040., 1570.):
            scene = design(z=z)
            model = estimate(scene[0])
            dims, xyz, blocks = model.lift(samples(scene), CAM)
            self.assertGreaterEqual(sum(t > 0 for t in blocks), 2)
            np.testing.assert_allclose(dims, DIMS, rtol=5.e-4)
            np.testing.assert_allclose(xyz, scene[0], rtol=5.e-4, atol=1.e-6)

    def test_image_axes_may_be_permuted_or_reversed(self):
        scene = design()
        evidence = samples(scene)
        for i in (np.arange(8) ^ 2, np.arange(8) ^ 6, np.array([0,1,4,5,2,3,6,7])):
            dims, xyz, _ = estimate(scene[0][i]).lift(evidence, CAM)
            np.testing.assert_allclose(dims, DIMS, rtol=5.e-4)
            np.testing.assert_allclose(xyz, scene[0][i], rtol=5.e-4)

    def test_all_three_sides_need_evidence(self):
        with self.assertRaisesRegex(ValueError, "need_top"):
            job.silhouette(design(tilt=0.)[0], CAM)
        with self.assertRaisesRegex(ValueError, "need_top"):
            job.silhouette(design(yaw=0.)[0], CAM)
        scene = design()
        fit = estimate(scene[0])
        with self.assertRaisesRegex(ValueError, "missing_second_face"):
            fit.lift(samples(scene, (1,)), CAM)
        with self.assertRaisesRegex(ValueError, "incoherent_scale"):
            fit.lift(samples(scene, extra=[0., 1.5, 0.]), CAM)
        with self.assertRaisesRegex(ValueError, "invalid_q6"):
            q, good = samples(scene)
            fit.lift((q.astype(float),good), CAM)

    def test_held_half_can_only_reject(self):
        model = design()[0]
        want, _ = job.silhouette(model, CAM)
        inputs = [np.zeros((480,640), [("left","u1"),("right","u1")])]*8
        for delta in (.25, 3.):
            with patch.object(job, "trace", side_effect=[*want, *(want+delta)]):
                if delta < 1.:
                    np.testing.assert_equal(job.stationary(inputs, want), want)
                else:
                    with self.assertRaisesRegex(ValueError, "rim_not_repeatable"):
                        job.stationary(inputs, want)

    def test_hd_uses_native_coordinate_and_calibration(self):
        scene = design()
        cam = dict(CAM, cx=CAM["cx"]+570, cy=CAM["cy"]+178, height=720, width=1280)
        outline, mapping = job.silhouette(scene[0], cam)
        model = job.reconstruct(outline, mapping, cam)
        hd = [np.pad(a, ((178, 62), (570, 70))) for a in samples(scene)]
        dims, xyz, _ = model.lift(hd, cam)
        np.testing.assert_allclose(dims, DIMS, rtol=5.e-4)
        np.testing.assert_allclose(xyz, scene[0], rtol=5.e-4)
        with self.assertRaisesRegex(ValueError, "invalid_q6"):
            model.lift(hd, CAM)
        with self.assertRaisesRegex(ValueError, "invalid_sensor"):
            model.lift(hd, dict(CAM, width=1280))

    def test_fixed_volume_does_not_exchange_near_square_walls(self):
        _, center, axes, _ = design()
        seed = center+(job.CORNERS*[165., 120., 118.]) @ axes
        target = center+(job.CORNERS*[165., 118., 120.]) @ axes
        volume = 165.*118.*120.
        for idx in (np.arange(8), np.arange(8)^6, np.array([0,1,4,5,2,3,6,7])):
            fit = estimate(target[idx])
            spans, v, drift = fit.at_volume(seed[idx], volume, CAM)
            expect = np.linalg.norm(target[idx[job.BITS]]-target[idx[0]], axis=1)
            np.testing.assert_allclose(spans, [120.,118.,165.], rtol=1.e-5)
            np.testing.assert_allclose(fit.in_seed_order(volume), expect, rtol=1.e-5)
            np.testing.assert_allclose(v-v[0], target[idx]-target[idx[0]], atol=1.e-4)
            self.assertGreater(drift, .5)
            self.assertLess(drift, 4.)
            # Keep the visible top junction even for reversed axes.
            np.testing.assert_allclose(v[np.where(idx == 1)[0][0]], seed[1], atol=1.e-5)

    def test_physical_right_must_match_the_measured_contour(self):
        scene = design()
        outline, order = job.silhouette(scene[0], CAM)
        # Shift the normalized right centre only. The ratios remain valid
        # but the new eye spacing disagrees with Q6 and the real baseline.
        outline[1, :, 0] -= 2.5*scene[1][2]/scene[0][[3,7,5,4,0,2], 2]
        fit = job.reconstruct(outline, order, CAM)
        audit = {}
        with self.assertRaisesRegex(ValueError, "right_view_moved"):
            fit.lift(samples(scene), CAM, audit=audit)
        self.assertTrue(audit["two_faces"] and audit["coherent_scale"])
        self.assertGreater(audit["right_drift_px"], job.MAX_DRIFT)

    def test_physical_mask_can_only_veto_previously_used_points(self):
        scene = design()
        fit = estimate(scene[0])
        original = job.Optical._face
        def lose_eye(self, cam, axis, eye, depth=None):
            mask = original(self, cam, axis, eye, depth)
            if eye == 1 and depth is not None:
                mask[:] = 0
            return mask
        with patch.object(job.Optical, "_face", new=lose_eye):
            with self.assertRaisesRegex(ValueError, "lost_right_support"):
                fit.lift(samples(scene), CAM)

    def test_shape_only_is_not_a_scale_source(self):
        fit = estimate(design()[0])
        v = np.prod(DIMS)
        np.testing.assert_allclose(fit.side_only(v*8.), np.array(DIMS)*2., rtol=1.e-5)
        self.assertAlmostEqual(np.prod(fit.side_only(v)), v, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
