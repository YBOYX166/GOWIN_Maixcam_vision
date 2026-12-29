"""Synthetic line geometry, without captures, firmware or fitted reference."""
import unittest
from unittest.mock import patch
import numpy as np
if __package__:
    from . import line_fit as solver
    from .test_lift_native import CAM, DIMS, design, samples
else:
    import line_fit as solver
    from test_lift_native import CAM, DIMS, design, samples


def exact(xyz):
    xy, mapping = solver.opt.silhouette(xyz, CAM)
    uv = np.concatenate((xy,np.ones((2,6,1))),axis=2)
    lines = np.cross(uv,np.roll(uv,-1,axis=1))
    lines /= np.linalg.norm(lines[:,:,:2],axis=2,keepdims=True)
    return lines,mapping


class LineFit(unittest.TestCase):
    def test_analytic_columns(self):
        v = design()[0]
        lines, mapping = exact(v)
        data = solver.system(lines,CAM)
        p,r = solver.projection_start(v,mapping,CAM)
        p = p + np.array([.02,.03,-.01, .002, -.003, .001])
        def at(delta):
            rot = solver.cv2.Rodrigues(delta[6:])[0]@r
            return solver.residual(p+delta[:6], rot, data)
        eps = 1.e-6
        fd = np.stack([(at(x*eps)[1]-at(-x*eps)[1])/(2*eps)
                       for x in np.eye(9)], axis=1)
        np.testing.assert_allclose(at(np.zeros(9))[2],fd,rtol=1.e-7,atol=1.e-6)

    def test_missing_in_one_eye_does_not_add_an_endpoint(self):
        scene = design()
        lines, order = exact(scene[0])
        lines[0,2] = np.nan
        lines[1,0] = np.nan
        initial = scene[0]*1.021+[13.,-6.,15.]
        audit = {}
        answer = solver.solve(initial, order, CAM, lines, lines.copy(), audit)
        self.assertEqual((audit["lines"],audit["repeat"]), (10,10))
        self.assertIsNone(answer.box.seen)
        sizes, vertices, support = answer.lift(samples(scene),CAM,audit)
        np.testing.assert_allclose(sizes, DIMS, rtol=1.e-4)
        np.testing.assert_allclose(vertices, scene[0], rtol=1.e-4)
        self.assertGreaterEqual(sum(b>=4 for b in support),2)
        self.assertTrue(audit["physical"])

    def test_later_edges_never_fill_or_move_a_measurement(self):
        v = design()[0]
        lines, order = exact(v)
        missing = lines.copy()
        missing[:,2:5] = np.nan
        with self.assertRaisesRegex(ValueError,"insufficient_lines"):
            solver.solve(v,order,CAM,missing,lines,{})
        held = lines.copy()
        held[...,2] += .3
        same = solver.solve(v,order,CAM,lines,held,{})
        np.testing.assert_allclose(same.box.side_only(np.prod(DIMS)),DIMS,rtol=1.e-7)
        held[1,1,2] += 3.
        with self.assertRaisesRegex(ValueError,"held_line_disagreement"):
            solver.solve(v,order,CAM,lines,held,{})

    def test_optical_only_is_not_a_metric_result(self):
        scene = design()
        v = scene[0]
        lines, order = exact(v)
        answer = solver.solve(v, order, CAM, lines, lines.copy(), {})
        with self.assertRaisesRegex(ValueError, "missing_second_face"):
            answer.lift(samples(scene,faces=(1,)), CAM,{})
        with self.assertRaisesRegex(ValueError, "incoherent_scale"):
            answer.lift(samples(scene, extra=[0.,1.5,0.]), CAM,{})

    def test_shared_scale_error_survives_a_constant_pixel_tolerance(self):
        scene = design()
        lines, order = exact(scene[0])
        audit = {}
        answer = solver.solve(scene[0], order, CAM, lines, lines.copy(), audit)
        q, good = samples(scene)
        dc = CAM["d_cx"]*64.
        q[good] = np.rint(dc+1.05*(q[good]-dc)).astype(q.dtype)
        dims, _, _ = answer.lift((q,good),CAM,audit)
        self.assertLess(audit["right_drift_px"],1.5)
        np.testing.assert_allclose(dims,np.array(DIMS)/1.05,rtol=.001)
        self.assertGreater(audit["shift_sigma_px"],0)
        self.assertAlmostEqual(audit["log_scale_gap"],np.log(1.05),places=3)
        self.assertAlmostEqual(audit["log_volume_gap"],3*np.log(1.05),places=3)

    def test_repeatability_uses_signed_common_endpoint_and_curvature(self):
        v = design()[0]
        lines, order = exact(v)
        left, right = lines.copy(), -lines.copy()
        left[1,2,2] += .9
        right[1,2,2] += .9
        p, r = solver.projection_start(v, order, CAM)
        self.assertAlmostEqual(solver.repeat_check(lines,-lines,p,r,CAM),0.)
        self.assertAlmostEqual(solver.repeat_check(left,right,p,r,CAM),1.8)
        _, _, j, root = solver.residual(p,r,solver.system(left,CAM))
        sigma = solver.sensitivity(j,root)
        approx = solver.sensitivity(j,root,.5)
        self.assertTrue(np.all(np.array(sigma)>=np.array(approx)-1.e-12))

    def test_degenerate_and_invisible_inputs(self):
        v = design()[0]
        lines, order = exact(v)
        first = lines[:,0:1].copy()
        with self.assertRaises(ValueError):
            solver.solve(v, order, CAM, np.repeat(first,6,axis=1), lines, {})
        with self.assertRaisesRegex(ValueError, "invalid_line_normal"):
            solver.solve(v, order, CAM, 2.*lines, lines, {})
        with self.assertRaisesRegex(ValueError, "stationary_only"):
            solver.fit([], v, CAM, {})

    def test_measured_is_a_distinct_per_eye_fit(self):
        v = design()[0]
        xy, _ = solver.opt.silhouette(v,CAM)
        lines, _ = exact(v)
        frames = [dict(left=np.zeros((480,640),"u1"),right=np.ones((480,640),"u1"))]*4
        outputs = list(lines.reshape(-1,3))
        outputs[3] = ValueError("ambiguous_edge")
        with patch.object(solver.strip_line,"locate",side_effect=outputs):
            measured = solver.measured(frames,xy)
        self.assertTrue(np.isnan(measured[0,3]).all())
        self.assertEqual(np.isfinite(measured).all(2).sum(),11)
        np.testing.assert_equal(measured[1], lines[1])


if __name__ == "__main__":
    unittest.main()
