"""Analytic planes and synthetic grayscale only. No replay, archive or labels."""
import json
import os
from pathlib import Path
import site
import sys
import unittest
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "software/host_pc"), str(ROOT / "verification/sim_python")]
sys.path.append(site.getusersitepackages())
from geometry_v11.v20 import print_slant as ps

np = ps.np
CAM = dict(fx=620., fy=620., cx=320., cy=240., d_cx=0., baseline_mm=30.)


def plane(e=.25):
    j, i = np.mgrid[:16, :16]
    x, y = (196+7*i+3).ravel(), (140+7*j+3).ravel()
    xy = np.column_stack((x, y))
    k = np.where(((i+j) % 2).ravel(), .75, -.75)
    code = 1280 + (x-245) - (y-189)
    rows = np.unique(xy//28, axis=0)*28+14
    return xy, k, code, np.column_stack((rows, np.full(len(rows), e)))


def shifted(base, k, e):
    return np.rint(base-64.*e*k).astype(np.uint16)


def evaluate(plan, q):
    return ps.challenge(plan, q, np.ones(len(q), bool))


class TestPlane(unittest.TestCase):
    def test_either_signed_vertical_perturbation(self):
        for e in (.25, -.25):
            xy, k, base, rows = plane(e)
            q = shifted(base, k, e)
            plan = ps.prepare(xy, k, q, rows)
            held = (q.astype(int)+np.arange(len(q)) % 3-1).astype(np.uint16)
            report = evaluate(plan, held)
            self.assertEqual(report["status"], "supported", report)
            self.assertLess(report["forward_mae_px"], .02)
            self.assertGreater(report["reverse_mae_px"], .3)
            self.assertEqual(report["vertical_px"], e)
            self.assertEqual(report["shuffle_rank"], 1./64.)
            self.assertEqual(report["improved_folds"], 4)
            self.assertFalse(plan.xy.flags.writeable or plan.delta.flags.writeable)

    def test_constant_and_tilted_disparity_changes_are_nuisances(self):
        xy, k, base, rows = plane()
        results = []
        for background in (base, base+15, base+xy[:, 0]-2*xy[:, 1]):
            q = shifted(background, k, .25)
            report = evaluate(ps.prepare(xy, k, q, rows), q)
            results.append([report[s] for s in ("baseline_mae_px", "forward_mae_px", "reverse_mae_px")])
        np.testing.assert_allclose(results, np.tile([.1875, 0., .375], (3, 1)), atol=1.e-9)

    def test_no_spatial_training_leakage(self):
        xy, k, base, rows = plane()
        q = shifted(base, k, .25)
        before = ps.prepare(xy, k, q, rows)
        omitted = before.folds == 0
        q[omitted] += 7
        rows[ps._blocks(rows[:, :2])[1] == 0, 2] += .08
        after = ps.prepare(xy, k, q, rows)
        np.testing.assert_allclose(before.baseline[omitted], after.baseline[omitted], atol=1.e-10)
        np.testing.assert_allclose(before.delta[omitted], after.delta[omitted], atol=1.e-10)

    def test_wrong_sign_and_no_direction_effect(self):
        xy, k, base, rows = plane()
        for e in (-.25, 0.):
            q = shifted(base, k, e)
            report = evaluate(ps.prepare(xy, k, q, rows), q)
            self.assertEqual(report["status"], "rejected", report)
            if e:
                self.assertEqual(report["reason"], "wrong_sign")

    def test_held_permutation_cannot_refit_direction(self):
        xy, k, base, rows = plane()
        plan = ps.prepare(xy, k, shifted(base, k, .25), rows)
        # Orthogonal rearrangement within each 4x4 spatial block.
        shuffled = np.where((xy[:, 0]//7) % 2, .75, -.75)
        report = evaluate(plan, shifted(base, shuffled, .25))
        self.assertEqual(report["status"], "rejected", report)
        self.assertGreater(report["shuffle_rank"], .05)
        self.assertEqual(evaluate(plan, shifted(base, k, .25))["status"], "supported")

    def test_rank_and_direction_vetoes(self):
        xy, k, base, rows = plane()
        q = shifted(base, k, .25)
        with self.assertRaisesRegex(ps.Unobservable, "single_orientation"):
            ps.prepare(xy, abs(k), q, rows)
        affine = (xy[:, 0]-xy[:, 0].mean()) / 65.
        with self.assertRaisesRegex(ps.Unobservable, "orientation_collinear_with_plane"):
            ps.prepare(xy, affine, q, rows)
        block_only = np.where((xy[:, 0]//28) % 2, .75, -.75)
        with self.assertRaisesRegex(ps.Unobservable, "no_local_orientation_mix"):
            ps.prepare(xy, block_only, q, rows)
        line = np.column_stack((np.arange(32)*7+3, np.full(32, 90)))
        with self.assertRaisesRegex(ps.Unobservable, "plane_collinearity"):
            ps.prepare(line, k[:32], q[:32], rows)

    def test_weak_and_missing_witnesses(self):
        xy, k, base, rows = plane()
        q = shifted(base, k, .25)
        with self.assertRaisesRegex(ps.Unobservable, "few_vertical_blocks"):
            ps.prepare(xy, k, q, rows[:2])
        with self.assertRaisesRegex(ps.Unobservable, "weak_vertical"):
            ps.prepare(xy, k, q, plane(0.)[-1])
        plan = ps.prepare(xy, k, q, rows)
        with self.assertRaisesRegex(ps.Unobservable, "insufficient_held_blocks"):
            ps.challenge(plan, q, plan.folds == 0)
        with self.assertRaisesRegex(ValueError, "invalid_held"):
            evaluate(plan, q.astype(float))


def frame():
    return np.zeros((480, 640), ps.DTYPE)


def cuboid():
    # A centered, front-facing rectangle with 20 px disparity.
    corners = [-270., 150., 930.] + ps.lines.COEFFICIENTS*[0., 0., 0.]
    corners += ps.lines.COEFFICIENTS @ np.array([[0., -360., 0.], [480., 0., 0.], [0., 0., 100.]])
    return {"corners": corners.tolist()}


def stripes(sign=1.):
    data = frame()
    y, x = np.ogrid[:480, :640]
    phase = .75*(7.-abs(y % 28 - 14))
    data["left"] = np.rint(127. + 60.*np.sin(.45*(x+phase))).astype("u1")
    data["right"] = np.roll(data["left"], -20, axis=1)
    region = np.s_[140:252, 196:308]
    data["conf"][region] = 195
    data["disp_q"][region] = (1280 - sign*np.where(y % 28 < 14, 12, -12))[140:252]
    data.flags.writeable = False
    return data


class TestPixels(unittest.TestCase):
    def test_row_estimator_sign_and_native_coordinate_recovery(self):
        data = frame()
        y, x = np.ogrid[:480, :640]

        def textured(u, v):
            return np.rint(127.+32.*np.sin(.48*u+.24*v)+35.*np.sin(.13*u-.46*v)
                           +21.*np.cos(.63*u-.09*v)).astype("u1")

        data["left"] = textured(x, y)
        data["right"] = textured(x+20., y-.25)
        data["disp_q"][140:285, 196:380] = 1280
        data["conf"][140:285, 196:380] = 195
        data.flags.writeable = False
        rows = ps._rows((data,)*4)
        self.assertGreater(len(rows), 8)
        self.assertAlmostEqual(float(np.median(rows[:, 2])), .25, delta=.06)
        np.testing.assert_allclose(rows[:, 0]-rows[:, 3], 20.)

    def test_gray_to_face_and_held_reversal(self):
        # Isolate the slant predictor by supplying independent vertical
        # witnesses. The real row estimator is exercised separately above.
        before, after = stripes(), stripes(-1.)
        rows = plane()[-1]
        witnesses = np.column_stack((rows, rows[:, 0]-20.))
        with patch.object(ps, "_rows", return_value=witnesses) as probe:
            result = ps.diagnose((before,)*8, cuboid(), CAM)
            self.assertEqual(result["supported_faces"], 1, result)
            self.assertTrue(result["diagnostic_only"])
            self.assertFalse(result["geometry_changed"] or result["metric_authorized"])
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
            bad = ps.diagnose((before,)*4+(after,)*4, cuboid(), CAM)
            self.assertEqual(bad["status"], "rejected", bad)
            self.assertTrue(all(item is before for item in probe.call_args.args[0]))
        self.assertFalse(before.flags.writeable or after.flags.writeable)

    def test_flat_and_replaced_holdout_texture(self):
        flat, train = frame(), stripes()
        flat["disp_q"] = train["disp_q"]
        flat["conf"] = train["conf"]
        flat.flags.writeable = False
        rows = plane()[-1]
        with patch.object(ps, "_rows", return_value=np.column_stack((rows, rows[:, 0]-20.))):
            result = ps.diagnose((flat,)*8, cuboid(), CAM)
            self.assertEqual(result["faces"][0]["reason"], "flat_texture")
            result = ps.diagnose((train,)*4+(flat,)*4, cuboid(), CAM)
            self.assertEqual(result["faces"][0]["reason"], "unstable_held_texture")

    def test_order_statistic_is_a_trusted_original_code(self):
        burst = []
        for value, flag in ((1279, 195), (1281, 195), (3000, 195), (1240, 0)):
            f = frame()
            f["disp_q"][10, 10], f["conf"][10, 10] = value, flag
            f.flags.writeable = False
            burst.append(f)
        q, ok = ps._observed(burst)
        self.assertTrue(ok[10, 10])
        self.assertEqual(q[10, 10], 1281)
        self.assertFalse(ok[11, 11])

    def test_refusal_and_mutable_input(self):
        f = frame()
        with self.assertRaisesRegex(ValueError, "readonly_eight_pairs"):
            ps.diagnose((f,)*8, None, CAM)
        f.flags.writeable = False
        result = ps.diagnose((f,)*8, {}, CAM)
        self.assertEqual(result["reason"], "no_model")
        self.assertFalse(result["faces"])


if __name__ == "__main__":
    ps.cv2.setNumThreads(1)
    unittest.main(verbosity=2)
