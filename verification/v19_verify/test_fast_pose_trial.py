"""No hardware, image files or installed native solver. Run as a script."""
import unittest

if __name__ == "__main__":
    from track_limits import restrict
    restrict()

from fast_pose_trial import MAX_ROWS, POSE, Plan, build, np, scene, synthetic


class FastPose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = build()

    def setUp(self):
        self.ref, self.args = synthetic(69, 151)
        self.plan = Plan(self.binary, self.ref)

    def same(self, ref, plan, args):
        expected = ref.step(*args)
        actual = plan.step(*args)
        np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-10)
        return actual

    def test_rows_and_tails(self):
        for n in (9, 10, 11, 12, 13, 29, 63, 128, 2378, 4097, MAX_ROWS):
            with self.subTest(rows=n):
                ref, args = synthetic(n, 274+n)
                self.same(ref, Plan(self.binary, ref), args)

    def test_new_or_mutated_jacobian(self):
        j, e, w = self.args
        original = self.same(self.ref, self.plan, self.args)
        j[:, 1] *= 3.
        new = self.same(self.ref, self.plan, self.args)
        self.assertGreater(np.max(abs(new-original)), 1.e-4)
        self.same(self.ref, self.plan, (j[:, ::-1].copy(), e, w))
        self.same(self.ref, self.plan, (j.copy(), e, w))

    def test_invalid_q6_is_not_substituted(self):
        j, e, w = self.args
        original = self.same(self.ref, self.plan, self.args)
        self.assertTrue((w == 0).any())
        e[w == 0] = -33.
        j[w == 0] *= 5.
        np.testing.assert_array_equal(original, self.same(self.ref, self.plan, self.args))

    def test_stale_calibration_is_rejected(self):
        for array in (self.ref.calibration, self.ref.engine.soft, self.ref.engine.reg, self.ref.orientation):
            old = array.flat[0]
            array.flat[0] = old + 1.
            with self.assertRaises(ValueError):
                self.plan.step(*self.args)
            array.flat[0] = old
        self.same(self.ref, self.plan, self.args)

    def test_gate_adjacent(self):
        ref, (j, e, w) = synthetic(9, 193)
        ref.calibration[:] = 0.
        ref.engine.reg = 1.e-9*np.eye(9)
        ref.orientation = ref.engine.reg[np.ix_(POSE, POSE)]
        j[:] = np.eye(9)
        w[:] = 1.
        plan = Plan(self.binary, ref)
        for k, limit in ((2, .31), (6, 3.), (7, 3.), (8, 3.)):
            for sign in (-1., 1.):
                for margin in (-1.e-6, 1.e-6):
                    e[:] = 0.
                    e[k] = sign*(limit+margin)
                    x = self.same(ref, plan, (j, e, w))
                    self.assertEqual(abs(x[2]) < .31 and np.max(abs(x[6:])) < 3., margin < 0.)

    def test_input_abi(self):
        j, e, w = self.args
        odd = np.ndarray(e.shape, buffer=bytearray(e.nbytes+1), dtype="f8", offset=1)
        for bad in ((j[:, 1:], e, w), (j.T, e, w), (np.asfortranarray(j), e, w),
                    (j, odd, w), (j, e[:, None], w), (j, e, w[:-1]), (j, e, w.astype("f")),
                    (j.tolist(), e, w), (j, [1.]*len(w), w)):
            with self.assertRaises(ValueError):
                self.plan.step(*bad)
        for n in (8, MAX_ROWS+1):
            with self.assertRaises(ValueError):
                Plan(self.binary, synthetic(n, 12)[0])
        self.ref.orientation[3, 2] += .25
        with self.assertRaises(ValueError):
            Plan(self.binary, self.ref)

    def test_nonfinite(self):
        for k, spot in ((0, (0, 1)), (0, (4, 6)), (0, (-1, 8)), (1, 0), (2, 3)):
            for value in (np.nan, -np.inf, np.inf):
                args = [a.copy() for a in self.args]
                args[k][spot] = value
                with self.assertRaises(ValueError):
                    self.plan.step(*args)
        for key in ("soft", "reg", "calibration", "jac"):
            ref, _ = synthetic(29, 9)
            getattr(ref if key == "calibration" else ref.engine, key).flat[0] = np.nan
            with self.assertRaises(ValueError):
                Plan(self.binary, ref)

    def test_degenerate_data_and_weights(self):
        j, e, w = self.args
        bad = j.copy()
        bad[:, 7] = j[:, 5]
        near = j.copy()
        near[:, 8] *= 1.e-15
        for matrix in (j*0., bad, near):
            with self.assertRaises(ValueError):
                self.plan.step(matrix, e, w)
        for weights in (w*0., -w, (np.arange(len(w)) < 8).astype(float)):
            with self.assertRaises(ValueError):
                self.plan.step(j, e, weights)
        e[5] = np.finfo(float).max
        with self.assertRaises(ValueError):
            self.plan.step(j, e, w)

    def test_regularizer_and_soft(self):
        for kind in ("nonsymmetric", "negative", "singular", "scale"):
            ref, args = synthetic(37, 14)
            if kind == "nonsymmetric":
                ref.engine.reg[0, 8] += .25
            elif kind == "negative":
                ref.engine.reg[2, 2] = -1.
            elif kind == "singular":
                ref.engine.reg[:] = 0.
            else:
                ref.engine.soft[0] = 0.
            ref.orientation = ref.engine.reg[np.ix_(POSE, POSE)]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                Plan(self.binary, ref).step(*args)

    def test_native_error_does_not_write(self):
        plan = self.plan
        bad = np.zeros_like(plan.columns)
        _, e, w = self.args
        output = np.full(9, 123.)
        for n, ptr in ((8, bad.ctypes.data), (MAX_ROWS+1, bad.ctypes.data),
                       (plan.n, None), (plan.n, bad.ctypes.data)):
            status = plan.solve(n, ptr, e.ctypes.data, w.ctypes.data, *plan.static, output.ctypes.data)
            self.assertNotEqual(status, 0)
            np.testing.assert_array_equal(output, np.full(9, 123.))

    def test_scene_current_evidence(self):
        _, _, cases, report = scene(self.binary)
        self.assertEqual({k:len(v) for k, v in cases.items()}, {"anchor":6, "reprojected":5})
        self.assertEqual(set(report["rejections"]),
                         {"right", "occlusion", "no_confidence", "no_depth", "nearer",
                          "local", "close_patch", "flat"})
        self.assertLess(max(report["max_difference"].values()), 1.e-7)


if __name__ == "__main__":
    unittest.main()
