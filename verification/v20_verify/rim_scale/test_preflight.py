"""All calculations use idealized cameras. No data sets or device state."""
import unittest

from preflight import np, lines, camera, plan, triangle, _burst, _jacobian, precision

THIN = (222., 49., 128.)
LARGE = (420., 210., 320.)


class Planning(unittest.TestCase):
    def test_full_derivative(self):
        # Reconstruct independently with perturbed lengths, centre, tilt and heading.
        cam = camera("vga", fx=613., fy=610., d_cx=.21)
        p, y = np.radians([14., 42.])
        direction = np.array([[1., 0., 0.], [0., np.cos(p), -np.sin(p)],
                              [0., np.sin(p), np.cos(p)]])
        center = np.array([19., 23., 1380.])
        size = np.array(LARGE)
        meta, view = _burst(cam, size, center, direction, np.degrees(y))
        self.assertEqual(meta["corners"], 6)
        points, _, _, _ = view
        j = _jacobian(view, cam, 1, False)

        def assemble(x):
            a, b, yaw = x[-5], x[-4], y+x[-2]
            rx = np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
            rz = np.array([[np.cos(b), -np.sin(b), 0.], [np.sin(b), np.cos(b), 0.], [0., 0., 1.]])
            axes = np.array([[0., -1., 0.], [np.cos(yaw), 0., np.sin(yaw)],
                             [-np.sin(yaw), 0., np.cos(yaw)]])
            sides = size*np.exp(x[:3])
            local = (lines.COEFFICIENTS-.5)*sides[[2, 0, 1]]@axes
            return center+x[3:6]+local@(rz@rx@direction).T

        ideal = assemble(np.zeros(j.shape[1]))
        keys = np.linalg.norm(points[:, None, :]-ideal, axis=2).argmin(1)
        np.testing.assert_allclose(ideal[keys], points, atol=1.e-10)

        def image(x):
            return lines.projection(assemble(x)[keys], cam).transpose(1, 0, 2).ravel()

        step = 1.e-6
        measured = np.column_stack([(image(h)-image(-h))/(2.*step)
                                    for h in step*np.eye(j.shape[1])])
        np.testing.assert_allclose(j, measured, atol=1.e-6, rtol=1.e-7)

    def test_common_shift_and_pivot(self):
        cam, size = camera("vga"), np.asarray(LARGE)
        center = np.array([15.2, 0., 2000.])
        burst = [_burst(cam, size, center, np.eye(3), a)[1] for a in (15., 40., 65.)]
        shared = precision(burst, cam, size)
        blocks = [_jacobian(b, cam, i, False) for i, b in enumerate(burst)]
        j = np.vstack(blocks)
        zero = np.zeros(len(j))
        zero[2::4] = -.2
        shifted = np.linalg.lstsq(j, zero, rcond=None)[0][:3]
        np.testing.assert_allclose(100.*shifted, shared["offset_pct"], atol=1.e-8)
        # Construct the worst lateral/forward displacements for the W axis,
        # independently from the complete unpartitioned inverse.
        inv = np.linalg.pinv(j)
        slip = np.zeros(len(j))
        lo = len(blocks[0])
        for b in blocks[1:]:
            effect = b[:, [3, 5]]
            unit = inv[1, lo:lo+len(b)] @ effect
            slip[lo:lo+len(b)] = effect @ (2.*unit/np.linalg.norm(unit))
            lo += len(b)
        direct = np.linalg.lstsq(j, slip, rcond=None)[0]
        self.assertAlmostEqual(100.*direct[1], shared["pivot_pct"][1], places=7)

    def test_equivalent_chords_do_not_create_physical_scale(self):
        t = triangle(2000., 275., (15., 40., 65.))
        self.assertTrue(t["one_direction_gap15"])
        self.assertAlmostEqual(t["chords_mm"][1], 4000.*np.sin(np.radians(25.)))
        self.assertGreater(t["area_mm2"], 0.)
        # The common principal point offset alone provides no metric baseline.
        degenerate = plan(camera("vga", baseline_mm=0., d_cx=.3), LARGE, 2000.)
        self.assertEqual(degenerate["fixed"], {"rank": 2})

    def test_same_front_face_hides_thickness(self):
        for heading in (0., 15.):
            result = plan(camera("vga"), THIN, 2000., angles=(heading,)*3)
            self.assertFalse(result["triangle"]["one_direction_gap15"])
            self.assertEqual(result["fixed"]["rank"], 2)
            self.assertEqual(result["free"]["rank"], 2)
        low = plan(camera("vga"), THIN, 3000.)
        self.assertEqual(low["free"]["rank"], 2)
        self.assertGreater(low["fixed"]["pivot_pct"][1], 10.)

    def test_direction_and_margin(self):
        a = plan(camera("hd"), LARGE, 2000.)
        b = plan(camera("hd"), LARGE, 2000., angles=(-15., -40., -65.))
        np.testing.assert_allclose(a["fixed"]["radius_mm"], b["fixed"]["radius_mm"], atol=1.e-8)
        self.assertTrue(b["triangle"]["one_direction_gap15"])
        self.assertFalse(triangle(2000., 275., (0., 35., -35.))["one_direction_gap15"])
        too_close = plan(camera("hd"), LARGE, 500.)
        self.assertNotIn("fixed", too_close)
        self.assertTrue(any(v["status"] == "clipped" for v in too_close["visits"]))
        far_lens = camera("vga", baseline_mm=400.)
        exceeded = plan(far_lens, LARGE, 2000.)
        self.assertTrue(any(v["status"] == "D96" for v in exceeded["visits"]))
        self.assertNotIn("fixed", exceeded)

    def test_nominal_uncertainty_and_scale(self):
        cam = camera("vga")
        a = plan(cam, LARGE, 2000.)
        b = plan(cam, LARGE, 2000., sigma=.5, offset=0., slip=0.)
        np.testing.assert_allclose(2.*a["fixed"]["radius_pct"], b["fixed"]["radius_pct"])
        np.testing.assert_allclose(b["fixed"]["offset_pct"], 0.)
        np.testing.assert_allclose(b["fixed"]["pivot_pct"], 0.)
        self.assertTrue(np.all(a["free"]["radius_pct"] >= a["fixed"]["radius_pct"]-1.e-8))
        self.assertTrue(np.all(a["fixed"]["offset_pct"] < 0.))

    def test_support_for_large_and_thin_boxes(self):
        thin = plan(camera("vga"), THIN, 2000.)
        box = plan(camera("vga"), LARGE, 2000.)
        count = lambda p: sum(v["faces"][1]["possible_patch"] for v in p["visits"])
        self.assertEqual(count(thin), 0)
        self.assertEqual(count(box), 2)
        self.assertLess(box["fixed"]["radius_pct"][1], thin["fixed"]["radius_pct"][1])
        self.assertLess(plan(camera("hd"), LARGE, 2000.)["fixed"]["radius_pct"][1],
                        box["fixed"]["radius_pct"][1])

    def test_invalid_inputs(self):
        for options in (dict(fx=0.), dict(cx=-1.), dict(baseline_mm=-3.)):
            with self.assertRaises(ValueError):
                camera("vga", **options)
        for options in (dict(angles=(5., 25.)), dict(angles=(15., 55., 123.)),
                        dict(pitch=np.nan), dict(sigma=0.), dict(slip=-2.)):
            with self.assertRaises(ValueError):
                plan(camera("vga"), LARGE, 2000., **options)


if __name__ == "__main__":
    unittest.main()
