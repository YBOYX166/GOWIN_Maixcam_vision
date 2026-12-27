"""Physical invariants and adversarial input tests; no board or saved photos."""
import unittest
import hd_scene as simulator
from hd_scene import np, cv2, DTYPE
from geometry_v11 import field_corner, measure
from geometry_v11.optics import native
from geometry_v11.v20 import hd, hd_evidence, hd_walls
from udp_contest_v9 import reliable


def cuboid(scene):
    center, axes, _ = simulator.placement(scene)
    flags = ((np.arange(8)[:, None] & [2, 4, 1]) != 0).astype(float)
    spans = simulator.DIMS[scene.form]
    return dict(dims=list(spans), corners=(center + ((flags - .5) * spans) @ axes).tolist())


class TestHD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.scene = list(simulator.matrix(True))[1]
        cls.box = cuboid(cls.scene)
        cls.cam = simulator.camera("hd_crop")
        cls.data = tuple(simulator.frames(cls.scene, cls.cam))
        cls.q = cls.data[-1]["disp_q"]
        cls.valid = reliable(cls.q, cls.data[-1]["conf"])

    def test_calibration_and_both_eyes(self):
        cam, box = self.cam, self.box
        points = np.asarray(box["corners"])
        measured = measure.geometry(box["dims"], points, cam)
        d = np.subtract(measured["left"], measured["right"])[:, 0]
        np.testing.assert_allclose(d, cam["fx"] * cam["baseline_mm"] / points[:, 2] + cam["d_cx"])
        self.assertGreater(np.max(np.array(measured["left"])[:, 0]), 640.)
        legacy = {k: cam[k] for k in measure.PARAMS}
        with self.assertRaisesRegex(ValueError, "clipped_stereo"):
            measure.geometry(box["dims"], points, legacy)
        with self.assertRaisesRegex(ValueError, "incomplete_sensor_shape"):
            measure.geometry(box["dims"], points, dict(legacy, height=720))
        with self.assertRaisesRegex(ValueError, "clipped_stereo"):
            measure.geometry(box["dims"], points, cam, sensor=(640, 480))
        self.assertEqual(hd.reconstruct(self.data, legacy)[1]["reason"], "missing_calibration")
        self.assertEqual(hd.reconstruct(self.data, simulator.camera("vga"))[1]["reason"],
                         "calibration_shape")
        self.assertEqual(hd.reconstruct(self.data, dict(cam, baseline_mm=0.))[1]["reason"],
                         "invalid_calibration")
        self.assertEqual(hd.reconstruct(self.data, dict(cam, d_cx=float("nan")))[1]["reason"],
                         "invalid_calibration")
        missing = dict(cam)
        del missing["d_cx"]
        self.assertEqual(hd.reconstruct(self.data, missing)[1]["reason"], "missing_calibration")

    def test_chart_maps_are_native(self):
        normal = np.array([.06, -1., -.22])
        table = (normal / np.linalg.norm(normal), 295.)
        direct = field_corner.Chart(table, self.cam)
        hd_chart = hd_evidence.Chart(table, self.cam)
        for eye, key in enumerate(("left", "right")):
            im = self.data[0][key]
            for x in (np.linspace(-950., 950., 273), np.linspace(-750., 800., 500).reshape(25, 20)):
                y = 20. - x * .45
                a = 56. + x * .02
                a0, v0 = direct.sample(im, x, y, a, eye)
                a1, v1 = hd_chart.sample(im, x, y, a, eye)
                np.testing.assert_array_equal(a0, a1)
                np.testing.assert_array_equal(v0, v1)

    def test_no_manufactured_votes(self):
        if not native.connect():
            self.skipTest("verified native rays unavailable")
        ev = hd_evidence.evidence(self.data, {})
        # Probe both sides of every seam, including the 640-word packing
        # boundary. Temporal medians must always be actual frame codes.
        y, x = np.meshgrid([0, 20, 238, 239, 240, 241, 478, 479, 480, 481, 719],
                           [0, 210, 638, 639, 640, 641, 1032, 1279])
        for k, key in enumerate(("left", "right")):
            expected = np.rint(np.mean([f[key][y, x] for f in self.data], axis=0))
            np.testing.assert_array_equal(ev.eyes[k][y, x], expected)
        raw = np.array([f["disp_q"][y, x] for f in self.data])
        conf = np.array([f["conf"][y, x] for f in self.data])
        strong = reliable(raw, conf) & ((conf & 192) == 192)
        for slot, part in enumerate((slice(None), slice(0, 4), slice(4, 8))):
            valid = strong[part]
            coded = np.where(valid, raw[part], 65535)
            median = np.take_along_axis(np.sort(coded, axis=0), valid.sum(0)[None] // 2, axis=0)[0]
            np.testing.assert_array_equal(ev.med[slot, y, x], median)
            supporters = (abs(coded.astype(int) - median) <= 16).sum(0)
            np.testing.assert_array_equal(ev.pairs[slot, y, x],
                                          (supporters >= len(coded) // 2) & (median < 65535))
        near = abs(np.where(strong, raw, 65535).astype(int) - ev.med[0, y, x]) <= 24
        corroborated = near[:4].any(0) & near[4:].any(0) & (near.sum(0) >= 3)
        np.testing.assert_array_equal(ev.observed[1][y, x], corroborated & (ev.med[0, y, x] < 65535))

    def test_motion_layout_and_one_eye_replay(self):
        changed = self.data[0].copy()
        self.assertEqual(hd.reconstruct([changed, *self.data[1:]], self.cam)[1]["reason"],
                         "read_only_hd_burst")
        changed["raw_right"] = self.data[-1]["raw_right"]
        changed.flags.writeable = False
        self.assertEqual(hd.reconstruct([changed, *self.data[1:]], self.cam)[1]["reason"],
                         "repeated_eye")
        changed = self.data[0].copy()
        changed["raw_left"][90:140, 790:840] = 0
        changed.flags.writeable = False
        self.assertEqual(hd.reconstruct([changed, *self.data[1:]], self.cam)[1]["reason"],
                         "moved_surface")
        self.assertEqual(hd.reconstruct(self.data[:7], self.cam)[1]["reason"], "read_only_hd_burst")

    def test_raw_q6_gate(self):
        probe = hd.prepare_q6(self.cam, self.box)
        ok = probe(self.q, self.valid)
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(hd.check_q6(self.q, self.valid, self.cam, self.box), ok)
        self.assertGreaterEqual(len(ok["supported"]), 2)
        self.assertFalse(probe(self.q, np.zeros_like(self.valid))["ok"])
        self.assertFalse(probe(self.q, self.valid.astype("u1"))["ok"])
        self.assertFalse(probe(self.q[::2], self.valid[::2])["ok"])
        self.assertFalse(probe(self.q.astype(float), self.valid)["ok"])
        for code in (0, 6144, 65535):
            self.assertFalse(probe(np.full_like(self.q, code), np.ones_like(self.valid))["ok"])
        self.assertEqual(probe(self.q + 128, self.valid)["reason"], "q6_plane_conflict")
        mask = np.zeros_like(self.valid)
        picked = probe.faces[-1]
        mask[picked.y, picked.x] = self.valid[picked.y, picked.x]
        self.assertFalse(probe(self.q, mask)["ok"])

    def test_uncertain_floor_no_vga_index_alias(self):
        if not native.connect():
            self.skipTest("verified native rays unavailable")
        # An upright blank wall spans all 1280 pixels, with no floor.
        # The right/bottom cells must not alias the previous VGA row.
        shots = []
        for f in self.data:
            shot = f.copy()
            shot["disp_q"] = 1536
            shot["conf"] = 0xc2
            shot.flags.writeable = False
            shots.append(shot)
        ev = hd_evidence.evidence(shots, {})
        uv, _, _ = hd_walls.tiles(ev, self.cam)
        self.assertTrue((uv.max(axis=0) > [1260, 700]).all())
        self.assertEqual(len(np.unique(uv // 16, axis=0)), len(uv))
        model, audit = hd.reconstruct(shots, self.cam)
        self.assertIsNone(model)
        self.assertFalse(audit["floor_observed"])
        self.assertEqual(audit["reason"], "no_roof_band")

    def test_d96_vs_crop(self):
        # A small complete body can be unreachable despite being centred.
        p = np.asarray(self.box["corners"])
        point = p.mean(0)
        close = dict(corners=(point * .25 + (p - point) * .1).tolist())
        with self.assertRaisesRegex(ValueError, "outside_d96"):
            hd.prepare_q6(self.cam, close)
        clipped = dict(corners=(p + [620., 0., 0.]).tolist())
        with self.assertRaisesRegex(ValueError, "clipped_stereo"):
            hd.prepare_q6(self.cam, clipped)
        damaged = p.copy()
        damaged[1, 0] += 5.
        self.assertFalse(hd.check_q6(self.q, self.valid, self.cam, dict(corners=damaged))["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
