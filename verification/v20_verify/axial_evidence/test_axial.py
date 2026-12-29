"""Analytic VGA counterexamples. Everything is generated in memory."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.path[:0] = [str(ROOT/"software/host_pc"), str(ROOT/"verification/sim_python")]

import numpy as np
from udp_contest_v9 import DTYPE, reliable
from geometry_v11 import support_profile
from geometry_v11.v20 import axial_evidence as audit

CAM = dict(fx=600., fy=600., cx=320., cy=240., baseline_mm=30., d_cx=0.)


def cuboid(slope=0., width=1000., height=600.):
    # The front plane intersects the central ray at Z=3000 mm. Its disparity
    # is exactly 6 + (x-320)*slope/100 px under CAM, including at nonzero tilt.
    scale = np.hypot(1., slope)
    edges = np.array([[0., -height, 0.], [width/scale, 0., -slope*width/scale],
                      [400.*slope/scale, 0., 400./scale]])
    flags = (np.arange(8)[:, None] & [1, 2, 4]) > 0
    corners = [0., 0., 3000.] + (flags-[.5, .5, 0.]) @ edges
    return dict(corners=corners.tolist())


def image(q=384, *, native=False, conf=0xc3):
    f = np.zeros((480, 640), dtype=DTYPE)
    f["disp_q"] = q
    f["conf"] = conf
    if native:
        evidence = support_profile.reference(f["disp_q"], f["conf"])
        f["conf"] = (conf & 254) | evidence.astype("u1")
    f.flags.writeable = False
    return f


def stripes(axis, tilt=False):
    y, x = np.ogrid[:480, :640]
    q = 384 + (x-320 if tilt else 0)
    return q + 24*((x if axis == "column" else y) % 8 == 0)


def front(summary):
    return next(f for f in summary["faces"] if f["axis"] == 2 and f["side"] == 0)


class Evidence(unittest.TestCase):
    def test_no_rewrite_and_no_authority(self):
        model = cuboid()
        before = json.dumps(model)
        f = image()
        digest = sha256(f).digest()
        out = audit.diagnose((f,)*8, model, CAM)
        self.assertEqual(json.dumps(model), before)
        self.assertEqual(sha256(f).digest(), digest)
        self.assertFalse(f.flags.writeable)
        self.assertEqual(out["status"], "measured")
        self.assertTrue(out["diagnostic_only"])
        self.assertFalse(out["metric_authorized"] or out["accuracy_verified"])
        self.assertEqual(out["support_source"], "e97_reconstructed")
        face = front(out)
        self.assertEqual(face["supported"]["tiles"], 16)
        self.assertEqual(face["supported"]["pixels"], face["core_pixels"])
        self.assertEqual(face["unsupported"]["pixels"], 0)
        self.assertIsNone(face["unsupported"]["plane_median_px"])
        self.assertLess(face["supported"]["model_abs_p90_px"], 1.e-9)
        json.dumps(out, allow_nan=False)

    def test_e97_valid_bit_is_not_support_and_e98_must_agree(self):
        q = stripes("column")
        old, current = image(q), image(q, native=True)
        self.assertEqual(int(old["conf"][240, 320]), 0xc3)
        self.assertEqual(int(current["conf"][240, 320]), 0xc2)
        self.assertTrue(reliable(current["disp_q"], current["conf"])[240, 320])
        # Supported at x=321, but not on the stripe itself or halfway to its
        # neighbour. A median-only gap could be zero in the unsupported set.
        self.assertEqual(int(current["conf"][240, 321]), 0xc3)
        self.assertEqual(int(current["conf"][240, 324]), 0xc2)
        a = audit.diagnose((old,)*8, cuboid(), CAM)
        b = audit.diagnose((current,)*8, cuboid(), CAM, native=True)
        self.assertEqual(b["support_source"], "e98_verified_bit0")
        self.assertEqual(a["faces"], b["faces"])
        self.assertLess(a["eligible_axial_pixels"], a["eligible_pixels"])
        self.assertEqual(b["reason"], "repeated_axial_stripe")
        self.assertAlmostEqual(front(b)["unsupported"]["plane_abs_p90_px"], .375)
        self.assertLess(front(b)["supported"]["plane_abs_p90_px"], 1.e-8)
        with self.assertRaisesRegex(ValueError, "axis_flag_mismatch"):
            audit.diagnose((current,)*7+(old,), cuboid(), CAM, native=True)

    def test_true_tilt_and_stripes_with_same_tilt(self):
        model = cuboid(600./384.)
        smooth = image(384 + np.arange(640)-320)
        base = front(audit.diagnose((smooth,)*8, model, CAM))
        self.assertEqual(base["status"], "measured")
        self.assertAlmostEqual(base["plane"]["dx"], 1./64.)
        self.assertLess(base["supported"]["model_abs_p90_px"], 1.e-8)
        for axis in ("row", "column"):
            with self.subTest(axis=axis):
                f = image(stripes(axis, tilt=True))
                face = front(audit.diagnose((smooth,)*4+(f,)*4, model, CAM))
                self.assertEqual(face["plane"], base["plane"])
                self.assertEqual(face["status"], "inspect")
                self.assertEqual(face["stripe"]["axis"], axis)
                self.assertEqual(face["stripe"]["period_px"], 8)
                self.assertEqual(face["stripe"]["sign"], 1)
                self.assertGreater(face["repeated_pixels"], 0)

    def test_transient_not_classified_as_repeated(self):
        clean, disturbed = image(), image(stripes("row"))
        for count in (1, 2):
            f = (clean,)*(8-count)+(disturbed,)*count
            result = front(audit.diagnose(f, cuboid(), CAM))
            self.assertEqual(result["repeated_pixels"], 0)
            self.assertIsNone(result["stripe"])
            self.assertEqual(result["status"], "measured")

    def test_coherent_bias_must_survive_detrending(self):
        # A perfectly flat but displaced matching plane has zero trend residual.
        # The independent, unmodified-model residual must still report the error.
        f = image(408)
        face = front(audit.diagnose((f,)*8, cuboid(), CAM))
        self.assertEqual(face["reason"], "coherent_model_disagreement")
        self.assertAlmostEqual(face["supported"]["model_median_px"], .375)
        self.assertLess(face["supported"]["plane_abs_p90_px"], 1.e-8)

    def test_missing_coverage_and_unavailable_model(self):
        missing = image(65535, conf=0)
        out = audit.diagnose((missing,)*8, None, CAM)
        self.assertEqual((out["status"], out["faces"]), ("no_model", []))
        for f, model, reason in ((missing, cuboid(), "few_axial_rays"),
                                 (image(), cuboid(width=40.), "no_binocular_core")):
            report = audit.diagnose((f,)*8, model, CAM)
            self.assertEqual((report["status"], report["reason"]), ("insufficient", reason))
            json.dumps(report, allow_nan=False)

    def test_reject_bad_codes_writable_frames_and_broken_geometry(self):
        for f, reason in ((image(6144), "reserved_code"), (image().copy(), "readonly_vga")):
            with self.assertRaisesRegex(ValueError, reason):
                audit.diagnose((f,)*8, cuboid(), CAM)
        model = cuboid()
        model["corners"][7][0] += 10
        with self.assertRaisesRegex(ValueError, "nonrigid_cuboid"):
            audit.diagnose((image(),)*8, model, CAM)


if __name__ == "__main__":
    unittest.main()
