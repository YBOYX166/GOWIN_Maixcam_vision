"""Ensure that repeated measurements can disprove a spurious top face."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import ROOT
from types import SimpleNamespace
import numpy as np, unittest
from geometry_v11.v20 import airspace as free
from geometry_v11.joint import lines


class TestRoof(unittest.TestCase):
    def setUp(self):
        self.cam = dict(
            width=320, height=192, fx=300.0, fy=300.0, cx=160.0, cy=96.0, baseline_mm=30.0, d_cx=0.0
        )
        # Left x right, y down. The proposed lid projects at row 83.
        c = np.array([-100.0, 60.0, 600.0]) + lines.COEFFICIENTS @ np.array(
            [[0.0, -85.0, 0.0], [200.0, 0.0, 0.0], [0.0, 0.0, 80.0]]
        )
        self.box = dict(corners=c, dims=[200.0, 80.0, 85.0])
        q = np.full((3, 192, 320), 960, "u2")
        self.ev = SimpleNamespace(med=q, pairs=np.zeros(q.shape, bool))

    def test_wall_above_lid(self):
        self.ev.pairs[:, 34:74, 128:192] = 1
        with self.assertRaisesRegex(ValueError, "occupied_above_lid"):
            free.verify(self.cam, self.box, self.ev)

    def test_no_fabrication(self):
        self.ev.pairs[:, 89:120, 128:192] = 1
        self.ev.pairs[:, 42, 174] = 1
        self.ev.pairs[2, 34:74, 128:192] = 1
        self.assertEqual(free.verify(self.cam, self.box, self.ev)["blocked_tiles"], 0)

    def test_wall_behind(self):
        self.ev.pairs[:, 34:74, 128:192] = 1
        self.ev.med[:] = 600
        self.assertEqual(free.verify(self.cam, self.box, self.ev)["blocked_tiles"], 0)

    def test_no_override(self):
        trace = dict(reason="ok", visibility="checked", accuracy_verified=False, used_reference=False)
        self.assertTrue(free.credible(self.box, trace, self.box))
        with self.assertRaisesRegex(ValueError, "unresolved_shape_change"):
            free.credible(self.box, trace, dict(dims=[200.0, 80.0, 160.0]))
        with self.assertRaisesRegex(ValueError, "unchecked_surface"):
            free.credible(self.box, dict(trace, visibility="rejected"), None)

    def test_above_lid_cannot_replace_measurement(self):
        from unittest.mock import patch
        from geometry_v11.v20 import joint_turns as jt, roof as branch

        cam = dict(
            width=1280,
            height=720,
            fx=1200.0,
            fy=1200.0,
            cx=640.0,
            cy=360.0,
            d_cx=0.0,
            baseline_mm=30.0,
        )
        base = dict(method="top", dims=[130.0, 85.0, 80.0])
        proposal = dict(method="top", dims=[130.0, 85.0, 16.0])
        info = dict(
            reason="ok",
            floor_observed=True,
            source="measured_floor",
            visibility="checked",
            accuracy_verified=False,
            used_reference=False,
            facets="ok",
        )
        with patch.object(jt.continuous, "reconstruct", return_value=(base, info)), patch.object(
            jt.envelope, "reconstruct", return_value=(None, {})
        ), patch.object(branch, "reconstruct", return_value=(proposal, info)), patch.object(
            jt.hd, "prepare_q6", return_value=True
        ):
            model, audit, options = jt.surface_candidates([], cam)
        self.assertIs(model, base)
        self.assertEqual(audit["surface_reason"], "unresolved_shape_change")
        self.assertEqual([o.name for o in options], ["primary"])


if __name__ == "__main__":
    unittest.main()
