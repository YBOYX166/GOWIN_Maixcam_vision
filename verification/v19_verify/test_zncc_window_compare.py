"""Aggregation and admission invariants, entirely synthetic."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import zncc_window_compare as w


def sample():
    folds = []
    for t in (0, 1):
        for p in (0, 1):
            errors = {k:dict(mae_px=.06 if k == "window" else .07) for k in w.DIRECTIONS}
            folds.append(dict(status="consistent", train_half=t, train_parity=p,
                              test_half=1-t, test_parity=1-p,
                              common=11-p, test_rows=11-p, train_rows=10+p,
                              training_window_cells=10+p, forward=errors, refit=errors))
    return dict(status="consistent", sites=90, rows=21, exposures=125, rejections={},
                validation=folds)


def entry(plane, status="admitted"):
    return dict(status=status, diagnosis=dict(planes={"floor":plane}))


class Aggregate(unittest.TestCase):
    def test_partition_not_scene_count(self):
        rows = [entry(sample()), entry(sample(), "refused"), dict(status="refused")]
        by = w.summarize(rows)
        self.assertEqual(by["bursts"], {"admitted":1, "refused":2})
        for key in ("no_box_floor", "floor"):
            self.assertEqual(by["planes"][key]["complete"], 1)
            self.assertAlmostEqual(by["planes"][key]["paired_gain_px"]["median"], .01)

    def test_weighted_holdout(self):
        plane = sample()
        p = plane["validation"][0]
        p["forward"] = dict(p["forward"], window={"mae_px":.48})
        got = w.pairs(plane)
        self.assertAlmostEqual(got["forward_window"], .06+.42*11/42)
        self.assertAlmostEqual(got["refit_window"], .06)

    def test_censor_entire_surface(self):
        for error in ("partial_support","sensor_mismatch","insufficient_validation"):
            a = sample()
            a["status"] = error
            self.assertIsNone(w.pairs(a))
            result = w.summarize([entry(a)])["planes"]["floor"]
            self.assertEqual(result["complete"], 0)
            self.assertNotIn("mean_mae_px", result)
        a = sample()
        a["validation"][-1]["status"] = "partial_support"
        self.assertIsNone(w.pairs(a))

    def test_no_overlap_or_repeated_folds(self):
        for change in (dict(common=1), dict(test_half=0), dict(train_parity=1, test_parity=0)):
            a = sample()
            a["validation"][0].update(change)
            with self.assertRaises(ValueError):
                w.pairs(a)

    def test_each_plane_gets_one_vote(self):
        a, b = sample(), sample()
        b["rows"] *= 40
        for row in b["validation"]:
            row["refit"] = dict(row["refit"], window={"mae_px":.09})
        result = w.summarize([entry(a), entry(b)])["planes"]["floor"]
        self.assertAlmostEqual(result["mean_mae_px"]["refit_window"], .075)
        self.assertEqual(result["improved_planes"], 1)

    def test_gradient_independent_of_render(self):
        plane = sample()
        plane["status"] = "insufficient_support"
        for a in plane["validation"]:
            a["status"] = "training_censored"
            a["gradient_pair"] = dict(status="available", common=a["test_rows"],
                                      center=dict(mae_px=.05), reverse=dict(mae_px=.06),
                                      gradient=dict(mae_px=.04), refit=dict(mae_px=.02))
        result = w.summarize([entry(plane)])["planes"]["floor"]
        self.assertEqual((result["gradient_complete"],result["complete"]), (1,0))
        self.assertEqual(result["gradient_better"],1)
        plane["validation"][0]["gradient_pair"]["status"] = "test_censored"
        self.assertIsNone(w.gradients(plane))

    def test_depth_motion_rejection_has_no_floor(self):
        def reject(frames, cam, **kw):
            kw["trace"].update(floor_observed=True, floor={}, motion=1.5)
            raise ValueError("moved_surface")
        fs = [SimpleNamespace(flags=SimpleNamespace(writeable=False))]*8
        cam = dict(fx=620., fy=620., cx=320., cy=240., d_cx=.4, baseline_mm=30.)
        with patch.object(w.acquire, "cold", side_effect=reject), patch.object(w.optical, "study") as calc:
            result = w.observe(fs, cam)
        calc.assert_not_called()
        self.assertEqual(result["status"], "refused")

    def test_normal_change_has_direction(self):
        a = dict(normal=[0., -1., 0.], h_mm=10.)
        b = dict(normal=[-1., -1., 0.], h_mm=5.)
        c = dict(normal=[0., 1., 0.], h_mm=20.)
        result = w.orientation(dict(center=a, window=b, gradient=c))
        self.assertNotIn("gradient", result)
        self.assertEqual(result["window"]["delta_h_mm"], -5.)
        self.assertAlmostEqual(result["window"]["angle_deg"], 45.)


if __name__ == "__main__":
    unittest.main()
