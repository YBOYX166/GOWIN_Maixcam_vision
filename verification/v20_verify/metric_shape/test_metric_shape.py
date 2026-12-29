"""Analytic metric-fusion checks. No data files, baseline replay, or grades."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(ROOT/"software/host_pc"), str(ROOT/"verification/sim_python")]

import numpy as np
from geometry_v11 import measure
from geometry_v11.v20 import metric_shape as ms

CAM = dict(fx=620., fy=615., cx=320., cy=240., baseline_mm=30., d_cx=.1)
ABS = np.array([270.4, 119.9, 159.7])
SLOPE = np.array([269.5, 120.2, 160.5])


def model():
    a, b = np.radians([30., 13.])
    axes = np.array([[0., -1., 0.], [np.cos(a), 0., np.sin(a)], [-np.sin(a), 0., np.cos(a)]])
    axes = axes @ np.array([[1., 0., 0.], [0., np.cos(b), np.sin(b)], [0., -np.sin(b), np.cos(b)]])
    pose = ms.gram.Pose(np.array([8., 10., 1100.]), axes, np.array([160., 270., 120.]), CAM)
    return measure.geometry(pose.side[[1, 2, 0]], pose.points(), CAM)


class Fusion(unittest.TestCase):
    def setUp(self):
        self.graph = {"a": {"b", "c"}, "b": {"a", "c"}, "c": {"a", "b"}}
        anchor = model()
        self.row = dict(refine=anchor, cycles=1, choice=dict(slope="used", absolute="used"),
                        slope=ms.gram.support(anchor, SLOPE, CAM)[0],
                        absolute=ms.gram.support(anchor, ABS, CAM)[0])
        self.info = {k: {"absolute": np.diag(p).tolist()} for k, p in (
            ("a", [100., 4., 1.]), ("b", [80., 20., 1.]), ("c", [120., 5., 2.]))}

    def run_mode(self, mode):
        return ms.propose("a", self.graph, {"a": self.row}, self.info, CAM, mode)

    def test_uniform_and_reverse_have_opposite_invariants(self):
        self.info = {}  # The two unweighted controls require no precision fit.
        for mode, shape, target in (("uniform", ABS, SLOPE), ("reverse", SLOPE, ABS)):
            with self.subTest(mode=mode):
                out, shift = self.run_mode(mode)
                d = np.asarray(out["dims"])
                self.assertAlmostEqual(np.prod(d)/np.prod(target), 1., places=12)
                np.testing.assert_allclose(d/d[-1], shape/shape[-1], rtol=1.e-12)
                expected, move = ms.gram.support(self.row["refine"], d, CAM)
                np.testing.assert_allclose(out["corners"], expected["corners"], atol=1.e-10)
                self.assertAlmostEqual(shift, move, places=10)
                self.assertFalse(out.get("metric_authorized", False))

    def test_only_novel_directions_from_direct_triangles(self):
        # b and c both improve W relative to a. Compare them to a separately.
        # The fourth neighbour has no direct link to b or c and no vote.
        self.graph["a"].add("d")
        self.graph["d"] = {"a"}
        self.info["d"] = {"absolute": np.diag([1., 1., 1.e12])}
        out, _ = self.run_mode("precision")
        delta = np.log(out["dims"]/ABS)
        weight = 1./np.array([120., 21., 2.])
        moved = np.log(SLOPE/ABS).sum()
        np.testing.assert_allclose(delta, moved*weight/weight.sum(), atol=1.e-12)
        self.assertLess(abs(delta[0]), abs(delta[1]))
        self.assertLess(abs(delta[1]), abs(delta[2]))

    def test_correlated_precision_stationarity_and_minimal_cost(self):
        # Off-diagonal information can require a negative log offset on one
        # dimension. An absolute-value allocation or diagonal solve fails.
        p = np.array([[8., 2.5, 0.], [2.5, 1., 0.], [0., 0., 2.]])
        for k in self.info:
            self.info[k]["absolute"] = p if k == "a" else p*.5
        out, _ = self.run_mode("precision")
        d = np.log(out["dims"]/ABS)
        self.assertLess(d[0], 0.)
        self.assertAlmostEqual(d.sum(), np.log(SLOPE/ABS).sum(), places=12)
        np.testing.assert_allclose(p @ d, np.full(3, np.mean(p @ d)), atol=1.e-12)
        cost = d @ p @ d
        for tangent in ([1., -1., 0.], [0., -1., 1.], [1., 1., -2.]):
            alt = d + np.array(tangent)*.0001
            self.assertLess(cost, alt @ p @ alt)

    def test_both_arm_receipts_and_all_six_directions_required(self):
        for mode in ms.METHODS:
            for arm in ("slope", "absolute"):
                self.row["choice"][arm] = "fallback"
                with self.assertRaisesRegex(ValueError, "unreviewed_input"):
                    self.run_mode(mode)
                self.row["choice"][arm] = "used"
            for key, peers in self.graph.items():
                for neighbor in tuple(peers):
                    peers.remove(neighbor)
                    with self.assertRaisesRegex(ValueError, "no_direct_cycle"):
                        self.run_mode(mode)
                    peers.add(neighbor)

    def test_original_anchor_order_and_inputs_unchanged(self):
        anchor = self.row["refine"]
        anchor["corners"] = [anchor["corners"][i] for i in (0, 1, 4, 5, 2, 3, 6, 7)]
        before = deepcopy((self.row, self.graph, self.info))
        original = ms.gram.Pose.read(anchor["corners"], CAM)
        for mode in ms.METHODS:
            out, _ = self.run_mode(mode)
            actual = ms.gram.Pose.read(out["corners"], CAM)
            np.testing.assert_allclose(original.axes, actual.axes, atol=1.e-10)
            np.testing.assert_allclose(actual.side[[2, 1, 0]], out["dims"], atol=1.e-10)
        self.assertEqual(before, (self.row, self.graph, self.info))

    def test_bad_precision_never_falls_back_to_uniform(self):
        for p in (np.eye(2), np.diag([1., 0., 3.]), np.diag([1., 1., np.nan]),
                  [[1., 2., 0.], [0., 1., 0.], [0., 0., 1.]]):
            self.info["b"]["absolute"] = p
            with self.assertRaisesRegex(ValueError, "invalid_precision"):
                self.run_mode("precision")
        del self.info["b"]
        with self.assertRaisesRegex(ValueError, "missing_face_information"):
            self.run_mode("precision")

    def test_unphysical_spans_or_projection_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown_metric_shape_mode"):
            self.run_mode("best_per_group")
        self.row["absolute"]["dims"] = [120., 270., 160.]
        with self.assertRaisesRegex(ValueError, "invalid_spans"):
            self.run_mode("uniform")
        for arm in ("slope", "absolute"):
            self.row[arm]["dims"] = (ABS*1.2).tolist()
        with self.assertRaises(ValueError):
            self.run_mode("uniform")


if __name__ == "__main__":
    unittest.main()
