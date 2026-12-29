"""Tests for independent silhouette witnesses. No samples or precompiled model."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import compare_shape as subject
    from .test_compare_prints import report
    from .test_shape_witness import view
else:
    import compare_shape as subject
    from test_compare_prints import report
    from test_shape_witness import view

link, np = subject.panel_links, subject.np


def forecast(last, failed=False, links=(True, True, True)):
    a, b, cal = view()
    outlines = {1: (a,b), 2: view(yaw=55.)[:2], 3: view(ratios=last, yaw=70.)[:2]}
    if failed:
        outlines[2] = (np.zeros_like(a), np.zeros_like(b))
    matches = {k: {"faces":(0, 0)} for k, ok in zip(subject.PAIRS, links) if ok}
    with patch.object(link, "inspect_outline", return_value=(report(links), matches, outlines)):
        return subject.predict(None, None, cal, None)


def plan(face):
    tiles = tuple((u,v,7,7) for u in (0, 25) for v in (0, 25))
    points = tuple((x+3.,y+3.) for x,y,_,_ in tiles)
    m = link.p._Proposal(np.eye(3), np.zeros((4,2)), np.zeros(2), points, 0.)
    return SimpleNamespace(proven=frozenset(tiles), tiles=tiles, faces=face, models=(m,m))


class ShapeChecks(unittest.TestCase):
    def test_split_never_invents_a_match_or_fills_a_missing_rim(self):
        coarse = forecast((1.65, .8), links=(True, True, False))
        strip = forecast((1.65, .8), failed=True)
        paired = subject.split(coarse, strip)
        self.assertEqual(paired["panel"], coarse["panel"])
        self.assertEqual(paired["shapes"], strip["shapes"])
        self.assertEqual(paired["checks"][0]["status"], "inconclusive")
        self.assertEqual(paired["checks"][-1]["status"], "unmatched")
        self.assertFalse(paired["uncontradicted_cycle"])
        self.assertFalse(paired["metric_authorized"])
    def test_compatible_is_not_identified(self):
        record = forecast((1.65, .8))
        self.assertTrue(record["uncontradicted_cycle"], record)
        self.assertFalse(any(record[k] for k in ("identity_verified", "accuracy_verified", "metric_authorized")))
        bodies = [None]+[dict(dims=[80,165,100])]*3
        score = subject.grade(json.loads(json.dumps(record, allow_nan=False)), bodies)
        totals = subject.totals([score])
        self.assertEqual(totals["no_conflict"], 3)
        self.assertEqual(totals["worst_ratio_p50_p90"], [0.,0.])

    def test_shape_change_and_missing_support_are_distinct(self):
        changed = forecast((1.2, 1.2))
        uncertain = forecast((1.65, .8), failed=True)
        partial = forecast((1.65, .8), links=(True,False,True))
        for row in (changed, uncertain, partial):
            self.assertFalse(row["uncontradicted_cycle"])
        self.assertIn("conflict", [p["status"] for p in changed["checks"]])
        self.assertEqual([p["status"] for p in uncertain["checks"]].count("inconclusive"), 2)
        self.assertEqual(partial["checks"][1]["status"], "unmatched")

    def test_shared_panel_can_be_second_without_changing_its_mate(self):
        pools = {p: [(10., plan((0,0)))] for p in subject.PAIRS}
        pools[1,3] = [(12., plan((1,1))), (8., plan((0,0)))]
        result = link._coherent(pools)
        self.assertEqual(result[1,3].faces, (0,0))
        pools[1,3][0] = (12., plan((1,0)))
        self.assertIs(link._coherent(pools)[1,3], pools[1,3][0][1])

    def test_only_confirmed_centres_form_the_overlap(self):
        item = plan((0,0))
        with self.assertRaisesRegex(link.p._Insufficient, "small_panel_validation"):
            link._visible_transfer(item, set(item.tiles[:3]))
        m, _ = link._visible_transfer(item, item.proven)
        self.assertEqual(len(m.centers), 4)
        self.assertAlmostEqual(link.cv.contourArea(m.hull), 625.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
