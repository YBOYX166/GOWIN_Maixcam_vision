"""Low-memory analytic stereo controls. No recorded data or device access."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"continuity"), str(HERE.parents[2]/"software/host_pc")]
from analytic import CAM, make, np
from geometry_v11.v20 import floor_shift as guide, continuity, constrained


def case(**opts):
    source, eyes = make(**opts)
    return [s["model"] for s in source["seeds"]], eyes


def read(seeds, eyes):
    original = continuity.check(seeds, CAM, eyes)
    result = guide.diagnose(seeds, CAM, eyes)
    for k in ("accepted", "metric_authorized", "identity_verified"):
        if result[k] is not False:
            raise AssertionError(k)
    if "views" in result or "dims" in result:
        raise AssertionError("unexpected_measurement")
    return original["reason"], result


class Slide(unittest.TestCase):
    def test_jacobian(self):
        seeds, eyes = case(drift=9.)
        views = [guide.borders.estimate(s, CAM, pair) for s, pair in zip(seeds, eyes)]
        base = guide._State.start(views)
        tilted = base.update(np.linspace(-.004, .009, 15))
        error, jac = tilted.system(views, CAM)
        self.assertEqual(jac.shape, (len(error), 15))
        for i in range(15):
            step = np.eye(15)[i]*1.e-6
            plus = tilted.update(step).system(views, CAM)[0]
            minus = tilted.update(-step).system(views, CAM)[0]
            np.testing.assert_allclose((plus-minus)/(2.e-6), jac[:,i], atol=2.e-6, rtol=2.e-7)
        p0, p1, p2 = tilted.poses
        for p in (p1,p2):
            np.testing.assert_allclose(p.axes[2], p0.axes[2], atol=1.e-12)
            np.testing.assert_allclose(p.lengths, p0.lengths)
            self.assertAlmostEqual((p.center-p0.center)@p.axes[2], 0., 9)

    def test_translate(self):
        for drift in (0, 2, 5, -5, 10, -10):
            reason, hint = read(*case(drift=drift))
            if abs(drift) >= 5:
                self.assertEqual(reason, guide.PIVOT)
                self.assertEqual(hint["action"], "check_floor_mark")
                self.assertGreater(hint["first_order_margin_mm"], 0.)
            else:
                self.assertEqual(hint["action"], "no_hint")

    def test_order(self):
        models, pairs = case(drift=5.)
        for ix in permutations(range(3)):
            choice = guide.diagnose([models[i] for i in ix], CAM, [pairs[i] for i in ix])
            self.assertEqual(choice["action"], "check_floor_mark")

    def test_changed_or_unobservable(self):
        for options in (dict(kind="plain", drift=6.), dict(kind="repeat", drift=6.),
                        dict(changed="different", drift=10.), dict(scale=1.03),
                        dict(scale=1.03, drift=6.), dict(scale=1.05),
                        dict(height_scale=1.12), dict(uniform=1.25)):
            with self.subTest(options=options):
                _, hint = read(*case(**options))
                self.assertEqual(hint["action"], "no_hint")

    def test_visits_and_cancellation(self):
        seeds, eyes = case(drift=5.)
        obs = [SimpleNamespace(ordinary=True, initial=s, check=q) for s, q in zip(seeds, eyes)]
        payload = json.dumps(dict(cam=CAM, continuity=continuity.check(seeds, CAM, eyes))).encode()
        plan = constrained.Plan(payload, sha256(payload).hexdigest())
        advice = guide.before_release(plan, obs)
        review = dict(accepted=False, reason=guide.PIVOT, legacy_ok=True,
                      detail=dict(vetoes=[guide.PIVOT]))
        self.assertEqual(guide.guidance(advice, review)["action"], "check_floor_mark")
        for change in (dict(accepted=True), dict(reason="other"), dict(legacy_ok=False),
                       dict(detail=dict(vetoes=[guide.PIVOT, "live_veto"]))):
            self.assertIsNone(guide.guidance(advice, {**review, **change}))
        # Exercise the release order and diagnostic integration. Frozen
        # physics and LIVE verdicts are injected solely for this wiring check.
        from unittest.mock import patch
        from geometry_v11.v20.requested.book import CaptureBook
        from geometry_v11.v20.wire import Profile
        client = Profile(0x06000001, 1, 0x2520abba, True, ("127.0.0.1", 6160))
        book = CaptureBook(client, CAM, source="a"*64, grid_sha="b"*64, fast=True)
        book.visits = [(k, raw, (), {"visit_sha":str(k)}) for k, raw in enumerate(obs)]
        with patch.object(book.engine, "freeze", return_value=plan), \
                patch.object(constrained, "review", return_value=review.copy()):
            out = book.solve("extent", confirmed=True, same_support=True)
        self.assertEqual(out["retake"]["action"], "check_floor_mark")
        self.assertFalse(out["accepted"] or out["eligible"] or out["current"])
        self.assertNotIn("views", out)
        self.assertTrue(all(row[1] is None and not row[2] for row in book.visits))
        self.assertEqual(out["detail"], review["detail"])
        obs[0].ordinary = False
        self.assertIsNone(guide.before_release(plan, obs))
        with self.assertRaisesRegex(ValueError, "changed_plan"):
            guide.before_release(constrained.Plan(payload+b" ", plan.digest), obs)


if __name__ == "__main__":
    unittest.main()
