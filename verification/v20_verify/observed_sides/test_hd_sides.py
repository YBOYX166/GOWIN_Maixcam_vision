"""Small analytic tests. No experiment files, frames, labels or devices."""
import unittest
from unittest.mock import patch

if __package__:
    from . import hd_sides as s, score_hd_sides as score
else:
    import hd_sides as s
    import score_hd_sides as score

np = s.np
CAM = dict(width=1280, height=720, fx=1191., fy=1189., cx=637., cy=360.,
           d_cx=1.3, baseline_mm=30.4)


def example(i):
    order = [0, 2, 1] if i == 1 else [0, 1, 2]
    before = np.array([147., 165., 164.])[order]
    measured = np.array([145.+i, 162.+i, 167.+i])[order]
    center = np.array([i*19., 5., 2300.+i*40.])
    axes = np.array([[0., -1., 0.], [-.8, 0., .6], [.6, 0., .8]])[order]
    base = s._box(center+(s.opt.CORNERS*before) @ axes, CAM)
    updated = center+[0., 0., 35.]+(s.opt.CORNERS*measured) @ axes
    ratio = measured*np.cbrt(np.prod(before)/np.prod(measured))
    obs = dict(shape=ratio.tolist(), pose=updated.tolist(), tiles=[7, 5, 0], reason="ok")
    return base, obs


def control():
    return tuple(map(list, zip(*(example(i) for i in range(3)))))


def proof(ok):
    return dict(strict=ok, frames=[True, True, ok], reason="ok" if ok else "live_veto")


class ShapeArms(unittest.TestCase):
    def test_factorial_changes_preserve_axis_order_and_centre(self):
        bases, rows = control()
        stamp = s.token([bases, rows])
        arms, why = s.proposals(bases, rows, CAM)
        for i, models in enumerate(arms):
            ref = bases[i]
            self.assertEqual(set(why[i].values()), {"proposed"})
            for key in ("ratio", "scale", "joint", "shared_joint"):
                self.assertEqual(models[key]["method"], "walls")
                np.testing.assert_allclose(models[key]["xyz"], ref["xyz"], atol=1.e-8)
            self.assertAlmostEqual(models["ratio"]["volume_cm3"], ref["volume_cm3"])
            scales = s.lengths(models["scale"]["corners"])/s.lengths(ref["corners"])
            np.testing.assert_allclose(scales, scales[0])
            self.assertAlmostEqual(models["scale"]["volume_cm3"], models["joint"]["volume_cm3"])
            np.testing.assert_allclose(s.lengths(models["joint"]["corners"]), s.lengths(rows[i]["pose"]))
            self.assertAlmostEqual(models["native_pose"]["xyz"][2]-ref["xyz"][2], 35.)
            expected = [146., 168., 163.] if i == 1 else [146., 163., 168.]
            np.testing.assert_allclose(s.lengths(models["shared_joint"]["corners"]), expected)
        self.assertEqual(s.token([bases, rows]), stamp)

    def test_shape_survives_missing_q6_but_sharing_does_not(self):
        bases, rows = control()
        rows[1].update(pose=None, tiles=[], reason="missing_second_face")
        rows[2].update(shape=None, pose=None, tiles=[], reason="weak_edge")
        models, why = s.proposals(bases, rows, CAM)
        self.assertIsNotNone(models[1]["ratio"])
        self.assertIsNone(models[1]["scale"])
        self.assertEqual(why[1]["joint"], "missing_second_face")
        self.assertTrue(all(m["shared_joint"] is None for m in models))
        self.assertTrue(all(m is None for m in models[2].values()))

    def test_missing_and_spliced_observations_fail_closed(self):
        bases, rows = control()
        with self.assertRaisesRegex(RuntimeError, "three_stops"):
            s.proposals(bases, rows[:2], CAM)
        rows[0]["shape"][1:] = rows[0]["shape"][1:][::-1]
        with self.assertRaisesRegex(RuntimeError, "unbound_shape"):
            s.proposals(bases, rows, CAM)
        with self.assertRaisesRegex(RuntimeError, "still_only"):
            s.observe([None]*11, bases[0], CAM)

    def test_missing_edge_does_not_trigger_scale_or_fallback_optimization(self):
        base, _ = example(0)
        with patch.object(s.opt, "silhouette", side_effect=ValueError("weak_edge")), \
                patch.object(s.matchcheck, "_anchor") as anchor:
            row = s.observe([None]*8, base, CAM)
            self.assertIsNone(row["shape"])
            self.assertEqual(row["reason"], "weak_edge")
            anchor.assert_not_called()


class SealedScoring(unittest.TestCase):
    def test_prior_to_verification_no_labels_or_observations_opened(self):
        with patch.object(s.a, "digest", return_value="wrong"), patch.object(s.io, "read") as read:
            with self.assertRaisesRegex(RuntimeError, "prediction_digest"):
                score.verified("99", "claimed")
            read.assert_not_called()
        with patch.dict(s.sys.modules, {"assess":object()}):
            with self.assertRaisesRegex(RuntimeError, "prediction_only"):
                s.isolated()

    def test_all_or_none_shared_policy(self):
        checks = [dict.fromkeys(s.ARMS, proof(i != 1)) for i in range(3)]
        used = score.policies(checks)
        self.assertEqual([p["shared_joint"] for p in used], [False]*3)
        self.assertEqual([p["joint"] for p in used], [True, False, True])
        with self.assertRaisesRegex(RuntimeError, "invalid_tail"):
            score._proof(dict(strict=True, frames=[{}]*2))

    def test_missing_is_not_success_and_swaps_have_no_numerical_score(self):
        checks = [dict.fromkeys(s.ARMS, v) for v in (proof(True), proof(False), None)]
        poses = []
        for i, flags in enumerate(score.policies(checks)):
            trial = [2., 0., 0., 0., 0.] if i != 2 else None
            poses.append(dict(observed=True, scaled=False, cause="demo",
                              use_candidate=flags, static=dict.fromkeys(s.ARMS, "demo"),
                              checks=dict(checks[i], A=proof(True)),
                              errors_pct=dict(dict.fromkeys(s.ARMS, trial), A=[0.]*5)))
        groups = {str(i):dict(same=i < 5, poses=poses if i < 5 else
                              [dict(row, errors_pct={}) for row in poses],
                              limit_pct=2., wrong_merge=False, parent_accepted=False,
                              empty_proposed=False, empty_strict=False) for i in range(7)}
        total = score.aggregate(groups)
        self.assertEqual(total["A"]["frames"], 45)
        arm = total["arms"]["ratio"]
        self.assertEqual(arm["attempt"]["available"], 10)
        self.assertEqual(arm["attempt"]["five"], 0)  # equality fails a strict limit
        self.assertEqual(arm["attempt"]["frames_ok"], 25)
        self.assertEqual(arm["used"], 5)
        self.assertEqual(arm["after_fallback"]["five"], 10)
        self.assertEqual(total["arms"]["shared_joint"]["used"], 0)
        self.assertEqual(total["shared_groups"]["A"]["five_and_strict"], 5)
        self.assertEqual(total["shared_groups"]["shared_joint"]["five"], 0)
        self.assertEqual(total["shared_all_strict_on_swap"], 0)
        self.assertEqual((total["empty_groups"], total["swap_groups"]), (7, 2))
        with self.assertRaisesRegex(RuntimeError, "wrong_denominator"):
            score.aggregate(dict(list(groups.items())[:6]))


if __name__ == "__main__":
    unittest.main()
