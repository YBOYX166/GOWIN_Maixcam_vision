"""Analytic native-Q6 planes only. No files, calibrated dimensions or engine."""
import json
import unittest

import numpy as np

if __package__:
    from . import phase
else:
    import phase


def grid():
    tap = np.array([8, 16, 24, 32])
    x = (48*np.arange(10)[:, None]+tap).ravel()
    y = (48*np.arange(7)[:, None]+tap).ravel()
    xx, yy = np.meshgrid(x, y)
    return xx.ravel(), yy.ravel()


def plane(amplitude, seed=7, outliers=False, alternate=False):
    x, y = grid()
    rng = np.random.default_rng(seed)
    p = 20.31+.0149*x-.0279*y if alternate else 11.42+.006*x+.0367*y
    q = p+amplitude*np.sin(2.*np.pi*p)+rng.normal(0., .003, len(p))
    if outliers:
        q[::43] += .62
    return x, y, np.rint(q*64.)/64.


class PhaseCheck(unittest.TestCase):
    def checked(self, result):
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["reason"], "ok")
        self.assertGreaterEqual(result["coverage"], 2.)
        self.assertEqual(len(result["folds"]), 2)
        return result

    def test_signed_amplitude_recovers_despite_sparse_bad_codes(self):
        for truth in (-.065, 0., .065):
            with self.subTest(truth=truth):
                result = self.checked(phase.fit(*plane(truth, outliers=True)))
                self.assertAlmostEqual(result["amplitude"], truth, delta=.008)
                self.assertLess(result["split_gap"], .015)
                self.assertEqual(result["blocks"], 70)
                self.assertEqual(result["n"], result["used"])

    def test_external_frozen_amplitude_vs_zero_wrong_sign_and_shuffled(self):
        training = self.checked(phase.fit(*plane(.075, seed=27, alternate=True)))
        a = training["amplitude"]
        samples = plane(.075, seed=52)
        good = self.checked(phase.hold(*samples, a))
        zero = self.checked(phase.hold(*samples, 0.))
        wrong = self.checked(phase.hold(*samples, -a))
        null = self.checked(phase.hold(*samples, a, salt=19))
        self.assertEqual(null, phase.hold(*samples, a, salt=19))
        self.assertEqual(zero["after"], zero["before"])
        self.assertEqual(zero["improved_blocks"]+zero["worsened_blocks"], 0)
        for test in (zero, wrong, null):
            self.assertEqual(test["before"], good["before"])
            self.assertEqual(test["coverage"], good["coverage"])
            self.assertLess(good["after"]["median"], test["after"]["median"]*.5)
        self.assertLess(good["after"]["p95"], good["before"]["p95"]*.6)
        self.assertGreater(wrong["after"]["median"], wrong["before"]["median"])
        self.assertGreater(good["improved_blocks"], good["blocks"]*.75)

    def test_held_pixels_do_not_predict_their_own_phase(self):
        x, y = grid()
        p = 11.+(x+3*y)/64.
        fold0 = (x//48+y//48) % 2 == 0
        q = p.copy()
        # The training fold is an exact plane. Only held pixels carry
        # the distortion, so the residual after correction is Q6 rounding
        # alone. Using sin(2*pi*q) instead would leave a larger error.
        q[fold0] += np.sin(2.*np.pi*p[fold0])/16.
        q = np.rint(q*64.)/64.
        check = self.checked(phase.hold(x, y, q, 1./16.))["folds"][0]
        self.assertLess(check["after"]["p95"], .003)
        self.assertGreater(check["before"]["p95"], .05)
        wrong = q-p-np.sin(2.*np.pi*q)/16.
        self.assertGreater(np.percentile(abs(wrong[fold0]), 95), .007)

    def test_reordering_repeated_addresses_and_excluded_guards(self):
        x, y, q = plane(-.06)
        for a in (x, y, q):
            a.flags.writeable = False
        report = self.checked(phase.fit(x, y, q, salt=17))
        repeat = np.r_[np.arange(len(x)), np.tile(np.arange(30), 8)]
        np.random.default_rng(5).shuffle(repeat)
        # Additional samples exactly on block boundaries are excluded.
        more = self.checked(phase.fit(np.r_[x[repeat], 48, 96],
                                      np.r_[y[repeat], 24, 72],
                                      np.r_[q[repeat], 91., 3.], salt=17))
        self.assertEqual(more["unique"], len(x)+2)
        for key in ("used", "coverage", "blocks", "amplitude", "folds"):
            self.assertEqual(more[key], report[key])

    def test_insufficient_span_and_integer_aliasing_are_distinct(self):
        x, y = grid()
        for q, why in ((np.rint(64.*(9.4+.002*x+.0009*y))/64., "insufficient_cycles"),
                       (12.+x/8., "insufficient_phase")):
            for result in (phase.fit(x, y, q), phase.hold(x, y, q, .05, salt=3)):
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], why)
                json.dumps(result, allow_nan=False)

    def test_collinear_or_sparse_points_give_no_amplitude(self):
        y = np.arange(8., 422., 6.)
        x = 2.*y+4.
        q = np.rint(64.*(10.+.03*y))/64.
        result = phase.fit(x, y, q)
        self.assertEqual(result["reason"], "degenerate_design")
        self.assertIsNone(result["amplitude"])
        self.assertEqual(phase.fit(x[:4], y[:4], q[:4])["reason"], "insufficient_points")

    def test_invalid_frozen_value_and_inputs_are_not_scored(self):
        x, y, q = plane(.04)
        for bad in (np.nan, np.inf, -.18, .18, None, True):
            report = phase.hold(x, y, q, bad)
            self.assertFalse(report["ok"])
            self.assertNotIn("after", report)
            json.dumps(report, allow_nan=False)
        self.assertEqual(phase.fit(x, y, q[:-1])["reason"], "sample_shape")
        self.assertEqual(phase.fit(x, y, q, salt=-1)["reason"], "invalid_salt")
        for v in (np.nan, 0., 96.):
            q[0] = v
            self.assertEqual(phase.fit(x, y, q)["reason"], "invalid_samples")


if __name__ == "__main__":
    unittest.main()
