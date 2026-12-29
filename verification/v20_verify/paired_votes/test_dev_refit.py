"""Small synthetic VGA maps, no captures, runtime engine or scoring inputs."""
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch
import json
import unittest

import numpy as np

if __package__:
    from . import dev_refit as job
else:
    import dev_refit as job


@dataclass(frozen=True)
class Initial:
    chart: object
    proposal: dict
    evidence: object


def fixture(cx=320., dc=1.):
    cam = dict(fx=500., fy=500., cx=cx, cy=240., d_cx=dc, baseline_mm=30.)
    corners = [[x, y, z] for z in (1000., 1100.)
               for x in (-40., 40.) for y in (-40., 40.)]
    med = np.full((480, 640), 320, np.uint16)
    valid = np.zeros_like(med, bool)
    ev = SimpleNamespace(eyes=(object(), object()), observed=(med, valid))
    seed = Initial(SimpleNamespace(cam=dict(cam)), {"corners": corners}, ev)
    return seed, cam, med, valid


class DevRefit(unittest.TestCase):
    def test_wide_not_near_and_witnesses_outside_query_window(self):
        state, cam, med, valid = fixture()
        x, y = 300, 240
        valid[y, x] = True
        # Each opposite pair needs one endpoint left of the query window
        # at both wide radii. Give the inner arm a different consensus.
        for r, code in ((2, 448), (4, 448), (8, 704), (12, 704)):
            for dy in (0, r, -r):
                for sign in (-1, 1):
                    i, j = y+sign*dy, x+sign*r
                    med[i, j], valid[i, j] = code, True
        med.flags.writeable = valid.flags.writeable = False
        original = med.copy()
        self.assertEqual([int(a[0]) for a in job.opposite.restore(med, valid, [x], [y])],
                         [448, 704, 320])
        candidate = {"review": {"applied": True}}
        stats = {}
        with patch.object(job, "_numerical", return_value=candidate) as solve:
            self.assertIs(job.propose(state, cam, stats), candidate)
        temporary, = solve.call_args.args
        changed, mask = temporary.evidence.observed
        self.assertIsNot(temporary, state)
        self.assertIs(temporary.proposal, state.proposal)
        self.assertIs(temporary.chart, state.chart)
        self.assertIs(temporary.evidence.eyes, state.evidence.eyes)
        self.assertIs(mask, valid)
        self.assertIs(state.evidence.observed[0], med)
        self.assertFalse(np.shares_memory(changed, med))
        self.assertFalse(changed.flags.writeable)
        self.assertEqual(changed[y, x], 704)
        np.testing.assert_array_equal(med, original)
        np.testing.assert_array_equal(changed[~valid], med[~valid])
        self.assertLess(stats["queried"], stats["original"])
        self.assertEqual(stats["changed"], int(np.count_nonzero(changed != med)))
        json.dumps(stats, allow_nan=False)

    def test_raw_right_limit_positive_depth_d96_and_holes(self):
        state, cam, med, valid = fixture(cx=25.)
        x = np.array([4, 10, 15, 16, 17, 20, 21, 22, 23])
        valid[240, x] = True
        codes = np.array([128, 0, 64, 65, 6144, 960, 1025, 65535, 320], "u2")
        stats = {}
        with patch.object(job.opposite, "restore", return_value=(None, codes, None)) as restore:
            changed, mask = job._substitute(state, cam, stats)
        np.testing.assert_array_equal(restore.call_args.args[2], x)
        expected = med.copy()
        expected[240, 16], expected[240, 20] = 65, 960
        np.testing.assert_array_equal(changed, expected)
        self.assertIs(mask, valid)
        self.assertEqual((stats["suggested"], stats["blocked"], stats["changed"]), (8, 6, 2))

    def test_unsigned_d96_and_negative_principal_point_offset(self):
        state, cam, med, valid = fixture(dc=-.5)
        valid[240, 300:304] = True
        codes = np.array([0, 1, 6143, 6144], "u2")
        with patch.object(job.opposite, "restore", return_value=(None, codes, None)):
            changed, _ = job._substitute(state, cam, {})
        np.testing.assert_array_equal(changed[240, 300:304], [320, 1, 6143, 320])

    def test_batch_reads_never_cascade_and_query_domain_is_limited(self):
        state, cam, med, valid = fixture()
        valid[:] = True
        sizes = []

        def mock_wide(q, good, x, y):
            self.assertIs(q, med)
            self.assertIs(good, valid)
            self.assertTrue((q == 320).all())
            self.assertTrue(0 < len(x) <= 1024)
            sizes.append(len(x))
            return None, np.full(len(x), 900, "u2"), None

        stats = {}
        with patch.object(job.opposite, "restore", side_effect=mock_wide):
            changed, _ = job._substitute(state, cam, stats)
        expected = med.copy()
        expected[217:264, 297:344] = 900
        np.testing.assert_array_equal(changed, expected)
        self.assertEqual(sizes, [1024, 1024, 161])
        self.assertEqual((stats["queried"], stats["batches"]), (47*47, 3))
        self.assertTrue((med == 320).all() and valid.all())

    def test_no_change_declines_before_numerical_proposal(self):
        state, cam, _, valid = fixture()
        valid[240, 10] = True
        with patch.object(job, "_numerical") as solve:
            for n in (0, 1):
                valid[240, 320] = bool(n)
                stats = {}
                with self.assertRaisesRegex(ValueError, "wide_no_change"):
                    job.propose(state, cam, stats)
                self.assertEqual((stats["queried"], stats["changed"]), (n, 0))
            solve.assert_not_called()

    def test_no_refine_fallback_and_camera_must_match(self):
        state, cam, _, valid = fixture()
        valid[240, 320] = True
        fake = (None, np.array([800], dtype=np.uint16), None)
        fallback = {"review": {"applied": False, "reason": "weak_fit"}}
        with patch.object(job.opposite, "restore", return_value=fake), patch.object(
                job, "_numerical", return_value=fallback) as solve:
            with self.assertRaisesRegex(ValueError, "wide_camera_mismatch"):
                job.propose(state, dict(cam, d_cx=-1.), {})
            solve.assert_not_called()
            with self.assertRaisesRegex(ValueError, "wide_not_applied:weak_fit"):
                job.propose(state, cam, {})
            solve.assert_called_once()


if __name__ == "__main__":
    unittest.main()
