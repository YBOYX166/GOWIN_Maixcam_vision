"""Synthetic ray-vote and state-isolation tests. No DLL build or field input."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.path[:0] = [str(ROOT/"software/host_pc"), str(ROOT/"verification/sim_python")]

import numpy as np
from udp_contest_v9 import DTYPE
from geometry_v11 import support_profile
from geometry_v11.v19 import refine
from geometry_v11.v20 import axis_refit

Y = 240
X = np.arange(80, 400, 32)


def exposure(i, *, native):
    # All centers have median 384 and strong temporal support. Some have
    # dissonant +/-4 neighbours, so only the vertical axis agrees there.
    frame = np.zeros((480, 640), DTYPE)
    q, c = frame["disp_q"], frame["conf"]
    q.fill(384)
    c.fill(0xc3)
    for x, witnesses in zip(X, (range(8), range(4), range(4, 8), (0, 4),
                                (0, 1, 4), (0, 1, 4), (0, 1, 4), (), range(8), (0, 4, 5)),
                            strict=True):
        if i not in witnesses:
            q[Y-4:Y+5, x-4:x+5] = 360
            q[Y-4:Y+5, x] = 384
    # Original medians stay at 384. For X[4] the supported-only median
    # would be 370. Test both inclusive boundaries and the first excess.
    if i in (0, 1, 4):
        q[Y-4:Y+5, X[4]-4:X[4]+5] = {0:360, 1:370, 4:408}[i]
    if i == 4:
        q[Y-4:Y+5, X[5]-4:X[5]+5] = 409
        c[Y, X[6]] = 0x43  # Axially plausible, but not Strong.
    if native:
        frame["conf"] = (c & 254) | support_profile.reference(q, c).astype("u1")
    frame.flags.writeable = False
    return frame


def evidence():
    mask = np.zeros((480, 640), bool)
    mask[Y, X] = True
    mask[Y, X[8]] = False   # An existing veto cannot be undone by support.
    return SimpleNamespace(observed=(np.full(mask.shape, 384, "u2"), mask), eyes=(object(), object()))


@dataclass(frozen=True)
class Seed:
    evidence: object
    trace: dict
    proposal: dict


class AxisVotes(unittest.TestCase):
    def test_native_and_reconstructed_votes_match_without_replacing_median(self):
        ev = evidence()
        original = ev.observed[1].copy()
        for native in (False, True):
            with self.subTest(native=native):
                frames = tuple(exposure(i, native=native) for i in range(8))
                before = [sha256(f).digest() for f in frames]
                (q, keep), counts = axis_refit.filter_evidence(frames, ev, native=native)
                self.assertIs(q, ev.observed[0])
                self.assertEqual(int(q[Y, X[4]]), 384)
                self.assertEqual([sha256(f).digest() for f in frames], before)
                np.testing.assert_array_equal(ev.observed[1], original)
                self.assertFalse(keep.flags.writeable)
                self.assertFalse(np.shares_memory(keep, ev.observed[1]))
                with self.assertRaises(ValueError):
                    keep.flags.writeable = True
                np.testing.assert_array_equal(np.flatnonzero(keep[Y]), X[[0, 4, 9]])
                self.assertEqual(int(keep.sum()), 3)
                self.assertEqual((counts["original"], counts["kept"], counts["dropped"]), (9, 3, 6))
                self.assertEqual((counts["first_only"], counts["last_only"], counts["few"]), (3, 1, 2))
                self.assertEqual(counts["witnesses"], 8+4+4+2+3+2+2+0+3)
                self.assertEqual(counts["support_source"],
                                 "e98_verified_bit0" if native else "e97_reconstructed")
                del frames

    def test_one_invalid_e98_flag_rejects_whole_burst(self):
        first = exposure(0, native=True)
        changed = first.copy()
        changed["conf"][20, 20] ^= 1  # Outside every original witness.
        changed.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "axis flag mismatch"):
            axis_refit.filter_evidence((first,)*7+(changed,), evidence(), native=True)
        with self.assertRaisesRegex(ValueError, "eight_frames"):
            axis_refit.filter_evidence((first,)*7, evidence())

    def test_cannot_resurrect_unreliable_or_invalid_samples(self):
        f = exposure(0, native=False).copy()
        # All are close to their indicated median or have a plausible axial
        # neighbourhood, but none is a legal witness to the existing ray.
        f["conf"][Y, X[:3]] = [0xc1, 0xd3, 0x83]
        f["disp_q"][Y, X[3:6]] = [0, 65535, 6144]
        f.flags.writeable = False
        ev = evidence()
        ev.observed[0][Y, X[6:]] = [0, 65535, 0, 65535]
        (_, keep), counts = axis_refit.filter_evidence((f,)*8, ev)
        self.assertFalse(keep.any())
        self.assertEqual(counts["dropped"], counts["original"])

    def test_proposal_only_replaces_evidence_without_installation(self):
        ev = evidence()
        state = Seed(ev, {"floor_observed": True}, {"before": True})
        mask = ev.observed[1].copy()
        mask[Y, X[0]] = False
        mask.flags.writeable = False
        pair = (ev.observed[0], mask)
        result = {"review": {"applied": True}}
        with patch.object(refine, "propose", return_value=result) as invoke:
            self.assertIs(axis_refit.proposal(state, pair), result)
            invoke.assert_called_once()
            trial, = invoke.call_args.args
            self.assertIsNot(trial, state)
            self.assertIsNot(trial.evidence, ev)
            self.assertIs(trial.evidence.eyes, ev.eyes)
            self.assertIs(trial.evidence.observed, pair)
            self.assertIs(trial.proposal, state.proposal)
            self.assertIs(state.evidence, ev)
            self.assertTrue(ev.observed[1][Y, X[0]])
            self.assertEqual(state.trace, {"floor_observed": True})
        for fallback in ({}, {"review": {"applied": False, "reason": "unobserved_floor"}}):
            with patch.object(refine, "propose", return_value=fallback), \
                    self.assertRaisesRegex(ValueError, "axis_not_applied"):
                axis_refit.proposal(state, pair)
        inflated = np.ones_like(mask)
        inflated.flags.writeable = False
        for wrong in ((pair[0].copy(), mask), (pair[0], inflated), (pair[0], mask.copy())):
            with patch.object(refine, "propose") as invoke, \
                    self.assertRaisesRegex(ValueError, "axis_evidence_mismatch"):
                axis_refit.proposal(state, wrong)
            invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
