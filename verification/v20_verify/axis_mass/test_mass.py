"""In-memory fixed-tile experiments. No field frames or geometry engine needed."""
from dataclasses import replace
import json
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
from geometry_v11 import panels, support_profile
from geometry_v11.joint.bundle import Interior
from geometry_v11.v19 import refine
from geometry_v11.v20 import axis_mass

CAM = dict(fx=505.5, fy=521., cx=312.2, cy=245.5, d_cx=-.375)
X, Y = np.arange(80, 272, 32), 240


def fixture():
    med = np.full((480, 640), 512, "u2")
    valid = np.zeros_like(med, bool)
    valid[Y, X] = True
    uv = np.c_[X, np.full(len(X), Y)]
    rays = np.c_[panels.rays(uv, CAM), [0, 0, 0, 2, 2, 2]]
    data = Interior(np.zeros(3, int), rays, med[Y, X]/64.-CAM["d_cx"],
                    np.array([2., 2., 5., 3., 1., 7.]), (3, 0, 3))
    for a in (med, valid, rays, data.index, data.code, data.inverse_sigma):
        a.flags.writeable = False
    ev = SimpleNamespace(observed=(med, valid), eyes=(object(), object()))
    state = SimpleNamespace(evidence=ev, trace={}, chart=SimpleNamespace(cam=CAM),
                            proposal={"seed": True})
    return state, SimpleNamespace(data=data, groups=[object()])


def exposure(early, native):
    frame = np.zeros((480, 640), DTYPE)
    q, c = frame["disp_q"], frame["conf"]
    q.fill(512)
    c.fill(0xc3)
    # Code-valid on E97, but no axial witness. A neighbouring pixel with
    # strong support must never replace the chosen 7x7 representative.
    q[Y-4:Y+5, X[0]-4:X[0]+5] = 480
    q[Y, X[0]] = 512
    q[Y-4:Y+5, X[1]-4:X[1]+5] = 488 if early else 536
    q[Y-4:Y+5, X[2]-4:X[2]+5] = 512 if early else 537
    c[Y, X[3:]] = 0x43
    if native:
        c[:] = (c & 254) | support_profile.reference(q, c).astype("u1")
    frame.flags.writeable = False
    return frame


class FixedMass(unittest.TestCase):
    def test_jeffreys_information_with_empty_and_unsupported_faces(self):
        state, system = fixture()
        old = system.data
        for native in (False, True):
            frames = (exposure(True, native),)*4 + (exposure(False, native),)*4
            new, stats = axis_mass._redistribute(old, CAM, state.evidence, frames, native=native)
            json.dumps(stats, allow_nan=False)
            self.assertEqual(stats["vote_histogram"], [4, 0, 0, 0, 1, 0, 0, 0, 1])
            self.assertEqual((stats["tiles"], stats["original_gate"], stats["first_only"]),
                             (6, 1, 1))
            self.assertEqual(stats["support_source"],
                             "e98_verified_bit0" if native else "e97_reconstructed")
            np.testing.assert_allclose(stats["mass_before"], [33., 0., 59.])
            np.testing.assert_allclose(stats["mass_after"], [33., 0., 59.])
            prior = old.inverse_sigma**2
            info = new.inverse_sigma**2
            self.assertAlmostEqual(info[1]/info[0], 17.)
            self.assertAlmostEqual((info[2]/prior[2])/(info[0]/prior[0]), 9.)
            self.assertAlmostEqual(sum(info[:3]), 33.)
            self.assertTrue(np.all(info > 0.))
            np.testing.assert_array_equal(new.inverse_sigma[3:], old.inverse_sigma[3:])
            np.testing.assert_array_equal(old.inverse_sigma, [2., 2., 5., 3., 1., 7.])
            self.assertFalse(new.inverse_sigma.flags.writeable)
            self.assertFalse(np.shares_memory(old.inverse_sigma, new.inverse_sigma))
            for field in ("index", "ray", "code", "counts"):
                self.assertIs(getattr(new, field), getattr(old, field))

    def test_authentication_covers_whole_frame_and_source_is_explicit(self):
        state, system = fixture()
        f = exposure(True, True).copy()
        f["conf"][32, 32] ^= 1
        for frames, native, reason in (((f,)*8, True, "axis flag mismatch"),
                                       ((f,)*7, True, "eight_frames"),
                                       ((f,)*8, 1, "explicit_source"),
                                       ((f[:-1],)*8, False, "vga_burst")):
            with self.assertRaisesRegex(ValueError, reason):
                axis_mass._redistribute(system.data, CAM, state.evidence, frames, native=native)

    def test_disallow_reassignment_of_tile_or_q6(self):
        state, system = fixture()
        old = system.data
        duplicate = old.ray.copy()
        duplicate[0] = duplicate[1]
        off = old.ray.copy()
        off[0, 0] += .4/CAM["fx"]
        for data, reason in ((replace(old, ray=duplicate), "tile_layout"),
                             (replace(old, ray=off), "off_grid"),
                             (replace(old, code=old.code+1./64.), "tile_evidence")):
            with self.assertRaisesRegex(ValueError, reason):
                axis_mass._pixels(data, CAM, *state.evidence.observed)

    def test_real_vote_path_keeps_original_system_and_runs_correction(self):
        state, system = fixture()
        frames = (exposure(True, False),)*8
        ev, old = state.evidence, system.data
        uncorrected, checks = {"seed": False}, {"relevel": True}
        with patch.object(refine.slabs, "preparation", return_value=system) as prepare, \
             patch.object(refine, "_candidate", return_value=(uncorrected, checks)) as candidate, \
             patch.object(refine, "_correct", return_value=({"correct": True}, {})) as correct:
            result, stats = axis_mass.proposal(state, frames)
        prepare.assert_called_once_with(state.chart, ev.eyes, *ev.observed,
                                        state.proposal, photometry=False)
        trial, eyes = candidate.call_args.args
        self.assertIs(eyes, ev.eyes)
        self.assertIsNot(trial, system)
        self.assertIs(system.data, old)
        self.assertIs(trial.groups, system.groups)
        self.assertIsNot(trial.data, old)
        self.assertIs(trial.data.ray, old.ray)
        correct.assert_called_once_with(trial, eyes, uncorrected, checks)
        self.assertTrue(result["correct"] and result["review"]["applied"])
        self.assertEqual(result["review"]["path"], "relevel")
        self.assertEqual(stats["tiles"], 6)

    def test_six_fallback_and_failure_never_emit_a_seed(self):
        state, system = fixture()
        frames = (exposure(True, False),)*8
        with patch.object(refine.slabs, "preparation", return_value=system), \
             patch.object(refine, "_candidate", side_effect=ValueError("rotation")) as candidate, \
             patch.object(refine.static_review, "evaluate", return_value=({}, {})) as six, \
             patch.object(refine, "_correct", return_value=({}, {})) as correct:
            with patch.object(support_profile, "reference",
                              return_value=np.zeros((480, 640), bool)):
                result, stats = axis_mass.proposal(state, frames)
                self.assertEqual(result["review"]["path"], "six")
                self.assertEqual(stats["changed"], 0)
                self.assertIs(six.call_args.args[0], candidate.call_args.args[0])
                self.assertIs(correct.call_args.args[0], candidate.call_args.args[0])
                six.side_effect = ValueError("weak")
                with self.assertRaisesRegex(ValueError, "axis_mass_not_applied:weak"):
                    axis_mass.proposal(state, frames)
        state.trace["floor_observed"] = False
        with self.assertRaisesRegex(ValueError, "unobserved_floor"):
            axis_mass.proposal(state, frames)


if __name__ == "__main__":
    unittest.main()
