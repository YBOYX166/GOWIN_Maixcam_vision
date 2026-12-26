"""Synthetic physics and rejection cases only. No archive, device or benchmark."""
import os
from pathlib import Path
import site
import sys
import unittest
import zlib


def _budget():
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    if os.name == "nt":
        import ctypes as ct

        class Memory(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("load", ct.c_uint32), ("memory", ct.c_uint64*7)]

        mem = Memory()
        mem.size = ct.sizeof(mem)
        api = ct.windll.kernel32
        if (not api.GlobalMemoryStatusEx(ct.byref(mem)) or mem.memory[1] <= 1.25*2**30
                or mem.memory[3] <= 3*2**30):
            raise SystemExit("deferred: insufficient free memory")
        api.GetCurrentProcess.restype = ct.c_void_p
        api.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        if not api.SetProcessAffinityMask(api.GetCurrentProcess(), 1 << 3):
            raise SystemExit("deferred: CPU3 unavailable")


if __name__ == "__main__":
    _budget()

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"software/host_pc"))
import numpy as np
# Match the station's -s environment, leaving its NumPy ahead of user OpenCV.
sys.path.append(site.getusersitepackages())
import cv2

import floor_rim_study as study
# Reuse the independent analytic two-eye renderer, never its solver outputs.
from test_solid_ray_study import biased, cuboid, fixture


def _simulate(true, *, tilt=0., **changes):
    state, frames, cam = fixture(true, nomination=biased(true, turn=tilt), **changes)
    # Even the ground seed is imperfect. Its measured replacement must come
    # from pixels outside the synthetic object's nominated silhouette.
    old = state.chart
    up = cv2.Rodrigues(np.array([.002, .001, -.001]))[0]@old.n
    state.chart = type(old)((up, 1.003*old.h), cam)
    return state, frames, cam


class FloorRim(unittest.TestCase):
    def test_rotations_and_scale(self):
        # In each case the seed overestimates H by 13%. Neither its corrected
        # value nor the analytic body enters predict() as an input.
        for yaw, scale, roll in ((.585, 1., .031), (.39, .78, -.043), (.81, 1.41, .009)):
            with self.subTest(yaw=yaw, scale=scale):
                true = cuboid(z=840.*scale, yaw=yaw, roll=roll,
                              lengths=tuple(scale*x for x in (131., 241., 156.)))
                trace = {}
                model = study.predict(*_simulate(true, tilt=.015), trace)
                self.assertIn("dims", model, trace)
                self._valid(model, true)
                expected = sorted(true.side[1:], reverse=True)+[true.side[0]]
                errors = (np.asarray(model["dims"])/expected-1.)*100.
                print(f"synthetic yaw={yaw}, scale={scale}, signed L/W/H % {errors.round(3)}")

    def _valid(self, model, true):
        self.assertIs(model["accuracy_verified"], False)
        expected = sorted(true.side[1:], reverse=True)+[true.side[0]]
        rel = abs(np.asarray(model["dims"])/expected-1.)
        self.assertLess(max(rel), .025, rel)
        self.assertLess(abs(model["volume_cm3"]*1000/np.prod(expected)-1.), .04)

    def test_shadow_and_print_do_not_extend_box(self):
        true = cuboid()
        for change in ("shadow", "printed"):
            with self.subTest(change=change):
                model = study.predict(*_simulate(true, **{change: True}), {})
                print(f"synthetic {change}: {model.get('reason', 'accepted')}")
                if "reason" not in model:
                    self._valid(model, true)

    def test_erased_edges_occlusion_and_motion(self):
        for change in ("empty", "hidden", "occlusion", "drift"):
            with self.subTest(change=change):
                model = study.predict(*_simulate(cuboid(), **{change: True}), {})
                self.assertEqual(set(model), {"reason"})
                if change == "occlusion":
                    self.assertEqual(model["reason"], "nearer_layer")

    def test_one_eye_cannot_supply_both_rims(self):
        state, frames, cam = _simulate(cuboid())
        for j, f in enumerate(frames):
            changed = f.copy()
            # The upper half of the right image lacks the complete roof.
            changed["right"][:260] = 100
            changed["raw_right"][:] = changed["right"]
            changed.flags.writeable = False
            frames[j] = changed
        state.evidence.items = (frames[-1], frames[3], frames[-1])
        trace = {}
        self.assertEqual(set(study.predict(state, frames, cam, trace)), {"reason"}, trace)

    def test_unobserved_floor_and_detached_frames(self):
        state, frames, cam = _simulate(cuboid())
        self.assertEqual(study.predict(None, frames, cam, {}), {"reason": "no_cold_nomination"})
        self.assertEqual(study.predict(state, frames[:7], cam, {}), {"reason": "read_only_vga_burst"})
        self.assertEqual(study.predict(state, frames[::-1], cam, {}), {"reason": "unrelated_evidence"})
        self.assertEqual(study.predict(state, frames, dict(cam, fx=1.), {}), {"reason": "unrelated_camera"})
        state.trace["floor_observed"] = False
        self.assertEqual(study.predict(state, frames, cam, {}), {"reason": "no_observed_ground"})
        state.trace["floor_observed"] = True
        state.evidence.pairs[1:].fill(False)
        self.assertEqual(study.predict(state, frames, cam, {}), {"reason": "floor_coverage"})

    def test_unchanged(self):
        state, frames, cam = _simulate(cuboid())
        before = repr((state.proposal, state.trace, cam)), [zlib.crc32(f) for f in frames]
        study.predict(state, frames, cam, {})
        self.assertEqual(before, (repr((state.proposal, state.trace, cam)), [zlib.crc32(f) for f in frames]))
        with self.assertRaisesRegex(ValueError, "private_diagnostics"):
            study.predict(state, frames, cam, state.trace)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    result = unittest.main(verbosity=2, exit=False)
    if os.name == "nt":
        import ctypes as ct

        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32), ("data", ct.c_size_t*8)]

        counters = Counters()
        counters.size = ct.sizeof(counters)
        query = ct.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ct.c_void_p, ct.POINTER(Counters), ct.c_uint32]
        if query(ct.windll.kernel32.GetCurrentProcess(), ct.byref(counters), counters.size):
            print(f"Peak working set {counters.data[0]/2**20:.1f} MiB")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
