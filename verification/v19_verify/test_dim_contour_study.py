"""Small deterministic synthetic checks only. No replay or I/O."""
import os
from pathlib import Path
import json
import sys
import unittest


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
        if (not api.GlobalMemoryStatusEx(ct.byref(mem)) or mem.memory[1] <= 1800*2**20
                or mem.memory[3] <= 4096*2**20):
            raise SystemExit("deferred: insufficient free memory")
        api.GetCurrentProcess.restype = ct.c_void_p
        api.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        api.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
        p = api.GetCurrentProcess()
        if not api.SetProcessAffinityMask(p, 1 << 4) or not api.SetPriorityClass(p, 0x0040):
            raise SystemExit("deferred: could not select CPU4 at low priority")


if __name__ == "__main__":
    _budget()

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"software/host_pc"))
import numpy as np
import dim_contour_study as study


CAM = dict(fx=600., fy=610., cx=319.5, cy=239.5, baseline_mm=30., d_cx=.375)


def _corners(angle=.055):
    cs, sn = np.cos(angle), np.sin(angle)
    spin = np.array([[cs, -sn, 0.], [sn, cs, 0.], [0., 0., 1.]])
    # A long side and a foreshortened side in the same field.
    p0 = np.array([0., 90., 750.])
    up = np.array([0., -180., 0.])
    ends = (np.array([-136., 0., 88.]), np.array([24., 0., 136.*24./88.]))
    feet = (p0, p0+ends[0], p0+ends[1], p0+ends[0]+ends[1])
    return np.array([v for f in feet for v in (f, f+up)])@spin.T


def _samples(p, edge, eye):
    points = p[[edge, edge+1]]-[eye*CAM["baseline_mm"], 0., 0.]
    u = CAM["cx"]+CAM["fx"]*points[:, 0]/points[:, 2]-eye*CAM["d_cx"]
    v = CAM["cy"]+CAM["fy"]*points[:, 1]/points[:, 2]
    y = np.arange(int(np.ceil(v[1])), int(np.floor(v[0]))+1)
    x = np.arange(int(u.min())-19, int(u.max())+21)
    line = np.interp(y, v[::-1], u[::-1])
    sign = np.sign(p[edge, 0]-p[0, 0])
    return (y[:, None], x), sign*(x-line[:, None])


def _sample_q6(frame, p, edge, xy, dist, depth):
    if depth == "absent":
        return
    y, x = xy
    normal = np.cross(p[edge]-p[0], p[1]-p[0])
    dot = (normal[0]*(x-CAM["cx"])/CAM["fx"] +
           normal[1]*(y-CAM["cy"])/CAM["fy"] + normal[2])
    plane = CAM["d_cx"]+CAM["fx"]*CAM["baseline_mm"]*dot/(p[0]@normal)
    end = CAM["d_cx"]+CAM["fx"]*CAM["baseline_mm"]/p[edge, 2]
    d = np.where(dist <= 0., plane, end-3.5)
    if depth == "printed":
        d = plane
    elif depth == "occluder":
        d[(abs(dist) < 3.) & (y > CAM["cy"])] = end+4.
    frame["disp_q"][xy] = np.rint(64.*d).astype("u2")
    frame["conf"][xy] = 0xd2 if depth == "excluded" else 0xc2


def _burst(*, angle=.055, shift=.5, amp=.3, depth="exit", pattern="step",
           seed=7319, other_shift=None):
    """Tiny independently rendered patches on otherwise empty VGA planes."""
    rng = np.random.default_rng(seed)
    p = _corners(angle)
    frames = tuple(np.zeros(study.SHAPE, study.DTYPE) for _ in range(32))
    for edge in (2, 4):
        for eye, name in enumerate(("left", "right")):
            xy, dist = _samples(p, edge, eye)
            y, x = xy
            dist -= other_shift if eye and other_shift is not None else shift
            if not eye:
                _sample_q6(frames[0], p, edge, xy, dist, depth)
            polarity = 1-2*eye
            # Independent renderer: a linear pixel ramp rather than tanh.
            step = np.clip(.5+dist/1.6, 0., 1.)
            if pattern == "stripe":
                step = np.clip(.5+(1.75-np.abs(dist)), 0., 1.)
            if pattern == "one_eye" and eye:
                step = 0.
            column = rng.integers(-4, 5, size=x.shape) + 8*(x > x.mean())
            illumination = 60.+column+(y % 9)-eye*6
            static = rng.normal(0., .33, size=dist.shape)
            for t, f in enumerate(frames):
                jitter = static if pattern == "fixed" else rng.normal(0., .33, size=dist.shape)
                exposure = int(7*np.sin(.22*t+.4*eye))
                sign = -polarity if pattern == "inverted" and t >= 16 else polarity
                radiance = illumination+exposure+sign*amp*step+jitter
                image = np.rint(radiance).astype("u1")
                f[name][xy] = image
                f["raw_"+name][xy] = image
                f["raw_"+name][0, 0] = t+eye+1
    for f in frames[1:]:
        f["disp_q"] = frames[0]["disp_q"]
        f["conf"] = frames[0]["conf"]
    if depth == "staggered":
        for edge in (2, 4):
            xy, dist = _samples(p, edge, 0)
            for t, f in enumerate(frames):
                # Separate five-of-eight majorities, only two actual pairs.
                enabled = np.where(dist <= shift, t % 8 < 5, t % 8 >= 3)
                f["conf"][xy] = np.where(enabled, 0xc2, 0)
    if pattern == "stale_rectified":
        for t, f in enumerate(frames[16:]):
            for name in ("left", "right"):
                f[name] = frames[t][name]
    for f in frames:
        f.flags.writeable = False
    return frames, p


def _run(**kw):
    frames, p = _burst(**kw)
    report = study.inspect(frames, CAM, p)
    return json.loads(json.dumps(report, allow_nan=False))


class DimContour(unittest.TestCase):
    def test_repeat_weak_two_independent_signs(self):
        for angle in (.055, -.043):
            result = _run(angle=angle)
            self.assertEqual(set(result), {"schema", "diagnostic_only", "edges"})
            self.assertTrue(result["diagnostic_only"])
            self.assertEqual(result["schema"], "dim-contour-1")
            self.assertEqual(set(result["edges"]), {"2-3", "4-5"})
            for edge in result["edges"].values():
                self.assertEqual(edge["status"], "supported_line", edge)
                self.assertGreaterEqual(min(edge["depth"]["paired_thirds"]), 2)
                for i, name in enumerate(("left", "right")):
                    eye = edge["eyes"][name]
                    self.assertEqual(eye["polarity"], 1-2*i)
                    self.assertEqual(eye["temporal_agreement"], 8)
                    a, b = eye["interval_px"]
                    self.assertGreaterEqual(a, -5.)
                    self.assertLessEqual(b, 5.)
                    self.assertLessEqual(b-a, 2.)
                    self.assertLessEqual(abs(eye["offset_px"]-.5), .5)
                    self.assertLessEqual(a, .5)
                    self.assertGreaterEqual(b, .5)

    def test_native_exit_or_counterevidence(self):
        for scene, status in (("printed", "continuation"), ("occluder", "occluder"),
                              ("absent", "photometric_only"), ("excluded", "photometric_only")):
            with self.subTest(depth=scene):
                for edge in _run(depth=scene, amp=2.)["edges"].values():
                    self.assertEqual(edge["status"], status, edge)

    def test_depth_must_coexist_in_one_exposure(self):
        for edge in _run(depth="staggered")["edges"].values():
            self.assertEqual(edge["status"], "photometric_only")
            self.assertGreater(edge["depth"]["interior_rows"], 0)
            self.assertGreater(edge["depth"]["far_rows"], 0)
            self.assertEqual(edge["depth"]["paired_rows"], 0)

    def test_sensor_column_and_frozen_appearance(self):
        for params, status in ((dict(angle=0., amp=5.), "column_degenerate"),
                               (dict(pattern="fixed", amp=4.), "no_temporal_dither"),
                               (dict(pattern="stale_rectified"), "repeated_local_pattern")):
            for edge in _run(**params)["edges"].values():
                self.assertEqual(edge["status"], "unresolved", edge)
                for eye in edge["eyes"].values():
                    self.assertEqual(eye["status"], status)

    def test_reject_unstable_or_ambiguous(self):
        for seed in (911, 912, 913):
            for edge in _run(amp=0., seed=seed)["edges"].values():
                self.assertNotEqual(edge["status"], "supported_line", edge)
        for pattern in ("stripe", "inverted", "one_eye"):
            with self.subTest(pattern=pattern):
                for edge in _run(amp=4., pattern=pattern)["edges"].values():
                    self.assertEqual(edge["status"],
                                     "single_eye" if pattern == "one_eye" else "unresolved", edge)

    def test_stereo_position_conflict(self):
        for edge in _run(amp=3., other_shift=-1.75)["edges"].values():
            self.assertEqual(edge["status"], "stereo_conflict", edge)
            self.assertNotIn("paired_rows", edge["depth"])

    def test_contract_before_estimation(self):
        frames, p = _burst()
        with self.assertRaisesRegex(ValueError, "immutable_vga32"):
            study.inspect(frames[:31], CAM, p)
        with self.assertRaisesRegex(ValueError, "immutable_vga32"):
            study.inspect(frames[:-1]+(frames[0][:, :-1],), CAM, p)
        with self.assertRaisesRegex(ValueError, "aliased_exposures"):
            study.inspect(frames[:-1]+(frames[0],), CAM, p)
        other = frames[0].copy()
        with self.assertRaisesRegex(ValueError, "immutable_vga32"):
            study.inspect(frames[:-1]+(other,), CAM, p)
        other["raw_left"][2, 2] += 1
        other.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "repeated_eye"):
            study.inspect(frames[:-1]+(other,), CAM, p)
        with self.assertRaisesRegex(ValueError, "invalid_camera"):
            study.inspect(frames, dict(CAM, baseline_mm=0.), p)
        broken = p.copy()
        broken[6, 1] += 1.
        with self.assertRaisesRegex(ValueError, "invalid_cuboid"):
            study.inspect(frames, CAM, broken)
        with self.assertRaisesRegex(ValueError, "invalid_points"):
            study.inspect(frames, CAM, p[:6])


if __name__ == "__main__":
    unittest.main()
