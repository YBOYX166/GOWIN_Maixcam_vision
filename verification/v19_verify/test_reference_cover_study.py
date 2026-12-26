"""Small deterministic synthetic checks only. No replay or I/O."""
import os
from pathlib import Path
import site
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
        if (not api.GlobalMemoryStatusEx(ct.byref(mem)) or mem.memory[1] <= 1.25*2**30
                or mem.memory[3] <= 3*2**30):
            raise SystemExit("deferred: insufficient free memory")
        api.GetCurrentProcess.restype = ct.c_void_p
        api.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        api.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
        p = api.GetCurrentProcess()
        if not api.SetProcessAffinityMask(p, 1 << 4) or not api.SetPriorityClass(p, 0x4000):
            raise SystemExit("deferred: could not select CPU4 at low priority")


if __name__ == "__main__":
    _budget()

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"software/host_pc"))
import numpy as np
sys.path.append(site.getusersitepackages())
import cv2

from geometry_v11.joint import lines
from geometry_v11.optics.projective import Pose
from udp_contest_v9 import DTYPE
from test_solid_ray_study import cuboid, fixture
import reference_cover_study as study


def _tile(seed):
    rng = np.random.default_rng(seed)
    rand = rng.normal(size=(480, 640)).astype("f")
    # A continuous textured floor in an arbitrary virtual pinhole chart.
    return np.clip(128.+68.*cv2.GaussianBlur(rand, (5, 5), .8), 12., 245.)


def _ground(master, pose, distance, eye):
    """Translate the old sensor horizontally and intersect rays with the floor."""
    cam, up = pose.cam, pose.axes[0]
    o = distance+eye*cam["baseline_mm"]
    v, u = np.indices(master.shape, dtype="f")
    x = (u-cam["cx"]+eye*cam["d_cx"])/cam["fx"]
    y = (v-cam["cy"])/cam["fy"]
    iz = ((x*up[0]+y*up[1]+up[2])/(pose.points()[0]@up-o*up[0])).astype("f")
    xmap = (u+cam["fx"]*o*iz+eye*cam["d_cx"]).astype("f")
    im = cv2.remap(master, xmap, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    return im, iz*(cam["fx"]*cam["baseline_mm"])+cam["d_cx"]


def _empty(master, pose, shift):
    old = [_ground(master, pose, shift, eye) for eye in (0, 1)]
    rng = np.random.default_rng(712)
    frames = []
    for _ in range(8):
        f = np.empty((480, 640), DTYPE)
        for key, (im, _) in zip(("left", "right"), old, strict=True):
            f[key] = np.clip(np.rint(im+rng.standard_normal(im.shape, dtype="f")), 0., 255.)
            f["raw_"+key] = f[key]
        q = np.rint(64.*old[0][1])
        f["disp_q"] = np.where((q > 0) & (q < 6144), q, 0)
        f["conf"] = np.where(f["disp_q"] > 0, 194, 0)
        f.flags.writeable = False
        frames.append(f)
    return frames


def _scene(*, seed=91, shift=13., yaw=.49, scale=1., shadow=True, blank=False,
           offset_px=0., empty=False, lost_eye=False, erased=False, uniform=None):
    true = cuboid(z=840.*scale, yaw=yaw, lengths=tuple(scale*x for x in (148., 262., 171.)))
    # A displaced lower edge, not a displaced real object. Expected distance
    # below this edge is withheld from the experiment and checked afterward.
    offset = offset_px*true.center[2]/true.cam["fy"]
    guess = Pose(true.center+.5*offset*true.axes[0], true.axes.copy(),
                 true.side-[offset, 0., 0.], true.cam)
    state, frames, cam = fixture(true, nomination=guess, empty=empty)
    master = _tile(seed)
    if blank:
        master.fill(128.)
    ref = study.make_reference(_empty(master, true, shift), cam)
    for eye, key in enumerate(("left", "right")):
        im, _ = _ground(master, true, 0., eye)
        poly = cv2.convexHull(lines.projection(true.points(), cam)[eye].astype("f"))
        face = np.zeros(im.shape, "u1")
        cv2.fillConvexPoly(face, np.rint(poly*32.).astype("i"), 1, shift=5)
        if shadow:
            band = np.zeros_like(face)
            cv2.fillConvexPoly(band, np.rint(poly+[0., 19.]).astype("i"), 1)
            im[band != 0] *= .42
        if empty:
            face.fill(0)
        rng = np.random.default_rng(718+eye)
        for i, f in enumerate(frames):
            replacement = f.copy() if eye == 0 else f
            gray = np.where(face, f[key], im+rng.standard_normal(im.shape, dtype="f"))
            if uniform is not None:
                # Deliberately retain analytic foreground Q6 on the flat
                # surface. Valid depth alone must not prove optical erasure.
                gray[face > 0] = uniform
            if lost_eye and eye == 1:
                gray[face > 0] = 0.
            if erased and i >= 4:
                gray[face > 0] = 0.
            replacement[key] = np.clip(np.rint(gray), 0., 255.)
            replacement["raw_"+key] = replacement[key]
            if eye == 1:
                replacement.flags.writeable = False
            frames[i] = replacement
    state.evidence.items = frames[7], frames[3], frames[-1]
    state.evidence.eyes = study.registration.eyes(frames)
    return state, frames, cam, [ref], -offset


class Contact(unittest.TestCase):
    def test_shadows_rotation_and_extrinsic_shift(self):
        for yaw, scale, shift, bias in ((.49, 1., 13., 0.), (.65, .74, -8., 9.),
                                        (.31, 1.38, 7., -9.)):
            with self.subTest(yaw=yaw):
                state, frames, cam, refs, truth = _scene(yaw=yaw, scale=scale, shift=shift,
                                                         offset_px=bias)
                trace = {}
                out = study.predict(state, frames, cam, refs, trace)
                self.assertIn("contact_offset_mm", out, trace)
                lo, hi = out["contact_offset_mm"]
                print("synthetic contact mm", round(truth, 3), [round(lo, 3), round(hi, 3)],
                      out["stations"])
                self.assertTrue(lo <= truth <= hi)
                self.assertEqual(out["excludes_seed"], bool(bias))
                self.assertFalse(out["floor_conflict"])
                self.assertEqual(set(out) & {"dims", "points", "corners", "box"}, set())
                self.assertTrue(all(t["shadow_preserved"] > 0 for pair in trace["halves"]
                                    for t in pair))

    def test_unknown_does_not_mean_occluded(self):
        for change in ("empty", "blank", "lost_eye", "erased"):
            with self.subTest(change=change):
                state, frames, cam, refs, _ = _scene(**{change: True})
                self.assertEqual(set(study.predict(state, frames, cam, refs, {})), {"reason"})

    def test_uniform_panels_and_shadow(self):
        state, frames, cam, refs, _ = _scene(uniform=217.)
        trace = {}
        answer = study.predict(state, frames, cam, refs, trace)
        self.assertIn("contact_offset_mm", answer, trace)
        self.assertFalse(answer["excludes_seed"])
        self.assertFalse(answer["floor_conflict"])
        state, frames, cam, refs, _ = _scene(uniform=14.)
        self.assertIn("reason", study.predict(state, frames, cam, refs, {}))

    def test_conflicting_intervals_cannot_be_averaged(self):
        wall = study._Wall([0, 1, 2], None, None, None, 1., (0, 2))
        a = [(i, -3., 1.) for i in range(3)]
        b = [(i, 3., 5.) for i in range(3)]
        with self.assertRaisesRegex(ValueError, "inconsistent_contact"):
            study._combine([a, b], wall, {})

    def test_self_reference_and_wrong_camera(self):
        state, frames, cam, refs, _ = _scene()
        current = study.make_reference(frames, cam)
        for bank, reason in (([current], "self_reference"), ([], "empty_reference_bank"),
                             (2*refs, "overlapping_references")):
            self.assertEqual(study.predict(state, frames, cam, bank, {}), dict(reason=reason))
        self.assertEqual(study.predict(state, frames, dict(cam, fx=500.), refs, {}),
                         dict(reason="other_calibration"))
        self.assertEqual(study.predict(state, frames[::-1], cam, refs, {}),
                         dict(reason="unrelated_evidence"))

    def test_unrelated_texture(self):
        state, frames, cam, refs, _ = _scene()
        decoy = study.make_reference(_empty(_tile(148), cuboid(), 7.), cam)
        self.assertIn("reason", study.predict(state, frames, cam, [decoy], {}))
        self.assertEqual(study.predict(state, frames, cam, [decoy, *refs], {}),
                         study.predict(state, frames, cam, [*refs, decoy], {}))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    result = unittest.main(verbosity=2, exit=False)
    if os.name == "nt":
        import ctypes as ct

        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32), ("data", ct.c_size_t*8)]

        stats = Counters()
        stats.size = ct.sizeof(stats)
        query = ct.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ct.c_void_p, ct.POINTER(Counters), ct.c_uint32]
        if query(ct.windll.kernel32.GetCurrentProcess(), ct.byref(stats), stats.size):
            print(f"Peak working set {stats.data[0]/2**20:.1f} MiB")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
