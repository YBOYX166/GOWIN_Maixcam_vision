"""Deterministic synthetic sensor and falsification tests for solid_ray_study.

No file I/O, dataset discovery, board, native DLL or texture libraries.
python -s -B verification/v19_verify/test_solid_ray_study.py
"""
import os
from pathlib import Path
import site
import sys
from types import SimpleNamespace
import unittest

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "nt":
        import ctypes as ct

        class Memory(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("load", ct.c_uint32),
                        ("total", ct.c_uint64), ("available", ct.c_uint64),
                        ("remaining", ct.c_uint64*5)]

        kernel = ct.windll.kernel32
        info = Memory()
        info.size = ct.sizeof(info)
        if (not kernel.GlobalMemoryStatusEx(ct.byref(info)) or
                info.available <= 1.1*2**30 or info.remaining[1] <= 3*2**30):
            raise SystemExit("deferred: insufficient free physical RAM or commit")
        kernel.GetCurrentProcess.restype = ct.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << 5):
            raise SystemExit(f"deferred: could not select a single CPU ({kernel.GetLastError()})")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"software/host_pc"))
import numpy as np
# Match the project's -s convention. Load NumPy from the active interpreter
# before exposing the local camera driver's OpenCV package, without .pths.
sys.path.append(site.getusersitepackages())
import cv2
from geometry_v11 import field_corner, measure
from geometry_v11.joint import lines
from geometry_v11.optics.projective import Pose
from udp_contest_v9 import DTYPE

import solid_ray_geometry as geo
import solid_ray_profile as rim
import solid_ray_study as study

if __name__ == "__main__":
    cv2.setNumThreads(1)


def cuboid(z=840., pitch=.435, yaw=.585, roll=.031, lengths=(131., 241., 156.)):
    cam = dict(fx=613., fy=606., cx=318.3, cy=232.9, d_cx=.31, baseline_mm=31.4)
    c, s = np.cos(pitch), np.sin(pitch)
    a, b = np.sin(yaw), np.cos(yaw)
    axes = np.array([[0., -c, -s], [a, -b*s, b*c], [-b, -a*s, a*c]])
    axes = axes@cv2.Rodrigues(np.array([0., 0., roll]))[0].T
    return Pose(np.array([14., 5., z]), axes, np.array(lengths), cam)


def biased(pose, offsets=(.13, .09, -.12), turn=.0):
    """Synthetic *nomination* only. One outer plane per dimension is wrong."""
    move = np.asarray(offsets)*pose.side
    return Pose(pose.center+move@pose.axes*.5,
                pose.axes@cv2.Rodrigues(pose.axes[0]*turn)[0].T, pose.side+move, pose.cam)


def render(pose, eye, texture=True, printed=False, empty=False, hidden=False, blend=False):
    """A polygon renderer independent of the solver's finite slab algorithm.
    Grey is integrated over signed edge distance, Q6 supplied at sensor
    sites only. Neither object ownership nor this renderer reaches fit().
    """
    cam = pose.cam
    shift = np.array([cam["cx"]-eye*cam["d_cx"], cam["cy"]])
    focal = np.array([cam["fx"], cam["fy"]])
    fb = cam["fx"]*cam["baseline_mm"]
    origin = np.array([eye*cam["baseline_mm"], 0., 0.])
    vertices = pose.points()
    rays = np.indices((480, 640), dtype="f")
    x, y = (rays[1]-float(shift[0]))/cam["fx"], (rays[0]-float(shift[1]))/cam["fy"]
    up = pose.axes[0]
    inverse_ground = (x*up[0]+y*up[1]+up[2])/((vertices[0]-origin)@up)
    d = (np.maximum(1./4890., inverse_ground)*fb).astype("f")
    air = 4. if blend else 187.
    light = np.full(d.shape, air, "f")
    if not empty:
        for axis in range(3):
            bit = 1 << axis
            a, b = [v for v in (1, 2, 4) if v != bit]
            normal = pose.axes[axis]
            delta = (origin-vertices[0])@normal
            if 0. <= delta <= pose.side[axis]:
                continue
            j = 0 if delta < 0. else bit
            quad = vertices[j+np.array([0, a, a+b, b])]-origin
            corners = shift+focal*quad[:, :2]/quad[:, 2:]
            lo = np.maximum(np.floor(corners.min(0)).astype(int)-3, 0)
            hi = np.minimum(np.ceil(corners.max(0)).astype(int)+4, [640, 480])
            sy = slice(lo[1], hi[1])
            sx = slice(lo[0], hi[0])
            v, u = np.ogrid[sy, sx]
            dist = np.full((len(v), u.size), np.inf)
            for p, q in zip(corners, np.roll(corners, -1, axis=0)):
                n = (q-p)[[1, 0]]*[-1., 1.]
                n *= np.sign(n@(corners.mean(0)-p))/np.linalg.norm(n)
                dist = np.minimum(dist, n[0]*(u-p[0])+n[1]*(v-p[1]))
            iy, ix = np.nonzero(dist > -.5)
            ix, iy = ix+lo[0], iy+lo[1]
            ray = np.c_[x[iy, ix], y[iy, ix], np.ones(len(iy))]
            z = ((vertices[j]-origin)@normal)/(ray@normal)
            local = (origin+z[:, None]*ray-vertices[0])@pose.axes.T
            q, r = local[:, a.bit_length()-1], local[:, b.bit_length()-1]
            paper = np.full(len(q), (104., 52., 137.)[axis])
            if texture:
                paper += (14.*np.sin(.454*q+.17*r)+18.*np.cos(.277*r-.538*q)+
                          16.*np.sin(.005*q*r))
            if blend and axis == 2:
                paper.fill(air)
            if printed:
                # A high-contrast false outline on both neighbouring faces.
                fold = pose.side[1]-local[:, 1]
                paper[(fold > 23.) & (fold < 33.)] = 12.
            alpha = np.clip(.5+dist[iy-lo[1], ix-lo[0]], 0., 1.)
            light[iy, ix] += (paper-air)*alpha
            hit = alpha > .5
            d[iy[hit], ix[hit]] = fb/z[hit]
    if hidden:
        light.fill(47.)
    return cv2.GaussianBlur(light, (7, 7), .87), d


def observations(pose, *, texture=True, printed=False, empty=False, hidden=False,
                 shadow=False, occlusion=False, drift=False, blend=False):
    kwargs = dict(texture=texture, printed=printed, empty=empty, hidden=hidden, blend=blend)
    left, disparity = render(pose, 0, **kwargs)
    right, other = render(pose, 1, **kwargs)
    fb = pose.cam["fx"]*pose.cam["baseline_mm"]
    if occlusion:
        # Coherent nearer foreground across a visible patch.
        middle = lines.projection(pose.points(), pose.cam)[0].mean(0).astype(int)
        x, y = middle
        disparity[y-29:y+29, x-22:x+22] = fb/(.63*pose.center[2])
    if shadow:
        # A second strong step beyond the bottom. It cannot create a true
        # extension through the independently observed floor.
        for im, uv in zip([left, right], lines.projection(pose.points(), pose.cam)):
            poly = cv2.convexHull(uv[::2].astype("f")).reshape(-1, 2)
            mask = np.zeros_like(im, "u1")
            cv2.fillConvexPoly(mask, np.rint(poly+[0., 17.]).astype("i"), 1)
            cv2.fillConvexPoly(mask, np.rint(poly).astype("i"), 0)
            im[mask > 0] *= .36
    d = disparity+pose.cam["d_cx"]
    y, x = np.indices(d.shape, dtype="i")
    right_x = np.rint(x-d).astype(int)
    smooth = cv2.dilate(d, np.ones((5, 5), "u1"))-cv2.erode(d, np.ones((5, 5), "u1"))
    shared = abs(other[y, np.clip(right_x, 0, 639)]-disparity) < .65
    if occlusion:
        shared |= (disparity > fb/(.7*pose.center[2]))
    ok = shared & (smooth < 1.6) & (right_x > 4) & (d < 95.)
    frames = []
    rng = np.random.default_rng(1077)
    for seq in range(8):
        f = np.empty((480, 640), DTYPE)
        for key, light, gain in (("left", left, 1.), ("right", right, .94)):
            gray = light*gain+1.5+rng.standard_normal(d.shape, dtype="f")*.75
            f[key] = np.clip(np.rint(gray), 0., 255.)
            f["raw_"+key] = f[key]
        change = .45 if drift and seq >= 4 else 0.
        code = np.rint((d+change)*64.+rng.standard_normal(d.shape, dtype="f")*1.25)
        usable = ok & (rng.random(d.shape, dtype="f") > .05)
        f["disp_q"] = np.where(usable, code, 0)
        f["conf"] = np.where(usable, 194, 0)
        f.flags.writeable = False
        frames.append(f)
    meds, pairs = [], []
    for batch in (frames, frames[:4], frames[4:]):
        q = np.stack([a["disp_q"] for a in batch])
        count = (q > 0).sum(0)
        q[q == 0] = 65535
        q.sort(axis=0)
        supported = count >= 3*len(batch)//4
        meds.append(np.where(supported, q[(len(batch)-1)//2], 0))
        pairs.append(supported)
    eyes = tuple(np.rint(np.mean([f[key] for f in frames], axis=0)).astype("u1")
                 for key in ("left", "right"))
    return SimpleNamespace(observed=(meds[0], pairs[0]), med=np.stack(meds),
                           pairs=np.stack(pairs), eyes=eyes,
                           items=(frames[7], frames[3], frames[7])), frames


def fixture(true, nomination=None, family="walls", **kwargs):
    """Construct the cold interface, exposing only the nominated solid.
    The measured chart is a synthetic extrinsic, independent of the biased
    nomination, just as it would come from support.fit on the current burst.
    """
    ev, frames = observations(true, **kwargs)
    pose = nomination if nomination is not None else biased(true)
    seed = measure.geometry(pose.side[[1, 2, 0]], pose.points(), pose.cam)
    chart = field_corner.Chart((true.axes[0], -true.points()[0]@true.axes[0]), true.cam)
    seed["method"] = family
    try:
        engine = study.current.Refit(chart, ev.eyes, *ev.observed, seed)
    except measure.NUMERIC:
        # Negative cases challenge the solver even with a stale nomination
        # that could not have passed the original cold detector.
        engine = SimpleNamespace(start=pose.points(), patch=SimpleNamespace(
            supported=(0, 1) if family == "top" else (1, 2)))
    state = SimpleNamespace(chart=chart, zones=None, evidence=ev, proposal=seed,
                            engine=engine, trace=dict(floor_observed=True))
    return state, frames, pose.cam


def solve(true, **kwargs):
    state, frames, cam = fixture(true, **kwargs)
    trace = {}
    box = study.candidates(state, frames, cam, trace)
    return box, trace


class Slabs(unittest.TestCase):
    def test_periodic_pattern_cannot_verify_transfer(self):
        cam = cuboid().cam
        x = np.arange(640, dtype=float)
        p = cam["fx"]*cam["baseline_mm"]/(12.-cam["d_cx"])
        xy = np.array([[260, 124], [268, 130], [275, 140], [279, 139]])
        rays = (xy-[cam["cx"], cam["cy"]])/[cam["fx"], cam["fy"]]
        for period in (3, 4, 5, 6, 8, 12):
            with self.subTest(period=period):
                left = np.tile(120.+50.*np.cos(x*(2*np.pi/period)), (480, 1)).astype("f")
                shot = geo.Shot((left, np.roll(left, -12, axis=1)), xy,
                                np.c_[rays, np.ones(4)], np.full(4, 12.-cam["d_cx"]),
                                np.ones(4, bool), np.arange(4))
                ok, bad = geo.texture(shot, np.arange(4), np.array([0., 0., 1.]), p, cam)
                self.assertFalse(ok.any() or bad.any())

    def test_true_interval_and_parallel_misses(self):
        direction = np.array([[0., 0., 1.], [.1, .2, 1.], [2., 0., 1.], [0., 0., -1.]])
        cuts = np.array([[-1., -1., 3.], [1., 1., 6.]])
        hit, z, face = geo.intersect(direction, cuts)
        np.testing.assert_array_equal(hit, [True, True, False, False])
        np.testing.assert_allclose(z[:2], 3.)
        np.testing.assert_array_equal(face, [2, 2, -1, -1])
        moved = geo.intersect(direction, cuts, np.array([3., 0., 0.]))
        self.assertFalse(moved[0].any())

    def test_indistinguishable_double_peak_is_not_a_vote(self):
        p = [rim.Peak(11., .45, .1, .4), rim.Peak(19., .44, .1, .4)]
        empty = SimpleNamespace(span=np.array([], int), near=np.zeros(0, bool),
                                free=np.zeros(0, bool), measured=np.zeros(0, bool),
                                distance=lambda s, end: np.zeros(0))
        with self.assertRaisesRegex(ValueError, "multiple_boundaries"):
            rim.choose((p, 1., [[empty], [empty]]), 1, 0, {})

    def test_nearer_layer_is_not_proof_of_empty_space(self):
        flag = np.ones(30, bool)
        zero = ~flag
        strip = SimpleNamespace(span=np.arange(30) % 6, near=zero, free=zero, measured=flag,
                                distance=lambda s, end: np.full(30, -12.))
        self.assertEqual(rim._cost(strip, 0., 1, 0), (0, 0.))
        strip.free = flag
        self.assertEqual(rim._cost(strip, 0., 1, 0)[0], 6)


class Sensors(unittest.TestCase):
    def assertFound(self, box, trace, truth, tol=.025):
        self.assertIn("dims", box, trace)
        expected = np.r_[np.sort(truth.side[1:])[::-1], truth.side[0]]
        self.assertLess(np.max(abs(np.asarray(box["dims"])/expected-1.)), tol, trace)

    def test_supported_facets_need_an_independent_floor(self):
        truth=cuboid()
        state, frames, cam=fixture(truth,family="facets")
        trace={}
        outputs=study.candidates(state,frames,cam,trace)
        for model in outputs.values():
            self.assertFound(model,trace,truth)
            self.assertEqual(model["method"],"facets")
        first=state.trace.get("floor_observed")
        self.assertTrue(first)
        state.trace["floor_observed"]=False
        refused=study.candidates(state,frames,cam,{})
        self.assertTrue(all(v=={"reason":"unobserved_floor"} for v in refused.values()))
        state.trace["floor_observed"]=True
        state.proposal["method"]="diagnostic_open_faces"
        refused=study.candidates(state,frames,cam,{})
        self.assertTrue(all(v=={"reason":"unknown_family"} for v in refused.values()))

    def test_reacquire_beyond_local_update_limits(self):
        truth = cuboid()
        seed = biased(truth)
        delta = lines.projection(seed.points(), truth.cam)-lines.projection(truth.points(), truth.cam)
        self.assertGreater(abs(delta).max(), 8.)
        self.assertGreater(max(abs(np.log(seed.side/truth.side))), np.log(1.08))
        state, frames, cam = fixture(truth, nomination=seed)
        self.assertIsInstance(state.engine, study.current.Refit)
        trace = {}
        box = study.candidates(state, frames, cam, trace)
        for item in box.values():
            self.assertFound(item, trace, truth)

    def test_unprinted_has_no_independent_transfer_claim(self):
        truth = cuboid()
        box, trace = solve(truth, texture=False)
        self.assertFound(box["rays"], trace, truth)
        self.assertEqual(box["transfer"], dict(reason="no_distinct_transfer"), trace)

    def test_both_halves_and_full_refusal(self):
        for key in ("empty", "hidden", "drift", "occlusion"):
            with self.subTest(case=key):
                box, trace = solve(cuboid(), **{key: True})
                self.assertTrue(all("reason" in v for v in box.values()), trace)

    def test_visible_roof_requires_a_measured_roof(self):
        truth = cuboid()
        state, frames, cam = fixture(truth, nomination=biased(truth, (0., .12, -.12)), family="top")
        self.assertIsInstance(state.engine, study.current.Refit)
        trace = {}
        box = study.candidates(state, frames, cam, trace)
        self.assertIn(0, trace["confirmed_faces"])
        for model in box.values():
            self.assertFound(model, trace, truth)
            self.assertEqual(model["method"], "top")
        del state, frames
        empty, _ = solve(truth, family="top", empty=True)
        self.assertTrue(all("reason" in v for v in empty.values()))

    def test_false_outline_cannot_silently_win(self):
        truth = cuboid()
        for condition in ("printed", "shadow"):
            with self.subTest(condition=condition):
                box, trace = solve(truth, **{condition: True})
                self.assertIn("reason", box["rays"], trace)
                if condition == "printed":
                    self.assertFound(box["transfer"], trace, truth)
                else:
                    self.assertIn("reason", box["transfer"], trace)

    def test_open_walls_are_not_a_measurement(self):
        # An almost-level rig with unequal left/right apparent narrow widths.
        truth = cuboid(620., .044, .38, .075, (125., 119., 257.))
        ev, frames = observations(truth)
        nominal = biased(truth, (.05, -.068, .06))
        trace = {}
        box = study.open_candidates(ev, frames, truth.cam, nominal.points()[:6], trace)
        self.assertLess(min(trace["open_wall"][1]["width_px"]), 21.)
        for item in box.values():
            self.assertIn("corners", item, trace)
            self.assertTrue(item["diagnostic_only"])
            self.assertFalse(item["floor_observed"])
            np.testing.assert_allclose(item["corners"], truth.points()[:6], atol=1.)
            self.assertFalse({"dims", "volume_cm3", "range_mm", "xyz"} & item.keys())
        del ev, frames
        # Give the algorithm even perfect depth on a dark unresolved side.
        # A completely missing outer boundary still disallows its endpoint.
        ev, frames = observations(truth, blend=True)
        trace = {}
        other = nominal.points()
        other[6:] = np.nan  # no evidence may be drawn from the unseen vertices
        box = study.open_candidates(ev, frames, truth.cam, dict(corners=other), trace)
        self.assertEqual(len(trace["open_edges"]), 7)
        self.assertTrue(all("reason" in v for v in box.values()), trace)

    def test_multiple_angular_sizes(self):
        # One stress example per angular size. These analytic observations
        # cannot validate a real camera, illumination or matcher.
        for params in ((510., .47, .52, .028, (108., 152., 95.)),
                       (1000., .30, .70, -.044, (160., 321., 190.)),
                       (2000., .23, .525, .012, (330., 510., 260.)),
                       (3000., .19, .65, .03, (280., 530., 290.))):
            with self.subTest(z=params[0]):
                truth = cuboid(*params)
                state, frames, cam = fixture(truth)
                self.assertIsInstance(state.engine, study.current.Refit)
                trace = {}
                box = study.candidates(state, frames, cam, trace)
                for item in box.values():
                    self.assertFound(item, trace, truth, tol=.01)
                del state, frames

    def test_camera_burst_and_seed_unchanged(self):
        import zlib
        true = cuboid()
        state, frames, cam = fixture(true)
        before = [zlib.crc32(f) for f in frames]
        original = repr((state.proposal, state.trace, cam))
        study.candidates(state, frames, cam, {})
        self.assertEqual(before, [zlib.crc32(f) for f in frames])
        self.assertEqual(original, repr((state.proposal, state.trace, cam)))
        with self.assertRaisesRegex(ValueError, "private_diagnostics"):
            study.candidates(state, frames, cam, state.trace)
        bad = study.candidates(state, frames, dict(cam, d_cx=0.), {})
        self.assertEqual(bad["rays"], dict(reason="unrelated_camera"))
        bad = study.candidates(state, frames[::-1], cam, {})
        self.assertEqual(bad["rays"], dict(reason="unrelated_evidence"))
        state.trace["floor_observed"] = False
        rejected = study.candidates(state, frames, cam, {})
        self.assertEqual(rejected["transfer"], dict(reason="unobserved_floor"))


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    if os.name == "nt":
        class Counters(ct.Structure):
            _fields_ = [("cb", ct.c_uint32), ("faults", ct.c_uint32), ("bytes", ct.c_size_t*8)]
        data = Counters()
        data.cb = ct.sizeof(data)
        query = ct.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ct.c_void_p, ct.POINTER(Counters), ct.c_uint32]
        if query(kernel.GetCurrentProcess(), ct.byref(data), data.cb):
            print(f"Peak working set {data.bytes[0]/2**20:.1f} MiB")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
