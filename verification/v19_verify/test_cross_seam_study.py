"""In-memory stereo generated from pinhole rays. No recordings or native DLL."""
import os
import json
import unittest
from types import SimpleNamespace

if __name__ == "__main__":
    import threading
    deadline = threading.Timer(55., os._exit, (124,))
    deadline.daemon = True
    deadline.start()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "nt":
        import ctypes as ct
        kernel = ct.windll.kernel32
        kernel.GetCurrentProcess.restype = ct.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        kernel.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
        me = kernel.GetCurrentProcess()
        if not kernel.SetProcessAffinityMask(me, 1 << 5) or not kernel.SetPriorityClass(me, 0x4000):
            raise SystemExit("Need low priority on CPU 5")

from test_solid_ray_study import cuboid, observations, cv2, np
import cross_seam_study as seam

if __name__ == "__main__":
    cv2.setNumThreads(1)


def setup(*, yaw=.52, roll=.045, drift=False, blend=False):
    pose = cuboid(710., .042, yaw, roll, (144., 135., 249.))
    ev, frames = observations(pose, texture=False, drift=drift, blend=blend)
    # A planar point cloud emulates only the independent broad plane nominee.
    # No rendered size, polygon, orientation or corner goes to the solver.
    a = pose.axes[1]
    d = pose.points()[0]@a
    _, _, rays, pts = seam.flank_fast.rows(*ev.observed, pose.cam)
    # Ground can intersect an infinitely extended plane. Render the finite
    # nominee here, then pass the subsampled, Q6-supported face only.
    local = (pts-pose.points()[0])@pose.axes.T
    keep = ((abs(pts@a-d) < (5. if drift else 1.)) &
            (local[:, 0] >= 0.) & (local[:, 0] <= pose.side[0]) &
            (local[:, 2] >= 0.) & (local[:, 2] <= pose.side[2]))
    rays = rays[keep][::3]
    xyz = rays*(d/(rays@a))[:, None]
    wall = SimpleNamespace(normal=a, distance=d, sigma=.03, xyz=xyz)
    return ev, pose.cam, frames, wall


def shadow_scene(*, blend=False):
    """A second strong broad-only horizontal transition outside the object."""
    ev, cam, frames, wall = setup(blend=blend)
    p = seam._plane(ev, cam, wall)
    for eye, key in enumerate(("left", "right")):
        cx = cam["cx"]-eye*cam["d_cx"]
        y, x = np.indices((480, 640), dtype="f")
        ox = eye*cam["baseline_mm"]
        xx = (x-cx)/cam["fx"]
        yy = (y-cam["cy"])/cam["fy"]
        a = p.patch.normal
        z = (p.patch.distance-ox*a[0])/(xx*a[0]+yy*a[1]+a[2])
        along = (xx*z+ox)*p.b[0]+yy*z*p.b[1]+z*p.b[2]
        level = (xx*z+ox)*p.up[0]+yy*z*p.up[1]+z*p.up[2]
        # A stripe on a nearly featureless planar extension. In the
        # photometric test both transitions are nearly equally strong.
        use = (along > p.lo[0]) & (along < p.hi[0])
        t = (level-p.lo[1])/p.patch.scale
        use &= (t > -20.) & (t < 15.)
        gray = 137.-23.*np.clip(-.5-t, 0., 1.)+73.*np.clip(-7.-t, 0., 1.)
        image = cv2.GaussianBlur(gray, (5, 5), .8)
        for f in frames:
            f.flags.writeable = True
            f[key][use] = np.rint(image[use]).astype("u1")
            f.flags.writeable = False
        ev.eyes[eye][:] = np.rint(np.mean([f[key] for f in frames], axis=0))
    return ev, cam, frames, wall


class CrossSeam(unittest.TestCase):
    def test_native_control_and_comparison(self):
        args = setup()
        ev, cam, frames, wall = args
        seam.flank.contacts(ev, cam, wall)
        response = seam.contacts(*args)
        audit = response["audit"]
        self.assertEqual(audit["native"], "ok")
        self.assertEqual(response["methods"]["cross_seam"], "native_corroborated", response)
        self.assertFalse(audit["metric"])
        for name in ("foot", "cap"):
            edge = audit[name]
            self.assertTrue(edge["independent_region"])
            self.assertEqual(edge["accepted_lines"], 4)
            self.assertEqual(edge["unique"], 0)
            self.assertEqual(len(edge["peaks"][0]["fold_error_px"]), 4)
        self.assertTrue(all(not f.flags.writeable for f in frames))
        json.dumps(response, allow_nan=False)

    def test_shadow_does_not_override_ambiguous_control(self):
        args = shadow_scene()
        response = seam.contacts(*args)
        trace = response["audit"]
        self.assertEqual(trace["native"], "ambiguous_border", response)
        edge = trace["foot"]
        self.assertGreaterEqual(len(edge["peaks"]), 2)
        self.assertTrue(all(q["correction_chart_px"] is not None for q in edge["peaks"]))
        self.assertEqual(response["methods"]["cross_seam"], "independent_preference", response)
        self.assertEqual({q["agreement"] for q in edge["peaks"] if q["contender"]},
                         {"supported", "contradicted"})
        self.assertTrue(trace["diagnostic_only"])
        self.assertNotIn("box", response)

    def test_oblique_narrow_secondary(self):
        response = seam.contacts(*setup(yaw=.345))
        trace = response["audit"]
        self.assertEqual(trace["native"], "ok", response)
        self.assertTrue(trace["foot"]["independent_region"], response)
        self.assertEqual(trace["foot"]["accepted_lines"], 4, response)
        self.assertEqual(trace["foot"]["unique"], 0, response)

    def test_missing_side_cannot_resolve_a_shadow(self):
        response = seam.contacts(*shadow_scene(blend=True))
        self.assertEqual(response["audit"]["native"], "ambiguous_border", response)
        self.assertNotIn("unique", response["audit"]["foot"])
        self.assertEqual(response["methods"]["cross_seam"], "unresolved", response)

    def test_motion_and_missing_contrast(self):
        args = setup()
        zones = SimpleNamespace(excluded=np.ones((480, 640), bool))
        self.assertEqual(seam.contacts(*args, zones=zones)["methods"]["cross_seam"], "motion_at_object")
        response = seam.contacts(*setup(blend=True))
        self.assertNotIn(response["methods"]["cross_seam"],
                         ("native_corroborated", "independent_preference"), response)

    def test_stale_or_moved(self):
        ev, cam, frames, wall = setup()
        response = seam.contacts(ev, cam, frames[::-1], wall)
        self.assertEqual(response["methods"]["cross_seam"], "unrelated_evidence")
        moved = seam.contacts(*setup(drift=True))
        self.assertNotIn(moved["methods"]["cross_seam"],
                         ("native_corroborated", "independent_preference"))

    def test_extrapolation_uses_regression_midpoint(self):
        p = SimpleNamespace(lo=np.array([-100., -70.]), hi=np.array([180., 70.]),
                            lower=np.array([-109., -76.]), upper=np.array([171., 64.]),
                            mid=np.array([9., 6.]), patch=SimpleNamespace(
                                scale=1., normal=np.array([0., 0., 1.]), distance=500.),
                            b=np.array([1., 0., 0.]), up=np.array([0., -1., 0.]))
        peak = seam.Peak(0, -72., .02, .03, {})
        line = seam.Line(np.array([0., 500., -68.8]), np.zeros(3), -68.8, .15, 1)
        seam._compare(p, seam.Fold(-100., 25., 0.), [peak], [line]*4,
                      {"consistent": True, "independent_region": True})
        self.assertAlmostEqual(peak.report["correction_chart_px"], -2.8)
        self.assertLess(max(abs(t) for t in peak.report["fold_error_px"]), .001)
        self.assertEqual(peak.report["agreement"], "supported")

    def test_one_eye_one_half_missing(self):
        ev, cam, frames, wall = setup()
        p = seam._plane(ev, cam, wall)
        native = seam.flank.contacts(ev, cam, wall)
        # Erase only the right half-window's strip on the side. The original
        # broad optical support and native depth are unchanged.
        fold = seam.Fold(native.fold, 120., 0.)
        mask = [np.zeros((480, 640), "u1") for _ in (0, 1)]
        x, rows, *_ = seam._strip(p, fold, cam, 1, -1, mask, None, {})
        for frame in frames[4:]:
            frame.flags.writeable = True
            frame["right"][rows, x] = 50
            frame.flags.writeable = False
        report = {}
        lines = seam._observe(frames, cam, p, fold, -1, mask, None, report)
        self.assertEqual(len(lines), 3, report)
        self.assertFalse(report["consistent"])
        mask[1][:] = 1
        with self.assertRaisesRegex(ValueError, "front_overlap"):
            seam._strip(p, fold, cam, 1, -1, mask, None, {})

    def test_missing_and_competing_are_not_counterevidence(self):
        def choose(b):
            return seam._decide(dict(peaks=[dict(contender=True, index=0, agreement="supported"),
                                            dict(contender=True, index=1, agreement=b)]))
        for missing in ("inconclusive", "supported", "unavailable"):
            self.assertIsNone(choose(missing))
        self.assertEqual(choose("contradicted"), 0)


if __name__ == "__main__":
    if os.name == "nt":
        import atexit
        @atexit.register
        def report_memory():
            class Counter(ct.Structure):
                _fields_ = [("cb", ct.c_uint32), ("faults", ct.c_uint32),
                            ("peak", ct.c_size_t), ("other", ct.c_size_t*7)]
            counters = Counter()
            counters.cb = ct.sizeof(counters)
            if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(me), ct.byref(counters), counters.cb):
                print("Peak working set MiB", round(counters.peak/2**20, 1))
    unittest.main(verbosity=2)
