"""Only analytic, in-memory tests of sole_contact_study. No sensor or files."""
import os
import sys
import unittest

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "nt":
        import ctypes as ct
        kernel = ct.windll.kernel32
        kernel.GetCurrentProcess.restype = ct.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        kernel.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
        handle = kernel.GetCurrentProcess()
        if not kernel.SetProcessAffinityMask(handle, 1 << 5) or not kernel.SetPriorityClass(handle, 0x4000):
            raise SystemExit("No isolated low-priority CPU")

from test_solid_ray_study import cuboid, observations, cv2, np, lines
import sole_contact_study as sole

if __name__ == "__main__":
    cv2.setNumThreads(1)


def scene():
    return cuboid(620., .044, .38, .075, (125., 119., 257.))


def sample(**kwargs):
    pose = scene()
    ev, frames = observations(pose, **kwargs)
    ev.pool = np.stack([sum((f["disp_q"] != 0).astype("u1") for f in part)
                        for part in (frames, frames[:4], frames[4:])])
    return ev, frames, pose.cam, pose.points()[:6]


def example():
    pose = scene()
    chart = sole.Chart(pose.axes[0], pose.points()[0], pose.axes[1])
    return pose.cam, chart, pose.points()[2]


def profiles(case="opaque", sign=1.):
    cam, chart, end = example()
    v = lines.projection(end[None], cam)[0, 0, 1]
    y = int(v)+np.arange(-16, -2)
    x = sole._project(cam, chart, end, y)
    A, b = sole._warp(cam, chart, y)
    if case == "shadow":
        x[1] = A*x[0]+b
    if case == "occlusion":
        x[1] -= 2.7
    out = []
    xx = np.arange(640)
    for i in (0, 1):
        im = np.zeros((480, 640), "f")
        im[y] = 7.+123.*(.5+.5*np.tanh(.85*sign*(xx-x[i, :, None])))
        out.append(sole._profile([im]*4, y, np.round(x[i])+.7, sign, {}))
    return out


class Geometry(unittest.TestCase):
    def test_exact_roll_non_square_pixels(self):
        cam, chart, end = example()
        v = lines.projection(end[None], cam)[0, 0, 1]
        y = v+np.arange(-19, 7)
        x = sole._project(cam, chart, end, y)
        A, b = sole._warp(cam, chart, y)
        np.testing.assert_allclose(x[0]-(x[1]-b)/A, (v-y)*sole._slope(cam, chart, v), atol=1e-10)

    def test_independent_area_both_polarities(self):
        cam, chart, end = example()
        for sign in (1., -1.):
            fitted, _, _ = sole._wedge(profiles(sign=sign), cam, chart, {})
            np.testing.assert_allclose(fitted, end, atol=.1)

    def test_strong_ground_mark_and_occluder(self):
        cam, chart, _ = example()
        for mode in ("shadow", "occlusion"):
            with self.assertRaises(ValueError):
                sole._wedge(profiles(mode), cam, chart, {})

    def test_visible_corner(self):
        response = sole.open_one(*sample(texture=False))
        self.assertEqual(response["methods"]["sole"], "conditional_wedge", response)
        self.assertTrue(response["audit"]["diagnostic_only"])
        self.assertFalse(response["audit"]["metric"])

    def test_invisible_and_changed(self):
        for kwargs in (dict(blend=True, texture=False), dict(drift=True, texture=False),
                       dict(texture=True), dict(texture=False, shadow=True)):
            with self.subTest(options=kwargs):
                response = sole.open_one(*sample(**kwargs))
                self.assertNotEqual(response["methods"]["sole"], "conditional_wedge", response)

    def test_no_reused_burst_or_hidden_corner_dependency(self):
        ev, frames, cam, points = sample(texture=False)
        poison = np.vstack([points, np.full((2, 3), np.nan)])
        output = sole.open_one(ev, frames, cam, dict(corners=poison))
        self.assertEqual(output["methods"]["sole"], "conditional_wedge", output)
        stale = sole.open_one(ev, frames[::-1], cam, points)
        self.assertEqual(stale["methods"]["sole"], "unrelated_evidence")
        # Reversing the supplied order must not alter which physical end
        # has to demonstrate its own wedge.
        alt = sole.open_one(ev, frames, cam, points[[0, 1, 4, 5, 2, 3]])
        self.assertEqual(alt["methods"]["sole"], "conditional_wedge", alt)
        self.assertNotEqual(output["audit"]["short_bit"], alt["audit"]["short_bit"])

    def test_single_good_eye_and_frozen_area_do_not_certify(self):
        cam, chart, _ = example()
        data = profiles()
        data[1].usable[:] = False
        with self.assertRaisesRegex(ValueError, "insufficient_common_rows"):
            sole._wedge(data, cam, chart, {})
        data = profiles()
        A, b = sole._warp(cam, chart, data[0].y)
        data[1].edge[:] = A*(data[0].edge-3.)+b
        with self.assertRaisesRegex(ValueError, "ground_like_or_reversed"):
            sole._wedge(data, cam, chart, {})

    def test_nearer_return_cannot_be_called_a_dark_background(self):
        cam, chart, end = example()
        from types import SimpleNamespace
        # Adversarial dense near curtain. Existing RGB remains unchanged.
        ev = SimpleNamespace(med=np.full((3, 480, 640), 5000, "u2"),
                             pool=np.full((3, 480, 640), 4, "u1"),
                             pairs=np.ones((3, 480, 640), bool))
        with self.assertRaisesRegex(ValueError, "continued_or_occluded"):
            sole._exterior(ev, 1, cam, chart, end, 1., {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
