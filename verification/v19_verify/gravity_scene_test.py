"""Analytic vanishing rays and independent rendered-room checks. No FPGA input."""
import unittest

from dev_roll import cv2, np
import gravity_scene as s


CAM = dict(fx=563., fy=570., cx=326., cy=233., d_cx=.68)
HULL = np.array([[220., 133.], [417., 133.], [417., 319.], [220., 319.]])
BASE = dict(left=HULL, right=HULL)
MAPS = np.zeros((480, 640, 2), dtype="uint32")


def axes(p=.31, y=.37, r=.04):
    n = np.array([0., -np.cos(p), -np.sin(p)])
    x = np.array([np.cos(y), -np.sin(p)*np.sin(y), np.cos(p)*np.sin(y)])
    return np.array([n, x, np.cross(n, x)])@cv2.Rodrigues(np.array([0., 0., r]))[0].T


def project(v, centers, size, eye=0):
    loc = np.asarray(centers)
    principal = [CAM["cx"]-eye*CAM["d_cx"], CAM["cy"]]
    direction = v[:2]*[CAM["fx"], CAM["fy"]]+v[2]*(principal-loc)
    return loc[:, None]+s._unit(direction)[:, None]*np.array([-.5, .5])[:, None]*size


def room(p=.31, r=.04, eye=0):
    up, x, z = axes(p=p, r=r)
    poles = project(up, [[50, 214], [95, 213], [143, 216], [501, 220], [573, 217], [611, 211]],
                    251., eye)
    width = project(x, [[308, 60], [308, 108], [302, 347], [310, 421]], 251., eye)
    depth = project(z, [[83, 349], [162, 371], [415, 346], [551, 372]], 132., eye)
    return up, poles, width, depth


def scene(p=.31, r=.04, eye=0):
    _, v, w, z = room(p, r, eye)
    image = np.full((480, 640), 154, np.uint8)
    for a, b in np.vstack((v, w, z)):
        cv2.line(image, tuple(np.rint(a*16).astype(int)), tuple(np.rint(b*16).astype(int)),
                 87, 2, cv2.LINE_AA, 4)
    # Misleading tall high-contrast text strictly inside the exclusion mask.
    for x in range(250, 400, 11):
        cv2.line(image, (x, 142), (x-19, 305), 3, 3)
    return image


class SceneDirection(unittest.TestCase):
    def test_horizontal_intersection(self):
        up, _, w, z = room()
        gravity = s.gravity(np.vstack((w, z)), CAM, 0, {})
        self.assertEqual(gravity.kind, "horizon")
        self.assertLess(s._angle(gravity.unit, up), .01)

    def test_vertical_bundle(self):
        up, v, _, _ = room()
        gravity = s.gravity(v, CAM, 0, {})
        self.assertEqual(gravity.kind, "vertical")
        self.assertLess(s._angle(gravity.unit, up), .01)

    def test_no_horizon_from_single_vanishing_point(self):
        with self.assertRaisesRegex(ValueError, "no_room_orientation"):
            s.gravity(room()[2], CAM, 0, {})

    def test_repeated_fragment(self):
        v = room()[1]
        with self.assertRaisesRegex(ValueError, "few_unique_lines"):
            s.gravity(np.repeat(v[:2], 8, axis=0), CAM, 0, {})

    def test_render(self):
        for p, r in ((.31, .04), (.525, -.006), (.20, .09)):
            with self.subTest(p=p, r=r):
                left, right = scene(p, r), scene(p, r, 1)
                frames = [dict(left=left, right=right)]*8
                direction, _ = s.estimate(frames, CAM, MAPS, BASE, {})
                self.assertLess(s._angle(direction, room(p, r)[0]), .3)

    def test_no_text_leak(self):
        left, right = scene(), scene(eye=1)
        frames = [dict(left=left, right=right)]*8
        first, _ = s.estimate(frames, CAM, MAPS, BASE, {})
        left[140:301, 226:410] = 0
        right[140:301, 226:410] = 255
        second, _ = s.estimate(frames, CAM, MAPS, BASE, {})
        np.testing.assert_allclose(first, second, atol=1.e-12)

    def test_camera_conflict(self):
        frames = [dict(left=scene(.20), right=scene(.525, eye=1))]*8
        with self.assertRaisesRegex(ValueError, "inconsistent_gravity"):
            s.estimate(frames, CAM, MAPS, BASE, {})

    def test_empty(self):
        self.assertEqual(s.solve((), {}, None, {"reason": "no_initial_model"})[0],
                         {"reason": "no_box_exclusion"})


if __name__ == "__main__":
    unittest.main()
