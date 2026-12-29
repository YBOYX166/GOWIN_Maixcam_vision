"""Generated stationary stereo views exercise the production print matcher."""
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"software/host_pc"), str(ROOT/"verification/sim_python")]

import cv2
import numpy as np

from udp_contest_v9 import DTYPE
from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.optics.projective import Pose
from geometry_v11.v20 import face_information as fi
from geometry_v11.v20.registration import faces
from geometry_v11.v20.turn_compare import identity


CAM = dict(fx=615., fy=609., cx=320., cy=240., baseline_mm=30.4, d_cx=.23)
VIEWS = ((16., 780.), (36., 880.), (60., 960.))


def _image(quad, pattern):
    mark = np.full((45, 72), 162., np.float32)
    if pattern is not None:
        # Plain border provides measured silhouette edges. Texture ends
        # inside that border, so the two cues are physically distinct.
        mark[3:-3, 3:-3] = np.random.default_rng(pattern).uniform(76., 230., (39, 66))
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [71, 0], [71, 44], [0, 44]]), np.float32(quad))
    gray = cv2.warpPerspective(mark, transform, (640, 480), borderValue=24.)
    return np.rint(cv2.GaussianBlur(gray, (0, 0), .75)).astype(np.uint8)


def _shot(index, *, stamp=None, pattern=38, wrong_held=False):
    degrees, z = VIEWS[index]
    a = np.radians(degrees)
    axes = np.array([[0., -1., 0.], [np.cos(a), 0., np.sin(a)],
                     [-np.sin(a), 0., np.cos(a)]])
    pose = Pose(np.array([12., 4., z]), axes, np.array([162., 260., 105.]), CAM)
    vertices = pose.points()
    model = measure.geometry([260., 105., 162.], vertices, CAM)
    quad = lines.projection(vertices, CAM)[:, [1, 3, 2, 0]]
    raw = np.zeros((8, 480, 640), DTYPE)
    for eye, key in enumerate(("left", "right")):
        raw[key] = _image(quad[eye], pattern)
        if eye and wrong_held:
            raw[key][6:] = _image(quad[eye], 91)
        raw["raw_"+key] = raw[key]
        # Unique exposures, differing outside the measured region.
        raw["raw_"+key][:, 0, 0] = (index if stamp is None else stamp)*16+2*np.arange(8)+eye
    # Analytic raw disparity to the visible printed plane. No other face
    # is given native support in this fixture.
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad[0]).astype(np.int32), 1)
    y, x = np.nonzero(mask)
    n = axes[2]
    inv_z = (n[0]*(x-CAM["cx"])/CAM["fx"]+n[2])/(n @ vertices[0])
    code = 64.*(CAM["d_cx"]+CAM["fx"]*CAM["baseline_mm"]*inv_z)
    raw["disp_q"][:, y, x] = np.rint(code).astype(np.uint16)
    raw["conf"][:, y, x] = 0xc3
    raw.flags.writeable = False
    return raw, model


def _extract(index, **settings):
    raw, model = _shot(index, **settings)
    return identity.extract(tuple(raw), model, CAM), model


class Identity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prints, cls.models = zip(*(_extract(i) for i in range(3)))

    def test_direct_triangle_with_integer_keys(self):
        graph, n = identity.link(self.prints, self.models, CAM)
        self.assertEqual(n, 3)
        self.assertEqual(graph, {0: {1, 2}, 1: {0, 2}, 2: {0, 1}})
        self.assertEqual(fi.triangles(2, graph), [(0, 1)])

    def test_compact_unserializable_bands_match_original_extraction(self):
        raw, model = _shot(1)
        owner = weakref.ref(raw)
        item = identity.extract(tuple(raw), model, CAM)
        p = Pose.read(model["corners"], CAM).points()
        original = faces.extract(raw["left"][:2].mean(0, dtype=np.float32),
                                 raw["right"][6:].mean(0, dtype=np.float32), p, CAM)
        self.assertTrue(original)
        self.assertEqual(len(item.faces), len(original))
        for got, expected in zip(item.faces, original):
            self.assertEqual(got.index, expected.index)
            for a, b in ((got.left, expected.left), (got.right, expected.right)):
                np.testing.assert_array_equal(a, b)
                self.assertFalse(np.shares_memory(a, raw))
                self.assertFalse(a.flags.writeable)
                with self.assertRaises(ValueError):
                    a.flags.writeable = True
        self.assertLess(item.nbytes, 1024*1024)
        with self.assertRaisesRegex(TypeError, "local_observations"):
            pickle.dumps(item)
        del raw
        self.assertIsNone(owner())

    def test_unrelated_or_flat_print_and_last_right_veto(self):
        for options in (dict(pattern=97), dict(pattern=None), dict(wrong_held=True)):
            with self.subTest(**options):
                last, m = _extract(2, **options)
                graph, n = identity.link((*self.prints[:2], last), (*self.models[:2], m), CAM)
                self.assertEqual(n, 1)
                self.assertEqual(graph[2], set())
                self.assertEqual(fi.triangles(2, graph), [])

    def test_two_links_never_supply_the_third_and_axis_cycle_is_checked(self):
        hits = faces.links(self.prints)
        with patch.object(faces, "links", return_value=hits[:2]):
            graph, n = identity.link(self.prints, self.models, CAM)
            self.assertEqual(n, 2)
            self.assertEqual(fi.triangles(2, graph), [])
        full = tuple(range(8))
        mirrored = tuple(i ^ 2 for i in full)
        bad = [faces.Link(i, j, (), (0, 1, 2), mirrored if i == 1 else full)
               for i, j in ((0, 1), (0, 2), (1, 2))]
        with patch.object(faces, "links", return_value=bad):
            with self.assertRaisesRegex(ValueError, "print_cycle_conflict"):
                identity.link(self.prints, self.models, CAM)
        swapped = tuple((i & 1) + ((i & 2) << 1) + ((i & 4) >> 1) for i in full)
        wrong = [faces.Link(0, 1, (), (0, 1, 2), full),
                 faces.Link(0, 2, (), (0, 2, 1), swapped),
                 faces.Link(1, 2, (), (0, 2, 1), swapped)]
        with patch.object(faces, "links", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "print_axis_mismatch"):
                identity.link(self.prints, self.models, CAM)

    def test_order_camera_and_replay_binding(self):
        with self.assertRaisesRegex(ValueError, "different_print_model"):
            identity.link(self.prints, self.models[::-1], CAM)
        with self.assertRaisesRegex(ValueError, "different_print_camera"):
            identity.link(self.prints, self.models, dict(CAM, d_cx=.24))
        with self.assertRaisesRegex(ValueError, "three_prints_required"):
            identity.link(self.prints[:2], self.models[:2], CAM)
        again, model = _extract(0)
        with self.assertRaisesRegex(ValueError, "missing_or_shared_exposure"):
            identity.link((*self.prints[:2], again), (*self.models[:2], model), CAM)

    def test_no_bypass_for_bad_native_support_or_repeated_frames(self):
        raw, model = _shot(0)
        with self.assertRaisesRegex(ValueError, "eight_raw_pairs"):
            identity.extract(raw[:7], model, CAM)
        with self.assertRaisesRegex(ValueError, "replayed_raw_eye"):
            identity.extract((raw[0],)*8, model, CAM)
        raw.flags.writeable = True
        with self.assertRaisesRegex(ValueError, "eight_raw_pairs"):
            identity.extract(raw, model, CAM)
        raw["conf"] = 0
        raw.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "unsupported_volume"):
            identity.extract(raw, model, CAM)


if __name__ == "__main__":
    unittest.main()
