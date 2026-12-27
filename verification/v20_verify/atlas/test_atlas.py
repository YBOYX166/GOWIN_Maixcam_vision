"""Synthetic data only. No images, poses or expectation labels are read from disk."""

from pathlib import Path
from types import SimpleNamespace
import sys
from unittest import TestCase, main
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20 import atlas


def obs(coords, gray, allowed=None):
    n = len(gray)
    return SimpleNamespace(
        object_xyz=np.array(coords, dtype=float).reshape(n, 3),
        intensity=np.array(gray, dtype=float),
        face=np.full(n, 2),
        candidate=np.ones(n, dtype=bool) if allowed is None else np.asarray(allowed),
    )


class TestAtlas(TestCase):
    def test_entry(self):
        rays = np.array(
            [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.6, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]
        )
        z, inside, f = atlas.hit(rays, [0, 0, 9], np.eye(3), [4, 2, 4])
        self.assertEqual(inside.tolist(), [True, True, False, False, False])
        self.assertEqual(f[inside].tolist(), [4, 4])
        np.testing.assert_allclose(z[inside], 7.0)
        z, inside, f = atlas.hit(rays[:1], [0, 5, 9], np.eye(3), [4, 2, 4])
        self.assertFalse(inside[0])

    def test_rotated(self):
        rot = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        z, inside, side = atlas.hit(np.array([[0.0, 0.0, 1.0]]), [0, 0, 10], rot, [2, 6, 4])
        self.assertEqual((z[0], inside[0], side[0]), (9.0, True, 1))
        self.assertEqual(
            atlas.hit(np.array([[0.0, 0.0, 1.0]]), [0, 0, 0], rot, [2, 6, 4])[1][0], False
        )

    def test_balance(self):
        # Many samples are not many independent viewing angles.
        a, b, c = [-1.5, -1.0, -0.5], [0.5, -1.0, -0.5], [1.5, -1.0, -0.5]
        views = [
            obs([a, a, a, c], [8, 10, 12, 250], [True, True, True, False]),
            obs([a, b], [20, 99]),
            obs([c], [37]),
        ]
        cells = atlas.raster(views, [4.0, 2.0, 2.0], 1.0)
        np.testing.assert_allclose(cells.positions, [a, b, c])
        self.assertEqual(cells.intensity.tolist(), [15, 99, 37])
        self.assertEqual(cells.observations.tolist(), [3, 2, 4])
        info = atlas.stats(cells)
        self.assertEqual(info["faces"], [0, 0, 3, 0, 0, 0])
        self.assertEqual(info["gain_pct"], 50)
        self.assertEqual(info["redundant_area_mm2"], 1)

    def test_corners_and_seams(self):
        s = obs([[-1.7, -1.0, -0.7], [1.7, -1.0, 0.7]], [90, 105])
        out = atlas.raster([s] * 3, [3.4, 2, 1.4], 1)
        np.testing.assert_allclose(out.area, [0.85 * 0.7] * 2)
        self.assertEqual(out.observations.tolist(), [7, 7])
        self.assertEqual(atlas.stats(out)["gain_pct"], 0)
        self.assertTrue((np.abs(out.positions[:, 0]) < 1.7).all())


if __name__ == "__main__":
    main()
