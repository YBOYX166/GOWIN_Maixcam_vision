"""Synthetic coverage counterexamples. No board, archives or scene labels."""
from pathlib import Path
import sys
import unittest
from analytic import make, CAM, np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20.continuity import borders as b, footprint as ft, scale_limits as sl


def draw(pose, axis):
    left, right = b.projection(pose.xyz()[pose.panel(axis)], CAM)
    q = np.full((720, 1280), 65535, np.uint16)
    c = np.zeros_like(q, dtype=np.uint8)
    for pix, rays, local in ft._tiles(pose, CAM, axis, left, right):
        x, y = pix.T
        predicted, _ = sl.wall_system(pose, CAM, rays, np.full(len(pix), axis))
        q[y, x] = np.rint((predicted + CAM["d_cx"])*64).astype("u2")
        c[y, x] = 2
    return q, c


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seeds, eyes = make()
        cls.view = b.estimate(seeds["seeds"][0]["model"], CAM, eyes[0])
        cls.pose = cls.view.pose

    def test_sparse_hole(self):
        q, c = draw(self.pose, 0)
        x, y = sl.locations(self.pose, CAM, 0)[0].T
        c[y, x] = 0
        frames = [(q.copy(), c.copy()) for _ in range(3)]
        self.assertEqual(sl.native(self.pose, CAM, frames), [])
        row = ft.inspect(self.view, CAM, frames, live=True)[0][0]
        self.assertEqual(row["stage"], "covered")
        # Nominal rays are not a substitute for measured (quantized) right
        # coordinates. Check all four footprint corners independently.
        y, x = np.where(c == 2)
        self.assertEqual(row["trusted"]["n"], len(x))
        right = b.projection(self.pose.xyz()[self.pose.panel(0)], CAM)[1]
        centers = np.column_stack((x-q[y, x]/64., y))
        inside = np.ones(len(x), dtype=bool)
        for a, z in zip(right, np.roll(right, -1, axis=0), strict=True):
            dx, dy = z-a
            ref = right.mean(0)-a
            sign = np.sign(dx*ref[1]-dy*ref[0])
            for u in (-6.5, 6.5):
                for v in (-5.5, 5.5):
                    rx, ry = (centers + [u, v] - a).T
                    inside &= sign*(dx*ry-dy*rx) > 0
        self.assertEqual(row["matched"]["n"], int(inside.sum()))
        self.assertLess(int(inside.sum()), len(x))
        self.assertTrue(row["majority"])
        self.assertLessEqual(row["representatives"], 256)

    def test_reused_and_hidden(self):
        q, c = draw(self.pose, 1)
        with self.assertRaisesRegex(ValueError, "reused_sample"):
            ft.inspect(self.view, CAM, [(q, c)]*3, live=True)
        c[0, 0] = 255
        with self.assertRaisesRegex(ValueError, "invalid_sample"):
            ft.inspect(self.view, CAM, [(q, c)]*3, live=True)

    def test_partner_and_flags(self):
        q, c = draw(self.pose, 0)
        frames = [(q.copy(), c.copy()) for _ in range(3)]
        frames[-1][0][:] = 6000
        row, term = ft.wall(self.pose, CAM, 0, frames)
        self.assertEqual(row["stage"], "matched")
        self.assertEqual(row["matched"]["n"], 0)
        self.assertIsNone(term)
        frames[-1][1][:] = 0
        row, _ = ft.wall(self.pose, CAM, 0, frames)
        self.assertEqual(row["stage"], "trusted")

    def test_mixed_evidence(self):
        q, c = draw(self.pose, 0)
        q2, c2 = draw(self.pose, 1)
        q[c2 == 2] = q2[c2 == 2]
        c |= c2
        early = ft.inspect(self.view, CAM, [(q.copy(), c.copy()) for _ in range(4)], live=False)
        late = ft.inspect(self.view, CAM, [(q.copy(), c.copy()) for _ in range(3)], live=True)
        row = ft.certificate(self.view, CAM, early, late)
        self.assertTrue(all(a["majority"] and a["stage"] == "covered" for a in row["late"]))
        for old, new in (("lines","still"), ("still","both")):
            self.assertTrue((row[new] <= row[old] + 1.e-9).all())
        self.assertLess(row["both"].max(), row["lines"].max())

    def test_outliers_retained(self):
        q, c = draw(self.pose, 1)
        q[c==2] += 128
        row, _ = ft.wall(self.pose, CAM, 1, [(q, c)]*3)
        self.assertGreater(row["conflict"], 10)
        self.assertFalse(row["majority"])
        self.assertEqual(row["conflict"], row["matched"]["n"])


if __name__ == "__main__":
    unittest.main()
