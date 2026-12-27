"""Analytic checks independent of the measured apertures or trials."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"turn_witness"))
from laboratory import np, Rig
from geometry_v11.v20 import ray_band as rb


class Bands(unittest.TestCase):
    def test_height_units_both_signs(self):
        for level in (-180., 230., 0.):
            depth = np.linspace(800, 3000, 1024)
            d = 1140.*30.4/depth
            row = 1140.*level/depth
            self.assertAlmostEqual(rb.height_anchor(row, d, 17.)*30.4/17., level)
        with self.assertRaises(ValueError):
            rb.height_anchor(row, d*0., 17.)

    def test_left_right_recover_end_after_roll(self):
        rig = Rig(291)
        c = dict(rig.cam, d_cx=-.37)
        for theta in (.33, 1.21):
            x, z = np.cos(theta), np.sin(theta)
            local_axes = np.array([[0.,-1.,0.], [-x,0.,z], [z,0.,x]])
            for roll in (-.12, .15):
                co, si = np.cos(roll), np.sin(roll)
                rot = np.array([[co,si,0.],[-si,co,0.],[0.,0.,1.]])
                basis = np.array([rig.x, rig.g, rig.z]) @ rot
                local = np.array([10.,430.,1710.]) + (rb.lines.COEFFICIENTS*rig.sides) @ local_axes
                pts = local @ basis
                for side, i in enumerate((2, 4)):
                    r = np.linspace(.1,.9,19)[:, None]
                    points = pts[i]*(1-r)+pts[i+1]*r
                    projections = rb.lines.projection(points, c)
                    u = rb.on_wall(projections, c, pts, side, basis)
                    expect = c["fx"]*local[i, 0]/local[i, 2]
                    np.testing.assert_allclose(u, expect, atol=1.e-8, rtol=0.)

    def test_malformed_rays(self):
        with self.assertRaises(ValueError):
            rb.on_wall(np.zeros((2,0,2)), {}, None, 1, np.eye(3))
        with self.assertRaises(ValueError):
            rb.on_wall(np.full((2,14,2), np.nan), {}, None, 0, np.eye(3))


if __name__ == "__main__":
    unittest.main()
