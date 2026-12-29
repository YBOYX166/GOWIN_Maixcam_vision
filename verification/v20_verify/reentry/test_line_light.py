"""Photometric controls. Synthetic packed frames only, no board required."""
from unittest import TestCase, main
from test_stationary import burst, image, d
from test_auto_v19 import grid
from geometry_v11.v19 import cold_extra
from geometry_v11.quality.scoped_motion import Rays
from geometry_v11.v20.reentry import line_light

np = d.np


class RowMotion(TestCase):
    def test_only_distributed_mild_changes_can_be_predicted(self):
        for sign in (-1., 1.):
            z = np.zeros((238, 318), "f")
            z[85:104, :] = 11.*sign
            z[87:93, 85:100] = -11.*sign
            z[93:95, 91:113] = 26.*sign
            z[106:120, 46:144] = 13.*sign
            original = (abs(z)>9.)
            saved = original.copy()
            result = line_light.residual(z, original)
            self.assertTrue(np.array_equal(saved, original))
            self.assertTrue(result[87:93, 85:100].all())
            self.assertTrue(result[93:95, 91:113].all())
            self.assertTrue(result[106:120, 46:144].all())
            self.assertFalse(result[85].any())
            self.assertFalse((result & ~original).any())

    def test_query_cannot_supply_own_vote(self):
        z = np.zeros((238, 318), "f")
        for block in (0, 3, 5, 8, 11):
            z[52, 3+block*26:3+(block+1)*26] = 12.
        hot = z > 9.
        self.assertTrue(np.array_equal(line_light.residual(z, hot), hot))

    def test_global_lighting_is_not_a_row_effect(self):
        z = np.full((238, 318), 8., "f")
        z[5] = 30.
        with self.assertRaisesRegex(ValueError, "global_lighting_change"):
            line_light.residual(z, z > 9.)

    def test_motion_cannot_be_overwritten_by_a_later_bright_band(self):
        frames = [image(x["raw"]) for x in burst()]
        first, later = [f.copy() for f in frames[:2]]
        first["raw_right"][230:266, 297:325] ^= 255
        strip = later["raw_right"][215:270]
        strip[:] = np.clip(strip.astype(int)+12, 0, 255)
        first.flags.writeable = later.flags.writeable = False
        seq = [first,later] + frames[2:]
        before = d.digest(seq)
        rays = Rays(grid())
        scan = cold_extra.motion(seq)
        trace = {}
        zones = line_light.cold(scan, seq, rays, trace)
        self.assertTrue(zones.excluded[245, 315])
        if scan._kernel is not None:
            self.assertGreater(trace["light_rows"]["original"], trace["light_rows"]["retained"])
        self.assertEqual(before, d.digest(seq))


if __name__ == "__main__":
    main()
