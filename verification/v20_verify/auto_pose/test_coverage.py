"""A confidence hole may be checked on other rays, a real change must retire."""
import unittest
from dataclasses import replace

from test_selector import CAM, picture, Selector, WAIT, np
from geometry_v11.v20.auto_pose import coverage, Difference
from geometry_v11.v20.auto_pose.timeline import Timeline


def hide(p, fraction, all_offsets=False, changed=False):
    y, q, c, _ = p
    q, c = q.copy(), c.copy()
    rng = np.random.default_rng(474)
    rays = np.s_[4::8,4::8]
    # Only the foreground has the static 28 px code in this fixture.
    drop = (np.abs(q[rays].astype(float)/64.-28.) < .05) & (rng.random(q[rays].shape) < fraction)
    if changed:
        q[rays][drop] = 8*64
    else:
        c[rays][drop] = 0x10
    if all_offsets:
        c[2::8,6::8] = 0x10
    q.flags.writeable = c.flags.writeable = False
    import zlib
    return y, q, c, zlib.crc32(y, zlib.crc32(q, zlib.crc32(c)))


class Coverage(unittest.TestCase):
    def lock(self):
        s = Selector(CAM)
        for i in range(1, WAIT+1):
            end = s.feed(i, *picture(i))
        self.assertTrue(end.pulse)
        return s

    def test_holes_only(self):
        s = self.lock()
        d = s.feed(WAIT+1, *hide(picture(WAIT+1), .42))
        self.assertLess(d.shift.iou, .61)
        self.assertTrue(d.active)
        self.assertFalse(d.pulse)
        s.cut("end")
        self.assertIsNone(s.witness)

    def test_real_disagreement_or_one_missing_grid(self):
        for mode in (dict(changed=True), dict(all_offsets=True)):
            s = self.lock()
            obs = s.feed(WAIT+1, *hide(picture(WAIT+1), .42, **mode))
            self.assertFalse(obs.active)
            self.assertFalse(obs.pulse)

    def test_return_does_not_resurrect(self):
        line = Timeline(CAM)
        for i in range(1, WAIT+1):
            line.feed(i, *picture(i))
        self.assertEqual(line.latest, 1)
        line.feed(WAIT+1, *picture(WAIT+1, box=False))
        up = line.feed(WAIT+2, *hide(picture(WAIT+2), .42))
        self.assertEqual(up[2], 0)
        self.assertEqual(line.entries[0].retired, WAIT+1)

    def test_motion_and_one_dissenting_grid_veto(self):
        d = Difference(.58, 100, .11, .2, 15)
        self.assertTrue(coverage.can_check(d))
        for arg in (dict(features=6), dict(flow_px=.81), dict(disparity_px=.22),
                    dict(samples=39), dict(iou=.46)):
            self.assertFalse(coverage.can_check(replace(d, **arg)))
        valid = np.ones((10,10), bool)
        plane = np.full(valid.shape, 1000, "u2")
        w = coverage.Witness(valid, (plane,)*4)
        for i in range(4):
            altered = list(w.codes)
            altered[i] = plane+64
            self.assertFalse(coverage.agrees(w, coverage.Witness(valid, tuple(altered)),
                                             valid, valid))


if __name__ == "__main__":
    unittest.main()
