"""Pure geometry checks. This file never opens a camera."""
from types import SimpleNamespace
from concurrent.futures import Future
import unittest

from motion_rig import np, Projector, wire, sequence
from geometry_v11.v20.auto_pose import opposed_depth
from geometry_v11.v20.trackproof.contract import live_crc, validate_planes
from walk import History, rates


def face(quarter, stencil=None):
    q = np.repeat(quarter, 6)
    q = np.tile(1536 + q, (16, 1)).astype("u2")
    coverage = np.ones_like(q, dtype=bool) if stencil is None else stencil
    return SimpleNamespace(q=q, occupancy=coverage)


class Motion(unittest.TestCase):
    def test_rotation_only(self):
        s = face([0, 0, 0, 0])
        for alt in [[40, 19, -4, -45], [-49, -2, 41, 4]]:
            self.assertTrue(opposed_depth(s, face(alt)))
            self.assertTrue(opposed_depth(face(alt), s))
        for alt in [[0, 0, 0, 0], [42, 48, 71, 43], [40, -40, 0, 0], [-35, 0, 0, 80]]:
            self.assertFalse(opposed_depth(s, face(alt)))

    def test_partial_bands(self):
        mask = np.ones((16, 24), dtype=bool)
        mask[:, 2:6] = False
        self.assertFalse(opposed_depth(face([0]*4), face([-61, 0, 0, 62], mask)))
        self.assertFalse(opposed_depth(face([0]*4), face([-61, 0, 0, 62], ~mask)))
        self.assertFalse(opposed_depth(face([0]*4), face([-61, 0, 0, 62], mask & False)))

    def test_history_does_not_change_live(self):
        # Sampling both eyes on demand cannot alter the next exposure.
        a, b = Projector(173), Projector(173)
        for seq, yaw in enumerate((None, *a.left.angles, None), 1):
            f, full = a.capture(seq, (yaw, 0), True)
            g, _ = b.capture(seq, (yaw, 0), False)
            self.assertEqual(f.crc, g.crc)
            self.assertEqual(live_crc(full), f.crc)
            validate_planes(f)
            validate_planes(full)
            expected = wire.unpack(a.packed, False)
            for x, y in zip((f.q, f.conf, f.trusted, f.preview), expected[:4]):
                np.testing.assert_array_equal(x, y)
                self.assertFalse(x.flags.writeable)

    def test_windows(self):
        good = [x/4 for x in range(49)]
        self.assertEqual(rates(good)["minimum_counts"], [4, 20, 40])
        self.assertEqual(rates(good[:13]+good[19:])["minimum_counts"], [0, 14, 34])

    def test_requested_history_matches_inline_after_new_pose(self):
        a, b = Projector(211), Projector(211)
        history = History(True)
        self.addCleanup(history.close)
        pending = []
        for seq, yaw in enumerate((*a.left.angles, None), 1):
            expected, full = a.capture(seq, (yaw, 0), True)
            f, job = b.capture(seq, (yaw, 0), True, worker=history.worker)
            self.assertEqual(f.crc, expected.crc)
            pending.append((f, full, job))
        for f, full, job in pending:
            job.result()
            got = history.checked(f.seq,f.crc,job)
            self.assertEqual(got.crc,full.crc)
            np.testing.assert_array_equal(got.pixels,full.pixels)
            with self.assertRaisesRegex(ValueError,"join_mismatch"):
                history.checked(f.seq, f.crc ^ 1, job)

    def test_history_cannot_wait_after_deadline(self):
        h = History(True)
        self.addCleanup(h.close)
        h.frames = [Future() for _ in range(8)]
        with self.assertRaisesRegex(ValueError, "history_not_ready"):
            h.release(None)

    def test_staged_input_preserves_both_eyes_and_every_byte(self):
        a,b = Projector(211),Projector(211)
        x,y,z = a.left.angles
        tape = [(None,0),(x,0),(x,0),((x+y)/2,0),(z,1),(y,1),(None,0)]
        self.assertLess(b.templates(tape),40*2**20)
        for n,pt in enumerate(tape,1):
            p,l = a.capture(n,pt,True)
            q,r = b.capture(n,pt,True)
            self.assertEqual(p.crc,q.crc)
            np.testing.assert_array_equal(a.packed,b.packed)
            np.testing.assert_array_equal(l.pixels,r.pixels)
        with self.assertRaisesRegex(ValueError,"already_rendering"):
            b.templates(tape)

    def test_prefix_and_turn_are_fixed(self):
        def run(**kw):
            return list(sequence((.1,.6,.8), "turn", **kw))
        standard = run()
        short = run(overlap=True)
        held = run(overlap=True,hold=True)
        self.assertEqual([len(a) for a in (standard,short,held)], [614,474,576])
        self.assertEqual(short[:-14],held[:460])
        for tape in (short,held,standard):
            self.assertEqual(tape[-14:], [(None,0)]*14)
            self.assertEqual(sum(p[0] not in {None,.1,.6,.8} for p in tape),60)


if __name__ == "__main__":
    unittest.main()
