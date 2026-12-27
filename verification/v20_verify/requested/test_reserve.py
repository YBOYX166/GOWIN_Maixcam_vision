"""Synthetic OHX1 preflight, no sockets, hardware, private images or compiler."""
from collections import deque
from hashlib import sha256
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compact"))
import check as c
from geometry_v11.v20.requested.reserve import preflight

c.cv2.setNumThreads(1)


def setup(k):
    profile, grid, stamp, get = c.source("generated")
    slots = deque([c.History.synthetic(profile, grid, stamp)])
    preflight(slots, k)
    return profile, grid, get, slots


def sheets(h):
    return [a for t in h.maps.tables for a in t]


class Reserve(unittest.TestCase):
    def test_independent_states(self):
        _, _, _, slots = setup(3)
        self.addCleanup(lambda: [r.close() for r in slots])
        self.assertEqual(len(slots), 3)
        for field in ("maps", "queue", "pending", "bound", "stats", "times_ms"):
            self.assertEqual(len({id(getattr(h, field)) for h in slots}), 3)
        a, b, last = slots
        for x, y, z in zip(*(sheets(h) for h in slots), strict=True):
            self.assertIs(x, y)
            self.assertIs(x, z)
            with self.assertRaises(ValueError):
                x.setflags(write=True)
        unique = {id(p): p.nbytes for h in slots for p in sheets(h)}
        self.assertEqual(len(unique), 4)
        self.assertEqual(sum(unique.values()), c.w.COUNT * 12)
        a.cut("cancel")
        b.queue.append(None)
        self.assertEqual(len(last.queue), 0)
        self.assertEqual(len(last.pending), 8)
        self.assertEqual(last.phase, "new")
        print("3 replies / retained bytes", sum(unique.values()),
              "/ saved", 2 * sum(unique.values()))

    def test_binding(self):
        p, grid, sha, _ = c.source("generated")
        with self.assertRaisesRegex(ValueError, "grid_sha256"):
            c.History.synthetic(p, grid, sha256(b"wrong").hexdigest())
        with self.assertRaisesRegex(ValueError, "synthetic_profile"):
            c.History.synthetic(c.replace(p, peer=("127.0.0.1", 10)), grid, sha)
        _, _, _, slots = setup(1)
        for bad in (-1, True, 4, 0.0):
            with self.assertRaisesRegex(ValueError, "bad_capacity"):
                preflight(slots, bad)
        slots[0].cut("already_used")
        with self.assertRaisesRegex(ValueError, "unused_simulation_required"):
            preflight(slots, 2)
        self.assertEqual(len(setup(0)[-1]), 0)

    def test_corruption_and_second_visit(self):
        p, grid, get, slots = setup(2)
        self.addCleanup(lambda: [r.close() for r in slots])
        fail, keep = slots
        image = get(0)
        batch = c.fixture.pack(image, False)
        link = c.w.Decoder(p)
        fence, src = (c.feed_live(link, p, n, batch) for n in (-1, 0))
        del batch
        for h in slots:
            self.assertTrue(h.begin(fence, c.control(p), c.stamp(-1) + .001))
            self.assertTrue(h.observe(src))
        seq = c.datagrams(p, grid, image, 0)
        first = next(seq)
        self.assertFalse(fail.push(c.change(first, 67), p.peer, 1.001))
        self.assertEqual(fail.reason, "header")
        self.assertFalse(keep.push(first[:-1] + bytes([first[-1] ^ 1]), p.peer, 1.001))
        self.assertEqual(keep.stats["erasure"], 1)
        for pkt in seq:
            keep.push(pkt, p.peer, 1.001)
        job = keep.pending[0].job
        self.assertIsNotNone(job)
        restored, _ = job.result(timeout=8)
        self.assertTrue(c.np.array_equal(restored.pixels, image))
        self.assertEqual(keep.stats["recovered"], 1)
        self.assertEqual(keep.phase, "receiving")
        self.assertIsNone(keep.poll(1.002))  # still needs seven more frames + seal


if __name__ == "__main__":
    unittest.main()
