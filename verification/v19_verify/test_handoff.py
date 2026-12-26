"""E99 request pacing must never replay a frame or hide changed warnings."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from dev_roll import ROOT
from geometry_v11.dashboard import tag
from geometry_v11.studio.stream import Stream
from geometry_v11.studio.handoff import Handoff


def frame(i, start=100, origin=10):
    sample = dict(certificate=dict(tick=(origin+i*642512) & ((1 << 64)-1),
                                   loc_ok=True, loc_error=False),
                  frame_id=(start+i)&0xffffffff, generation=2, calib_id=7, cfg_epoch=99,
                  raw=bytes([i]), xyz8=bytes([i+1])*102336, xyz_crc=i, xyz_count=5,
                  seconds=i*.0238+30, crc32=55+i)
    return (12, sample, dict(key=tag(sample), rx_generation=12, origin="hardware", live=True,
              dark=False, dim=False, glare=False, weak_eye=0, level=1, sectors=[1,0,0,0,0],
              solid=dict(state="waiting"), tracking=dict(stable=False), surface=dict(available=False)))


class TestHandoff(unittest.TestCase):
    def setUp(self):
        self.h = Handoff()
        self.a, self.b, self.c = [frame(i) for i in range(3)]
        self.after = self.a[2]["key"]
        self.now = self.c[1]["seconds"]+.009

    def select(self, a=None, b=None, c=None):
        a, b, c = a or self.a, b or self.b, c or self.c
        self.h.publish(None, a)
        self.h.publish(a, b)
        self.h.publish(b, c)
        return self.h.choose(c, a[2]["key"], self.now)

    def test_order_and_clients(self):
        self.assertIs(self.select(), self.b)
        self.assertIs(self.h.choose(self.c, self.after, self.now), self.b)
        self.assertIs(self.h.choose(self.c, self.b[2]["key"], self.now), self.c)
        self.assertIs(self.h.choose(self.c, "", self.now), self.c)
        self.assertIs(self.h.choose(self.c, "other", self.now), self.c)
        self.h.publish(self.c, frame(3))
        self.assertEqual(self.h.choose(frame(3), self.after, self.now)[1]["frame_id"], 103)
        self.h.publish(frame(3), None)
        self.assertIsNone(self.h.before)
        self.assertIsNone(self.h.anchor)

    def test_rollovers(self):
        samples = [frame(i, 0xffffffff, (1 << 64)-700000) for i in range(3)]
        self.assertIs(self.select(*samples), samples[1])

    def test_aged_packet(self):
        self.now = self.b[1]["seconds"] + .05201
        self.assertIs(self.select(), self.c)
        self.assertEqual(self.h.counts["expired"], 1)

    def test_gaps(self):
        self.assertIs(self.select(a=frame(4)), self.c)
        for k, v in dict(generation=99, calib_id=3, cfg_epoch=97, frame_id=100).items():
            b = frame(1)
            b[1][k] = v
            self.assertIs(self.select(b=b), self.c)
        self.assertIs(self.select(b=frame(1, origin=34000)), self.c)
        self.assertIs(self.select(b=(13,*self.b[1:])), self.c)

    def test_transitions(self):
        for key, change in dict(sectors=[0]*5, level=2, dark=True, dim=True, glare=True,
                                 weak_eye=2, live=False, rx_generation=0, key="different",
                                 origin="file", surface=dict(available=True),
                                 tracking=dict(stable=True)).items():
            c = frame(2)
            c[2][key] = change
            self.assertIs(self.select(c=c), c, key)
        for state in ("checking","lost","unavailable","live"):
            c = frame(2)
            c[2]["solid"] = dict(state=state, initial=100)
            self.assertIs(self.select(c=c), c)
        c = frame(2)
        c[1]["xyz_count"] = 0
        self.assertIs(self.select(c=c), c)
        for k, v in (("loc_ok", False), ("loc_error", True)):
            c = frame(2)
            c[1]["certificate"][k] = v
            self.assertIs(self.select(c=c), c)
        for x in (self.b, self.c):
            x[2]["solid"] = dict(state="live", initial=99)
        self.assertIs(self.select(), self.b)
        self.c[2]["solid"]["initial"] += 1
        self.assertIs(self.select(), self.c)

    def test_real_reader_keeps_crc_and_key_together(self):
        def rig(now):
            return 12, (self.c[1],), 0., {}
        rx = SimpleNamespace(closed=False, read=rig)
        s = Stream(rx, SimpleNamespace(wire=SimpleNamespace(epoch=99), capture_class=42))
        self.assertIsNone(s.handoff)
        s.handoff = self.h
        for p in (self.a, self.b, self.c):
            s.publish(p)
        with patch.object(time, "perf_counter", return_value=self.now):
            meta, (raw, xyz) = s.head(self.after, 0., with_points="split")
            self.assertEqual(meta["xyz8"]["frame"], self.b[1]["frame_id"])
            self.assertIs(raw, self.b[1]["raw"])
            self.assertIs(xyz, self.b[1]["xyz8"])
            self.assertEqual(meta["key"], self.b[2]["key"])
            self.assertAlmostEqual(meta["age_ms"], 32.8)
            self.assertEqual(s.head(meta["key"], 0., with_points=True)[0]["key"], self.c[2]["key"])
            self.assertEqual(s.head(self.c[2]["key"], 0., with_points=True), (None,None))
            rx.read = lambda now: (12, (frame(3)[1],), 0., {})
            self.assertEqual(s.head(self.after, 0., with_points=True)[0]["key"], self.c[2]["key"])
            rx.read = lambda now: (13, (frame(3)[1],), 0., {})
            self.assertIsNone(s.head(self.after, 0., with_points=True)[1])


if __name__ == "__main__":
    unittest.main()
