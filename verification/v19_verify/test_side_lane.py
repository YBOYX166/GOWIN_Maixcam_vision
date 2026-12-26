"""Deterministic stale-frame, worker and receipt checks using only tiny fixtures."""
from threading import Event
from time import perf_counter
import unittest
from unittest.mock import patch

from dev_roll import np
from geometry_v11.studio import side_lane
from verify_chain import check_lane


def message(i, dark=False, generation=3):
    return dict(frame=dict(epoch=99,cal=12,generation=generation,id=i,tick=i*643000),
                rx_generation=generation, loc_ok=True, dark=dark, dim=False, dt=0.1)


class Tracker:
    def __init__(self):
        self.release = Event()
        self.entered = Event()
        self.resets = 0

    def reset(self):
        self.resets += 1

    def update(self, meta, data):
        self.entered.set()
        if not self.release.wait(4):
            raise TimeoutError("blocked synthetic job")
        if "solid" in meta:
            raise AssertionError("worker observed main solver mutations")
        return dict(stable=False, mode="survey", votes=0, reason="test")


class Marker:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def update(self, f, meta, outcome, data):
        return dict(available=True, token=dict(meta["frame"]), cloud_crc=f["xyz_crc"], source="test")


class TestLane(unittest.TestCase):
    def setUp(self):
        self.tracker, self.marker = Tracker(), Marker()
        self.lane = side_lane.SideLane(self.tracker,self.marker)
        self.data = tuple(np.frombuffer(bytes([j,j]), dtype="u1") for j in range(4))
        self.f = dict(xyz_crc="ad023981")
        self.addCleanup(self.lane.close)
        self.addCleanup(self.tracker.release.set)

    def send(self, m, **kw):
        return self.lane.start(self.f,m,self.data,**kw)

    def done(self, req, m):
        return self.lane.finish(req,self.f,m,self.data,perf_counter()-1.)

    def test_drain_without_replay(self):
        m = message(51)
        r = self.send(m)
        self.assertTrue(self.tracker.entered.wait(2))
        out, position = self.done(r,m)
        self.assertFalse(position["available"])
        self.assertEqual(out["reason"],"surface_deadline")
        for i in (52,53,54):
            second = message(i)
            _, p = self.done(self.send(second),second)
            self.assertEqual(p["reason"],"surface_busy")
        dark = message(55, dark=True)
        self.assertEqual(self.done(self.send(dark),dark)[1]["reason"],"poor_signal")
        self.tracker.release.set()
        self.lane.job.result(2)
        m = message(56, generation=4)
        r = self.send(m)
        self.lane.job.result(2)
        _, position = self.done(r,m)
        self.assertEqual(position["token"], m["frame"])
        self.assertEqual((self.tracker.resets,self.marker.resets),(1,1))
        self.lane.close()
        lane = self.lane.report()
        self.assertEqual(lane["counts"]["discarded_position"],1)
        self.assertEqual(lane["counts"]["paired_position"],1)
        records = dict(surface_lane=lane,totals=dict(analysed=6))
        start = dict(split_surface=True,chart=True,refinement="refine")
        self.assertIs(check_lane(start,records), lane)
        with self.assertRaisesRegex(ValueError,"surface mode"):
            check_lane({},records)
        self.assertIsNone(check_lane({},dict(totals={})))
        lane["counts"]["paired"] += 1
        with self.assertRaisesRegex(ValueError,"unreconciled"):
            check_lane(start,records)
        with self.assertRaisesRegex(ValueError,"closed_surface"):
            self.send(message(57))

    def test_immediate_cuboid_precedence(self):
        m = message(12)
        req = self.send(m)
        m["solid"] = dict(state="live",pose={})
        with patch.object(side_lane.surface_slot, "current", return_value=dict(available=False,reason="no_cloud")):
            out, target = self.done(req,m)
        self.assertTrue(out["volume"])
        self.assertFalse(target["available"])
        self.assertEqual(target["reason"],"no_cloud")
        self.tracker.release.set()
        self.lane.close()
        self.assertEqual(self.lane.counts["discarded"],1)

    def test_reset_and_same_number_after_reconnect(self):
        self.tracker.release.set()
        m = message(1)
        req = self.send(m)
        self.lane.job.result(2)
        self.lane.reset()
        out, _ = self.done(req,m)
        self.assertEqual(out["reason"], "surface_reset")
        m = message(2)
        req = self.send(m)
        self.lane.job.result(2)
        out, _ = self.done(req,message(2,generation=6))
        self.assertEqual(out["reason"],"surface_reset")
        m = message(3)
        out, _ = self.done(self.send(m,occupied=True),m)
        self.assertEqual(out["reason"], "cuboid_check")
        self.lane.close()
        self.assertEqual(self.lane.counts["discarded"],2)

    def test_different_xyz_crc(self):
        self.tracker.release.set()
        m = message(10)
        req = self.send(m)
        self.lane.job.result(2)
        self.f = dict(xyz_crc="09123acd")
        with self.assertRaisesRegex(ValueError,"unmatched_surface"):
            self.done(req,m)

    def test_worker_fault_cannot_be_a_normal_timeout(self):
        with patch.object(self.marker,"update",side_effect=ArithmeticError("marker fault")):
            req = self.send(message(4))
            self.assertEqual(self.done(req,message(4))[1]["reason"],"surface_deadline")
            self.tracker.release.set()
            with self.assertRaisesRegex(ArithmeticError,"marker fault"):
                self.lane.close()

    def test_writable_plane(self):
        self.data = (np.ones(2), *self.data[1:])
        with self.assertRaisesRegex(ValueError, "mutable_survey"):
            self.send(message(37))

    def test_hot_hint_changes_wait_only(self):
        self.lane.adaptive = True
        for n in (11, 12, 23, 24):
            self.tracker.release.clear()
            self.tracker.entered.clear()
            m = dict(message(n, generation=(4 if n == 24 else 3)), capture_class=42)
            req = self.send(m)
            self.assertTrue(self.tracker.entered.wait(2))
            with patch.object(side_lane, "wait") as wait:
                out, pos = self.lane.finish(req, self.f, m, self.data, perf_counter())
            self.assertEqual(wait.called, n == 12)
            self.assertEqual(out["reason"], "surface_deadline")
            self.assertFalse(pos["available"])
            self.tracker.release.set()
            self.lane.job.result(2)
        self.lane.reset()
        self.assertIsNone(self.lane.last_signal)
        self.lane.close()
        self.assertIsNone(self.lane.last_signal)
        self.assertEqual(self.lane.counts["overlap_only"], 3)
        self.assertEqual(self.lane.counts["discarded_position"], 4)


if __name__ == "__main__":
    unittest.main()
