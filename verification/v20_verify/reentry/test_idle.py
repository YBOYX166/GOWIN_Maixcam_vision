"""Reference lifetimes while the live loop is still running. Synthetic VGA only."""
from concurrent.futures import Future
from pathlib import Path
import sys
import time
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v19_verify"))
from test_auto_v19 import Receiver, Scene, measure, np, DTYPE, grid, session
from geometry_v11.studio.stream import Stream


class Feed:
    """Drive the real panel loop synchronously, no socket, disk or wall wait."""
    closed = False
    checks = 0

    def __init__(self, steps):
        self.geom = Receiver(Scene().cam, 42).geom
        self.steps = iter(steps)
        self.frame_ready = self
        self.last = None
        self.refs = []
        self.sizes = []
        self.outputs = []
        self.waiting = None

    def read(self, now):
        action = next(self.steps, "empty")
        if action == "empty":
            self.last = None
        elif action != "same":
            buf = np.full(640*480*DTYPE.itemsize, (0 if action == "dark" else 103), "u1")
            k = len(self.outputs)+1
            row = Receiver(self.geom.cam, 42).emit(buf.tobytes(), k)[0][-1]
            row["certificate"].update(max_q=0, commit_ms=1., sectors=[], global_alert=0)
            self.last = row
            if action == "bright":
                self.refs.append(weakref.ref(row["raw_left"]))
                self.sizes.append(len(row["raw"]))
        return 5, (() if self.last is None else (self.last,)), 42., {}

    def unpack(self, f):
        data = measure.planes(f)
        self.refs.extend(weakref.ref(a) for a in data)
        self.sizes.extend(a.nbytes for a in data)
        return data

    def update(self, meta, data):
        self.outputs.append((meta["frame"]["id"], len(data)))
        return dict(mode="test", reason="fixture", stable=False)

    def drain(self):
        return [], None

    def reset(self):
        pass

    def clear(self):
        pass

    def wait(self, _):
        self.checks += 1
        if self.checks > 5:
            raise AssertionError("panel did not reach requested check")
        self.closed = self.waiting(self.checks)


def panel(feed, registered=False):
    s = Stream(feed, feed.geom, automatic=registered, registration_grid=grid() if registered else None)
    s.marker = None
    s.tracker = feed
    s.unpack = feed.unpack
    return s


class Idle(unittest.TestCase):
    def test_duplicate_then_disconnect(self):
        feed = Feed(["bright", "same", "empty"])
        s = panel(feed)
        def check(n):
            self.assertEqual(sum(feed.sizes), 3686400)
            self.assertEqual(s.output is None, n == 2)
            self.assertEqual([ref() is not None for ref in feed.refs], [n == 1]+[False]*4)
            return n == 2
        feed.waiting = check
        s.run()
        self.assertEqual(s.fault, "")
        self.assertEqual(feed.outputs, [(1, 4)])
        self.assertEqual(feed.checks, 2)

    def test_dark_input_replaces_unpacked_data(self):
        feed = Feed(["bright", "dark", "same"])
        s = panel(feed)
        def check(n):
            self.assertTrue(s.output[2]["weak_eye"])
            self.assertTrue(all(ref() is None for ref in feed.refs))
            return True
        feed.waiting = check
        s.run()
        self.assertEqual(s.fault, "")
        self.assertEqual(feed.outputs, [(1, 4), (2, 0)])
        self.assertEqual(feed.checks, 1)

    def test_old_nomination_finishes_after_reset(self):
        feed = Feed(["bright", "empty"])
        s = panel(feed, True)
        ctrl = s.auto
        self.addCleanup(ctrl.close)
        box = []

        def begin(*_):
            ticket = session.Nomination(ctrl.serial, None, 0., time.perf_counter(), frozenset(), {})
            ctrl.pending, ctrl.job = ticket, Future()
            ctrl.job.set_running_or_notify_cancel()

        def check(n):
            self.assertIsNone(s.output)
            self.assertIsNone(ctrl.live)
            self.assertIsNone(ctrl.preview)
            if n == 1:
                self.assertNotEqual(ctrl.pending.serial, ctrl.serial)
                self.assertTrue(ctrl.job.running())
                scratch = np.zeros((480, 640), dtype="u2")
                box.append(weakref.ref(scratch))
                ctrl.job.set_result((scratch, "", 8.))
                return False
            self.assertIsNone(box[0]())
            self.assertIsNone(ctrl.job)
            self.assertIsNone(ctrl.pending)
            self.assertEqual(ctrl.stats["orphaned"], 1)
            self.assertEqual(ctrl.reasons["old_segment"], 1)
            self.assertEqual(s.rates.totals["collected_after_reset"], 1)
            return n == 3
        s.observer = begin
        feed.waiting = check
        s.run()
        self.assertEqual(s.fault, "")
        self.assertEqual(feed.checks, 3)

    def test_current_candidate_still_needs_another_exposure(self):
        s = panel(Feed([]), True)
        ctrl = s.auto
        self.addCleanup(ctrl.close)
        ctrl.pending = session.Nomination(ctrl.serial, None, 0., time.perf_counter(), frozenset(), {})
        ctrl.job = Future()
        ctrl.job.set_result((object(), "", 1.))
        s._collect_withdrawn()
        self.assertTrue(ctrl.job.done())
        self.assertIsNone(ctrl.live)
        self.assertEqual(ctrl.stats["orphaned"], 0)


if __name__ == "__main__":
    unittest.main()
