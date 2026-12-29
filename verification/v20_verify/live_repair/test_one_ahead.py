"""Small deterministic checks for the one-exposure handoff and its clocks."""
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace
import unittest

from one_ahead import (History, Ledger, OneAhead, PacketCamera, SEED, STEP, Timing,
                       audit_clock, reservation, room)


def two_slots(*, serial):
    """The first observer takes longer than a slot. No real time is changed."""
    rows = []
    for seq in (1, 2):
        due = seq * STEP
        submitted = 0. if seq == 1 else (rows[-1].post if serial else rows[-1].staged)
        started = submitted + .0001
        prepared = started + .002
        release = max(due, prepared)
        ready = release + .002
        taken = max(ready, rows[-1].post if rows else 0.)
        callback = taken + (.033 if seq == 1 else .002)
        rows.append(Timing(seq, due, submitted, started, prepared, release,
                           release+.0002, release+.001, ready, taken, taken+.0001,
                           taken+.0002, callback, callback+.0001))
    return rows


class Handoff(unittest.TestCase):
    def test_observer_backlog_is_visible(self):
        rows = two_slots(serial=False)
        report = audit_clock(rows, 0., serial=False, trace=True)
        self.assertEqual(report["ready_before_previous_post"], 1)
        self.assertEqual(report["callback_past_next_slot"], 1)
        self.assertEqual(report["over_20_ms_from_receive"], 1)
        self.assertEqual(report["source_overruns"], 0)
        metrics = report["ms_p50_p95_max"]
        self.assertGreater(metrics["ready_to_take"][-1], 8.)
        self.assertEqual(metrics["receive_to_callback"][-1], 34.)
        self.assertEqual(report["seconds_from_origin"][1][report["columns"].index("received")],
                         rows[1].received)
        serial = audit_clock(two_slots(serial=True), 0., serial=True)
        self.assertEqual(serial["ready_before_previous_post"], 0)
        self.assertEqual(serial["source_overruns"], 1)
        self.assertGreater(serial["ms_p50_p95_max"]["first_packet_lag"][-1], 12.)

    def test_clock_and_queue_vetoes(self):
        a, b = two_slots(serial=False)
        for bad in (replace(b, seq=3), replace(b, due=b.due+.001),
                    replace(b, received=b.taken), replace(b, first=b.due-.001),
                    replace(b, submitted=a.due), replace(b, taken=b.ready),
                    replace(b, callback=b.received+.121, post=b.received+.122)):
            with self.assertRaises(ValueError):
                audit_clock([a, bad], 0., serial=False)
        with self.assertRaisesRegex(ValueError, "receive_order"):
            audit_clock([a, b], 0., serial=True)

    def test_request_made_after_next_submission(self):
        # n+1 is in flight before authorize(n). Only n+4..n+11 may
        # produce full pairs. The first one goes through History.checked.
        room()
        ledger = Ledger()
        camera = PacketCamera(SEED, ledger)
        pose = (camera.left.angles[0], 0)
        camera.templates([pose])
        history = History(offload=True)
        session = SimpleNamespace(live_crc={})
        origin = perf_counter()
        pipe = OneAhead(camera, history.worker, origin)
        rows = []
        try:
            pipe.issue(1, pose, history)
            for seq in range(1, 6):
                with self.assertRaisesRegex(ValueError, "capacity_or_order"):
                    pipe.issue(seq+1, pose, history)
                f, full, t = pipe.take(seq, history)
                self.assertEqual((t.first, t.received), (f.first_s, f.complete_s))
                self.assertEqual(t.due, origin+seq*STEP)
                self.assertGreaterEqual(t.first, t.due)
                self.assertEqual(full is not None, seq == 5)
                notice = history.stage(session, f, full)
                t.staged = perf_counter()
                if seq < 5:
                    pipe.issue(seq+1, pose, history)
                t.observer = perf_counter()
                if seq == 1:
                    history.authorize(1, 1)
                    self.assertIsNone(reservation(history, 2))
                    self.assertEqual(reservation(history, 5), (1, 5, True))
                    self.assertEqual(reservation(history, 12), (1, 5, True))
                    self.assertEqual(reservation(history, 13), (1, 5, False))
                    self.assertEqual(reservation(history, 15), (1, 5, False))
                    self.assertIsNone(reservation(history, 16))
                if seq == 5:
                    self.assertEqual(notice["arm_s"], f.first_s)
                    self.assertEqual(session.live_crc, {5: f.crc})
                else:
                    self.assertIsNone(notice)
                t.callback = t.post = perf_counter()
                rows.append(t)
                del f, full
            self.assertEqual(history.frames[0].result().seq, 5)
            self.assertEqual(ledger.report(5)["decoder"]["repaired_frames"], 5)
            self.assertEqual(audit_clock(rows, origin, serial=False)["pending_limit"], 1)
            self.assertIsNone(pipe.pending)
            with self.assertRaisesRegex(ValueError, "no_pending_receive"):
                pipe.take(6, history)
        finally:
            pipe.close()
            history.close()
        room()

    def test_completed_future_cannot_be_overwritten_or_rebound(self):
        room()
        camera = PacketCamera(SEED, Ledger())
        history = History(offload=True)
        pipe = OneAhead(camera, history.worker, perf_counter())
        try:
            pipe.issue(1, (None, 0), history)
            pipe.pending[2].result()
            with self.assertRaisesRegex(ValueError, "capacity_or_order"):
                pipe.issue(2, (None, 0), history)
            with self.assertRaisesRegex(ValueError, "changed_reservation"):
                pipe.take(2, history)
            history.notice = dict(first=1, generation=2)
            with self.assertRaisesRegex(ValueError, "changed_reservation"):
                pipe.take(1, history)
            self.assertEqual(pipe.consumed, 0)
        finally:
            pipe.close()
            history.close()
        room()


if __name__ == "__main__":
    unittest.main()
