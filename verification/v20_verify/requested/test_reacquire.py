"""Exercise the discontinuity fence, including delayed worker and token races."""
from collections import deque
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import sys
from unittest import TestCase, main
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytic_walk"))
from motion_rig import PROFILE, PERIOD, STEP
from geometry_v11.v20.requested import reacquire as rr
from geometry_v11.v20.trackproof.contract import Mark


def stamp(seq, segment=0):
    return Mark(PROFILE, seq, round(seq * PERIOD), 0, 865, 865, segment,
                43, 77, 550123, seq+681, seq*STEP-.002, seq*STEP)


def session(seq, wait):
    return NS(timeline=NS(entries=[1, 2], wait=wait), failure=None,
              future=None, track=NS(failure=None, queue=deque(), _proof=None,
                                      _poll=Mock(), _pop=Mock()), close=Mock(),
              cut=Mock(), first_seq=seq, still=Mock())


class Boundaries(TestCase):
    def controller(self):
        q = object.__new__(rr.Reacquire)
        q.profile = PROFILE
        q.failure, q.closed, q.draining = None, False, False
        q.epoch, q.previous = 2, stamp(151)
        q.losses, q.recent, q.seen, q.records = deque(), deque(), set(), deque()
        q.active = session(101, 207)
        q.detach = Mock(return_value=rr.Drain(2, 2, 151, True))
        def spawn(first):
            q.active = session(first, 0)
            q.epoch += 1
        q._start = Mock(side_effect=spawn)
        q._remember("live", q.previous.crc)
        return q

    def setUp(self):
        self.time = Mock()
        for p in [patch.object(rr, "perf_counter", self.time),
                  patch.object(rr.tp, "mark", lambda f: f),
                  patch.object(rr, "summary", return_value={"failure":"loss_revoked"}),
                  patch.object(rr.Series, "live", return_value="started")]:
            p.start()
            self.addCleanup(p.stop)

    def feed(self, q, f, **kw):
        self.time.return_value = f.complete_s+.0001
        return q.live(f, **kw)

    def test_only_small_physical_gaps(self):
        prev = stamp(151)
        for skip in (1,2,3):
            self.assertTrue(rr.short_loss(prev, stamp(152+skip,1)))
        good = stamp(153,1)
        for bad in [stamp(153), stamp(153,2), stamp(152,1), stamp(151,1), stamp(156,1),
                    stamp(150,1), replace(good, tick=good.tick+30000),
                    replace(good, first_s=prev.complete_s-.01),
                    replace(good, complete_s=prev.complete_s+.121),
                    replace(good, profile=object())]:
            self.assertFalse(rr.short_loss(prev,bad))
            q = self.controller()
            with self.assertRaises(ValueError):
                self.feed(q, bad)
            q.detach.assert_not_called()
            q._start.assert_not_called()
            self.assertTrue(q.failure)

    def test_abort_ack_bound_to_old_issuance(self):
        ack = rr.Drain(2, 2, 151, True)
        for bad in (None, replace(ack, epoch=1), replace(ack, issued=1),
                    replace(ack, through=152), replace(ack, empty=False), replace(ack, empty=1)):
            q = self.controller()
            q.detach.return_value = bad
            with self.assertRaisesRegex(ValueError, "undrained_history"):
                self.feed(q, stamp(153,1))
            self.assertTrue(q.failure)
            q._start.assert_not_called()

    def test_wait_does_not_consume_or_reuse(self):
        q, stage = self.controller(), Mock(return_value=None)
        old = q.active
        old.future = Future()
        old.track._proof = Future()
        for seq in (153,154):
            d = self.feed(q, stamp(seq,1), stage=stage)
            self.assertFalse(d.single or d.joint)
        self.assertEqual(q.losses[-1]["lost"],1)
        old.future.set_result({"stale":True})
        self.assertEqual(self.feed(q, stamp(155,1),stage=stage).reason, "draining_old_fit")
        old.track._proof = None
        old.track.queue.append(Future())
        self.assertEqual(self.feed(q, stamp(156,1),stage=stage).reason, "draining_old_fit")
        old.track.queue.clear()
        stage.assert_not_called()
        old.close.assert_not_called()
        self.assertEqual(self.feed(q, stamp(157,1),stage=stage), "started")
        old.cut.assert_called_once_with("loss_revoked")
        old.close.assert_called_once()
        self.assertEqual(q.records[-1]["failure"], "loss_revoked")
        self.assertEqual(q.active.timeline.wait,207)
        q._start.assert_called_once_with(157)
        q.detach.assert_called_once_with(2,151)
        stage.assert_called_once_with(q,stamp(157,1))
        self.assertEqual(q.losses[-1]["restart"],157)
        self.assertEqual(q.epoch,3)
        self.assertTrue(all(("live",stamp(k).crc) in q.seen for k in (151,153,154,155,156)))

    def test_wait_for_sender_without_blocking_or_reusing(self):
        for mode in ("ok","wrong","failed","cancelled"):
            q, token = self.controller(), Future()
            q.detach.return_value = token
            self.feed(q, stamp(153,1))
            hold = self.feed(q, stamp(154,1))
            self.assertEqual(hold.reason, "draining_old_history")
            self.assertFalse(hold.single or hold.joint)
            q._start.assert_not_called()
            if mode=="ok":
                token.set_result(rr.Drain(2,2,151,True))
                self.assertEqual(self.feed(q,stamp(155,1)), "started")
                q._start.assert_called_once_with(155)
                continue
            if mode=="wrong":
                token.set_result(rr.Drain(2,2,152,True))
            elif mode=="failed":
                token.set_exception(ValueError("producing"))
            else:
                token.cancel()
            with self.assertRaisesRegex(ValueError, "failed_drain|undrained_history"):
                self.feed(q,stamp(155,1))
            self.assertTrue(q.failure)
            q._start.assert_not_called()

    def test_replay_and_second_loss_never_restart(self):
        for bad, code in [(replace(stamp(154,1),crc=stamp(151).crc),"series_replay"),
                          (stamp(155,2),"unsettled_loss")]:
            q = self.controller()
            self.feed(q,stamp(153,1))
            with self.assertRaisesRegex(ValueError,code):
                self.feed(q,bad)
            q._start.assert_not_called()
            self.assertEqual(q.detach.call_count,1)

    def test_reject_stale_arms_and_unexpected_history(self):
        for seq in (153,154):
            q = self.controller()
            if seq==154:
                self.feed(q,stamp(153,1))
            with self.assertRaisesRegex(ValueError,"receipt_across_loss"):
                self.feed(q,stamp(seq,1),record={"epoch":2})
            q._start.assert_not_called()
        q = self.controller()
        self.feed(q,stamp(153,1))
        with self.assertRaisesRegex(ValueError, "history_after_revoke"):
            q.still(None,{"epoch":2})
        q.active.still.assert_not_called()
        with self.assertRaisesRegex(ValueError,"series_closed"):
            self.feed(q,stamp(154,1))

    def test_profile_and_expiry_checked_before_staging(self):
        for f, delay in [(stamp(153,1),.121),(stamp(153,1),-.010),
                         (replace(stamp(153,1),profile=None),0.)]:
            q, stage = self.controller(), Mock()
            self.time.return_value = f.complete_s+delay
            with self.assertRaises(ValueError):
                q.live(f, stage=stage)
            stage.assert_not_called()
            q.detach.assert_not_called()


if __name__ == "__main__":
    main()
