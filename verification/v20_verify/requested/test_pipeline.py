"""Request n+1 while fitting n. One work item maximum, no stale presentation."""
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import Mock, patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"multi_chain"))
from test_flow import station, picture, tp, Angles
from geometry_v11.v20.requested import Session


class Pipeline(TestCase):
    def setUp(self):
        for target in (patch.object(tp,"Book"), patch.object(tp,"mark",side_effect=lambda f:f.seq)):
            target.start()
            self.addCleanup(target.stop)
        self.a = station()
        self.addCleanup(self.a.close)
        self.a._pipeline_history = Session._pipeline_history
        self.a.count = 1
        self.job = self.a.future = Future()
        self.screen = Mock()
        self.screen.active.side_effect = AssertionError("stale_check")

    def collect(self):
        for seq in range(131,142):
            state = self.a.live(picture(seq), dict(generation=2, fence=130))
            self.assertEqual(state, (False,False,False,"no_current_measurement"))
        self.assertEqual(self.a.armed[1], list(range(131,139)))
        self.assertEqual([x.seq for x in self.a.armed[2]], [139,140,141])

    def release(self):
        for seq in range(131,139):
            f = picture(seq)
            f.full = True
            self.a.still(f, dict(first=131,generation=2,released_s=1.))

    def test_late_job_observed_not_displayed(self):
        self.collect()
        self.job.set_result((self.screen,{"accepted":True},dict(visit=1,eligible=True)))
        state = self.a.live(picture(142), None)
        self.assertFalse(any(state[:3]))
        self.assertIsNone(self.a.report)
        self.assertIsNone(self.a.screen)
        self.assertEqual([a["visit"] for a in self.a.audit], [1])
        self.screen.active.assert_not_called()

    def test_ready_in_final_history_gap(self):
        self.collect()
        self.job.set_result((self.screen,None,dict(visit=1)))
        with patch.object(self.a.pool,"submit",return_value=Future()) as post:
            self.release()
            post.assert_called_once()
        self.assertFalse(self.a.failure)
        self.assertIsNone(self.a.screen)
        self.assertEqual(len(self.a.audit),1)

    def test_worker_not_ready_no_second_queue(self):
        self.collect()
        with patch.object(self.a.pool,"submit") as post:
            self.release()
            post.assert_not_called()
        self.assertEqual(self.a.failure,"previous_fit_pending")
        self.assertTrue(self.job.cancelled())
        self.assertIsNone(self.a.armed)

    def test_wrong_result_generation_cuts_session(self):
        self.collect()
        self.job.set_result((self.screen,None,dict(visit=2)))
        self.assertEqual(self.a.live(picture(142),None)[-1],"wrong_result_order")
        self.assertFalse(self.a.audit)

    def test_no_rearm_during_history(self):
        self.collect()
        self.assertEqual(self.a.live(picture(142),dict(generation=3,fence=141))[-1],"overlap")

    def test_static_replay_cannot_overlap(self):
        self.a._pipeline_history = Angles._pipeline_history
        self.assertEqual(self.a.live(picture(131),dict(generation=2,fence=130))[-1],"overlap")


class CurrentFrame(TestCase):
    """The third span must be submitted once; no second permit path."""
    def setUp(self):
        a = self.a = Session.__new__(Session)
        a.log = [(210,"locked",3)]
        a.timeline, a.actor, a.track = Mock(), Mock(), Mock()
        a.timeline.entries = [NS(first=k) for k in (1,101,201)]
        a.audit = [dict(visit=i,eligible=True) for i in (1,2,3)]
        a.timeline.live.side_effect = lambda f: (f.seq,"held",3)
        a.track.passed.return_value = True
        a.retired, a.count = [],3
        self.calls = Mock()
        for name in ("timeline","actor","track"):
            self.calls.attach_mock(getattr(a,name), name)

    def frame(self, seq, old=True):
        with patch.object(Angles, "live", return_value=(True,True,old,"ok")):
            return self.a._take(picture(seq), None)

    def test_contour_alone_cannot_trigger_permit(self):
        valid, joint, prior, reason = self.frame(211,False)
        self.assertFalse(self.a.publishable(valid, prior))
        self.assertFalse(joint)
        self.assertEqual(reason, "historical_veto")
        self.a.track.passed.assert_not_called()
        self.a.audit[-1]["eligible"] = False
        valid, joint, prior, reason = self.frame(212)
        self.assertFalse(self.a.publishable(valid, prior))
        self.assertFalse(joint)
        self.assertEqual(reason, "ineligible_visit")
        self.a.track.passed.assert_not_called()
        self.a.audit[-1]["eligible"] = True
        self.assertEqual(self.frame(213), (True,True,True,"ok"))
        self.a.track.passed.assert_called_once()
        self.assertEqual(self.a.track.passed.call_args.args[0], 213)

    def test_start_in_parallel_only_after_window_lock(self):
        self.frame(211)
        self.frame(212)
        self.assertEqual([e[0] for e in self.calls.mock_calls], [
            "timeline.live","actor.lock_window","track.push","track.passed",
            "track.push","timeline.live","track.passed"])
        p,q = self.a.track.push.call_args_list
        self.assertEqual(p.args[1], ((1,11),(101,111),(201,211)))
        self.assertIsNone(q.args[1])
        self.assertEqual([p.args[0].seq,q.args[0].seq],[211,212])

    def test_stale_cannot_use_early_worker(self):
        self.a.timeline.live.side_effect = lambda f: (f.seq,"lost",0)
        self.assertEqual(self.frame(211)[-1],"no_longer_held")
        self.a.track.passed.assert_not_called()
        self.a.track.push.assert_called_once()


if __name__ == "__main__":
    main()
