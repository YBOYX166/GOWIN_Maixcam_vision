"""Whole-round reuse must not reuse a prior frame ID, pending fit or image."""
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import Mock, patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"analytic_walk"))
from motion_rig import PROFILE
from geometry_v11.v20.requested import Motion
from geometry_v11.v20.requested.series import CLEAR, Series, clear_to_change, tp
from geometry_v11.v20.trackproof.contract import PERIOD


def empty():
    seq = list(range(441,441+CLEAR))
    state = [(k,"no_target",0,1.) for k in seq]
    track = NS(failure=None,queue=deque(),_proof=None,_poll=Mock(),
               path=[(k,None,0,0,"no_foreground",1.) for k in seq])
    return NS(failure=None,count=3,armed=None,future=None,audit=[1,2,3],
              timeline=NS(latest=0,entries=[1,2,3],wait=385),log=state,track=track)


class Control(TestCase):
    def test_clear_needs_two_independent_observations(self):
        s = empty()
        self.assertTrue(clear_to_change(s))
        for reason in ("floor_lost","multiple_foregrounds","ok"):
            s.track.path[-2] = (451,None,0,0,reason,1.)
            self.assertFalse(clear_to_change(s))
        s = empty()
        s.log[0] = (441,"uncertain",0,1.)
        self.assertFalse(clear_to_change(s))
        s = empty()
        s.log.pop()
        self.assertFalse(clear_to_change(s))

    def test_pending_fit_or_camera_cannot_be_replaced(self):
        for field, value in (("failure","camera_moved"), ("armed",(1,)),("future",Future()),
                             ("audit",[1,2])):
            s = empty()
            setattr(s,field,value)
            self.assertFalse(clear_to_change(s))
        s = empty()
        s.track.queue.append(Future())
        self.assertFalse(clear_to_change(s))
        s = empty()
        s.track._proof = Future()
        self.assertFalse(clear_to_change(s))
        s = empty()
        s.timeline.wait=1000
        self.assertFalse(clear_to_change(s))

    def test_absolute_future_and_prior_ids(self):
        t = object.__new__(Motion)
        t._proof,t.queue,t.permits = None,deque(),[]
        t.tracker,t.failure,t.ready = True,None,0.
        t.path = [(901,2),(902,3),(903,3)]
        t.finished = [(901,1.),(902,2.),(903,3.)]
        t.evidence = dict(chain_still_observed=True,compatible=True)
        for other in (1,2,3,900,901,904):
            t.evidence["request"] = [(other-10,other)]
            self.assertFalse(t.passed(903,3.1))
        t.evidence["request"]=[(892,902)]
        self.assertFalse(t.passed(903,2.9))
        self.assertTrue(t.passed(903,3.1))
        self.assertEqual(t.permits,[(903,3,3.,3.1)])
        t.path[1]=(899,3)
        self.assertFalse(t.passed(903,3.1))

    def mock_series(self):
        q = object.__new__(Series)
        q.failure,q.previous,q.closed = None,None,False
        q.profile,q.epoch = PROFILE,2
        q.active = Mock(first_seq=901)
        q.recent,q.seen=deque(),set()
        return q

    def test_no_history_from_old_round(self):
        for epoch,first in ((1,901),(2,900)):
            q=self.mock_series()
            with self.assertRaisesRegex(ValueError,"wrong_epoch"):
                q.still(NS(crc=3),dict(epoch=epoch,first=first))
            q.active.still.assert_not_called()
            q.active.cut.assert_called_once()
            with self.assertRaisesRegex(ValueError,"series_closed"):
                q.still(NS(crc=3),dict(epoch=2,first=901))

    def test_keep_clock_and_replay_fence_across_change(self):
        for seq,crc,segment,error in ((903,456,0,"live_gap"),(902,123,0,"series_replay"),
                                      (902,456,1,"live_gap")):
            q=self.mock_series()
            q.previous=NS(seq=901,tick=round(901*PERIOD),segment=0,complete_s=1.)
            q._remember("live",123)
            f=NS(profile=PROFILE,seq=seq,crc=crc,segment=segment,tick=round(seq*PERIOD),
                 complete_s=1.024,first_s=1.001)
            with patch.object(tp,"mark",return_value=f),self.assertRaisesRegex(ValueError,error):
                q.live(f)
            q.active.live.assert_not_called()
            q.active.cut.assert_called_once()


if __name__=="__main__":
    main()
