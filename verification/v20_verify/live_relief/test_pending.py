"""Test the diagnostic before an actual request without running the solver."""
from time import perf_counter
from types import SimpleNamespace as NS
import unittest
from weakref import ref

from test_relief import fixture, np
from geometry_v11.v20.live_relief.pending import Tap, Pending, WAIT
from geometry_v11.v20.auto_pose import Body


class PendingTest(unittest.TestCase):
    def setUp(self):
        camera,self.mask,self.q,self.t,_,plane=fixture()
        plane.cam=camera
        self.body=Body(None,self.mask,None,None)
        plane.locate=lambda q,t,image:self.body
        self.plane=Tap(plane)
        self.select=NS(plane=self.plane,locked=None,sample=Body(None,None,None,None))
        self.time=NS(first=100,latest=0,entries=[],selector=self.select,wait=174)
        self.active=NS(camera=camera,timeline=self.time,failure=None,track=NS(failure=None))
        self.engine=NS(active=self.active,closed=False,failure=None,epoch=3,profile=3,
                       draining=False,losses=[dict(epoch=2,restart=100,wait=174)])
        self.viewer=Pending(stable_only=False)
        self.trust=self.t==0x82

    def feed(self,n,state="busy",*,expire=False,delta=0,alarm=False,model=False):
        t=self.t if not alarm else np.zeros_like(self.t)
        q=self.q+delta
        q.flags.writeable=t.flags.writeable=False
        f=NS(seq=n,q=q,conf=t,trusted=self.trust,crc=n+10,full=False,profile=3,
             complete_s=perf_counter()-(.4 if expire else 0.))
        self.time.seq=n
        self.select.settled=n-99
        self.select.previous=self.active.last=self.engine.previous=f
        self.active.log=[(n,state,0)]
        self.plane.locate(q,t,None)
        decision=NS(single=model,joint=False,seq=n,epoch=self.engine.epoch)
        return self.viewer.view(self.engine,decision,f)

    def test_waiting_three_frames_and_request_starts_over(self):
        n=99+WAIT
        self.assertEqual(self.feed(n).kind,"live_points")
        self.assertEqual(self.feed(n+1,delta=3).kind,"live_points")
        out=self.feed(n+2,delta=6)
        self.assertEqual(out.kind,"pending_surface")
        self.assertEqual(out.first,n)
        self.assertFalse(out.metric_authorized)
        self.assertFalse(hasattr(out,"dims"))
        x,y=out.pixels.T
        np.testing.assert_array_equal(out.code,self.q[y,x]+3)
        self.assertEqual(self.time.entries,[])
        self.time.latest=1
        self.time.entries=[NS(issued=n+3)]
        self.select.locked=self.body
        self.assertEqual(self.feed(n+3,"request").kind,"live_points")
        self.assertEqual(self.feed(n+4,"held").kind,"live_points")
        self.assertEqual(self.feed(n+5,"held").kind,"visible_surface")

    def test_two_good_medians_are_still_raw_then_promote(self):
        self.viewer=Pending()
        for n in range(108,112):
            self.assertEqual(self.feed(n).kind,"live_points")
        patch=self.feed(112,delta=4)
        self.assertEqual((patch.kind,patch.first),("pending_surface",108))
        self.assertEqual(self.feed(113,"uncertain").kind,"live_points")

    def test_third_check_must_still_match(self):
        self.viewer=Pending()
        for n in range(108,112):
            self.feed(n)
        self.assertIsNone(self.feed(112,alarm=True))
        self.assertEqual(self.feed(113).kind,"live_points")

    def test_no_reservation_no_pending(self):
        self.time.wait=0
        for i in range(108,112):
            self.assertEqual(self.feed(i).kind,"live_points")
        self.time.wait=174
        self.assertEqual(self.feed(112).kind,"live_points")

    def test_no_reuse_on_new_sample_or_epoch(self):
        self.feed(108)
        self.feed(109)
        self.select.sample=Body(None,None,None,None)
        self.assertEqual(self.feed(110).kind,"live_points")
        self.engine.epoch+=1
        self.assertEqual(self.feed(111).kind,"live_points")
        self.assertIsNone(self.viewer.walls.shape)

    def test_missing_conflicting_and_late_frames(self):
        self.feed(108)
        self.feed(109)
        self.assertEqual(self.feed(111).kind,"live_points")
        self.assertIsNone(self.feed(112,expire=True))
        self.assertIsNone(self.feed(113,model=True))
        self.assertIsNone(self.feed(114,alarm=True))

    def test_support_lost_then_recovers_never_reuses_first(self):
        self.feed(108)
        self.feed(109)
        self.assertIsNone(self.feed(110,alarm=True))
        self.assertEqual(self.feed(111).kind,"live_points")
        self.assertEqual(self.feed(112,"uncertain").kind,"live_points")
        self.assertEqual(self.feed(113).kind,"live_points")
        self.engine.draining=True
        self.active.failure="loss_revoked"
        self.assertIsNone(self.feed(114))

    def test_cache_is_exposure_local_and_not_a_frame_store(self):
        q=self.q.copy()
        t=self.t.copy()
        self.plane.locate(q,t,None)
        self.assertIsNone(self.plane.candidates(q,t))
        q.flags.writeable=t.flags.writeable=False
        self.plane.locate(q,t,None)
        self.assertIs(self.plane.candidates(q,t)[1],self.mask)
        other=q.copy()
        other.flags.writeable=False
        self.assertIsNone(self.plane.candidates(other,t))
        self.assertIsNone(self.plane.candidates(q,t.copy()))
        held=ref(q)
        del q
        self.assertIsNone(held())
        self.body=None
        self.plane.locate(other,t,None)
        self.assertIsNone(self.plane.candidates(other,t))


if __name__=="__main__":
    unittest.main()
