"""No network, camera, images or labelled poses. Adversarial ordering tests."""
from concurrent.futures import Future
from unittest import TestCase, main
import latch
from receipts import audit
from replay import LimitedDuplex
from geometry_v11.v20.auto_pose.timeline import Request
from geometry_v11.v20.requested import Motion, CaptureBook

CAM = dict(width=1280,height=720,cx=640.,cy=360.,fx=1100.,fy=1100.,baseline_mm=31.,d_cx=.1)


def trial():
    live, js, labels = [], [], []
    events = [Request(k+1,3+k*130,7+k*130).record(403) for k in range(3)]
    decisions = [dict(visit=e["generation"], first=e["first"], eligible=True, reason="ok",
                      start=e["first"]+91.,ready=e["first"]+94.) for e in events]
    trace = dict(track_permits=[], track_done=[], track=[], observer=[], spans=[])
    for i in range(1,404):
        flag = i==399
        live.append(dict(seq=i,tick=i*20,complete=i+.1,decoded=i+.11,accepted=i+.15,
                         delivered=i+.2,valid=flag,selected=flag,combined=flag))
        js.append(dict(seq=i,tick=i*20,complete=i+.1,opened=i+.16,sent=i+.18,
                       ack=i+.4,browser_done=2.*i))
        labels.append([i,2.*i,3 if flag else 0,3 if flag else 0,True])
        trace["track"].append((i,55,22,13,"ok",1.))
        trace["track_done"].append((i,i+.131))
        trace["observer"].append((i,"held",3 if 267<=i<400 else 0,1.))
        trace["spans"].append(dict(first=i+.05))
        if flag:
            trace["track_permits"].append((i,55,i+.131,i+.14))
    evidence=dict(compatible=True,chain_still_observed=True,
                  request=[[e["first"],e["last"]] for e in events])
    report=dict(decisions=decisions,source=dict(stop=403.2),report=dict(accepted=True),
                hands_free=dict(proof_ready=279.,session=dict(events=events),tracking=evidence))
    return live,js,labels,trace,report


class TestReceipts(TestCase):
    def test_cancel_and_drain(self):
        data=trial()
        r=audit(*data)
        self.assertTrue(all(r[k] for k in ("label_records","causal","current_witness",
                        "decisions_in_window","tracking_by_ack","compatible")))
        self.assertEqual(r["canvas_joint"],1)
        row=data[2][398]
        row[3:]=[0,False]
        r=audit(*data)
        self.assertTrue(r["label_records"])
        self.assertEqual(r["canvas_joint"],0)
        self.assertEqual(r["preempted"],[399])
        row[3:]=[3,False]
        self.assertFalse(audit(*data)["label_records"])
        data[3]["track_done"][-1]=(403,403.5)
        data[4]["decisions"][-1]["ready"]=403.3
        result=audit(*data)
        self.assertFalse(result["tracking_by_ack"] or result["decisions_in_window"])
        self.assertFalse(result["current_witness"])

    def test_missing_link_and_replay(self):
        data=trial()
        data[3]["track_permits"][0]=(398,55,398.131,398.14)
        self.assertFalse(audit(*data)["current_witness"])
        data=trial()
        data[3]["track"][398]=(399,88,22,13,"ok",1.)
        self.assertFalse(audit(*data)["current_witness"])
        data=trial()
        data[1][2]["tick"]=41
        self.assertFalse(audit(*data)["causal"])
        data=trial()
        data[4]["hands_free"]["session"]["events"][0]["stationary"]=False
        self.assertFalse(audit(*data)["current_witness"])
        data=trial()
        data[4]["report"]["accepted"]=False
        self.assertFalse(audit(*data)["current_witness"])
        data=trial()
        data[2][1][1]=data[2][2][1]
        self.assertFalse(audit(*data)["label_records"])
        data=trial()
        data[1].pop(1)
        self.assertFalse(audit(*data)["label_records"])

    def test_pending_not_evidence(self):
        m=Motion(CAM)
        try:
            m.evidence=dict(compatible=True,chain_still_observed=True,request=[(1,1)])
            m.ready=1.
            m.path=[(1,5,22,13,"ok",1.)]
            m.finished=[(1,1.)]
            self.assertFalse(m.passed(2,1.))
            f=Future()
            m.queue.append(f)
            self.assertFalse(m.passed(2,1.))
            f.set_result((2,5,22,13,"ok",1.,False,None,1.1,1.2))
            self.assertFalse(m.passed(2,1.1))
            self.assertEqual(m.permits,[])
            other=Future()
            other.set_result((3,5,22,13,"ok",1.,False,None,1.2,1.3))
            m.queue.append(other)
            self.assertTrue(m.passed(3,1.4))
            changed=Future()
            changed.set_result((4,6,22,13,"ok",1.,False,None,1.4,1.5))
            m.queue.append(changed)
            self.assertFalse(m.passed(4,1.6))
        finally:
            m.close()

    def test_review_does_not_block_or_backdate(self):
        from threading import Event
        from time import perf_counter
        from types import SimpleNamespace
        started,release=Event(),Event()

        class Hold:
            def observe(self,f):
                return dict(chain=7,tracks=30,stereo_links=22,reason="ok",terminal=False)

            def report(self,spans):
                started.set()
                if not release.wait(3):
                    raise RuntimeError("test_timeout")
                return dict(compatible=True,chain_still_observed=True,request=spans)

        m=Motion(CAM)
        m.tracker=Hold()
        try:
            m.push(SimpleNamespace(seq=1),((1,1),))
            self.assertTrue(started.wait(2))
            # More frames than the entire queue, with the report still blocked.
            for i in range(2,18):
                m.push(SimpleNamespace(seq=i),None)
                m.queue[-1].result(timeout=2)
            self.assertIsNone(m.failure)
            self.assertFalse(m.passed(17,perf_counter()+1))
            release.set()
            m._proof.result(timeout=2)
            self.assertFalse(m.passed(17,perf_counter()+1))
            m.push(SimpleNamespace(seq=18),None)
            self.assertTrue(m.passed(18,perf_counter()+1))
            self.assertEqual([r[0] for r in m.permits],[18])
            self.assertLessEqual(m.ready,m.permits[0][2])
            m.push(SimpleNamespace(seq=19),((1,1),))
            self.assertEqual(m.failure,"duplicate_motion_review")
        finally:
            release.set()
            m.close()

    def test_last_frame_cut_excluded(self):
        from dataclasses import replace
        client=replace(latch.DIAG,peer=("127.0.0.1",6160))
        book=CaptureBook(client,CAM,source="a"*64,grid_sha="b"*64)
        event=Request(1,3,7,retired=17,why="motion")
        with self.assertRaisesRegex(ValueError,"wrong_window"):
            book.lock_window(event,16)
        book.lock_window(event,17)
        event.retired=None
        self.assertEqual(book.windows,[(7,False)])
        with self.assertRaisesRegex(ValueError,"wrong_window"):
            book.lock_window(event,17)
        book.lock_window(Request(2,130,134,retired=145),144)
        self.assertTrue(book.windows[1][1])
        book.visits=[(None,None,(),{})]*3
        self.assertEqual(book.solve("extent",confirmed=True,same_support=True)["reason"],"moving_stop")
        book.cut("ended")
        self.assertEqual(book.windows,[])

    def test_incomplete_reservation_still_fails(self):
        from dataclasses import replace
        from optical_source import io
        from hashlib import sha256
        client=replace(latch.DIAG,peer=("127.0.0.1",6160))
        _,ref,_=io.fixture()
        for budget in (0,1,2):
            receiver=LimitedDuplex(client,ref.grid,sha256(ref.grid).hexdigest(),3,count=budget)
            self.assertEqual(len(receiver.reserve),budget)
            receiver.close()
            self.assertEqual(receiver.failure,"unfinished" if budget else None)


if __name__=="__main__":
    main()
