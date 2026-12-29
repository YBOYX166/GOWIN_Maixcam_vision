"""A lost exposure never unlocks the next round before both workers exit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as Item
from unittest import TestCase, main
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"requested"))
from test_retire import fixture, m, CAM
from geometry_v11.v20 import differential as d
from geometry_v11.v20.requested import reacquire, regions


class Cancellation(TestCase):
    def test_first_cause_and_worker_isolation(self):
        stale,_ = fixture()
        other,_ = fixture()
        stale._checkpoint()
        stale.cut("loss_revoked")
        stale.cut("cancelled")
        self.assertEqual(stale.abort,"loss_revoked")
        self.assertEqual(stale.visits,[])
        self.assertEqual(stale.windows,[])
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            stale._checkpoint()
        other._checkpoint()
        with patch.object(regions.still_fast,"_prepare") as prepare:
            with self.assertRaisesRegex(RuntimeError,"cancelled"):
                regions.refit(None,None,checkpoint=stale._checkpoint)
            prepare.assert_not_called()

    def test_revoke_during_numerical_fit(self):
        book,_ = fixture()
        def enter(step):
            book.cut("loss_revoked")
            return 1
        def numerical(fun,x0,jac,**kw):
            fun(0.)
            jac(0.)
            self.fail("an expired step crossed a derivative")
        with patch.object(d,"functions",return_value=(enter,lambda v:0)), \
                patch.object(d,"least_squares",numerical):
            with self.assertRaisesRegex(RuntimeError,"cancelled"):
                d.fit(None,None,None,None,checkpoint=book._checkpoint)

    def test_parallel_identity_still_has_to_exit(self):
        book,_ = fixture()
        started,releasing,saw_cancel = Event(),Event(),Event()
        sessions = [Item(cam=CAM,signatures=tuple(range(i*16,(i+1)*16))) for i in range(3)]
        slots = []
        def make(view):
            slot = Item(recent={0:1})
            slots.append(slot)
            return slot
        def proof(v,c):
            started.set()
            if not releasing.wait(3.):
                raise AssertionError("never released")
        def solving(*args,checkpoint=None,**kwargs):
            if not started.wait(3.):
                raise AssertionError("identity not started")
            book.cut("loss_revoked")
            try:
                checkpoint()
            finally:
                saw_cancel.set()
        with patch.object(d.still_fast,"_Residuals",make),patch.object(d,"solve",solving), \
                patch.object(d.reference,"_identity",proof), ThreadPoolExecutor(1) as pool:
            job = pool.submit(d.freeze,sessions,confirmed=True,same_support=True,
                              parallel_check=True,batched=True,checkpoint=book._checkpoint)
            session = Item(future=job,track=Item(queue=[],_poll=lambda:None,_proof=None))
            try:
                self.assertTrue(saw_cancel.wait(3.))
                self.assertFalse(reacquire.finished(session))
            finally:
                releasing.set()
            with self.assertRaisesRegex(RuntimeError,"cancelled"):
                job.result(3.)
            self.assertTrue(reacquire.finished(session))
        self.assertEqual(len(slots),3)
        self.assertTrue(all(not slot.recent for slot in slots))

    def test_cancel_between_freeze_and_postcheck(self):
        book,_ = fixture()
        book.rebin = True
        book.engine = m.still_fast
        book.detector = "edge_refit"
        def stop(visits,**options):
            self.assertTrue(options["quick_print"])
            options["checkpoint"]()
            book.cut("loss_revoked")
            return Item(digest="0"*64)
        with patch.object(d,"freeze",stop), patch.object(m.floor_shift,"before_release") as floor, \
                patch.object(m.review_once,"review") as review:
            with self.assertRaisesRegex(ValueError,"cancelled"):
                book.solve("extent",confirmed=True,same_support=True)
            floor.assert_not_called()
            review.assert_not_called()
        self.assertEqual(book.abort,"loss_revoked")
        self.assertIsNone(book.outcome)


if __name__=="__main__":
    main()
