"""Verify that the executor can release the batch before the joint solve.

Tiny weak-reference sentinels stand in for full frames. The last _run
argument is kept on purpose, as in concurrent.futures, up to callback exit.
"""
from threading import Event
from types import SimpleNamespace as NS
from unittest import TestCase,main
from unittest.mock import patch
import weakref
from test_flow import station,profile,tp
from geometry_v11.v20.multi_chain import _Handoff


class Image:
    def __init__(self,seq):
        self.seq=seq
        self.full=True
        self.profile=profile()


class Owner:
    def __init__(self):
        self.arrived=Event()
        self.continue_add=Event()
        self.solving=Event()
        self.finish=Event()

    def add(self,frames,marks,tail,*,record,live_crc,native_crc):
        self.ids=[f.seq for f in frames]
        self.meta=(marks,tuple(f.seq for f in tail),record,live_crc,native_crc)
        self.arrived.set()
        if not self.continue_add.wait(3):
            raise RuntimeError("test_hung_on_add")
        return dict(eligible=False,reason="no_display",model=None)

    def solve(self,*args,**kw):
        self.solving.set()
        if not self.finish.wait(3):
            raise RuntimeError("test_hung_on_solve")
        return dict(accepted=False,eligible=False,reason="test_joint")

    def cut(self,reason):
        self.reason=reason


class Check(TestCase):
    def test_still_worker_transfers_once(self):
        with patch.object(tp,"Book",new=OwnerFactory):
            worker=station(native_crc={i:i*2 for i in range(101,109)},
                           live_crc={i:i*4 for i in range(101,112)})
        owner=worker.actor
        marks=list(range(101,109))
        receipt=dict(first=101,generation=3,released_s=.2)
        worker.armed=(101,marks,[Image(i) for i in range(109,112)],[])
        seen=[weakref.ref(f) for f in worker.armed[2]]
        worker.count=3
        try:
            for n in marks:
                f=Image(n)
                seen.append(weakref.ref(f))
                worker.still(f,receipt)
                del f
            self.assertTrue(owner.arrived.wait(3))
            self.assertIsNone(worker.armed)
            self.assertTrue(all(r() is not None for r in seen))
            self.assertEqual(owner.ids,marks)
            self.assertEqual(owner.meta,(tuple(marks),(109,110,111),receipt,
                                         [i*4 for i in range(101,112)],
                                         [i*2 for i in marks]))
            owner.continue_add.set()
            self.assertTrue(owner.solving.wait(3))
            self.assertTrue(all(r() is None for r in seen))
            owner.finish.set()
            model,answer,info=worker.future.result(timeout=3)
            self.assertIsNone(model)
            self.assertFalse(answer["accepted"])
            self.assertEqual(info["visit"],3)
        finally:
            owner.continue_add.set()
            owner.finish.set()
            worker.close()

    def test_still_ownership_after_failure(self):
        def fail(*args,**kw):
            raise ValueError("rejected_crc")
        envelope=_Handoff(((Image(99),),(),()))
        with self.assertRaisesRegex(ValueError,"rejected_crc"):
            envelope.add(NS(add=fail))
        self.assertIsNone(envelope.images)
        with self.assertRaisesRegex(ValueError,"history_already_consumed"):
            envelope.add(NS(add=fail))


def OwnerFactory(*args,**kwargs):
    return Owner()


if __name__=="__main__":
    main()
