"""Replay, scheduling and geometric checks around a new E99 burst.

Uses synthetic observations only. No changes to in-flight station state.
"""
from concurrent.futures import Future
from contextlib import closing
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

from dev_roll import np
from test_flank import Receiver, Scene, grid, sample, DTYPE
from geometry_v11.v19 import acquire, face_veto as veto
from geometry_v11.v19.session import Automatic, Receipt, Nomination


def stamp(k):
    return Receipt((99,4,7,2),k&0xffffffff,642512*k,900+k,(102+k,400+k))


def headers(identities):
    return [dict(frame_id=r.number, crc32=r.crc, certificate=dict(tick=r.tick)) for r in identities]


class History(unittest.TestCase):
    def test_overlap_and_single_replay(self):
        for start in (120,0xfffffffc):
            ids = [stamp(start+i) for i in range(8)]
            old = stamp(start-5)
            kept = (old, ids[0], ids[3], ids[7])
            raw, keys = headers(ids), [r.eyes for r in ids]
            acquire.prior_eyes(raw,keys,kept)
            for i in (0,2,7):
                for side in [0,1]:
                    changed=list(keys[i])
                    changed[side]=old.eyes[side]
                    values=keys.copy()
                    values[i]=tuple(changed)
                    with self.assertRaisesRegex(ValueError,"replayed"):
                        acquire.prior_eyes(raw,values,kept)

    def test_same_pixel_key_wrong_identifiers(self):
        rows=[stamp(80+k) for k in range(8)]
        for mod in (dict(session=(99,4,7,9)),dict(number=20),dict(tick=4444),dict(crc=34)):
            saved = (replace(rows[0],**mod),rows[-1])
            with self.assertRaisesRegex(ValueError,"replayed"):
                acquire.prior_eyes(headers(rows), [r.eyes for r in rows], saved)
        with self.assertRaisesRegex(ValueError,"wrong_burst_end"):
            acquire.prior_eyes(headers(rows), [r.eyes for r in rows], (stamp(77),))

    def test_hidden_eye_in_unprocessed_frame_never_fits(self):
        scene=Scene()
        driver=Receiver(scene.cam,42)
        base=scene.render()
        old=driver.emit(sample(base,1),1)[0][-1]
        first=Receipt((99,8,1,1),1,old["certificate"]["tick"],old["crc32"],acquire.eye_keys(old))
        for i in range(9,17):
            raw=sample(base,i)
            if i==12:
                x=np.frombuffer(raw,DTYPE).copy()
                x["raw_right"]=np.frombuffer(old["raw"],DTYPE)["raw_right"]
                raw=x.tobytes()
            driver.emit(raw,i)
        latest=driver.ring[-1]
        saved=(first,Receipt(first.session,16,latest["certificate"]["tick"],latest["crc32"],
                             acquire.eye_keys(latest)))
        # Eight internally distinct stereo pairs can still contain one old eye.
        self.assertEqual(len(acquire.verified(driver.geom,tuple(driver.ring))[1]),8)
        with patch.object(acquire,"cold") as fit:
            result=acquire.initialize(driver.geom, tuple(driver.ring), retained=saved)
            self.assertEqual(result[:2], (None,"replayed_burst_eye"))
            fit.assert_not_called()

    def test_hard_fault_survives_in_receive_ring(self):
        scene=Scene()
        base=scene.render()
        for eye in ("raw_right","raw_left"):
            driver=Receiver(scene.cam,42)
            started=[]
            def submit(*args,**options):
                started.append(([f["frame_id"] for f in args[2]],options["retained"]))
                return Future()
            ctrl=Automatic(driver.geom,grid(),refinement="refine",temporal_guard=True,open_faces=True)
            with closing(ctrl),patch.object(ctrl.pool,"submit",submit):
                raw=[sample(base,i) for i in range(18)]
                absolute=time.perf_counter()
                ctrl.retry=absolute+9.
                for i,payload in enumerate(raw):
                    with patch("time.perf_counter",return_value=absolute+i/42.):
                        if i==9:
                            copy=np.frombuffer(payload,DTYPE).copy()
                            copy[eye]=np.frombuffer(raw[0],DTYPE)[eye]
                            payload=copy.tobytes()
                        out=ctrl.update(*driver.emit(payload,i))
                    if i==9:
                        self.assertEqual(out,dict(state="unavailable",reason="repeated_eye"))
                    if i<17:
                        self.assertFalse(started)
                self.assertEqual(ctrl.stats["guard_drain"],7)
                self.assertEqual(len(started),1)
                self.assertEqual(started[0][0],list(range(10,18)))
                self.assertEqual(started[0][1][-1].number,17)
                self.assertFalse(ctrl.hold_search)


class Reclaim(unittest.TestCase):
    def setUp(self):
        self.ctrl = Automatic(Receiver(Scene().cam,42).geom,grid(),refinement="refine",
                              temporal_guard=True,open_faces=True)
        self.addCleanup(self.ctrl.close)

    def pending(self,stale=False,expired=False):
        c=self.ctrl
        c.pending=Nomination(c.serial,stamp(16),5.,10.,frozenset({33}),
                             dict(floor_error="weak_floor_consensus"),
                             continuity=c.continuity-int(stale))
        c.pending.facets.append(object())
        c.pending.trace["walls_error"]="unresolved_uprights"
        c.job=Future()
        c.retry=14.
        if expired:
            c.pending=replace(c.pending,submitted=8.4)

    def test_unclaimed_complete_result_is_retired_too(self):
        for whole in (None,object()):
            self.pending(stale=True)
            self.ctrl.job.set_result((whole,"weak_floor_consensus",10.))
            self.ctrl._advance(10.1)
            self.assertIsNone(self.ctrl.live)
            self.assertIsNone(self.ctrl.preview)
            self.assertEqual(self.ctrl.retry,0.)
        self.assertEqual(self.ctrl.stats["continuity_retired"],2)

    def test_late_nomination_is_not_a_bare_desk(self):
        self.pending(expired=True)
        self.ctrl.job.set_result((None,"weak_floor_consensus",1600.))
        self.ctrl._advance(10.1)
        self.assertEqual(self.ctrl.stats["facets_expired"],1)
        self.assertEqual(self.ctrl.stats["retry_after_unusable_search"],1)
        self.assertIsNone(self.ctrl.preview)
        self.assertEqual(self.ctrl.retry,0.)

    def test_unrelated_brightness_cannot_advance_refresh(self):
        c=self.ctrl
        c.preview=object()
        c.preview_uv=np.zeros((2,6,2))
        c.retry=12.
        c.thumbnail=np.zeros((96,128),np.int16)
        image=np.zeros((480,640),np.uint8)
        image[:40,:40]=180
        rows=headers([stamp(k) for k in range(8)])
        for k,row in enumerate(rows):
            row.update(seconds=10.+k/42.)
        with patch("geometry_v11.v19.session.cadence.order"),patch.object(c.pool,"submit",return_value=Future()) as run:
            c._launch(rows,stamp(7),10.2,image)
            run.assert_not_called()
            self.assertEqual(c.stats["preview_owns_motion_check"],1)
            c._launch(rows,stamp(7),12.,image)
            run.assert_called_once()
            self.assertEqual(c.stats["refresh"],1)


class Support(unittest.TestCase):
    def setUp(self):
        self.uv=np.array([[[40.,85.],[40.,20.],[22.,85.],[22.,20.],[55.,85.],[55.,20.]]]*2)
        self.uv[1,:,0]-=8.
        self.data=(np.full((100,100),77,np.uint8),)*2+(
            np.full((100,100),1200,np.uint16),np.full((100,100),194,np.uint8))

    def test_drift_across_footprint_starts_a_new_history(self):
        past=None
        for i in range(4):
            past=veto.Veto.record(dict(frame_id=i,seconds=i*.02),self.uv,self.data,past)
        self.assertTrue(past.ready)
        view=self.uv.copy()
        view[1,[4,5],0]-=1.1
        past=veto.Veto.record(dict(frame_id=4,seconds=.08),view.copy(),self.data,past)
        self.assertTrue(past.ready)
        view[1,[4,5],0]-=1.1
        self.assertFalse(veto.within(past.indices,view))
        row=dict(frame_id=5,seconds=.10)
        self.assertFalse(past.matches(row,view,self.data))
        new=veto.Veto.record(row,view,self.data,past)
        self.assertEqual(len(new.recent),1)
        self.assertTrue(veto.within(new.indices,view))
        for i in range(6,9):
            new=veto.Veto.record(dict(frame_id=i,seconds=i*.02),view,self.data,new)
        self.assertTrue(new.ready)

    def test_clipped_and_degenerate_lattices(self):
        points=veto.lattice(self.uv)
        self.assertTrue(veto.within(points,self.uv))
        for eye in (0,1):
            q=self.uv.copy()
            q[eye,[2,3]]=q[eye,[0,1]]
            self.assertFalse(veto.within(points,q))
            q=self.uv.copy()
            q[eye,4,1]=np.nan
            self.assertFalse(veto.within(points,q))


if __name__=="__main__":
    unittest.main()
