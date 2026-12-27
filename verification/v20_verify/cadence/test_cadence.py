"""Failure gates, without needing the pre-rendered suite."""
from concurrent.futures import Future
from dataclasses import replace
import json
from multiprocessing import freeze_support
import unittest
from unittest.mock import patch

from bench import IsolatedStation, TEST, link, memory, np, w, windows, fast, project_receipt
from fixture import pack, packets, batches, pattern
from geometry_v11.v20.cadence import evidence
from geometry_v11.v20.cadence import live
from geometry_v11.v20.cadence import merge, stream, worker
from geometry_v11.v20.cadence.worker import _restore
from test_turns import observation, sim
import test_joint


class TestGate(unittest.TestCase):
    def test_gap_and_late_worker_result(self):
        station=IsolatedStation(TEST,sim.camera("hd_crop"),calibrated_id=TEST.calib_id,solver="joint")
        self.addCleanup(station.close)
        first=observation(1)
        station.accept(first)
        station.begin_turns(first,confirmed=True,now=first.complete_s)
        stale=link.Measurement(1,8,station.collect.segment,{}, {}, 12., None, 8*648000)
        station.task=Future()
        station.result=stale
        self.assertFalse(station.accept(observation(3))["compatible"])
        self.assertIsNone(station.result)
        self.assertEqual(station.turn_state["reason"],"live_gap")
        station.task.set_result(stale)
        self.assertFalse(station.accept(observation(4))["compatible"])
        self.assertEqual(station.counts["expired_fit"],1)
        self.assertIsNone(station.result)
        station.result=replace(stale, segment=station.collect.segment)
        station.expire(.24)
        self.assertIsNone(station.result)
        self.assertEqual(station.turn_state["reason"],"stalled")
        station.close()
        self.assertFalse(station.pool._buffer)

    def test_crc_and_readonly(self):
        p=np.zeros((8,10,6),w.DTYPE)
        f=replace(observation(1),crc=w.crc32(p[0]))
        with self.assertRaisesRegex(ValueError,"integrity"):
            _restore([f]*8,p)
        p[7,1,4]["left"]=128
        p.flags.writeable=False
        with self.assertRaisesRegex(ValueError,"integrity"):
            _restore([f]*8,p)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            _restore([f]*7,p)

    def test_fps_hole(self):
        t=np.arange(501,dtype=float)*.024
        complete=windows(t)
        self.assertEqual(complete["1"],41)
        self.assertLess(windows(np.delete(t,np.s_[180:183]))["1"],40)
        self.assertLess(windows(t,-.1,t[-1])["1"],40)




class TestVector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        live.build()

    def test_words_and_bad_counters(self):
        ref=link.Duplex(TEST).live
        opt=live.VectorDuplex(TEST).live
        data=bytearray(w.PAYLOAD*w.LIVE)
        ref.data=opt.data=data
        pairs=np.frombuffer(data,w.PAIR)
        pairs["display"]=np.arange(w.COUNT//2,dtype=np.uint32)%256
        raw=np.arange(w.COUNT,dtype=np.uint32)
        # Every legal code with every possible confidence triplet.
        words=((raw%6145)|(((raw//6145)%8)<<13)).astype("<u2")
        pairs["words"]=words.reshape(-1,2)
        good=((words&8191)>0)&((words&8191)<6144)
        nbad=int((~good).sum())
        nout=int((~good|((words&0x6000)!=0x2000)).sum())
        a,b=(d._restore(False,nbad,nout) for d in (ref,opt))
        for x,y in zip(a[:-1],b[:-1],strict=True):
            self.assertEqual(x.tobytes(),y.tobytes())
            self.assertEqual(y.dtype,x.dtype)
            self.assertFalse(y.flags.writeable)
        for d in (ref,opt):
            with self.assertRaisesRegex(ValueError,"point_count"):
                d._restore(False,nbad+1,nout)
        for lane in range(8):
            idx=lane-8
            pairs["words"][idx//2,idx%2]=6145+lane
            for d in (ref,opt):
                with self.assertRaisesRegex(ValueError,"illegal_code"):
                    d._restore(False,nbad,nout)
            pairs["words"][idx//2,idx%2]=words[idx]

    def test_complete_frames(self):
        rng=np.random.default_rng(1027)
        p=np.frombuffer(rng.bytes(w.COUNT*7),w.DTYPE).reshape(720,1280).copy()
        p["disp_q"]%=6145
        p["disp_q"][p["disp_q"]==6144]=65535
        p.flags.writeable=False
        decs=[link.Duplex(TEST),live.VectorDuplex(TEST)]
        frames=[[],[]]
        for full in (False,True):
            for buf,n in batches(packets(pack(p,full)),start=2. if full else 1.):
                for result,dec in zip(frames,decs,strict=True):
                    result.extend(dec.batch(buf,n))
        self.assertEqual([len(t) for t in frames],[2,2])
        for a,b in zip(*frames,strict=True):
            for field in ("q","conf","trusted","preview"):
                self.assertEqual(getattr(a,field).tobytes(),getattr(b,field).tobytes())
            self.assertEqual(a.crc,b.crc)
        tx=fast.Raster().draw(frames[0][0])
        self.assertEqual(tx.tobytes(),live.VectorRaster().draw(frames[1][0]).tobytes())



class DeferredStub:
    def resolve(self,ticket,matrix,cam):
        self.request=ticket,matrix,cam
        self.future=Future()
        self.future.set_running_or_notify_cancel()
        return self.future

    def shutdown(self,**_):
        pass


class TestDeferred(unittest.TestCase):
    arm=test_joint.Joint.arm
    release=test_joint.Joint.release
    advance=test_joint.Joint.advance
    witness=test_joint.Joint.witness

    def setUp(self):
        self.cam=sim.camera("hd_crop")
        self.position=1
        with patch.object(worker,"_Mailbox",DeferredStub):
            station=IsolatedStation(TEST,self.cam,calibrated_id=TEST.calib_id,
                                    solver="panel",defer_joint=True)
        self.station=station
        self.addCleanup(station.close)
        station.accept(observation(1))
        self.arm()
        for yaw in (16,40,65):
            self.release(yaw)
            self.witness()
            out=self.advance(3)
        self.assertEqual(out["phase"],"combining")
        self.assertNotIn("joint",out)
        self.assertNotIn("summary",out)
        self.future=station.pool.future
        self.answer=merge.resolve(*station.pool.request)

    def test_delayed(self):
        self.advance(3)
        with self.assertRaisesRegex(ValueError,"association_in_progress"):
            self.arm()
        self.future.set_result(self.answer)
        self.advance(1)
        report=self.station.turn_state
        self.assertEqual(report["phase"],"complete")
        self.assertTrue(report["joint"]["compatible"])
        self.assertEqual(report["joint"]["valid_paths"],8)
        self.assertFalse(report["joint"]["accuracy_verified"])
        self.assertEqual(len(self.station.merge_history),1)

    def test_historical_evidence(self):
        # Direct numerical projection only. No calibration or camera registered.
        ticket,matrix,cam=self.station.pool.request
        answer=self.answer[2]
        inputs=[]
        for i,(_,last,stamp) in enumerate(ticket.source):
            p=pattern(500+i)
            mask=w.reliable(p["disp_q"],p["conf"])
            f=replace(observation(last),pixels=p,tick=stamp,crc=w.crc32(p),trusted=mask)
            inputs.append(evidence._Exposure(f,last+4,stamp+4*648000))
        g=evidence._Group(ticket,matrix,answer,tuple(inputs),cam)
        report=g.value
        self.assertEqual(report.views[-1].confirmed_on,ticket.last_live[0])
        self.assertFalse(report.accuracy_verified)
        for i,v in enumerate(report.views):
            self.assertEqual(v.name,answer["visits"][i])
            self.assertEqual(v.last,ticket.source[i][1])
            self.assertAlmostEqual(v.movement_px,answer["projection"]["movement_px"][i])
            self.assertEqual(v.corners_mm.shape,(8,3))
            self.assertEqual(v.uv_left.shape,(8,2))
            self.assertTrue(np.all(v.uv_left[:,0]>v.uv_right[:,0]))
            self.assertEqual(v.raw_left.tobytes(),inputs[i].still.pixels["raw_left"].tobytes())
            self.assertEqual(v.raw_right.tobytes(),inputs[i].still.pixels["raw_right"].tobytes())
            for plane in (v.corners_mm,v.q6,v.trusted,v.raw_left,v.points):
                with self.assertRaises(ValueError):
                    plane.setflags(write=True)
            idx=v.points["index"]
            self.assertGreater(len(idx),0)
            np.testing.assert_array_equal(v.points["gray"],v.left[4::8,4::8].ravel()[idx])
            self.assertTrue(np.all(v.trusted[4::8,4::8].ravel()[idx]))
        with self.assertRaisesRegex(ValueError,"unrelated_exposure"):
            _=replace(g,exposures=g.exposures[::-1]).value
        with self.assertRaisesRegex(ValueError,"wrong_joint_decision"):
            evidence.project_views(matrix,dict(answer,valid_paths=0),cam)
        with self.assertRaisesRegex(ValueError,"wrong_final_proof"):
            _=replace(g,ticket=replace(ticket,last_live=(0,0))).value

    def test_offline_manifest_does_not_grant_approval(self):
        self.future.set_result(self.answer)
        self.advance(1)
        group=project_receipt((self.position,self.station.last_joint),self.cam)
        serialized=json.dumps(group,default=lambda x:x.tolist(),allow_nan=False)
        self.assertFalse(group["physical"] or group["accuracy_verified"])
        self.assertTrue(group["repeat_only"] and group["computed_after_trial"])
        self.assertNotIn("raw_left",serialized)
        self.assertEqual(group["confirmed_on"]+1,group["first_corroborated"])
        self.assertEqual(len(group["views"]),3)
        for v in group["views"]:
            self.assertEqual(v["uv_left"].shape,(8,2))
            np.testing.assert_array_equal(v["uv_left"][:,1],v["uv_right"][:,1])
            c=v["corners_mm"]
            dim=np.linalg.norm(c[[1,2,4]]-c[0],axis=1)
            np.testing.assert_allclose(np.r_[np.sort(dim[1:])[::-1],dim[0]],self.answer[2]["dims"])

    def test_selected_pose_must_remain_current(self):
        self.future.set_result(self.answer)
        st=self.station
        frame=observation(self.position+1)
        mark=st.accept(frame)
        # Ensure this test exercises a different hypothesis from the primary.
        r=st.result
        name=self.answer[2]["visits"][-1]
        other=next(o for o in r.options if o.name==name)
        accepted=replace(other,box=dict(other.box),probe=lambda *_:dict(ok=True))
        st.result=replace(r,options=(accepted,))
        self.assertTrue(stream._supports_selection(st,frame,mark))
        self.assertFalse(stream._supports_selection(st,frame,dict(mark,tick=frame.tick-1)))
        self.assertFalse(stream._supports_selection(st,frame,dict(mark,measurement_end=r.first)))
        st.result=replace(r,options=(replace(accepted,probe=lambda *_:dict(ok=False)),))
        self.assertFalse(stream._supports_selection(st,frame,mark))
        self.assertNotIn("repeat_only",stream._model(st,mark))

    def test_late_after_gap(self):
        self.station.accept(observation(self.position+2))
        self.future.set_result(self.answer)
        self.station.accept(observation(self.position+3))
        self.assertEqual(self.station.turn_state["reason"],"live_gap")
        self.assertEqual(self.station.counts["expired_joint"],1)
        self.assertFalse(self.station.merge_history)

    def test_late_after_cancel_and_rearm(self):
        old=self.station.result
        self.station.cancel_turns("new_object")
        self.arm()
        self.assertIsNone(self.station.result)
        self.station.task=Future()
        self.station.task.set_result(old)
        self.future.set_result(self.answer)
        self.advance(1)
        self.assertIsNone(self.station.result)
        self.assertEqual(self.station.counts["prearm_fit"],1)
        self.assertEqual(self.station.turn_state["phase"],"armed")
        self.assertFalse(self.station.merge_history)

    def test_cancel_while_fit_without_rearming(self):
        st=self.station
        old=st.result
        st.cancel_turns("new_object")
        self.arm()
        st.task=Future()
        st.cancel_turns("operator_cancel")
        self.assertFalse(st.collect.pending or st.collect.records)
        st.task.set_result(old)
        mark=st.accept(observation(self.position+1))
        self.assertFalse(mark["compatible"])
        self.assertIsNone(st.result)
        self.assertEqual(st.counts["prearm_fit"],1)
        self.assertEqual(st.counts["modeled"],0)
        self.assertEqual(st.turn_state["phase"],"closed")

    def test_changed_live(self):
        self.station.result=None
        self.advance(1)
        self.future.set_result(self.answer)
        self.advance(1)
        self.assertEqual(self.station.turn_state["phase"],"closed")
        self.assertFalse(self.station.merge_history)

    def test_wrong_reply(self):
        kind,token,answer,t=self.answer
        self.future.set_result((kind,replace(token,run=token.run+1),answer,t))
        self.advance(1)
        self.assertEqual(self.station.turn_state["reason"],"wrong_association")
        self.assertIsNone(self.station.result)
        self.assertFalse(self.station.merge_history)

    def test_damaged_request(self):
        token,matrix,cam=self.station.pool.request
        with self.assertRaisesRegex(RuntimeError,"turn_identity"):
            merge.resolve(token,matrix[::-1],cam)

    def test_stall(self):
        self.station.expire(self.station.last_live_s+.125)
        self.future.set_result(self.answer)
        self.station.expire(self.position*.024+.25)
        self.assertEqual(self.station.turn_state["reason"],"stalled")
        self.assertFalse(self.station.merge_history)

if __name__=="__main__":
    freeze_support()
    memory()
    unittest.main()
