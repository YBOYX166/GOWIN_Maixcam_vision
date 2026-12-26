"""Same-exposure renewal, quarantines and disjoint fresh search windows."""
from concurrent.futures import Future
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch
import time
import unittest

import dev_roll
import numpy as np
from test_flank import make_controller, keep
from geometry_v11 import measure
from geometry_v11.v19 import renewal
from geometry_v11.v19.session import Receipt, Nomination


def receipt(i, run=1):
    return Receipt((run,1), i&0xffffffff, (642512*i)&0xffffffffffffffff,
                   700+i, (100+i,200+i))


def sequence(i):
    return [dict(frame_id=j&0xffffffff,crc32=700+j) for j in range(i-7,i+1)]


def proposal(i):
    return Nomination(4, receipt(i), 10., 10., frozenset(f["crc32"] for f in sequence(i)), {})


class Fresh(unittest.TestCase):
    def test_disjoint_window_after_rollover(self):
        for i in (60,0xfffffffc):
            a=proposal(i)
            visit=renewal.Revisit(a.stamp,a.crcs,a.serial,5)
            for n in (1,7,8,10,24,66):
                self.assertEqual(visit.ready(receipt(i+n),sequence(i+n),4,5,42),8<=n<64)
            for ident,epoch,c in ((3,5,1),(4,6,1),(4,5,2)):
                self.assertFalse(visit.ready(receipt(i+8,c),sequence(i+8),ident,epoch,42))
            self.assertFalse(visit.ready(receipt(i+8),sequence(i+8),4,5,30))
            for bad in ({"frame_id":(i+2)&0xffffffff,"crc32":5},{"frame_id":(i+4)&0xffffffff,
                         "crc32":700+i}, {}, None):
                row=sequence(i+8)
                row[3]=bad
                self.assertFalse(visit.ready(receipt(i+8),row,4,5,42))

    def test_no_fast_path_on_unrelated_or_dangerous_refusals(self):
        for reason in ("motion_at_object","hidden_edge","shadow","unverified",
                       "competing_foreground","occluding_layer","printed_panel",""):
            trace=dict(floor_error="weak_floor_consensus",walls_error="unresolved_uprights",
                       facets_error=reason)
            self.assertFalse(renewal.retryable(trace))
        trace["facets_error"]="ambiguous_border"
        self.assertTrue(renewal.retryable(trace))
        trace["floor_error"]="no_lower_span"
        self.assertFalse(renewal.retryable(trace))

    def test_no_spin_or_overlap_after_a_decline(self):
        driver,ctrl,payloads,scene=make_controller()
        seen=[]
        def decline(*args,**kwargs):
            seen.append(tuple(f["frame_id"] for f in args[2]))
            kwargs["trace"].update(floor_error="weak_floor_consensus",
                                   walls_error="unresolved_uprights",facets_error="ambiguous_border")
            x=Future()
            x.set_result((None,"weak_floor_consensus",0.1))
            return x
        with closing(ctrl), patch.object(ctrl.pool,"submit",decline):
            # Advance the receiver on an exact synthetic clock. No waiting
            # on OS scheduling can turn this into a conventional cooldown.
            base=time.perf_counter()
            for k,p in enumerate(payloads[:33]):
                with patch("time.perf_counter",return_value=base+k/42.):
                    out=ctrl.update(*driver.emit(p,k))
                self.assertNotIn(out["state"],("facets","live","pose"))
            self.assertEqual(ctrl.stats["fresh_retries"],2)
            self.assertEqual([list(range(i,i+8)) for i in (0,8,16)],
                             [list(s) for s in seen])


class DoubleNomination(unittest.TestCase):
    def test_old_visible_faces_do_not_replenish_two_retries(self):
        from dataclasses import replace
        from test_flank import offer, sample
        driver,ctrl,payloads,scene=make_controller()
        raw=scene.render()
        payloads.extend(sample(raw,i) for i in range(34,37))
        starts=[]
        def declined(*args,**kw):
            starts.append(args[2][-1]["frame_id"])
            kw["trace"].update(floor_error="weak_floor_consensus",
                               walls_error="unresolved_uprights",facets_error="ambiguous_border")
            job=Future()
            job.set_result((None,"weak_floor_consensus",.2))
            return job
        base=time.perf_counter()
        with closing(ctrl):
            with patch("time.perf_counter",return_value=base):
                offer(driver,ctrl,payloads,scene)
            with patch.object(ctrl.pool,"submit",declined):
                for k in range(8,37):
                    with patch("time.perf_counter",return_value=base+(k-7)/42.):
                        if k==10:
                            ctrl.preview_id=replace(ctrl.preview_id,submitted=base-2.41)
                            ctrl.retry=0.
                        result=ctrl.update(*driver.emit(payloads[k],k))
                        if k>=9:
                            keep(result,driver.ring[-1])
                self.assertEqual(starts,[10,18,26])
                self.assertEqual(ctrl.stats["fresh_retries"],2)
                self.assertEqual(ctrl.retries,2)
                self.assertIsNone(ctrl.revisit)

    def test_real_double_challenge_no_inherited_votes(self):
        from geometry_v11.v19 import acquire, discover_planes
        driver,ctrl,payloads,scene=make_controller()
        original=discover_planes.find
        def unresolved(*args,**kwargs):
            try:
                original(*args,**kwargs)
            except measure.NUMERIC:
                pass
            raise ValueError("unresolved_uprights")

        # Force only the two *upstream* refusals to enter the open route.
        # Both workers build independent projections from disjoint bursts.
        with closing(ctrl), patch.object(acquire.support,"fit",side_effect=ValueError("weak_floor_consensus")), \
             patch.object(discover_planes,"find",side_effect=unresolved):
            clock=time.perf_counter()
            def step(k):
                with patch("time.perf_counter",return_value=clock+k/42.):
                    out=ctrl.update(*driver.emit(payloads[k],k))
                    if k in (7,15):
                        ctrl.job.result(timeout=12.)
                        self.assertEqual(len(ctrl.pending.facets),1)
                    return out
            for k in range(8):
                step(k)
            self.assertEqual(step(8)["state"],"checking")
            for k in range(9,15):
                keep(step(k),driver.ring[-1])
            old=ctrl.preview
            ctrl.retry=0.
            keep(step(15),driver.ring[-1])
            self.assertTrue(ctrl.pending.crcs.isdisjoint(ctrl.preview_id.crcs))
            result=step(16)
            keep(result,driver.ring[-1])
            self.assertEqual((result["initial"],ctrl.preview_id.stamp.number),(7,15))
            self.assertIsNot(old,ctrl.preview)
            self.assertIsNone(ctrl.joint_frame)
            self.assertIsNone(ctrl.preview_veto)
            result=step(17)
            keep(result,driver.ring[-1])
            self.assertEqual(result["initial"],15)
            self.assertEqual(ctrl.stats["renewal_frames"],1)
            self.assertEqual(ctrl.stats["facet_frames"],9)
            self.assertEqual(ctrl.stats["published"],0)
            self.assertEqual(ctrl.retries,0)


class Cross(unittest.TestCase):
    def setUp(self):
        self.a=proposal(37)
        self.stamp=receipt(49)
        self.uv=np.zeros((2,6,2))
        self.raw=dict(frame_id=49,crc32=749,cfg_epoch=99,calib_id=7,generation=1,
                      certificate=dict(tick=self.stamp.tick),seconds=10.2)
        self.face=dict(left=self.uv[0],right=self.uv[1],frame=measure.identity(self.raw))
        self.probe=SimpleNamespace(eye_keys=tuple(receipt(k).eyes for k in range(30,38)),
                                   challenge=lambda data,frame:self.face)
        self.ctrl=SimpleNamespace(preview=self.probe,preview_id=self.a,
             preview_uv=self.uv,preview_misses=0,recheck_used=False,recheck_left=0,
             continuity=0,preview_veto=SimpleNamespace(number=48,time=10.18),
             recent=[receipt(48),self.stamp])

    def test_only_unchanged_confirmed_and_uninterrupted(self):
        self.assertIsNone(renewal.JointFrame.arm(self.ctrl,self.probe))
        for name,value in (("recent",[]),("continuity",1),("preview_misses",1),
                ("recent",[receipt(47),self.stamp]),("recent",[receipt(48,2),self.stamp]),
                ("preview_veto",None),("preview_veto",SimpleNamespace(number=8)),
                ("recheck_used",True),("recheck_left",1),("preview_uv",None)):
            with patch.object(self.ctrl,name,value):
                self.assertIsNone(renewal.JointFrame.arm(self.ctrl,object()))

    def test_not_a_held_pose(self):
        joint=renewal.JointFrame.arm(self.ctrl,object())
        self.assertIsNotNone(joint)
        def release(uv=None,serial=4,stamp=None,now=10.215):
            with patch("time.perf_counter",return_value=now):
                return joint.current(serial,42,stamp or self.stamp,self.raw,None,
                                     self.uv if uv is None else uv)
        result=release()
        self.assertEqual(result["initial"],37)
        self.assertIs(result["facet"],self.face)
        for code,kw in (("renewal_disagreement",dict(uv=self.uv+2.0)),
                        ("not_a_new_frame",dict(serial=25)),("renewal_gap",dict(stamp=receipt(50))),
                        ("stale_result",dict(now=10.44)),("preview_expired",dict(now=14.1))):
            with self.assertRaisesRegex(ValueError,code):
                release(**kw)
        with patch.object(self.probe,"challenge",side_effect=ValueError("motion_at_object")):
            with self.assertRaisesRegex(ValueError,"motion_at_object"):
                release()
        self.probe.eye_keys=(*self.probe.eye_keys,self.stamp.eyes)
        with self.assertRaisesRegex(ValueError,"not_a_new_frame"):
            release()


if __name__=="__main__":
    unittest.main()
