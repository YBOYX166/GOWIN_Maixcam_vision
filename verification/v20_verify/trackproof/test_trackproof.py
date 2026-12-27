"""Small native-width synthetic contract tests. No devices, sockets, files or score labels."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import pickle
import sys
from types import MappingProxyType
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fixture
from geometry_v11.v20 import trackproof as tp, upright
from geometry_v11.v20.trackproof import contract as tc

w = fixture.w
P = w.Profile(0x06000001, 1, 0x11223344, False, ("127.0.0.1",43210))
CAM = dict(width=1280, height=720, fx=1100., fy=1100., baseline_mm=30., cx=640., cy=360., d_cx=0.)
OPT = dict(grid_sha="a"*64, source="b"*64)


def frame(image, i, full):
    body, meta = fixture.pack(image, full)
    start = 2.2+i*.25 if full else 2.+i*.024025
    finish = 4.25+i*.005 if full else start+.020
    data = w.unpack(body, full)
    return w.Frame(P, 11+i, 10000+(11+i)*648686, -104, 865, 865, *meta, start, finish, 0, *data)


def visit():
    # The first 8 contain independent noise on empty black frames. The rest
    # only travel as 20-bit LIVE. Include 0, 6143, sentinel and all flags.
    a = np.zeros((720,1280),w.DTYPE)
    a["conf"][0,:256] = np.arange(256)
    a["disp_q"][0,:3] = [0,6143,65535]
    burst, witness, tail = [], [], []
    for i in range(11):
        a["raw_left"][0,0] = 1+i
        a["raw_right"][0,0] = 30+i
        a["disp_q"][0,3] = 1024+i
        a["left"][:2] = 17*i
        live = frame(a, i, False)
        if i<8:
            burst.append(frame(a,i,True))
            witness.append(tp.mark(live))
        else:
            tail.append(live)
    ends = [f.first_s+.2 for f in burst]
    record = dict(join=dict(live=8,matched=8,complete=1),generation=1,fence=10,first=11,last=18,
                  crc=[f.crc for f in burst],arm_s=1.995,first_packet_s=burst[0].first_s,
                  wire_end_s=max(ends),seal_s=4.2,decoded_s=4.24,released_s=burst[-1].complete_s,
                  observed_end_s=ends)
    return tuple(burst), tuple(witness), tuple(tail), record


def change(ls, i=0, **kwargs):
    z = list(ls)
    z[i] = replace(z[i],**kwargs)
    return tuple(z)


def book():
    return tp.Book(P,CAM,**OPT)


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b, cls.w, cls.t, cls.r = visit()

    def admit(self, *, b=None, w=None, t=None, r=None, prior=()):
        return tc.bind(P,self.b if b is None else b, self.w if w is None else w,
                       self.t if t is None else t, self.r if r is None else r, prior)

    def test_identity(self):
        v = self.admit()
        self.assertEqual(v.evidence["live_crc"], [a.crc for a in self.w+self.t])
        self.assertEqual(len(v.images),11)
        for f,a in zip(self.b,v.images[:8],strict=True):
            self.assertIs(f.pixels,a)
        for f,a in zip(self.t,v.images[8:],strict=True):
            self.assertEqual(set(a),{"disp_q","conf"})
            np.testing.assert_array_equal(f.conf,a["conf"])
            np.testing.assert_array_equal(f.q,a["disp_q"])
            self.assertEqual(int(a["disp_q"][0,2]),65535)
            self.assertFalse(a["disp_q"].flags.writeable)
            with self.assertRaises(TypeError):
                a["left"]=np.zeros(1)

    def test_camera_and_receipts(self):
        with self.assertRaisesRegex(ValueError,"loopback"):
            tp.Book(fixture.TEST,CAM,**OPT)
        with self.assertRaisesRegex(ValueError,"missing_source"):
            tp.Book(P,CAM,grid_sha="A"*64,source=None)
        with self.assertRaisesRegex(ValueError,"calibration"):
            tp.Book(P,dict(CAM,width=640),**OPT)

    def test_transport_faults(self):
        wrong = dict(self.r,join=dict(live=8, matched=7,complete=0))
        mask = np.logical_not(self.b[0].trusted)
        mask.flags.writeable = False
        for reason,kw in [
            ("history_or_witness",dict(b=self.t[:1]+self.b[1:])),
            ("need_8",dict(b=self.b[:-1])),
            ("need_8",dict(t=self.t[:2])),
            ("missing_ohx1",dict(r=wrong)),
            ("wrong_ohx1",dict(r=dict(self.r, fence=11))),
            ("history_chronology",dict(r=dict(self.r, released_s=9.))),
            ("history_delivery",dict(r=dict(self.r, observed_end_s=self.r["observed_end_s"][1:]))),
            ("changed_profile",dict(t=change(self.t, profile=replace(P,cfg_epoch=2)))),
            ("changed_profile",dict(w=change(self.w, profile=replace(P,peer=("127.0.0.1",43211))))),
            ("spliced_exposure",dict(b=change(self.b, segment=1))),
            ("spliced_exposure",dict(b=change(self.b, profile=replace(P,session_id=2)))),
            ("spliced_exposure",dict(b=change(self.b, commit_ticks=13))),
            ("sensor_clock",dict(w=change(self.w, line_r=855))),
            ("sensor_clock",dict(t=change(self.t, dt=870))),
            ("exposure_clock",dict(t=change(self.t, tick=self.t[0].tick+4500))),
            ("live_gap_or_segment",dict(t=change(self.t,segment=1))),
            ("live_gap_or_segment",dict(t=self.t[::-1])),
            ("live_gap_or_segment",dict(t=change(self.t,2,seq=30))),
            ("backward_or_expired",dict(w=change(self.w,1,first_s=1.999))),
            ("live_expired",dict(t=change(self.t,0,complete_s=3.1))),
            ("duplicate_live",dict(t=change(self.t,crc=self.w[0].crc))),
            ("wrong_live_crc",dict(w=change(self.w,crc=self.w[0].crc^1))),
            ("confidence_or_count",dict(b=change(self.b,trusted=mask)))
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                self.admit(**kw)

    def test_splice_and_cache(self):
        decoded = pickle.loads(pickle.dumps(self.b[1]))
        frozen = tp.reopen(decoded)
        self.assertFalse(frozen.pixels.flags.writeable)
        self.assertFalse(frozen.trusted.flags.writeable)
        with self.assertRaisesRegex(ValueError,"spliced_history_plane"):
            tp.reopen(replace(decoded,q=self.b[0].q))
        # Change a native low bit undetectable by LIVE. The 56-bit CRC must catch this.
        changed = frozen.pixels.copy()
        changed["raw_right"][0,0] ^= 1
        changed.flags.writeable=False
        with self.assertRaisesRegex(ValueError,"full_frame_crc"):
            self.admit(b=change(self.b,1,pixels=changed))
        with self.assertRaisesRegex(ValueError,"live_crc"):
            self.admit(t=change(self.t,crc=self.t[0].crc^1))
        with self.assertRaisesRegex(ValueError,"non_live_flags"):
            c = (self.t[0].conf | 4)
            c.flags.writeable=False
            self.admit(t=change(self.t,conf=c))
        with self.assertRaisesRegex(ValueError,"duplicate_native_eye"):
            previous=self.admit()
            # Supply an earlier stop that has different LIVE CRCs but one matching raw eye.
            stop=replace(previous,generation=0,released_s=1.9,
                         stamps=(replace(self.w[0],seq=7,tick=self.w[0].tick-4*648686,
                                         crc=1,complete_s=1.89,first_s=1.88),))
            self.admit(prior=(stop,))

    def test_wrap(self):
        end=replace(self.w[0],seq=w.MASK32,tick=w.MASK64-100)
        tc.next_stamp(end,replace(self.w[1],seq=0,tick=648585))

    def test_geometry_must_see_a_box(self):
        worker = book()
        seed = worker.add(self.b, self.w, self.t, record=self.r)
        self.assertIsNone(seed["model"])
        self.assertNotEqual(seed["reason"],"ok")
        self.assertFalse(seed["metric_authorized"])
        self.assertEqual(seed["stop"],1)
        self.assertEqual(seed["evidence"]["source"],OPT["source"])
        self.assertFalse(worker.solve("upright",confirmed=True,fixed=True)["accepted"])
        worker.cut("no_box")
        self.assertEqual(worker.solve("upright",confirmed=True,fixed=True)["reason"],"no_box")

    def test_book_serial_cache(self):
        # Isolate dispatch/cache behavior from optics. Use real verifier below
        # for the independent physical Q6 fixture. No mocked output is scored.
        v = self.admit()
        seed = dict(model=dict(index=1),reason="ok",window=dict(legacy_ok=True))
        worker = book()
        def fit(sets, cam, boxes, detail):
            self.assertEqual(boxes,[dict(index=1)]*3)
            detail["windows"]=[dict(legacy_ok=True)]*3
            return boxes
        with (patch.object(tp,"bind",return_value=v),
              patch.object(tp.upright,"acquire",side_effect=lambda *args:deepcopy(seed)) as acquire,
              patch.object(tp.translation,"joint",side_effect=fit) as merger,
              patch.object(tp.faceprint,"average",return_value=[]),
              patch.object(tp.continuity,"inspect",return_value=dict(
                  additional_veto=True,reason="unobserved_print"))):
            for k in range(3):
                out = worker.add(None,None,None,record={})
                out["model"]["index"]=9
            self.assertFalse(worker.solve("translation",confirmed=True)["accepted"])
            for j in range(2):
                out = worker.solve("translation",confirmed=True,same_support=True)
                self.assertTrue(out["accepted"])
                self.assertFalse(out["eligible"])
                self.assertFalse(out["metric_authorized"])
                self.assertEqual(out["eligibility_reason"],"unobserved_print")
                self.assertEqual(out["views"][0]["index"],1)
                out["views"][0]["index"]=8
            self.assertFalse(worker.solve("translation",same_support=True)["accepted"])
            self.assertEqual((acquire.call_count,merger.call_count),(3,1))
            worker.cut("reset")
            self.assertFalse(worker.solve("translation",confirmed=True,same_support=True)["accepted"])

    def test_cut_during_fit(self):
        worker = book()
        def interrupt(*_):
            worker.cut("interrupted")
            return dict(model=None,reason="ignored")
        with patch.object(tp.upright,"acquire",side_effect=interrupt):
            out = worker.add(self.b,self.w,self.t,record=self.r)
            self.assertEqual(out["reason"],"interrupted")
            self.assertIsNone(out["model"])
            self.assertFalse(worker.solve("upright",confirmed=True,fixed=True)["accepted"])

    def test_extent_and_sender(self):
        native = [a.crc for a in self.b]
        live = [a.crc for a in self.w+self.t]
        worker = tp.Book(P,CAM,**OPT,detector="extent")
        seed = worker.add(self.b,self.w,self.t,record=self.r,native_crc=native,live_crc=live)
        self.assertIsNone(seed["model"])
        self.assertTrue(seed["evidence"]["source_crc_verified"])
        self.assertEqual(seed["evidence"]["detector"],"extent")
        self.assertEqual(worker.solve("translation",confirmed=True,same_support=True)["reason"],
                         "detector_mismatch")
        self.assertEqual(worker.solve("extent",confirmed=False,same_support=True)["reason"],
                         "witness_required")
        self.assertEqual(worker.solve("extent",confirmed=True,same_support=True)["reason"],
                         "three_turns_required")
        self.assertEqual(book().solve("extent",confirmed=True,same_support=True)["reason"],
                         "detector_mismatch")
        visit=self.admit()
        with patch.object(tp,"bind",return_value=visit):
            self.assertEqual(worker.add(None,None,None,record={})["reason"],
                             "changed_sender_crc_policy")
            for n,l,why in [(native,None,"incomplete_sender_crc"),
                            (native[::-1],live,"wrong_sender_native_crc"),
                            (native,live[:8],"wrong_sender_live_crc"),
                            (native,live[:-1]+[live[-1]^1],"wrong_sender_live_crc")]:
                rejected=book().add(None,None,None,record={},native_crc=n,live_crc=l)
                self.assertIsNone(rejected["model"])
                self.assertEqual(rejected["reason"],why)


def analytical():
    # Independent ray-AABB slab test, two visible walls, no supporting floor
    # required because this tests only the final frame's evidence primitive.
    c, s = np.cos(.66), np.sin(.66)
    R = np.array([[0.,-1.,0.],[c,0.,s],[-s,0.,c]])
    lengths = np.array([200.,350.,220.])
    center = np.array([15.,0.,2000.])
    corners = center+((((np.arange(8)[:,None] & [1,2,4])!=0)-.5)*lengths)@R
    box = dict(tp.hd_probe.geometry(dict(corners=corners),CAM),method="walls")
    code = np.zeros((720,1280),"u2")
    y,x = np.mgrid[270:450,480:800]
    rays = np.stack([(x-640.)/1100., (y-360.)/1100.,np.ones_like(x)],axis=2) @ R.T
    pos = -R@center
    with np.errstate(divide="ignore"):
        near, far = ((j*lengths-pos)/rays for j in (-.5,.5))
    z = np.minimum(near,far).max(2)
    keep = z<=np.maximum(near,far).min(2)
    code[y[keep],x[keep]]=np.rint(64*33000/z[keep]).astype("u2")
    return box,code


class Geometry(unittest.TestCase):
    def test_q6_two_fields_only(self):
        box, code = analytical()
        field = MappingProxyType(dict(disp_q=code, conf=np.full_like(code,0x82,dtype="u1")))
        # None sentinels for frames outside this primitive prove no optical
        # images are read and no legacy fields are implicitly synthesized.
        valid = (None,)*8+(field,)*3
        check = upright.verify(box,CAM,valid)
        self.assertTrue(check["legacy_ok"])
        for n in range(3):
            corrupt = dict(field,conf=np.zeros_like(field["conf"]))
            test = valid[:8+n]+(corrupt,)+valid[9+n:]
            with self.assertRaisesRegex(ValueError,"full_"):
                upright.verify(box,CAM,test)
            conflict = dict(field,disp_q=np.where(code>0,code+80,code))
            with self.assertRaisesRegex(ValueError,"full_"):
                upright.verify(box,CAM,valid[:8+n]+(conflict,)+valid[9+n:])


if __name__=="__main__":
    unittest.main(verbosity=2)
