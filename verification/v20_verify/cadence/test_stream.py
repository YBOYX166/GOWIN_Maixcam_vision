"""Synthetic OSH4 fault injection, no socket or physical authorization."""
from dataclasses import replace
import json
import socket
from threading import Event
import unittest
from unittest.mock import patch

from source import TEST, PERIOD, memory, np, packets, tick, w
from fixture import batches, pack, pattern
from geometry_v11.v20 import wire_native as fast
from geometry_v11.v20.calibration import Receipt
from geometry_v11.v20.cadence import stream, snapshot

SPACING=1418/125.e6


def damaged(stream_packets,index):
    for k,p in enumerate(stream_packets):
        yield p if k!=index else p[:-1]+bytes([p[-1]^1])


def offline(profile=TEST):
    return stream.LiveStream.replay(profile)


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fast.build()
        cls.a=pattern(6652)
        cls.payload=pack(cls.a,False)

    def setUp(self):
        self.t=53.
        self.live=offline()

    def send(self,seq,*,stamp=None,dt=-104,profile=TEST,damage=None,late=0.,match=True,
             spacing=SPACING):
        stamp=tick(seq)&w.MASK64 if stamp is None else stamp
        p=packets(self.payload,seq,tick=stamp,dt=dt,profile=profile)
        if damage is not None:
            p=damaged(p,damage)
        for buf,n in batches(p,start=self.t,spacing=spacing,match=match):
            when=fast.ABI.unpack_from(buf,(n-1)*fast.STRIDE)[0]+.00001+late
            self.live.feed_replay(buf,n,now=when)
        self.t+=PERIOD
        return self.live.snapshot()

    def ready(self):
        first,_=self.send(1)
        self.assertFalse(first["available"])
        self.assertTrue(self.send(2)[0]["available"])

    def test_snapshot(self):
        self.ready()
        header,body=self.live.snapshot()
        current=self.live.latest()
        self.assertEqual(current.seq,2)
        self.assertFalse(current.calibrated or current.confirmed or current.points.size)
        self.assertIsNone(self.live.evidence())
        latest,historical=self.live.review()
        self.assertIs(latest,current)
        self.assertIsNone(historical)
        for plane in (current.q6,current.trusted,current.gray4x17):
            self.assertEqual(plane.shape,(720,1280))
            with self.assertRaises(ValueError):
                plane.setflags(write=True)
        self.assertIs(type(body),bytes)
        json.dumps(header,allow_nan=False)
        self.assertEqual(header["source"],"offline_preview")
        self.assertFalse(header["calibrated"])
        self.assertFalse(header["model"]["compatible"])
        q,mask,y,p=snapshot.unpack(header,body)
        self.assertFalse(q.flags.writeable)
        self.assertEqual(len(body),57600)
        self.assertEqual(p.size,0)
        grid=self.a[4::8,4::8]
        np.testing.assert_array_equal(q,grid["disp_q"])
        np.testing.assert_array_equal(mask,w.reliable(q,grid["conf"]))
        np.testing.assert_array_equal(y,(grid["left"]>>4)*17)
        self.assertEqual(header["seq"],2)
        with self.assertRaisesRegex(ValueError,"missing_snapshot"):
            snapshot.unpack(header,body[:-5])
        with self.assertRaisesRegex(ValueError,"verified_live_required"):
            self.live.arm(confirmed=True)
        with self.assertRaisesRegex(ValueError,"no_socket"):
            self.live.run(None,None)
        self.send(3)
        self.assertEqual(header["seq"],2)
        header["counts"]["published"]=999
        self.assertEqual(self.live.snapshot()[0]["counts"]["published"],2)

    def test_clock_wrap(self):
        self.send(0xffffffff,stamp=(1<<64)-24000)
        meta,_=self.send(0,stamp=tick(1)-24000)
        self.assertTrue(meta["available"])
        self.assertEqual(meta["seq"],0)
        self.assertEqual(meta["ticks_27mhz"],tick(1)-24000)

    def test_stale_socket_backlog_at_startup(self):
        self.assertFalse(self.send(1,spacing=1.e-6)[0]["available"])
        m,b=self.send(2,spacing=1.e-6)
        self.assertEqual((m["state"],b),("buffered_startup",b""))
        self.assertTrue(self.send(3)[0]["available"])
        self.assertFalse(self.send(5,spacing=1.e-6)[0]["available"])
        self.assertFalse(self.send(6,spacing=1.e-6)[0]["available"])
        self.assertTrue(self.send(7)[0]["available"])

    def test_clock_not_host_time(self):
        self.ready()
        m,b=self.send(3,stamp=tick(2)+24025)
        self.assertEqual((m["state"],b),("exposure_clock",b""))
        # Only resume once a coherent pair actually exists.
        self.assertFalse(self.send(4)[0]["available"])
        self.assertTrue(self.send(5)[0]["available"])

    def test_wrong_clock_family_even_within_old_tolerance(self):
        self.send(1)
        m,_=self.send(2,stamp=tick(1)+round(stream.PERIODS[3]))
        self.assertEqual(m["state"],"cadence_mismatch")
        self.live=offline()
        self.assertFalse(self.send(1,dt=4000)[0]["available"])

    def test_gap_and_resume(self):
        self.ready()
        m,b=self.send(4)
        self.assertEqual((m["state"],b),("live_gap",b""))
        self.assertIsNone(self.live.latest())
        self.assertIsNone(self.live.review())
        self.assertTrue(self.send(5)[0]["available"])
        old,_=self.send(5)
        self.assertEqual(old["counts"]["published"],2)
        self.live.feed_replay(fast.Buffer(),0,now=self.t+.12)
        self.assertFalse(self.live.snapshot()[0]["available"])

    def test_current_packet_failure(self):
        self.ready()
        m,b=self.send(3,damage=1799)
        self.assertEqual((m["state"],b),("wire_error",b""))
        self.assertFalse(self.send(4)[0]["available"])
        self.assertTrue(self.send(5)[0]["available"])

    def test_mixed_session(self):
        self.ready()
        for key in ("calib_id","cfg_epoch","session_id"):
            self.assertFalse(self.send(3,profile=replace(TEST,**{key:33}))[0]["available"])
        self.assertFalse(self.send(3,profile=replace(TEST,swap=True))[0]["available"])

    def test_foreign_and_late(self):
        self.ready()
        meta,_=self.send(3,match=False)
        self.assertEqual(meta["seq"],2)
        self.assertEqual(meta["counts"]["published"],1)
        self.assertFalse(self.send(4,late=.18)[0]["available"])

    def test_partial_timeout_and_clock_reversal(self):
        self.ready()
        p=packets(self.payload,3,tick=tick(3))
        first,n=next(batches(p,start=self.t,spacing=SPACING))
        self.live.feed_replay(first,n,now=self.t+.005)
        self.live.feed_replay(first,0,now=self.t+.106)
        self.assertEqual(self.live.snapshot()[0]["state"],"wire_error")
        self.live.feed_replay(first,0,now=self.t+.105)
        self.assertEqual(self.live.snapshot()[0]["state"],"host_clock")

    def test_queue_loss_cannot_hold_snapshot(self):
        # An IOCP test double, with actual OSH4 bytes and decoding. No socket.
        feed=[]
        for i in (1,2):
            p=packets(self.payload,i,tick=tick(i))
            feed.extend(batches(p,start=self.t+(i-1)*PERIOD,spacing=SPACING))
        owner=self
        receiver=stream.LiveStream.preview(TEST)
        class Fake:
            family=socket.AF_INET
            type=socket.SOCK_DGRAM
            def getsockname(self):
                return "127.0.0.1",39000
            def gettimeout(self):
                return None
        class Queue:
            stats={}
            stopped=False
            def read(self,buf):
                if not feed:
                    owner.assertTrue(receiver.snapshot()[0]["available"])
                    owner.t+=.125
                    owner.assertFalse(receiver.snapshot()[0]["available"])
                    return -10055
                incoming,n=feed.pop(0)
                buf[:n*fast.STRIDE]=incoming[:n*fast.STRIDE]
                owner.t=fast.ABI.unpack_from(buf,(n-1)*fast.STRIDE)[0]+.00002
                return n
            def close(self):
                self.stopped=True
                return 43
        q=Queue()
        with (patch.object(stream.queued_reader,"Session",return_value=q),
              patch.object(stream.queued_reader,"library",return_value=None),
              patch.object(stream,"perf_counter",side_effect=lambda:self.t)):
            with self.assertRaises(OSError):
                receiver.run(Fake(),Event())
            self.assertTrue(q.stopped)
            meta,body=receiver.snapshot()
            self.assertEqual((meta["state"],body),("queue_overrun",b""))
            self.assertIsNone(receiver.latest())
            with self.assertRaisesRegex(RuntimeError,"new_stream"):
                receiver.run(Fake(),Event())

    def test_binding(self):
        with self.assertRaises(ValueError):
            stream.LiveStream.preview(w.RawProfile(0,1,4,False))
        with self.assertRaisesRegex(ValueError,"review_sha256"):
            stream.LiveStream.verified(TEST,Receipt(b"{}",b""),b"",
                                       expected_build_id=1,review_sha256="0"*64)
        with self.assertRaisesRegex(ValueError,"preview_replay_only"):
            stream.LiveStream.preview(TEST).feed_replay(fast.Buffer(),0,now=1.)


class Projection(unittest.TestCase):
    def test_positive_parallax_and_aperture(self):
        # Exercise the coordinate calculation in isolation, granting no profile.
        q=np.full(snapshot.N,16*64,"<u2")
        trusted=np.zeros(snapshot.N,bool)
        y=np.full(snapshot.N,136,np.uint8)
        k=45*160+80
        trusted[[k,k+1,k+2,k-79]]=True
        q[k+1]=64
        q[k+2]=65535
        lens=dict(fx=1000.,fy=800.,baseline_mm=30.,d_cx=1.,cx=640.,cy=360.)
        p=np.frombuffer(snapshot._project(q,trusted,y,lens),snapshot.POINT)
        self.assertEqual(p.size,1)
        self.assertEqual(p["index"][0],k)
        self.assertEqual(p["gray"][0],136)
        np.testing.assert_array_equal(p["mm"][0],[8.,10.,2000.])
        trusted[:]=False
        self.assertEqual(snapshot._project(q,trusted,y,lens),b"")


if __name__=="__main__":
    memory()
    unittest.main()
