"""Exact 720p packet erasures, reversed delivery, stale metadata and poison."""
from dataclasses import replace
from pathlib import Path
from itertools import chain
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from fixture import TEST, TICKS, pattern, pack, packets, feed, batches, crc, w, np
from geometry_v11.v20.live_repair import Decoder, NativeDecoder, redundancy, COLUMNS


def hdr(packet, **updates):
    names = "tag seq i count w h cal epoch tick session dt ll lr flags frac bits version ck inv excl age".split()
    head = dict(zip(names,w.HEAD.unpack_from(packet),strict=True))
    head.update(updates)
    return crc(w.HEAD.pack(*head.values())+packet[w.HEAD.size:-4])


def poison(p):
    v = bytearray(p[:-4])
    v[w.HEAD.size+122] ^= 8
    return crc(v)


class Erasures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = pack(pattern(123),False)
        cls.stream = tuple(packets(cls.sample,6))
        cls.extra = tuple(redundancy(cls.sample[0],cls.stream[-1]))
        cls.pristine, = feed(w.Decoder(TEST),cls.stream)

    def same(self,current):
        baseline = self.pristine
        for field in ("seq","profile","tick","dt","line_l","line_r","crc","invalid",
                      "excluded","commit_ticks","segment","pixels"):
            self.assertEqual(getattr(current,field),getattr(baseline,field))
        for field in ("q","conf","trusted","preview"):
            a,b = getattr(current,field),getattr(baseline,field)
            self.assertEqual(a.dtype,b.dtype)
            self.assertFalse(a.flags.writeable)
            np.testing.assert_array_equal(a,b)

    def test_native_packet_path_and_tail(self):
        damaged = self.stream[:-22]+self.extra[8:]
        decoder = NativeDecoder(TEST)
        frames = [f for buf,n in batches(damaged) for f in decoder.batch(buf,n)]
        self.assertEqual(len(frames),1)
        self.same(frames[0])
        self.assertEqual(decoder.last_delivery.recovered,tuple(range(1778,1800)))
        self.assertGreater(decoder.counts["fast_packets"],1700)
        self.assertEqual(decoder.counts["aborted"],0)

    def test_no_loss_does_not_wait_or_reissue(self):
        d = Decoder(TEST)
        frame, = feed(d,self.stream)
        self.same(frame)
        self.assertEqual(frame.complete_s,self.pristine.complete_s)
        self.assertFalse(feed(d,self.extra,start=1.04))
        self.assertEqual(d.counts["unused_parity"],COLUMNS)
        self.assertFalse(d.last_delivery.recovered)
        self.assertFalse(d._blocks)

    def test_burst_front_middle_last_and_crossover(self):
        wire = self.stream+self.extra
        for i,n in ((0,30),(1,1),(257,11),(972,30),(1770,30),(1771,30),(1799,30),(1800,30)):
            d = Decoder(TEST)
            row, = feed(d,wire[:i]+wire[i+n:])
            self.same(row)
            missing = tuple(range(i,min(i+n,w.LIVE)))
            self.assertEqual(d.last_delivery.recovered,missing)
            self.assertEqual(d.counts["repaired_packets"],len(missing))

    def test_arbitrary_permutation_and_delayed_data(self):
        d = Decoder(TEST)
        # Parities first after one data packet, then reverse. Multiple holes
        # in the same column become repairable only on later arrivals.
        source = chain([self.stream[0]],self.extra,reversed(self.stream[1:]))
        row, = feed(d,source)
        self.same(row)
        self.assertEqual(d.last_delivery.recovered,tuple(range(1,31)))
        self.assertEqual(d.counts["live"],1)

    def test_distinct_columns_and_delayed_previous_frame(self):
        d = Decoder(TEST)
        missing = {1,137,1799}
        data = [b for i,b in enumerate(self.stream) if i not in missing]
        frame, = feed(d,chain(data,self.extra))
        self.same(frame)
        self.assertEqual(d.last_delivery.recovered,tuple(sorted(missing)))
        later = tuple(packets(self.sample,7))
        nxt, = feed(d,chain(later[:31],self.extra,later[31:]),start=1.04)
        self.assertTrue(nxt.follows(frame, period=(TICKS, TICKS)))
        self.assertEqual(d.counts["aborted"],0)
        self.assertEqual(d.last_delivery.recovered,())

    def test_double_hole_is_not_a_frame(self):
        for holes in ({8,38},set(range(101,132))):
            d = Decoder(TEST)
            self.assertFalse(feed(d,(v for i,v in enumerate(self.stream+self.extra) if i not in holes)))
            self.assertIsNone(d.last_delivery)
            nxt, = feed(d,packets(self.sample,7),start=1.04)
            self.assertEqual(nxt.segment,1)
            self.assertEqual(d.counts["incomplete"],1)
            self.assertEqual(d.counts["repaired_packets"],0)

    def test_missing_column_or_late_parity(self):
        d = Decoder(TEST)
        self.assertFalse(feed(d,chain(self.stream[1:],self.extra[1:])))
        self.assertFalse(feed(d,self.extra[:1],start=1.3))
        self.assertEqual(d.counts["timeout"],1)
        self.assertIsNone(d.last_delivery)

    def test_binding_and_uncorrectable_damage(self):
        good = self.extra[0]
        for packet,why in ((hdr(good,epoch=999),"repair_binding"),(hdr(good,session=7),"repair_binding"),
                           (hdr(good,tick=42),"repair_binding"),(hdr(good,flags=12),"repair_binding"),
                           (hdr(good,dt=3),"repair_binding"),(hdr(good,i=30),"repair_binding"),
                           (hdr(good,age=1),"repair_certificate"),(hdr(good,inv=w.COUNT),"repair_certificate"),
                           (good[:-1],"repair_length"),(good[:-1]+bytes([good[-1]^1]),"repair_crc"),
                           (poison(good),"frame_crc")):
            d = Decoder(TEST)
            self.assertFalse(feed(d,chain(self.stream[1:],[packet])),why)
            self.assertIsNone(d.last_delivery)
            self.assertEqual(d.counts[why],1,why)
            self.assertEqual(d.segment,1)
            self.assertIsNone(d.active)

    def test_duplicate_parity_and_reordered_footer(self):
        d = Decoder(TEST)
        p = self.extra[3]
        self.assertFalse(feed(d,[self.stream[4],p,p,poison(p)]))
        self.assertEqual(d.counts["duplicate_repair"],1)
        self.assertEqual(d.counts["repair_conflict"],1)
        d = Decoder(TEST)
        self.assertFalse(feed(d,chain(self.stream[:15],[hdr(self.extra[2],age=19)],self.stream[15:])))
        self.assertEqual(d.counts["repair_certificate"],1)

    def test_foreign_and_damaged_live(self):
        d = Decoder(TEST)
        self.assertFalse(feed(d,self.stream[1:]))
        self.assertFalse(feed(d,self.extra[:1],start=1.04,peer=("127.0.0.1",123)))
        self.assertEqual(d.counts["foreign"],1)
        f, = feed(d,self.extra[:1],start=1.05)
        self.same(f)
        d = Decoder(TEST)
        p = self.stream[20]
        self.assertFalse(feed(d,chain(self.stream[:20],[p[:-1]+bytes([p[-1]^1])],
                                           self.stream[21:],self.extra)))
        self.assertEqual(d.counts["packet_crc"],1)

    def test_encoder_checks_full_input(self):
        data,tail = self.sample
        with self.assertRaises(ValueError):
            list(redundancy(data,hdr(self.stream[-1],ck=tail[0]^1)))
        with self.assertRaises(ValueError):
            list(redundancy(data[:-1],self.stream[-1]))
        # Check the other permitted physical eye order without changing pixels.
        swapped = replace(TEST,swap=True)
        stream = tuple(packets(self.sample,6,profile=swapped))
        d = Decoder(swapped)
        result, = feed(d,chain(stream[:-1],redundancy(data,stream[-1])))
        self.assertTrue(result.profile.swap)
        self.assertEqual(result.crc,tail[0])


if __name__=="__main__":
    unittest.main()
