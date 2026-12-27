"""Deterministic OSH4 handoff and fault fixtures. No sensor or socket."""
from dataclasses import replace
from itertools import chain
from pathlib import Path
import sys
import unittest

V=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V))
sys.path.insert(0,str(V/"cadence"))
from source import memory
from fixture import TEST, batches, crc, crc32, np, packets, pack, pattern, w
from geometry_v11.v20 import link,wire_native
from geometry_v11.v20.cadence.ingress import BatchedDuplex,build
from geometry_v11.v20.interleave import CompiledDuplex,StagedDuplex,build_accel
from geometry_v11.v20.interleave.accel import _Rows


class Differential(unittest.TestCase):
    optimized=StagedDuplex

    @classmethod
    def setUpClass(cls):
        build()
        cls.frame=pattern(3107)
        cls.a=tuple(packets(pack(cls.frame,False)))
        cls.raw,cls.cert=pack(cls.frame,True)
        cls.b=tuple(packets((cls.raw,cls.cert)))

    def pair(self,stream,*,force_timeout=False):
        old,new=BatchedDuplex(TEST),self.optimized(TEST)
        result=[]
        for buf,n in batches(stream,spacing=11.344e-6):
            x,y=old.batch(buf,n),new.batch(buf,n)
            self.assertEqual(len(x),len(y))
            for a,b in zip(x,y,strict=True):
                for name in a.__dataclass_fields__:
                    l,r=getattr(a,name),getattr(b,name)
                    if isinstance(l,np.ndarray):
                        self.assertEqual(l.dtype,r.dtype)
                        self.assertEqual(l.shape,r.shape)
                        self.assertEqual(l.tobytes(),r.tobytes())
                        self.assertFalse(r.flags.writeable)
                    else:
                        self.assertEqual(l,r)
                result.append(b)
        if force_timeout:
            for d in (old,new):
                d.expire(3.)
        for tag in ("live","still"):
            a,b=(getattr(d,tag) for d in (old,new))
            for key in ("counts","active","high","last_tick","segment","last_time"):
                self.assertEqual(getattr(a,key),getattr(b,key))
        return new,result

    def test_reverse_terminal_with_live(self):
        # Final STILL overtakes LIVE, then LIVE overtakes STILL. Neither
        # ordering may be changed even if both are in one native read.
        a,b=self.a,self.b
        for suffix,expected in (([b[-1],a[-1]],[True,False]),([a[-1],b[-1]],[False,True])):
            d,out=self.pair(chain(b[:-1],a[:-1],suffix))
            self.assertEqual([frame.full for frame in out],expected)
            self.assertEqual(d.staged["staged"],1)
            self.assertGreater(d.staged["rows_before_tail"],670)
            self.assertEqual(d.staged["rows_before_tail"]+d.staged["rows_at_tail"],720)

    def test_join_does_not_take_unrelated_carrier(self):
        _,out=self.pair(chain(self.a,self.b))
        join=link.Join(TEST)
        for f in out:
            join.accept(f)
        self.assertEqual(join.counts["matched"],1)
        self.assertEqual(wire_native.compact_crc(out[1]),out[0].crc)
        join=link.Join(TEST)
        join.accept(replace(out[0],crc=out[0].crc^1))
        join.accept(out[1])
        self.assertEqual(join.counts["orphan_or_mismatch"],1)
        self.assertFalse(join.pending)

    def test_hole_recovered_out_of_order(self):
        b=self.b
        d,out=self.pair(chain(b[:128],b[129:],[b[128]]))
        self.assertEqual(len(out),1)
        self.assertEqual((d.staged["fallback_gap"],d.staged["native"]),(1,1))

    def test_hole_expiry_and_cross_generation(self):
        b=self.b
        d,out=self.pair(chain(b[:390],b[391:]),force_timeout=True)
        self.assertFalse(out)
        self.assertEqual(d.still.counts["timeout"],1)
        next_image=pack(pattern(891),True)
        d,out=self.pair(chain(b[:400],packets(next_image,seq=2),b[400:]))
        self.assertEqual([f.seq for f in out],[2])
        self.assertEqual(d.still.counts["incomplete"],1)
        self.assertTrue(d.still.counts["late"])
        self.assertEqual(out[0].pixels.tobytes(),next_image[0])

    def test_duplicate_and_conflict_after_staging(self):
        b=self.b
        _,out=self.pair(chain(b[:1024],[b[0]],b[1024:]))
        self.assertEqual(len(out),1)
        bad=bytearray(b[0][:-4])
        bad[90]^=1
        d,out=self.pair(chain(b[:1024],[crc(bad)],b[1024:]))
        self.assertFalse(out)
        self.assertEqual(d.still.counts["conflict"],1)

    def test_packet_crc(self):
        b=self.b
        bad=b[-1][:-1]+bytes([b[-1][-1]^1])
        d,out=self.pair(chain(b[:-1],[bad]))
        self.assertFalse(out)
        self.assertEqual(d.still.counts["packet_crc"],1)

    def test_frame_crc_precedes_illegal_code(self):
        payload=bytearray(self.raw)
        payload[4:6]=(6144).to_bytes(2,"little")
        for code,reason in ((self.cert[0],"frame_crc"),(crc32(payload),"illegal_code")):
            d,out=self.pair(packets((payload,(code,*self.cert[1:]))))
            self.assertFalse(out)
            self.assertEqual(d.still.counts[reason],1)

    def test_bad_final_counts(self):
        for j in (1,2):
            tail=list(self.cert)
            tail[j]+=1
            d,out=self.pair(packets((self.raw,tail)))
            self.assertFalse(out)
            self.assertEqual(d.still.counts["point_count"],1)

    def test_packed_code_range_and_every_confidence(self):
        image=self.frame.copy()
        i=np.arange(w.COUNT,dtype=np.uint32).reshape(image.shape)
        image["conf"]=i&255
        image["disp_q"]=i%6145
        image["disp_q"][image["disp_q"]==6144]=65535
        image.flags.writeable=False
        _,out=self.pair(packets(pack(image,True)))
        np.testing.assert_array_equal(out[0].trusted,w.reliable(image["disp_q"],image["conf"]))


class Native(Differential):
    optimized=CompiledDuplex

    @classmethod
    def setUpClass(cls):
        build_accel()
        super().setUpClass()

    def test_unsigned_range_every_lane(self):
        image=self.frame.copy()
        i=np.arange(w.COUNT,dtype=np.uint32).reshape(image.shape)
        image["disp_q"]=i//8
        image["conf"]=i//8
        block=_Rows()
        for k in (8,17,719,720):
            block.advance(image,k)
        self.assertTrue(block.illegal)
        q=image["disp_q"]
        mask=w.reliable(q,image["conf"])
        np.testing.assert_array_equal(block.keep,mask)
        self.assertEqual(block.excluded,w.COUNT-int(mask.sum()))
        self.assertEqual(block.invalid,w.COUNT-int(((q>0)&(q<6144)).sum()))
        for lane in range(8):
            image["disp_q"][:]=65535
            image["disp_q"][-1,-8+lane]=0x8000+lane
            block=_Rows()
            block.advance(image,720)
            self.assertTrue(block.illegal)


if __name__=="__main__":
    memory()
    unittest.main()
