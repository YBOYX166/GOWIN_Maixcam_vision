"""Original vs batched OSH4 qualification including out-of-order closures."""
from itertools import chain
import unittest

from source import TEST, memory, np, packets, tick, w
from fixture import batches, pack, pattern
from geometry_v11.v20 import link,wire_native as native
from geometry_v11.v20.cadence import ingress


class Gather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ingress.build()
        a=pattern(394)
        cls.live=list(packets(pack(a,False),seq=1,tick=tick(1)))
        cls.still=list(packets(pack(a,True),seq=1,tick=tick(1)))

    def compare(self,stream):
        reference=link.Duplex(TEST)
        accelerated=ingress.BatchedDuplex(TEST)
        out=[]
        for buf,n in batches(stream,start=2.,spacing=11.344e-6):
            oracle=reference.batch(buf,n)
            actual=accelerated.batch(buf,n)
            self.assertEqual(len(oracle),len(actual))
            for x,y in zip(oracle,actual,strict=True):
                out.append(y.full)
                for key in x.__dataclass_fields__:
                    v,z=getattr(x,key),getattr(y,key)
                    if isinstance(v,np.ndarray):
                        self.assertEqual(v.tobytes(),z.tobytes())
                    else:
                        self.assertEqual(v,z)
        for source in ("live","still"):
            a,b=(getattr(d,source) for d in (reference,accelerated))
            self.assertEqual(a.segment,b.segment)
            self.assertEqual(a.active,b.active)
            self.assertEqual(a.high,b.high)
            self.assertEqual(a.last_time,b.last_time)
            def counts(obj):
                return {k:v for k,v in obj.counts.items() if k!="fast_packets"}
            self.assertEqual(counts(a),counts(b))
        return out,accelerated

    def test_dual_finish(self):
        a,b=self.live,self.still
        # Both terminal datagrams arrive before the missing earlier words.
        # The STILL finishes first here. Stable grouping alone would reverse it.
        incoming=chain(a[:-2],b[:-2],[a[-1],b[-1],b[-2],a[-2]])
        out,d=self.compare(incoming)
        self.assertGreater(d.ordered,0)
        self.assertEqual(out,[True,False])

    def test_replay(self):
        a,b=self.live,self.still
        def cadence():
            for k in range(192):
                yield from a[9*k:9*k+9]
                yield b[k]
            yield from a[9*192:]
            yield from b[192:]
        out,d=self.compare(cadence())
        self.assertGreater(d.mixed,5)
        self.assertEqual(out,[False,True])

    def test_bad_crc_and_duplicate(self):
        a,b=self.live,self.still
        corrupt=bytearray(b[2])
        corrupt[-1]^=1
        out,d=self.compare(chain(a[:3],b[:2],[a[2],corrupt],a[3:],b[3:]))
        self.assertEqual(out,[False])
        self.assertEqual(d.still.counts["packet_crc"],1)
        self.assertEqual(d.live.counts["duplicate"],1)

    def test_bad_batch_and_single_class(self):
        d=ingress.BatchedDuplex(TEST)
        with self.assertRaisesRegex(ValueError,"io_buffer"):
            d.batch(native.Buffer(),257)
        self.assertFalse(d.batch(native.Buffer(),0))
        self.assertEqual(self.compare(self.live)[0],[False])
        self.assertEqual(self.compare(self.still)[0],[True])


if __name__=="__main__":
    memory()
    unittest.main()
