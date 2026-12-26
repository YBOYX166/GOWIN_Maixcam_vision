"""Synthetic A539 byte framing, counter wrap and refusal accounting."""
from struct import pack
import unittest

from panel_watch import Watch
from pair_audit import cross, MASK


def record(i, lost=0, stale=0):
    return [i&MASK,-522,-1,stale,lost,0xa8,0]


class PairAudit(unittest.TestCase):
    def test_split(self):
        rows=[record(MASK,42,5),record(0,43,6)]
        blob=b"".join(pack("<HBBIihHI",0x39a5,led,init,i,dt,dl,st,lost)
                      for i,dt,dl,st,lost,led,init in rows)
        for split in range(41):
            watch=Watch()
            watch.bus.push(blob[:split])
            watch.bus.push(blob[split:])
            self.assertEqual(watch.pairs,rows)
            self.assertEqual(watch.bus.cnt["unscored"],2)
            self.assertFalse(watch.bus.c1 or watch.bus.d1)

    def test_wrap(self):
        ids=[MASK-2,MASK-1,MASK,0,1]
        pairs=[record(i,MASK if n<2 else 0,65535 if n<3 else 0) for n,i in enumerate(ids)]
        got=cross(ids[0],1,[ids[0],1],[ids[0],MASK,1],[ids[0],MASK,0,1],pairs)
        self.assertEqual((got["missing_rx"],got["one_no_rx"],got["both_no_rx"],got["no_rx_or_witness"]),
                         (3,1,1,1))
        q=got["paired_diagnostic"]
        self.assertEqual((q["drop_counter_delta"],q["stale_counter_delta"],q["same_step_gaps"]),(1,1,1))
        self.assertTrue(q["continuous"])
        self.assertFalse(q["crc_available"] or got["qualified"] or q["counter_suspect"])

    def test_incomplete(self):
        ids=[0,1,2,3,4]
        pairs=[record(i) for i in ids if i!=2]
        a=cross(0,4,[0,1,3,4],[0,1,3,4],[0,1,3,4],pairs)
        self.assertEqual(a["paired_diagnostic"]["absent_at_all_sources"],1)
        self.assertEqual(a["paired_diagnostic"]["edges"],2)
        self.assertFalse(a["paired_diagnostic"]["continuous"])
        self.assertIsNone(cross(0,4,ids,ids,ids)["paired_diagnostic"])
        for bad in (pairs[::-1], pairs+[pairs[-1]], pairs+[[1]*6], [record(0,1<<32)]):
            with self.assertRaises(ValueError):
                cross(0,4,ids,ids,ids,bad)


if __name__=="__main__":
    unittest.main()
