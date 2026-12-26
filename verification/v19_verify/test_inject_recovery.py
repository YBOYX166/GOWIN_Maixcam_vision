"""No receiver access. Boundaries and refusals of the impairment fixture."""
import unittest

from inject_recovery import Campaign, MASK, Masked


def settle(size, start=0):
    campaign = Campaign(1,(size,))
    def emit(j,state="facets",wire=True):
        i=(start+j)&MASK
        t=j/42.0
        if wire:
            campaign.receipt(dict(frame_id=i,seconds=t,certificate=dict(tick=j*642512)))
        if state is not None:
            campaign.record(0,i,t,t+.006,state)
    for k in range(8):
        emit(k)
    return campaign,emit


class Trials(unittest.TestCase):
    def test_any_gap(self):
        for size in (1,2,3,5):
            c,emit=settle(size,MASK-8)
            self.assertEqual(len(c.hidden),size)
            for j in range(8,8+size):
                emit(j,None)
            emit(8+size,"checking")
            emit(9+size)
            got=c.scores()
            self.assertTrue(got["finished"])
            row,=got["trials"]
            self.assertTrue(row["isolated"])
            self.assertAlmostEqual(row["recovery_ms"],29.81,places=2)
            self.assertEqual(got["masked"],got["actually_received"])

    def test_interference(self):
        c,emit=settle(2)
        emit(8,None)
        emit(10,"waiting")
        emit(11)
        row,=c.scores()["trials"]
        self.assertFalse(row["isolated"])
        self.assertEqual(c.scores()["actually_received"],1)

    def test_censored(self):
        c,emit=settle(1)
        emit(8,None)
        emit(9,"waiting")
        emit(10,"live")
        report=c.scores()
        self.assertFalse(report["finished"])
        self.assertFalse(report["trials"][0]["recovered"])

    def test_reject_stale(self):
        c,emit=settle(1)
        with self.assertRaises(ValueError):
            emit(8)
        with self.assertRaises(ValueError):
            emit(9)

    def test_real_interruption_cannot_score(self):
        for second in (False, True):
            c, emit=settle(2)
            emit(8,None)
            emit(9,None)
            if second:
                emit(10,"checking")
            c.record(1,11,11/42,11/42+.001,"waiting")
            result=c.scores()
            self.assertTrue(result["finished"])
            self.assertEqual(result["summary"]["facets2"]["receiver_restarts"],1)
            row,=result["trials"]
            self.assertEqual(row["generation_interrupted_at"],11)
            self.assertFalse(row["recovered"] or row["isolated"])
            self.assertNotIn("recovery_ms",row)
        c,_=settle(1)
        with self.assertRaises(ValueError):
            c.record(1,10,10/42,10/42+.001,"facets")

    def test_prescribed_spacing(self):
        c=Campaign(1,(5,),spacing=84)
        for j in range(83):
            c.record(0,j,j/42,j/42+.006,"facets")
        self.assertFalse(c.events)
        c.record(0,83,83/42,83/42+.006,"facets")
        self.assertEqual(c.hidden,set(range(84,89)))
        with self.assertRaises(ValueError):
            Campaign(1,spacing=5)

    def test_no_invented_loss(self):
        class Source:
            def read(self,now):
                return 3,[{"frame_id":k} for k in range(11,15)],42,{"count":99}
        gen,ring,hz,counts=Masked(Source(),{12}).read(0)
        self.assertEqual((gen,hz,counts["count"]),(3,42,99))
        self.assertEqual([f["frame_id"] for f in ring],[11,13,14])


if __name__=="__main__":
    unittest.main()
