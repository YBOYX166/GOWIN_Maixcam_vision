"""Counterexamples for the read-only presentation loss audit."""
import unittest

import stall_audit as a

class Gaps(unittest.TestCase):
    def test_ids_wrap(self):
        wire=[0xfffffffd,0xfffffffe,0xffffffff,1,2,4,5]
        pc=[0xfffffffe,1,2,4]
        shown=[0xfffffffe,1,4]
        self.assertEqual(list(a.losses(shown,wire,pc)),[
            dict(not_received=1,not_analysed=1,not_painted=0),
            dict(not_received=1,not_analysed=0,not_painted=1)])

    def test_changes_or_ghosts(self):
        for s,r,p in [([1,2,2],[1,2],[1,2]),([1,2],[1,2],[1]),
                      ([1],[1,3],[1,2]),([1,2],[1,3,2],[1,2]),([0],[0],[False])]:
            with self.assertRaises(ValueError):
                list(a.losses(s,r,p))

    def test_isolated_counter_does_not_count_drops(self):
        wire = [[t,t+.025,0,0,t,0,90,1234] for t in range(10)]
        self.assertEqual(a.context(wire,1.001,1.9),dict(samples=0))
        self.assertIsNone(a.context(wire,1.2,3.)["discarded"])
        c=a.context(wire,.015,4.012)
        self.assertEqual((c["samples"], c["discarded"]), (3,2))

    def test_mixed_deficit(self):
        trace=dict(begin=55.,rx=[(40.+i*.02,i) for i in (10,12,13,14,15)],
                   analysed=[(40.02+i*.02,i) for i in (10,13,14,15)], facets=[(40.28,13)])
        view=dict(start=200.,duration=500.,times=[40.,340.,360.],ids=[10,14,15],
                  before=[[0.,0.,40.,55.]]*5,after=[[800.,800.,40.8,55.]]*5)
        wire=[[40.+x,40.+x+.001,0,0,x,0,60,1572864] for x in (.2,.25,.4,.55)]
        f=dict(missing_before_accept=1,skipped_analysis=1,skipped_render=1)
        val=a.collect(trace, view, wire,dict(exposure_flow=f))
        self.assertEqual(val["intervals_with_holes"],1)
        gap,=val["gaps_over_or_equal_100ms"]
        self.assertEqual([gap[k] for k in a.SIGNS],[1,1,1])
        self.assertEqual((gap["processed_facets"],gap["processed"]),(1,1))
        self.assertEqual(gap["load"]["samples"],2)
        self.assertEqual(gap["load"]["median_mib"],1.5)
        f["skipped_analysis"]=0
        with self.assertRaises(ValueError):
            a.collect(trace, view, wire,dict(exposure_flow=f))

if __name__=="__main__":
    unittest.main()
