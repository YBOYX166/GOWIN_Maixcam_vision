"""Synthetic exact-window and proof-cohort checks, without opening a device."""
import itertools
import math
import unittest

import sustain_check as tool


def row(i, **change):
    vals = dict.fromkeys(("source","name","station","browser","record"),str(i))
    vals.update(implementation="timebase-A",host_begin=float(i),host_end=i+.5,
                first=2000*i,last=2000*i+29,passes_600=True)
    vals.update(change)
    return vals


class Duration(unittest.TestCase):
    def test_exhaustive(self):
        # All subsets on this grid. Count every start boundary and every
        # open interval separately. No use of the sweep being tested.
        for n in range(9):
            for indices in itertools.combinations(range(8), n):
                at = [j/4 for j in indices]
                counts = [sum(i<=j*2<i+8 for j in indices) for i in range(9)]
                for floor in (1,2,4):
                    val=tool.continuity(at,0.,2.,1.,floor)
                    self.assertEqual(val["floor"],min(counts))
                    self.assertEqual(val["pass_all"],min(counts)>=floor)
                    self.assertEqual(val["fraction"],sum(v>=floor for v in counts[1::2])/4.)

    def test_regular(self):
        each = [3.+x/40. for x in range(2400)]
        self.assertTrue(tool.continuity(each,3.,63.,1.,40)["pass_all"])
        s = tool.continuity(each,3.,63.,10.,401)
        self.assertEqual((s["floor"], s["fraction"]),(400,0.))
        self.assertEqual(s["longest_bad_starts_ms"],50000.)
        stall = tool.continuity(each[:80]+each[120:],3.,63.,1.,40)
        self.assertLess(stall["fraction"],1.)
        self.assertEqual(stall["floor"],0)

    def test_endpoints(self):
        # A lone exact boundary cannot be discarded by the minimum check.
        r=tool.continuity([1.,1.5],0.,2.,1.,1)
        self.assertEqual((r["floor"], r["fraction"], r["pass_all"]),(0,1.,False))
        for times in ([1.,0.],[math.nan],[math.inf]):
            with self.assertRaises(ValueError):
                tool.continuity(times,0.,2.,1.,1)
        with self.assertRaises(ValueError):
            tool.continuity([],0.,1.,1.,1)


class Cohort(unittest.TestCase):
    def test_clean(self):
        self.assertTrue(tool.cohort([row(1),row(2),row(3)])["all_three_or_more"])
        self.assertFalse(tool.cohort([row(1),row(2)])["all_three_or_more"])
        self.assertFalse(tool.cohort([row(1),row(2,passes_600=False),row(3),row(4)])["all_three_or_more"])

    def test_no_reuse(self):
        for key in ("source","name","browser","station","record"):
            with self.assertRaises(ValueError):
                tool.cohort([row(1),row(2,**{key:"1"}),row(3)])
        for last in (row(3,implementation="B"),row(3,host_begin=2.5),row(3,first=4028)):
            with self.assertRaises(ValueError):
                tool.cohort([row(1),row(2),last])
        first=row(1,first=0xffffe000,last=0xffffe010)
        self.assertTrue(tool.cohort([first,row(2),row(3)])["all_three_or_more"])


if __name__=="__main__":
    unittest.main()
