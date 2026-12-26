"""Join synthetic PDH intervals to NIC observations on one monotonic clock."""
import unittest

import core_intervals as join
import core_load as cpu
from test_core_load import snap, receipt


def nic(t, drops=0):
    return [t,t,int(t*10000),int(t*1000),drops,0,56.0,8192]


def pdh(t, name="0,0"):
    return cpu._interval(snap(t,label=name), snap(t+.25,0,250000,25000,name))


class Alignment(unittest.TestCase):
    def test_complete(self):
        data=receipt([pdh(1),pdh(1.25),pdh(1.5),pdh(1.75)])
        r=join.classify(data,[nic(1),nic(1.25),nic(1.5,3),nic(1.75,5),nic(2,6)],1.,2.25)
        self.assertFalse(r["specific_to_nic"])
        self.assertEqual(r["coverage"]["aligned_pct"],80)
        self.assertEqual(r["clear"]["intervals"],1)
        self.assertEqual(r["discard"]["intervals"],3)
        self.assertEqual(r["unknown"]["intervals"],0)
        self.assertEqual(r["discard"]["leaders"],[["0,0",11.]])
        self.assertEqual(r["clear"]["logical"]["0,0"]["busy_ge_90_pct"],100.)

    def test_straddling(self):
        data=receipt([pdh(.875),pdh(1.125),pdh(1.375),pdh(1.625)])
        r=join.classify(data,[nic(1),nic(1.25),nic(1.5,1),nic(1.75,2)],.75,2)
        self.assertEqual(r["unknown"]["reasons"],{"outside_nic_span":2,"transition":1})
        self.assertNotIn("clear",r)
        self.assertEqual(r["discard"]["intervals"],1)
        self.assertEqual(r["coverage"]["aligned_pct"],20)

    def test_invalid_or_changed_cpu(self):
        bad=cpu._interval(snap(1.5), (1.75,None,None))
        r=join.classify(receipt([pdh(1),pdh(1.25,"0,1"),bad]),
                        [nic(1),nic(1.5),nic(1.75)],1.,2.)
        self.assertEqual(r["coverage"]["invalid"],2)
        self.assertEqual(r["unknown"]["reasons"],{"invalid_pdh":1,"processor_set":1})
        self.assertEqual(r["clear"]["seconds"],.25)

    def test_observation_gap(self):
        for nic_rows in ([nic(1),nic(1.51)], [[1,1.125,*nic(1)[2:]],nic(1.5)]):
            r=join.classify(receipt([pdh(1.125)]),nic_rows,1,2)
            self.assertEqual(r["unknown"]["reasons"],{"long_nic_query":1})
            self.assertEqual(r["coverage"]["aligned"],0)

    def test_unavailable(self):
        empty=dict(receipt([]),status="pdh_unavailable")
        r=join.classify(empty,[nic(1),nic(1.25,42)],1.,2.)
        self.assertEqual(r["coverage"]["status"],"pdh_unavailable")
        self.assertEqual(r["coverage"]["aligned_pct"],0)
        self.assertNotIn("discard",r)
        self.assertEqual(r["logical_instances"],0)

    def test_nic_reset_or_invalid(self):
        for index, bad in enumerate([float("nan"),float("inf"),1,1,-1,True,101,-1]):
            tail=nic(1.5)
            tail[index]=bad
            with self.assertRaises(ValueError):
                join.classify(receipt([pdh(1)]),[nic(1),tail],1.,2.)
        for rows in ([nic(1,4),nic(1.5,3)],[nic(1),nic(1)],[nic(1),nic(2)]):
            with self.assertRaises(ValueError):
                join.classify(receipt([pdh(1)]),rows,1.,2.)


if __name__=="__main__":
    unittest.main()
