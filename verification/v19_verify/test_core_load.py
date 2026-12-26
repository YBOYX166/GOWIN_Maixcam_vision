"""Pure PDH timer arithmetic and one optional two-second read-only live test."""
import json
import os
import sys
import time
import unittest

import core_load as cpu


def snap(t, idle=0, dpc=0, isr=0, label="0,0"):
    return (t, int(10_000_000*t), {label: [idle,dpc,isr]})


def receipt(rows):
    return dict(schema=cpu.SCHEMA, period_s=cpu.PERIOD, status="ok", rows=rows)


class Counters(unittest.TestCase):
    def test_time_weighting(self):
        x = snap(1)
        y = snap(1.25, 1_250_000, 125_000, 50_000)
        z = snap(1.75, 2_500_000, 150_000, 75_000)
        first, second = cpu._interval(x,y), cpu._interval(y,z)
        self.assertEqual(cpu.percentages(first), {"0,0": [50.,5.,2.]})
        h = json.loads(json.dumps(receipt([first,second]),allow_nan=False))
        r = cpu.inside(h,1.,2.)
        self.assertEqual((r["valid"],r["invalid"],r["seconds"],r["coverage_pct"]),(2,0,.75,75.))
        self.assertAlmostEqual(r["cores"]["0,0"]["busy_pct"], 200./3.)
        self.assertEqual(r["cores"]["0,0"]["dpc_pct"],2.)
        self.assertEqual(r["cores"]["0,0"]["isr_pct"],1.)
        self.assertEqual(cpu.inside(h,1.,1.75)["valid"],1)
        self.assertEqual(cpu.inside(h,1.15,1.75)["cores"],{})

    def test_reject_invalid(self):
        left = snap(1.,5000)
        for right in (snap(1.25,0), snap(1.25,1000,1,1), snap(1.25,3_000_000),
                      snap(1.02,5000), snap(2.,5000), snap(1.25,5000,label="1,0"),
                      (1.25,None,None), (1.25,10**6,left[2]), (1.25,14_000_000,left[2])):
            row = cpu._interval(left,right)
            self.assertFalse(row["valid"])
            self.assertEqual(cpu.percentages(row),{})
            out = cpu.inside(receipt([row]),0,3)
            self.assertEqual((out["valid"],out["invalid"],out["sample_hz"]),(0,1,0))
            self.assertEqual(out["status"],"no_valid_intervals")

    def test_malformed(self):
        row = cpu._interval(snap(1.),snap(1.25))
        for bad in (dict(row, ticks=-1),dict(row, end=2.),dict(row, reason="x"),
                    dict(row, raw={"_Total":[0,0,0]}), dict(row, raw={"0,0":[1,0,-1]}),
                    dict(row, valid=False),dict(row, begin=float("nan"))):
            with self.assertRaises(ValueError):
                cpu.percentages(bad)
        with self.assertRaises(ValueError):
            cpu.inside(receipt([row,row]),0.,2.)
        with self.assertRaises(ValueError):
            cpu.Watch().seal()

    def test_missing_query(self):
        failed = dict(receipt([]),status="pdh_unavailable")
        r = cpu.inside(failed,0,12)
        self.assertEqual((r["status"],r["intervals"],r["cores"]),("pdh_unavailable",0,{}))


def smoke():
    if os.name != "nt":
        raise RuntimeError("Windows PDH required")
    a = time.perf_counter()
    with cpu.Watch() as watch:
        time.sleep(2.)
    b = time.perf_counter()
    report = json.loads(json.dumps(watch.seal(),allow_nan=False))
    r = cpu.inside(report,a,b)
    print("PDH", {k: v for k,v in r.items() if k!="cores"},"instances",len(r["cores"]))
    if r["status"] != "ok" or r["valid"]<4 or not r["cores"]:
        raise RuntimeError("too few valid PDH samples")


if __name__ == "__main__":
    if sys.argv[1:]==["--smoke"]:
        smoke()
    else:
        unittest.main()
