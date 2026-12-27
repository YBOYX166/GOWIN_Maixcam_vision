"""Real headless OP20, using the original canvas SHA and server checks."""
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter, sleep
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"viewer"),str(HERE.parent)]
from test_screen import browser,scene,emission,code
from geometry_v11.v20.smooth import SmoothLatest


def wait_for(check):
    limit=perf_counter()+3
    while not check() and perf_counter()<limit:
        sleep(.001)
    if not check():
        raise TimeoutError("missing_ack")


class TestSink(unittest.TestCase):
    def test_origin(self):
        raw=scene()
        f=emission(raw,1)
        with self.assertRaisesRegex(ValueError,"origin_changed"):
            SmoothLatest().simulation(f)
        lab=SmoothLatest(synthetic=True)
        lab.simulation(f)
        with self.assertRaisesRegex(ValueError,"replayed_exposure"):
            lab.simulation(f)
        with self.assertRaisesRegex(ValueError,"loopback_only"):
            lab.simulation(replace(f,profile=replace(f.profile,peer=("192.0.2.1",52010))))

    def test_retire(self):
        raw=scene()
        expected=code(raw,False),code(raw,True)
        with SmoothLatest(synthetic=True,audit=True) as display, browser(display) as read:
            for k,good,selected,gray,state in ((1,True,True,False,"三次历史观测相符"),
                  (2,True,False,False,"当前姿态通过复查"),(3,False,False,False,"未确认当前箱体"),
                  (4,True,True,True,"三次历史观测相符"),(6,False,False,True,"未确认当前箱体")):
                if gray!=display._gray:
                    self.assertEqual(read("toggle"),"changed")
                    wait_for(lambda:display._gray==gray)
                display.simulation(emission(raw,k),good,selected)
                wait_for(lambda:display.records and display.records[-1]["seq"]==k)
                entry=display.records[-1]
                self.assertEqual(entry["status"],"draw")
                self.assertLess(entry["ack"]-entry["complete"],.120)
                seq,sha,w,h,method,actual=json.loads(read("sample"))
                self.assertEqual([seq,sha,w,h],["#"+str(k),expected[gray],1280,720])
                self.assertIn("左目亮度" if gray else "视差",method)
                self.assertIn(state,actual)
                if not selected:
                    self.assertNotIn("三次历史",actual)
            sleep(.16)
            self.assertIn("没有新帧",json.loads(read("sample"))[-1])
            display.simulation(replace(emission(raw,7),complete_s=perf_counter()-1))
            wait_for(lambda:display.events["expired"]==1)
            self.assertEqual([r["seq"] for r in display.records],[1,2,3,4,6])
            self.assertEqual(display.events["sent"],5)
            display.simulation(emission(raw,8))
            wait_for(lambda:display.records[-1]["seq"]==8)
            self.assertIn("未确认当前箱体",json.loads(read("sample"))[-1])


if __name__=="__main__":
    unittest.main()
