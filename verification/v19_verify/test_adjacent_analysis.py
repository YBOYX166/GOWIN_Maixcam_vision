"""Bounded handoff before analysis, independent of all model decisions."""
from copy import deepcopy
import unittest

from dev_roll import np
from geometry_v11.dashboard import tag
from geometry_v11.studio.handoff import available
from test_handoff import frame


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        picture=np.full((480,640),83,"u1")
        picture.flags.writeable=False
        self.ring=tuple(frame(i)[1] for i in range(3))
        for f in self.ring:
            f.update(raw_left=picture,raw_right=picture)
            f["certificate"].update(global_alert=0,sectors=[0]*5,line_l=1306,line_r=1306,
                                    skew_lines=0.,alert_ms=1.,location_ms=1.,excluded=0,
                                    invalid=0,found=False)
        self.prev=(12,tag(self.ring[0]))
        self.now=self.ring[-1]["seconds"]+.006

    def accept(self,ring=None,prev=None,now=None):
        return available(self.prev if prev is None else prev,12,
                         self.ring if ring is None else ring,self.now if now is None else now)

    def test_only_the_next_real_exposure(self):
        self.assertTrue(self.accept())
        self.assertFalse(self.accept(prev=(12,tag(self.ring[1]))))
        self.assertFalse(self.accept(prev=(11,self.prev[1])))
        self.assertFalse(self.accept(self.ring[:2]))
        self.assertFalse(self.accept(now=self.now-.007))
        self.assertFalse(self.accept(now=self.now+.007))
        self.assertFalse(available(None,12,self.ring,self.now))
        bad=deepcopy(self.ring)
        bad[1]["seconds"]=self.now-.0362
        self.assertFalse(self.accept(bad))
        for k,f in enumerate(bad):
            f["frame_id"]=(k-1)&0xffffffff
        bad[1]["seconds"]=self.ring[1]["seconds"]
        self.assertTrue(self.accept(bad,prev=(12,tag(bad[0]))))
        for k,f in enumerate(bad):
            f["certificate"]["tick"]=((k-1)*642512)&0xffffffffffffffff
        self.assertTrue(self.accept(bad,prev=(12,tag(bad[0]))))

    def test_alarm_identity_and_timing_take_priority(self):
        for k in (0,1,2):
            for name,value in (("xyz_count",0),("generation",3),("cfg_epoch",97),
                              ("calib_id",16),("frame_id",123456)):
                with self.subTest(k=k,key=name):
                    bad=deepcopy(self.ring)
                    bad[k][name]=value
                    self.assertFalse(self.accept(bad))
            for name,value in (("global_alert",2),("sectors",[1]*5),("loc_error",True),
                               ("loc_ok",False),("line_l",1700),("line_r",1050),
                               ("skew_lines",1.2),("tick",45678)):
                with self.subTest(k=k,key=name):
                    bad=deepcopy(self.ring)
                    bad[k]["certificate"][name]=value
                    self.assertFalse(self.accept(bad))
        bad=deepcopy(self.ring)
        bad[1]["crc32"]=bad[2]["crc32"]
        self.assertFalse(self.accept(bad))

    def test_light_and_scene_change(self):
        for k in (1,2):
            for eye in ("raw_left","raw_right"):
                for value in (8,255,91):
                    bad=deepcopy(self.ring)
                    bad[k][eye]=np.full((480,640),value,"u1")
                    self.assertFalse(self.accept(bad))
                bad=deepcopy(self.ring)
                image=bad[k][eye]=bad[k][eye].copy()
                image[198:283,231:334]=121
                self.assertFalse(self.accept(bad))


if __name__=="__main__":
    unittest.main()
