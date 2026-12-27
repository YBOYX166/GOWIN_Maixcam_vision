"""State, interruption and motion checks for opt-in 720p three-view capture."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

from fixture import TEST, TICKS, np, w
sys.path.insert(0,str(Path(__file__).parent/"geometry"))
import hd_scene as sim
from geometry_v11 import measure
from geometry_v11.v20 import link


def observation(seq, when=None, full=False):
    array = np.zeros(1)
    return w.Frame(TEST,seq,TICKS*seq,-104,864,864,seq,0,0,642345,
                   (seq-1)*.024,(seq*.024 if when is None else when),0,
                   array,array,array,array,b"reference" if full else None)


class TestTurn(unittest.TestCase):
    def setUp(self):
        self.cam = sim.camera("hd_crop")
        self.station = link.Station(TEST,self.cam,calibrated_id=TEST.calib_id)
        self.addCleanup(self.station.close)
        self.position = 1
        self.station.accept(observation(self.position))

    def arm(self):
        current = observation(self.position)
        self.station.begin_turns(current,confirmed=True,now=current.complete_s)

    def release(self, yaw, *, seq=None, positive=True, receipt=None):
        # Inject a completed fit to test only time, identity and state checks.
        item = sim.Scene(1200,yaw,"print","pilot",182)
        center, axes, _ = sim.placement(item)
        dims = sim.DIMS[item.form]
        i = np.arange(8)[:,None]
        xyz = center + ((((i & [2,4,1])>0)-.5)*dims) @ axes
        b = dict(measure.geometry(dims,xyz,self.cam),method="facets")
        end = self.position+8 if seq is None else seq
        self.advance(9)
        st = self.station
        st.result = link.Measurement(end-7,end,st.collect.segment,b,
                    receipt or dict(visibility="checked",reason="ok",used_reference=False,
                                    accuracy_verified=False), 101.,lambda *_:dict(ok=positive),end*TICKS)

    def advance(self,n):
        for _ in range(n):
            self.position+=1
            mark = self.station.accept(observation(self.position))
            self.assertFalse(mark["new_measurement"])
        return self.station.turn_state

    def test_three_confirmed(self):
        self.arm()
        for n,theta in enumerate((15,40,65),1):
            self.release(theta)
            self.assertEqual(self.advance(2)["total"],n-1)
            t=self.advance(1)
            self.assertEqual(t["total"],n)
            self.assertFalse(t["accuracy_verified"])
        self.assertEqual(t["phase"],"complete")
        self.assertTrue(t["summary"]["show_model"])
        self.assertNotIn("corners",json.dumps(t,allow_nan=False))
        np.testing.assert_allclose(t["summary"]["median_mm"],sim.DIMS["pilot"])
        self.assertIsNone(self.station.guide)

    def test_no_replay_or_mirror(self):
        self.arm()
        self.release(20,seq=8)
        self.assertEqual(self.advance(3)["reason"],"exposure_reuse")
        self.release(20)
        self.assertEqual(self.advance(3)["total"],1)
        self.release(-20)
        self.assertEqual(self.advance(3)["reason"],"repeat_bearing")
        self.release(45,positive=False)
        self.assertEqual(self.advance(4)["total"],1)
        self.assertIsNone(self.station.result)

    def test_gap_during_confirmation(self):
        self.arm()
        self.release(15)
        self.advance(2)
        self.position+=1
        t=self.advance(1)
        self.assertEqual(t["reason"],"live_gap")
        self.assertEqual(t["total"],0)
        self.assertIsNone(self.station.result)

    def test_no_session_splicing(self):
        st=self.station
        with self.assertRaisesRegex(ValueError,"confirm_same_box"):
            st.begin_turns(observation(1),now=.024)
        with self.assertRaisesRegex(ValueError,"fresh_live_required"):
            st.begin_turns(observation(1),confirmed=True,now=3.)
        self.arm()
        self.assertIsNone(st.accept(replace(observation(2),profile=replace(TEST,session_id=7))))
        self.assertIsNone(st.guide)
        self.assertIsNone(st.result)
        self.assertEqual(st.turn_state["total"],0)
        self.assertFalse(st.collect.pending)

    def test_no_unverified_box(self):
        self.arm()
        self.release(18,receipt=dict(reason="ok"))
        self.assertEqual(self.advance(3)["reason"],"unverified_endpoint")
        self.assertIsNone(self.station.guide)
        self.arm()
        self.station.expire(self.position*.024+.5)
        self.assertIsNone(self.station.guide)
        self.assertEqual(self.station.turn_state["reason"],"stalled")


if __name__=="__main__":
    unittest.main(verbosity=2)
