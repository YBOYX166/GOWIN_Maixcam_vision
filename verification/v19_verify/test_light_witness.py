"""Optical witnesses and disjoint windows. No COM, NIC or saved pixels."""
from collections import Counter
from copy import deepcopy
import unittest
from light_witness import joined, group, photometry, MASK
from test_dim_receiver import commit, dim
from exercise_chain import Fixture, rays


def sample(gain=248):
    groups,packets=[],[]
    for start in (MASK-3,16):
        block=[]
        for j in range(8):
            i=(start+j)&MASK
            c=dim.decode(commit(g=gain,fid=i))
            d=dict(kind="regions",pair=i,fg=0,components=0,largest=0,crc=0,hits=0,ok=True,epoch=99)
            packets.extend((c,d))
            e=dict(mean_l=4992,mean_r=4800,clip_l=0,clip_r=0,fg=0,frame=i,
                   loc_error=0,bright=False,dark=True)
            block.append(dict(pair=i,probe=e,ref=d.copy(),alert=1))
        groups.append((block,dict(weak_both=8,stationary=True,light_ok=False)))
    return groups,packets,Counter(commit=16,regions=16)


class TestJoin(unittest.TestCase):
    def test_aligned(self):
        for g,extended in ((248,False),(248,True),(372,True)):
            q=joined(*sample(g),extended)
            self.assertEqual(q["checked"],16)
            self.assertEqual(q["light_and_still"],0)
            self.assertEqual(q["eligible_windows"],{})
            self.assertEqual(q["both_weak"],16)
            self.assertEqual(q["frame_settings"],[dict(exposure_q4=15680,gain=g,count=16)])
        blocks,p,c=sample()
        p[4]=dim.decode(commit(g=372,fid=p[4]["pair"]))
        r=joined(blocks,p,c,True)
        self.assertFalse(r["one_setting"])
        self.assertEqual(r["mixed_windows"],1)
        with self.assertRaises(ValueError):
            joined(blocks,p,c,False)

    def test_faults(self):
        for idx,change in [(0,dict(verified=False)), (0,dict(vts_lock=False)),
                           (0,dict(y_l=27.)), (0,dict(y_r=24.)),
                           (0,dict(saturated_l=1/192.)),(0,dict(fg_pixels=1)),
                           (0,dict(decision=0x15)),(0,dict(decision=0x85)),
                           (0,dict(loc_errors=1)),(0,dict(pair=100)),
                           (1,dict(epoch=98)),(1,dict(ok=False)),(1,dict(crc=1))]:
            a,b,c=sample()
            b[idx].update(change)
            with self.assertRaises(ValueError):
                joined(a,b,c,False)
        for key in ("crc_error","malformed","regions"):
            a,b,c=sample()
            c[key]+=1
            with self.assertRaises(ValueError):
                joined(a,b,c,False)
        a,b,c=sample()
        with self.assertRaises(ValueError):
            joined(a[:1],b,c,False)
        with self.assertRaises(ValueError):
            joined(a[::-1],b,c,False)
        with self.assertRaises(ValueError):
            joined([a[0],deepcopy(a[0])],b,c,False)

    def test_real_decoder(self):
        engine=Fixture(rays.Scene(),"OSR2")
        frames=[]
        for i in range(1,9):
            engine.send(engine.make(i,"place"))
            frames.append(engine.view.ring[-1])
        # A synthetic fixture supplies the complete E99 pixels but no signed
        # board registration. It can test the optics, never a live witness.
        with self.assertRaisesRegex(ValueError,"unregistered geometry"):
            group(frames,engine.geom)
        summary=photometry(frames,engine.geom)
        self.assertLessEqual(summary["axial_common_pct"],summary["native_common_pct"])
        for key in ("left_clip_pct","right_clip_pct","left_tile_lt33_pct","right_tile_lt33_pct"):
            self.assertTrue(0<=summary[key]<=100)
        self.assertTrue(all(not isinstance(v,(bytes,bytearray,memoryview)) for v in summary.values()))


if __name__=="__main__":
    unittest.main()
