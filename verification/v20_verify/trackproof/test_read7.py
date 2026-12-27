"""Full-size native/reference comparisons without transport or a board."""
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter
from unittest import TestCase,main
from zlib import crc32

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"analytic_walk"))
from motion_rig import Projector, np, wire, PROFILE, STEP
from geometry_v11.v20.trackproof import contract as c, packed


def frames():
    p = Projector(122)
    marks,burst,tail = [],[],[]
    for i in range(1,12):
        f,raw = p.capture(i,(p.left.angles[0],0),i<=8)
        f = replace(f,first_s=i*STEP,complete_s=i*STEP+.001)
        if raw is None:
            tail.append(f)
        else:
            marks.append(c.mark(f))
            burst.append(replace(raw,first_s=1.,complete_s=1.7))
    record = dict(generation=1,join=dict(live=8,matched=8,complete=1),fence=0,
                  first=1,last=8,crc=[r.crc for r in burst],arm_s=STEP,
                  first_packet_s=1.,observed_end_s=[1.4]*8,wire_end_s=1.4,
                  seal_s=1.5,decoded_s=1.6,released_s=1.7)
    return burst,marks,tail,record


class Extraction(TestCase):
    @classmethod
    def setUpClass(cls):
        packed.build()

    def test_combinations(self):
        # All confidence bytes, invalid sentinels and Q6 endpoints.
        a = np.empty((720,1280),dtype=wire.DTYPE)
        a.view(np.uint8)[:] = np.random.default_rng(433).integers(256,size=(720,8960),dtype="u1")
        a["disp_q"] = np.resize(np.repeat(np.array([0,1,13,63,64,6143,65535],dtype="<u2"),256),a.shape)
        a["conf"] = np.arange(256,dtype="u1").tolist()*5
        keep = wire.reliable(a["disp_q"],a["conf"])
        raw, eyes, stats = packed.split(a,keep)
        self.assertEqual(stats,(0,np.sum((a["disp_q"]==0)|(a["disp_q"]==65535)),np.sum(~keep),0))
        self.assertTrue(np.array_equal(eyes[0],a["raw_left"]))
        self.assertTrue(np.array_equal(eyes[1],a["raw_right"]))
        q,flags,t,lum,_ = wire.unpack(raw,False)
        for got,expected in ((q,a["disp_q"]),(flags,a["conf"]&wire.CONF_LIVE),
                             (t,keep),(lum,(a["left"]>>4)*17)):
            np.testing.assert_array_equal(got,expected)
        mock = wire.Frame(PROFILE,1,0,0,865,865,0,0,0,0,0.,0.,1,q,a["conf"],keep,a["left"],a)
        self.assertEqual(crc32(raw),c.live_crc(mock))
        a["disp_q"][-1,-1] = 6144
        keep[0,0] = True
        self.assertEqual(packed.split(a,keep)[2][::3], (1,1))
        with self.assertRaisesRegex(ValueError,"incompatible"):
            packed.split(a[::-1],keep)

    def test_identity(self):
        burst,marks,tail,receipt = frames()
        readings = []
        for mode in (False,True):
            start = perf_counter()
            readings.append(c.bind(PROFILE,burst,marks,tail,receipt,(),packed=mode))
            print("admission ms", mode,round((perf_counter()-start)*1000,2),flush=True)
        ref,fast = readings
        self.assertEqual(fast.evidence,ref.evidence)
        self.assertEqual(fast.original,ref.original)
        self.assertEqual(fast.stamps,ref.stamps)
        for i in range(8):
            self.assertTrue(np.shares_memory(fast.images[i],ref.images[i]))
        for i in range(8,11):
            for key in ("disp_q","conf"):
                np.testing.assert_array_equal(fast.images[i][key],ref.images[i][key])

    def test_reject_splices_and_corruption(self):
        burst,marks,tail,receipt = frames()
        f,m = burst[0],marks[0]
        def rejected(name, bad=f, mark=m, record=receipt):
            for mode in (False,True):
                with self.assertRaisesRegex(ValueError,name):
                    c.bind(PROFILE,[bad]+burst[1:],[mark]+marks[1:],tail,record,(),packed=mode)
        rejected("wrong_live_crc",mark=replace(m,crc=m.crc^1))
        rejected("full_frame_crc",replace(f,crc=f.crc^1),
                 record=dict(receipt,crc=[f.crc^1]+receipt["crc"][1:]))
        rejected("spliced_history_plane",replace(f,preview=f.preview[:,::-1]))
        bad = f.q.copy()
        bad[-1,-1] ^= 1
        bad.flags.writeable = False
        rejected("spliced_history_plane",replace(f,q=bad))
        rejected("spliced_history_plane",replace(f,conf=f.pixels["left"]))
        wrong = f.trusted.copy()
        wrong[-1,-1] ^= True
        wrong.flags.writeable = False
        rejected("confidence_or_count",replace(f,trusted=wrong))
        with self.assertRaisesRegex(ValueError,"invalid_scan_mode"):
            c.bind(PROFILE,burst,marks,tail,receipt,(),packed=1)


if __name__=="__main__":
    main()
