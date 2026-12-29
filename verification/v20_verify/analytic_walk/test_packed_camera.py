from dataclasses import fields
import unittest
from zlib import crc32

from packed_camera import ProjectedPayload, Projector, np, scheduling


class Packed(unittest.TestCase):
    def compare(self,staged):
        a,b=Projector(173),ProjectedPayload(173)
        poses=[(None,0)]+[(angle,mode) for angle in a.left.angles
                        for mode in (0,0,1)]+[(None,0)]
        if staged:
            a.templates(poses)
            b.templates(poses)
        old=None
        for i,pose in enumerate(poses,1):
            history=i in (3,7)
            one=a.capture(i,pose,history,segment=int(i>=6))
            two=b.capture(i,pose,history,segment=int(i>=6))
            self.assertTrue(a.packed.tobytes() == b.packed.tobytes())
            for x,y in zip(one,two,strict=True):
                if x is None:
                    self.assertIsNone(y)
                    continue
                for field in fields(x):
                    m,n=getattr(x,field.name),getattr(y,field.name)
                    if isinstance(m,np.ndarray):
                        self.assertFalse(n.flags.writeable)
                        self.assertEqual(m.dtype,n.dtype)
                        self.assertEqual(m.shape,n.shape)
                        self.assertTrue(m.tobytes() == n.tobytes(),field.name)
                    else:
                        self.assertEqual(m,n,field.name)
            if old is not None:
                f,stamp=old
                self.assertEqual(stamp,crc32(f.q))
                self.assertFalse(np.shares_memory(f.q,two[0].q))
            old=two[0],crc32(two[0].q)

    def test_normal(self):
        self.compare(False)

    def test_prepared(self):
        self.compare(True)

    def test_absolute_deadlines_and_holes(self):
        cam=type("Source",(),{"timings":[(.001,.002)]*4})
        history=[(1,5.,6.,1.),(3,101.,120.,19.),(4,3.,5.,2.)]
        result=scheduling(cam,history,[2])
        self.assertEqual(result["worst_frame"],3)
        self.assertEqual(result["over_120_ms"],1)
        self.assertEqual(result["restore_ms"],[2.]*3)
        for items in (history[:-1],history[:2]+[(4,3.,5.,1.)],
                      [(1,-1.,2.,3.)]+history[1:],history[::-1]):
            with self.assertRaisesRegex(ValueError,"deadline_history"):
                scheduling(cam,items,[2])

    def test_real_certificate_vetoes(self):
        a=ProjectedPayload(173)
        crc,invalid,excluded,_=a.payload((a.left.angles[0],0),False)
        for certificate in [(crc^1,invalid,excluded),(crc,invalid,excluded+1)]:
            with self.assertRaisesRegex(ValueError,"rejected_payload"):
                a.decode(1,0,certificate)
        self.assertEqual(a.decoder.counts["frame_crc"],1)
        self.assertEqual(a.decoder.counts["point_count"],1)


if __name__=="__main__":
    unittest.main()
