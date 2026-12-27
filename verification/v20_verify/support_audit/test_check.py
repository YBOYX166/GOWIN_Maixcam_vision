"""Small discriminator checks, no experiment archive necessary."""
import unittest
from check import mask_only,name_by_axis,work,np


class Limits(unittest.TestCase):
    def test_face_name_independent_of_label_order(self):
        pts=work.hd_probe.lines.COEFFICIENTS*np.array([1,2,4])
        self.assertEqual(name_by_axis(dict(corners=pts)),("roof","wide","end"))
        self.assertEqual(name_by_axis(dict(corners=pts[:,::-1]*[1,4,1])),
                         ("roof","end","wide"))

    def test_coverage_is_not_depth(self):
        # A probe with a large number of valid depth codes, all 2 px off.
        h=work.hd_probe
        y,x=np.indices((8,8)).reshape(2,-1)
        cells=y//2*4+x//2
        f=h._Face(1,y+2,x+32,np.full(64,10.),cells)
        mask=np.ones((12,42),bool)
        q=np.full(mask.shape,12*64,np.uint16)
        def classify(face):
            a=h.Probe(mask.shape,0.,(face,),"walls")
            report=a(q,mask)
            return mask_only(a,q,mask,report)[1]
        self.assertEqual(classify(f),(True,True))
        mask[:]=False
        self.assertEqual(classify(f),(False,True))
        single=h._Face(1,y+2,x+32,np.full(64,10.),cells*0)
        self.assertEqual(classify(single),(False,False))
        self.assertTrue(np.all(q==12*64))


if __name__=="__main__":
    unittest.main()
