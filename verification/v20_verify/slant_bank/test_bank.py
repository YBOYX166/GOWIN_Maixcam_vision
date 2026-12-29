"""Independent pixel-by-pixel match against every computed correlation."""
import unittest

import numpy as np
from bank import candidates,costs,BATCH


def shifted(seed=124,turn=0,d=19):
    rng=np.random.default_rng(seed)
    b=rng.integers(12,206,(19,240),dtype=np.uint8)
    a=np.zeros_like(b)
    axis=np.arange(240)
    for y in range(len(a)):
        a[y]=np.rint(np.interp(axis-d-turn*(y-9)/5,axis,b[y]))
    return a,b


class Check(unittest.TestCase):
    def test_bruteforce_every_moment(self):
        a,b=shifted()
        u,v=167,11
        out=costs(a,b,np.array([u]),np.array([v]))
        l=a[v-5:v+6,u-5:u+6].astype(float)
        l-=l.mean()
        for i,sign in enumerate([0,1,-1]):
            for d in range(96):
                dest=np.arange(u-5,u+6)-d
                patch=np.stack([np.interp(dest-sign*j/5,np.arange(240),b[v+j])
                                for j in range(-5,6)])
                patch-=patch.mean()
                score=np.sum(l*patch)/np.sqrt(np.sum(l*l)*np.sum(patch*patch))
                self.assertAlmostEqual(score,out[0,i,d],places=12)

    def test_symmetric(self):
        for sign in [0,1,-1]:
            a,b=shifted(turn=sign)
            x=np.arange(135,135+BATCH+5)
            y=np.full(len(x),9)
            hit=candidates(a,b,x,y)
            self.assertTrue(np.all(hit.slopes.slope==sign))
            self.assertTrue(np.all(np.abs(hit.slopes.code-19*64)<=6))
            self.assertTrue(hit.paired.all())
            self.assertTrue(np.all(hit.slopes.strength>.9999))
            if sign:
                self.assertGreater(float(np.mean(hit.slopes.strength-hit.plain.strength)),.1)

    def test_repeats_and_flat(self):
        tile=np.tile(np.arange(10,dtype=np.uint8)*22,(23,21))
        flat=np.full_like(tile,200)
        for a,b in [(tile,tile),(flat,tile),(tile,flat)]:
            hit=candidates(a,b,[162],[12])
            self.assertFalse(hit.paired[0])
            self.assertEqual(hit.slopes.lead[0],0.)
            if a is flat or b is flat:
                self.assertEqual(hit.slopes.code[0],-1)

    def test_boundaries(self):
        a,b=shifted()
        out=candidates(a,b,[5,6,7,25],[5,6,7,9])
        self.assertTrue((out.slopes.code==-1).all())
        m=costs(a,b,np.array([25]),np.array([7]))
        self.assertTrue((m[0,:,20:]==-2).all())
        for arg in [np.array([-1]),np.array([3.5]),np.array([235],np.uint64)]:
            with self.assertRaisesRegex(ValueError,"coordinates"):
                candidates(a,b,arg,[9])
        z=candidates(a,b,np.empty(0,int),np.empty(0,int))
        self.assertEqual(z.paired.size,0)

    def test_exposure_offset_and_gain(self):
        a,b=shifted(turn=-1)
        a=np.rint(.71*a+41).astype(np.uint8)
        hit=candidates(a,b,[160,175],[9,9])
        self.assertTrue(hit.paired.all())
        self.assertTrue(np.all(hit.slopes.slope==-1))


if __name__=="__main__":
    unittest.main()
