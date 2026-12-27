"""Frozen foreground oracle, including touching components and seed order."""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace as NS
from unittest import main, TestCase
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.v20.requested.regions import Ordered,remaining,np
from geometry_v11.v20.perimeter.scene import Scene


def synth(shape, blocks, rng=None):
    y,x = np.indices(shape)
    code = np.zeros(shape)+5.
    for u,v,w,h,d in blocks:
        code[v:v+h,u:u+w] += d
    if rng is not None:
        code += rng.uniform(-.2,.2,shape)
    s = Scene.__new__(Scene)
    s.uv = np.column_stack((x.ravel(),y.ravel()))*4
    s.step,s.shape,s.fb = 4,shape,36000.
    s.cam = dict(fy=1100.)
    s.code = code.ravel()
    s.rays = np.column_stack(((x.ravel()-40.)/280.,(y.ravel()-38.)/280.,np.ones(x.size)))
    s.ground = NS(residual=.035,disparity=np.array([0.,0.,5.]))
    return s


class Selection(TestCase):
    def compare(self,s,reason=None):
        try:
            a = s.foreground()
        except ValueError as exc:
            if reason:
                self.assertEqual(str(exc),reason)
            with self.assertRaisesRegex(ValueError,str(exc)):
                Ordered(s).foreground()
        else:
            self.assertIsNone(reason)
            b = Ordered(s).foreground()
            np.testing.assert_array_equal(a,b)
            return len(a)

    def test_removed_inside_same_row(self):
        seeds = np.ones((4,7),np.uint8)
        mask = np.zeros((6,9),np.uint8)
        generator = remaining(seeds,mask)
        self.assertEqual(next(generator),(0,0))
        mask[1:4,1:6] = 1
        self.assertEqual(next(generator),(0,5))
        mask[1:4,:] = 2
        self.assertEqual(next(generator),(3,0))

    def test_touching_wall(self):
        self.assertEqual(self.compare(synth((80,110),[(15,0,40,16,1.),(15,16,40,39,9.)])),40*39)
        self.assertEqual(self.compare(synth((80,110),[(15,10,20,20,9.),(35,10,45,40,4.)])),45*40)

    def test_empty_and_ambiguous(self):
        self.compare(synth((80,110),[]),"no_standing_object")
        self.compare(synth((80,110),[(15,15,18,36,2.),(33,15,18,36,7.)]),"ambiguous_objects")
        s = synth((80,110),[])
        s.ground = None
        self.compare(s,"no_support")

    def test_random_mixtures(self):
        rng = np.random.default_rng(998)
        for _ in range(48):
            blocks = [(*rng.integers([0,0,3,3],[86,64,38,35]),rng.uniform(.1,6.5))
                      for _ in range(rng.integers(1,7))]
            self.compare(synth((80,110),blocks,rng))

    def test_hd_high_occupancy(self):
        s = synth((180,320),[(12,0,300,164,1.),(75,46,150,85,6.)])
        self.assertEqual(self.compare(s),150*85)
        a,b = s.foreground,Ordered(s).foreground
        timer = [[],[]]
        for k in range(4):
            for j in (k%2,1-k%2):
                start = perf_counter()
                (a,b)[j]()
                timer[j].append(1000.*(perf_counter()-start))
        print("full sparse-grid foreground median ms",*(round(median(t),2) for t in timer))


if __name__=="__main__":
    main()
