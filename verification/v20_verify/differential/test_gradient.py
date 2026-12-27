"""Derivative and integrity checks independent of any recorded image."""
from itertools import combinations
from pathlib import Path
import sys
from unittest import main,TestCase

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"constrained"))
from test_contact import observation,CAM,D,np,ground
from geometry_v11.v20 import differential as diff,translation
from geometry_v11.v20.faceprint import ties


def central(fun, p):
    steps = np.full(len(p), 1.e-5)
    steps[6::3] = 1.e-7
    return np.stack([(fun(p+d)-fun(p-d))/(2.*h)
                     for d,h in zip(np.diag(steps),steps,strict=True)],axis=-1)


def network(layout,p):
    floor = translation.Ground(layout.layout,layout.tangent,layout.above)
    state = layout.print_state(p)
    rot = ties.axes(ties.normaliser(layout.layout),state[:9])
    local = floor.local(state)
    mrks,links = [],[]
    rng = np.random.default_rng(673)
    for eye in (0,1):
        for axis in (0,1):
            points = ties.homogeneous(rng.uniform(-55,55,(23,2)))
            groups = []
            for i in range(3):
                layer = ties.Print(i,eye,axis,2*axis-1,ties.calibration(CAM,eye),.6)
                matrix = ties.frame(layer,local[i],rot,layout.layout.vertical)
                xy = ties.xy_from(points,matrix)
                noise = rng.normal(size=xy.shape)*.5
                groups.append((len(mrks),ties.homogeneous(xy+noise)))
                mrks.append(layer)
            for (i,x),(j,y) in combinations(groups,2):
                links.append(ties.Transfer(i,j,x,y))
    return translation.Network(floor,mrks,links)


class Derivatives(TestCase):
    def setUp(self):
        self.visits = [observation(k) for k in range(3)]
        self.layout = diff.Ground.make(self.visits)
        self.p = self.layout.start + np.random.default_rng(23).uniform(-.003,.003,13)

    def check(self, visits, layout, p, net=None):
        fun, jac = diff.functions(layout, visits, CAM,net)
        actual, expect = jac(p), central(fun,p)
        np.testing.assert_allclose(actual,expect,atol=1.e-5,rtol=3.e-6)
        self.assertLess(np.linalg.norm(actual-expect)/np.linalg.norm(expect),5.e-8)

    def test_mixed_transfer(self):
        self.check(self.visits,self.layout,self.p,network(self.layout,self.p))

    def test_planes_and_silhouettes(self):
        self.check(self.visits,self.layout,self.p)

    def test_exchanged_axes(self):
        self.layout.layout.along[1] = False
        self.check(self.visits,self.layout,self.p)

    def test_recovery(self):
        p,_ = diff.fit(self.layout,self.visits,CAM,self.layout.start)
        approx,_ = ground.fit(self.layout,self.visits,CAM,self.layout.start)
        self.assertLess(abs(p[:3]-D).max(),.005)
        np.testing.assert_allclose(p,approx,rtol=1.e-7,atol=1.e-5)
        self.assertLess(abs(self.layout.vertices(p)[:,::2]@self.layout.layout.vertical+p[3]).max(),1.e-6)

    def test_admission(self):
        for views, witness in ((self.visits,False),(self.visits[:2],True),
                               (self.visits[:2]+self.visits[:1],True)):
            with self.assertRaises(ValueError):
                diff.freeze(views,confirmed=witness,same_support=True)


if __name__=="__main__":
    main()
