"""Exact comparison to unbatched two-point differences, including printing."""
from unittest import main,TestCase

from test_gradient import observation,CAM,network,np,diff,ground
from geometry_v11.v20.differential import stencil


class Check(TestCase):
    def setUp(self):
        self.visits = [observation(k) for k in range(3)]
        self.g = diff.Ground.make(self.visits)

    def verify(self, p, linked):
        net = network(self.g,p) if linked else None
        f,_ = diff.functions(self.g,self.visits,CAM,net)
        b = stencil.Columns(self.g,self.visits,CAM,net,f)
        shift = np.sqrt(np.finfo(float).eps)*np.maximum(1.,abs(p))
        base = f(p)
        reference = []
        for i,h in enumerate(shift):
            v = p.copy()
            v[i] += h if v[i]>=0 else -h
            reference.append((f(v)-base)/(v[i]-p[i]))
        expected = np.stack(reference).T
        np.testing.assert_array_equal(expected,b.jacobian(p))
        np.testing.assert_array_equal(expected,b.jacobian(p.copy()))
        bad = p.copy()
        bad[3] += .1
        b.residual(bad)
        np.testing.assert_array_equal(expected,b.jacobian(p))

    def test_zero_yaw(self):
        self.verify(self.g.start,False)

    def test_both_eyes_and_both_signs(self):
        rng = np.random.default_rng(7910)
        self.verify(self.g.start+rng.uniform(-.007,.007,13),True)

    def test_exchanged_axes(self):
        self.g.layout.along[1] = False
        self.verify(self.g.start,True)

    def test_equivalent_shape_fit(self):
        a,ra = ground.fit(self.g,self.visits,CAM,self.g.start)
        b,rb = diff.fit(self.g,self.visits,CAM,self.g.start,batched=True)
        np.testing.assert_array_equal(a,b)
        for k in ra:
            np.testing.assert_array_equal(ra[k],rb[k])

    def test_modes_and_invalid_states(self):
        with self.assertRaisesRegex(ValueError,"linearization_mode"):
            diff.freeze(self.visits,confirmed=True,same_support=True,all_stages=True,batched=True)
        with self.assertRaisesRegex(ValueError,"bad_ground_state"):
            stencil.samples(self.g.start[:10])
        probes,_ = stencil.samples(self.g.start)
        probes[2,1] = probes[2,0]+10
        with self.assertRaisesRegex(ValueError,"axis_inversion"):
            stencil.vertices(self.g,probes)


if __name__=="__main__":
    main()
