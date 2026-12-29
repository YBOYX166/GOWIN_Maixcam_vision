"""Fixed, dual-eye texture ranking on prequalified native addresses."""
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch

from test_repeatable import r, np


class Texture(TestCase):
    def setUp(self):
        self.sparse = np.arange(80)
        self.dense = np.arange(80, 680)
        y, x = np.indices((20, 34)).reshape(2, -1)
        x, y = x + 14, y + 5
        faces = [self.sparse, self.dense]
        bands = [[chunk for axis in (x, y) for chunk in
                  np.array_split(face[np.argsort(axis[face])], 4)] for face in faces]
        self.plan = NS(x=x, y=y, by_face=faces, regions=bands, supported=[1, 2])
        self.q = np.full((32, 56), 640, 'u2')
        self.valid = np.ones_like(self.q, dtype=bool)
        self.images = tuple(np.random.default_rng(17).integers(0, 256, (2, *self.q.shape), 'u1'))

    def mask(self):
        return r.patterned(self.plan, self.images, self.q, self.valid)

    def test_no_address_added_no_data_changed_and_dense_plan_kept(self):
        p = self.plan
        self.valid[p.y[:5], p.x[:5]] = False
        before = [x.tobytes() for x in (*self.images, self.valid, self.q)]
        out = self.mask()
        selected = out[p.y, p.x]
        self.assertLess(selected[self.sparse].sum(), 75)
        self.assertTrue(selected[self.dense].all())
        self.assertTrue(r.distributed(p, out))
        self.assertFalse((out & ~self.valid).any())
        np.testing.assert_array_equal(self.mask(), out)
        self.assertEqual(before, [x.tobytes() for x in (*self.images, self.valid, self.q)])

    def test_ties_or_missing_right_image_do_not_choose_a_corner(self):
        self.images[1][:] = 0
        self.assertIs(self.mask(), self.valid)
        self.images = ()
        self.assertIs(self.mask(), self.valid)

    def test_missing_native_quarter_is_not_replaced_by_texture(self):
        band = self.plan.regions[0][2]
        self.valid[self.plan.y[band], self.plan.x[band]] = False
        self.assertIs(self.mask(), self.valid)
        self.assertFalse(r.distributed(self.plan, self.valid))

    def test_right_scores_use_q6_not_proposed_depth(self):
        p = self.plan
        self.q[p.y[0], p.x[0]] = 2048
        with patch.object(r, "strength", wraps=r.strength) as scores:
            out = self.mask()
            self.assertEqual(scores.call_count, 2)
            np.testing.assert_array_equal(scores.call_args.args[1][1:], p.x[1:]-10)
        self.assertFalse(out[p.y[0], p.x[0]])

    def test_new_plane_in_subset_cannot_replace_an_anchor(self):
        ev = NS(eyes=self.images, observed=(self.q, self.valid),
                med=(self.q, self.q, self.q), pairs=(self.valid, self.valid, self.valid))
        start = NS(chart=None, engine=NS(patch=self.plan), evidence=ev, proposal={},
                   trace=dict(local_certified=True))
        extra = NS(patch=NS(supported=[0, 1, 2]))
        original = NS(patch=NS(supported=[1, 2]))
        with patch.object(r.current, "Refit", side_effect=[extra, original]) as make:
            self.assertIs(r.prospective(start), original)
            self.assertEqual(make.call_count, 2)
            self.assertIs(make.call_args.args[2], self.q)
            self.assertFalse(start.trace["texture_probes"])


if __name__ == "__main__":
    main()
