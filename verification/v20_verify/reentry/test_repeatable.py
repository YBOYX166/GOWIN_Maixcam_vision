"""Prospective support only. No box priors, live receiver or archived inputs."""
from types import SimpleNamespace as Obj
from unittest import TestCase, main
from unittest.mock import patch
from test_stationary import d
from geometry_v11.v20.reentry import repeatable as r

np = d.np


class Repeat(TestCase):
    def setUp(self):
        med = np.full((3, 4, 24), 1370, "u2")
        self.ev = Obj(med=med, pairs=np.ones_like(med, bool), eyes=(),
                      observed=(med[0], np.ones_like(med[0], bool)))
        p = Obj(supported=[1, 2])
        p.y, p.x = np.indices((4, 24)).reshape(2, -1)
        p.by_face = [np.flatnonzero(p.x < 12), np.flatnonzero(p.x >= 12)]
        p.regions = [[col for v in [p.x, p.y]
                      for col in np.array_split(f[np.argsort(v[f])], 4)] for f in p.by_face]
        self.start = Obj(chart=None, engine=Obj(patch=p), evidence=self.ev,
                         proposal={}, trace=dict(local_certified=True))

    def test_uint16_boundaries_and_disjoint_support(self):
        ev = self.ev
        ev.med[1, 0, :6] = [1355, 1354, 1385, 1386, 65535, 6144]
        ev.med[2, 0, 6] = 0
        ev.observed[1][0, 7] = False
        ev.pairs[1, 0, 8] = ev.pairs[2, 0, 9] = False
        snap = (ev.med.copy(), ev.pairs.copy(), ev.observed[1].copy())
        keep = r.shared(ev)
        self.assertEqual(list(np.flatnonzero(keep[0, :11])), [0, 2, 10])
        for before, after in zip(snap, (ev.med, ev.pairs, ev.observed[1])):
            np.testing.assert_array_equal(before, after)

    def test_no_remeasurement_on_one_end_alone(self):
        self.ev.pairs[1, :, -3:] = False
        with patch.object(r.current, "Refit", side_effect=AssertionError):
            self.assertIs(r.prospective(self.start), self.start.engine)

    def test_both_walls_still_required(self):
        with patch.object(r.current, "Refit", return_value=Obj(patch=Obj(supported=[1]))):
            self.assertIs(r.prospective(self.start), self.start.engine)
        self.start.trace.clear()
        with self.assertRaisesRegex(ValueError, "uncertified_tracking"):
            r.prospective(self.start)

    def test_only_q6_and_repeated_sites_used(self):
        self.ev.pairs[1, 1, 1] = False
        valid = Obj(patch=Obj(supported=[1, 2]))
        with patch.object(r.current, "Refit", return_value=valid) as constructor:
            self.assertIs(r.prospective(self.start), valid)
            args = constructor.call_args.args
            self.assertIs(args[2], self.ev.observed[0])
            self.assertFalse(args[3][1, 1])
            self.assertEqual(args[3].sum(), 95)
            self.assertIs(args[4], self.start.proposal)


if __name__ == "__main__":
    main()
