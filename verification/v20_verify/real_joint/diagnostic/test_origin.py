import math
import unittest
from fixed_origin import bound


class CommonOrigin(unittest.TestCase):
    def test_touching_open_intervals(self):
        p = (0, 0, 500)
        r = bound([(p, 490, 510), (p, 510, 600)])
        self.assertEqual(r["at_most_origin_and_scale"], 1)
        self.assertEqual(r["pairs_ruling_out_translation"], 1)
        r = bound([(p, 490, 510), (p, math.nextafter(510., 0.), 600)])
        self.assertEqual(r["at_most_origin"], 2)

    def test_affine_certificate(self):
        # Pair distances alone accept these five incompatible squared radii.
        basis = [(0,0,500), (100,0,500), (0,100,500), (0,0,600), (100,100,500)]
        samples = [(p, 499, 501) for p in basis]
        samples[-1] = (samples[-1][0], 530, 532)
        r = bound(samples)
        self.assertEqual(r["pairs_ruling_out_translation"], 0)
        self.assertEqual(r["at_most_origin_and_scale"], 4)

    def test_any_valid_transform_survives(self):
        points = [(i*17, i*i*3, 500+2*i**3) for i in range(8)]
        for k in (.85, 1., 2.):
            raw = []
            for x, y, z in points:
                radial = math.hypot(k*x+40, k*y-13, k*z-23)
                raw.append(((x,y,z), radial-.001, radial+.001))
            r = bound(raw)
            self.assertEqual(r["at_most_origin_and_scale"], len(points))
            self.assertEqual(r["at_most_origin"] == len(points), k == 1)
            self.assertEqual(r, bound(raw[::-1]))

    def test_malformed_input(self):
        for bad in ([], [((1, 2), 1, 2)], [((1,2,3), 11, 10)]):
            with self.assertRaises(ValueError):
                bound(bad)


if __name__ == "__main__":
    unittest.main()
