"""Small deterministic controls for the B route, no archive or live camera."""
import unittest
from unittest.mock import patch

import dev_roll as d
import duel_br as secondary

np = d.np


class TestSecondary(unittest.TestCase):
    def test_never_replaces_a_success(self):
        result, details = secondary.solve((), {}, None, object(), None)
        self.assertEqual(result, {"reason": "already_nominated"})
        self.assertFalse(details["release"])

    @staticmethod
    def votes(flat=False, disagreement=False):
        # Local ray map in an orthogonal chart. Each half of each side
        # independently sees a disparity slope toward the middle hinge.
        samples = []
        for side in (-1., 1.):
            windows = []
            for half in (0, 1):
                x = side * np.linspace(.03, .19, 32)
                rays = np.column_stack([np.ones_like(x), x])
                expected = 10. - 8.*np.abs(x)
                signal = 10.+.2*x if flat or (disagreement and half) else expected
                windows.append((rays,signal,expected))
            samples.append(windows)
        with patch.object(secondary.discover_compact, "observations", return_value=samples):
            return secondary._time_transfer(None, None, None)

    def test_each_transfer_needs_signed_depth(self):
        consensus = self.votes()
        self.assertTrue((consensus[:,0] > 2./64.).all())
        self.assertTrue((consensus[:,1] > .75).all())

    def test_flat_graphic_does_not_create_depth(self):
        self.assertTrue((self.votes(flat=True)[:,0] < 0.).all())

    def test_disagreement_is_not_averageable(self):
        self.assertLess(self.votes(disagreement=True)[:,0].min(), 0.)

    def test_continuing_line_is_not_a_corner(self):
        cam = dict(fx=500., fy=500., cx=64., cy=64., baseline_mm=24., d_cx=0.)
        points = np.array([[[-20.,0.,1000.],[20.,0.,1000.]]])
        image = np.full((128,128),40,np.uint8)
        image[64:] = 110
        edges = np.array([[0,1]])
        strength, start, end = secondary._transitions((image,image),cam,points,edges)
        self.assertGreater(strength[0,0], 5.)
        self.assertEqual(start[0,0], 0.)
        self.assertEqual(end[0,0], 0.)


if __name__ == "__main__":
    unittest.main()
