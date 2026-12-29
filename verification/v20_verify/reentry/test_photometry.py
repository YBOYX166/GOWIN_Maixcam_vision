"""Light responses at dark apertures, flat surfaces and printed patches."""
from unittest import TestCase, main
import test_light_motion_guard as guard

from geometry_v11.v20.reentry import line_light as ll
from geometry_v11.v20.reentry import photometry

np = guard.np


def check(earlier, later):
    z = earlier-later
    hot = abs(z) > 9.
    initial = ll.residual(z, hot)
    before = [x.copy() for x in (z, earlier, hot, initial)]
    kept = photometry.peers(z, hot, initial, earlier, ll._GROUP)
    for source, prior in zip((z, earlier, hot, initial), before):
        np.testing.assert_array_equal(source, prior)
    return kept


class PhotometricVeto(TestCase):
    def sample(self):
        return np.full((238, 318), 100., "f")

    def test_dark_stripes_need_independent_peers(self):
        for direction in (1., -1.):
            roi = np.s_[90:108, 137:150]
            a = self.sample()
            a[roi] = 2.
            b = a.copy()
            b[90:108] += 12.*direction
            b[roi] = 2.+direction
            self.assertTrue(check(a, b)[roi].any())
            for start in (61, 219):
                a[90:108, start:start+12] = 2.
                b[90:108, start:start+12] = 3.
            self.assertFalse(check(a, b)[roi].any())
            # A hand appears in the dark cell.
            b[roi] = 42.
            self.assertTrue(check(a, b)[roi].all())

    def test_missing_or_one_peer_cannot_explain_a_local_jump(self):
        a = self.sample()
        b = a.copy()
        b[92:100] -= 3.
        roi = np.s_[92:100, 136:152]
        a[roi], b[roi] = 55., 44.
        self.assertTrue(check(a, b)[roi].all())
        a[92:100, 61:74], b[92:100, 61:74] = 55., 44.
        self.assertTrue(check(a, b)[roi].all())
        a[92:100, 217:228], b[92:100, 217:228] = 55., 44.
        self.assertFalse(check(a, b)[roi].any())
        # A higher-contrast local change still vetoes the release.
        b[roi] = 14.
        self.assertTrue(check(a, b)[roi].all())

    def test_dark_estimate_cannot_erase_an_original_change(self):
        a = self.sample()
        a[:, 52:80] = a[:, 120:148] = a[:, 235:256] = 1.
        b = a.copy()
        b[98:121, 120:148] += 12.
        self.assertTrue(check(a, b)[98:121, 120:148].all())

    def test_mixed_direction_and_cancellation(self):
        a = self.sample()
        for sign in (-1., 1.):
            b = a.copy()
            for g in range(12):
                b[75:110, 3+26*g:29+26*g] += (-1)**g*sign*12.
            self.assertTrue(check(a, b)[75:110, 3:315].all())
            for counter in (-7., 0., 2.):
                b[75:110] = a[75:110]+sign*12.
                b[93:105, 111:121] = a[93:105, 111:121]+sign*counter
                self.assertTrue(check(a, b)[93:105, 111:121].any())


if __name__ == "__main__":
    main()
