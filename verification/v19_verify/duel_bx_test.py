"""Deterministic optics controls. No recordings and no score labels."""
import unittest
from types import SimpleNamespace

import dev_roll
import duel_bx as bx

np = bx.np


class Optics(unittest.TestCase):
    @staticmethod
    def pair(flat=False):
        y, x = np.mgrid[:96, :112]
        packed = ((y*112+x).astype('u4') << 8)
        grid = np.stack([packed,packed],axis=-1)
        def pattern(u):
            if flat:
                return np.full(u.shape, 112., dtype=float)
            return 112.+43.*np.sin(.87*u+.15*y)+27.*np.cos(.7*y-.15*u)
        data = [dict(raw_left=pattern(x),raw_right=1.12*pattern(x+5.)-4.)]*8
        return data, grid

    @staticmethod
    def offset(data, grid):
        pts = np.array([[56.,52.],[44.,29.],[52.,37.]])
        return bx._align(data,grid,pts,np.full(3,4.625),np.zeros(3),np.zeros(3))

    def test_registration_offset_and_sign(self):
        dx,ok = self.offset(*self.pair())
        self.assertTrue(ok.any())
        np.testing.assert_allclose(dx[ok],.375,atol=.045)

    def test_blank_is_not_consensus(self):
        dx,ok = self.offset(*self.pair(True))
        self.assertFalse(ok.any())

    def test_movement_not_averaged(self):
        data,grid = self.pair()
        changed = dict(data[-1],raw_right=np.roll(data[-1]['raw_right'],1,axis=1))
        dx,ok = self.offset(data[:4]+[changed]*4,grid)
        self.assertFalse(ok.any())

    def test_signed_common_offset_on_floor(self):
        chart = SimpleNamespace(F=500.,B=30.,n=np.array([0.,-.8,-.6]),h=360.)
        rays = np.array([[.12,.2,1.],[-.15,.38,1.]])
        n,h = bx._ground(chart,.15)
        pred = -chart.F*chart.B*(rays@n)/h
        before = -chart.F*chart.B*(rays@chart.n)/chart.h
        np.testing.assert_allclose(pred,before-.15)

    def test_no_old_substitution(self):
        self.assertEqual(bx.solve((),{},None,None,object())[0]["reason"],"already_nominated")

    def test_no_lower_scored_rescue(self):
        p = dict(dims=[100.,70.,60.],xyz=[1.,1.,1600.],rig_range_mm=1600.)
        fits = [(p,dict(score=1.,flat_test=dict(gain_px=0.))),
                (p,dict(score=.9,flat_test=dict(gain_px=.10)))]
        with self.assertRaisesRegex(ValueError,"single_plane_explains_corner"):
            bx.facets.choose(fits)


if __name__=="__main__":
    unittest.main()
