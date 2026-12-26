"""Synthetic mathematical controls only. Does not open any score archive."""
import math
import random
import unittest

import error_budget as budget


class BudgetTests(unittest.TestCase):
    def test_constant_scale(self):
        a,b = budget.common_window([2.,2.,2.,100.*(1.02**3-1.),2.],1.)
        self.assertAlmostEqual(a,.99**(1./3.)/1.02)
        self.assertAlmostEqual(b,1.01**(1./3.)/1.02)
        self.assertLess(a,1./1.02)
        self.assertGreater(b,1./1.02)

    def test_open_intervals(self):
        # The two intervals touch at a threshold. Equality fails.
        windows = [(1.,2.),(2.,3.),(4.,3.),(3.,3.),(1.99,2.01)]
        self.assertEqual(budget.scale_ceiling(windows),dict(one_shared=2,separate_per_scene=3))
        edge = budget.common_window([-1.,0.,1.],1.)
        self.assertEqual(budget.scale_ceiling([edge])["one_shared"],0)

    def test_equal_physical_error_does_not_imply_equal_axes(self):
        wrong = budget.axes([2.,-2.,0.],1.)
        self.assertAlmostEqual(wrong["best_scale_worst_pct"],2.)
        self.assertGreater(wrong["min_condition"],1.)
        self.assertEqual(wrong["failed"],"LW")
        shift = wrong["minimum_change_pct"]
        self.assertAlmostEqual(1.02*(1.+shift[0]/100.),1.01)
        self.assertAlmostEqual(.98*(1.+shift[1]/100.),.99)
        self.assertEqual(shift[2],0.)

    def test_local_limit(self):
        self.assertAlmostEqual(budget.local_bound([0.,0.,12.]),100.*(1.12/1.08-1.))
        self.assertAlmostEqual(budget.local_bound([0.,-12.,0.]),100.*(1.-.88*1.08))
        self.assertAlmostEqual(budget.local_bound([0.,-6.,5.]),0.)

    def test_projected_height(self):
        angle = budget.orientation(12.,2.)
        self.assertAlmostEqual(math.cos(math.radians(angle))*1.12,1.02)
        self.assertEqual(budget.orientation(-3.,2.),0.)
        self.assertIsNone(budget.focal_limit(12.,2.,5.))
        f = budget.focal_limit(12.,2.,38.)
        h = math.hypot(math.cos(math.radians(38.)),f*math.sin(math.radians(38.)))
        self.assertAlmostEqual(h*1.12,1.02)

    def test_zero_point_bound_for_both_signs(self):
        # Check the inequality against explicit projective transformations
        # of off-axis segment endpoints at independent depths and angles.
        rng = random.Random(771)
        for _ in range(800):
            z,h = rng.uniform(380.,3150.),rng.uniform(15.,270.)
            fb = rng.uniform(16000.,22600.)
            angle = rng.uniform(-.9,.85)
            azimuth = rng.uniform(-math.pi,math.pi)
            unit = [math.cos(azimuth)*math.cos(angle),
                    math.sin(azimuth)*math.cos(angle),math.sin(angle)]
            center = [rng.uniform(-.4,.4)*z,rng.uniform(-.3,.3)*z,z]
            delta = rng.uniform(.001,.51)
            cap = budget.disparity_bound(z,math.hypot(*center),h,
                                         abs(math.degrees(angle)),fb,delta)
            for sign in (-1.,1.):
                points = []
                for t in (-.5,.5):
                    p = [x+t*h*a for x,a in zip(center,unit)]
                    points.append([x/(1.+sign*delta*p[2]/fb) for x in p])
                contraction = 100.*(1.-math.dist(*points)/h)
                self.assertLessEqual(contraction,cap+1e-9)

    def test_unobservable_input(self):
        with self.assertRaisesRegex(ValueError,"singularity"):
            budget.disparity_bound(510.,512.,100.,30.,18300.,34.)
        with self.assertRaisesRegex(ValueError,"invalid percent"):
            budget.common_window([2.,float("nan"),0.],1.)

    def test_do_not_exclude_rejections(self):
        good = dict(signed_pct=[0.,0.,0.],rel_pct=[0.,0.,0.],pass_sides=True)
        fail = dict(reason="no geometry",pass_sides=False)
        data = [dict(tier=9,refine=p,auto=p) for p in (good,fail)]
        result = budget.totals(data,{9:1.})
        self.assertEqual(result["n"],2)
        self.assertEqual(result["refused"],1)
        self.assertEqual(result["LWH"]["one_shared"],1)
        self.assertEqual(result["local_ceiling"],1)

    def test_score_consistency(self):
        bad = dict(signed_pct=[2.,2.,2.,0.],rel_pct=[2.,2.,2.,0.])
        with self.assertRaisesRegex(ValueError,"volume"):
            budget.signed({"method":bad},"method")
        bad["rel_pct"][0]=3.
        with self.assertRaisesRegex(ValueError,"score mismatch"):
            budget.signed({"method":bad},"method")

    def test_scope_before_io(self):
        for name in ("other.json","../precision_scores_20260101_000000_000000.json",
                     "precision_predictions_20260101_000000_000000.json"):
            with self.assertRaisesRegex(ValueError,"basename"):
                budget.receipt("precision_scores",name)
        flags = dict(type="precision_development_score",development_only=True,
                     blind=False,board=False,accuracy_verified=False)
        for key,value in (("development_only",False),("blind",True),("board",True),
                          ("accuracy_verified",True)):
            with self.assertRaises(ValueError):
                budget.scope(dict(flags,**{key:value}),"precision_scores")


if __name__=="__main__":
    unittest.main(verbosity=2)
