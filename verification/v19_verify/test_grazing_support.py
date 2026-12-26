"""Small deterministic tests using synthetic measurements only.

Run from project root: python -s -B verification/v19_verify/test_grazing_support.py
"""
from types import SimpleNamespace
import unittest

from dev_roll import np
import grazing_support as candidate


CAM = dict(fx=612., fy=606., cx=319., cy=231., baseline_mm=30.2, d_cx=.1875)
Y, X = np.ogrid[:480, :640]
# The lattice is sparse in BOTH axes. Even with 6-10 scattered samples
# per cell, only a fraction of the lower field has depth at all.
BASE = ((Y >= 273) & (Y < 456) & (X >= 84) & (X < 624)
        & ((Y % 12) >= 4) & ((Y % 12) <= 6)
        & ((X % 12) >= 4) & ((X % 12) <= 6))
PHASE = (5*(X//12)+3*(Y//12)) % 4
SPARSE = BASE & (PHASE == 0)
WALL = ((Y < 228) & (Y % 12 == 6) & (X % 12 == 6) & (X > 24))


def slopes(pitch, height, roll):
    theta, alpha = np.deg2rad([pitch, roll])
    normal = np.array([np.sin(alpha)*np.cos(theta),
                       np.cos(alpha)*np.cos(theta), np.sin(theta)])
    a = CAM["baseline_mm"]*normal[0]/height
    b = CAM["fx"]*CAM["baseline_mm"]*normal[1]/(height*CAM["fy"])
    k = CAM["d_cx"] + CAM["fx"]*CAM["baseline_mm"]*normal[2]/height
    return a, b, k-a*CAM["cx"]-b*CAM["cy"], normal


def pattern(x, y):
    return 34*np.sin(.39*x+.14*y)+23*np.cos(.18*x-.28*y)+15*np.sin(.33*x-.12*y)


def slot(pitch=1.7, height=107., roll=-1.2, *, mask=SPARSE, wall=False,
         other=None, texture="normal", seed=3):
    # Generate both views from a continuous radiance field, not by copying
    # the same left image. Radiance gain and offset differ between views.
    a, b, k, _ = slopes(pitch, height, roll)
    x, y = X.astype("f"), Y.astype("f")
    left = (116+pattern(x,y)).astype("u1")
    right = (110+.85*pattern((x+b*y+k)/(1-a), y)).astype("u1")
    values = np.where(mask, a*x+b*y+k, 0.)
    if wall:
        values[WALL] = 11.5
    if other is not None:
        region, pitch2, height2, roll2 = other
        a2, b2, k2, _ = slopes(pitch2, height2, roll2)
        values[region] = (a2*x+b2*y+k2)[region]
        alt = (110+.85*pattern((x+b2*y+k2)/(1-a2), y)).astype("u1")
        # All competing synthetic patches are on the right of the first.
        split = np.nonzero(region)[1].min()
        right[:, split-15:] = alt[:, split-15:]
    if texture == "flat":
        left[:] = 50
        right[:] = 44
    elif texture == "bands":
        left[:] = (114+70*np.sin(.57*y)).astype("u1")
        right[:] = left
    elif texture == "glare":
        right = 255-right
    elif texture == "island":
        left[:,215:] = 85
        right[:,215:] = 85

    rng = np.random.default_rng(seed)
    valid = (values > 0.) & (values < 95.8) & (x-values >= 4.)
    q = np.zeros(valid.shape, "u2")
    q[valid] = np.rint(64*values[valid]).astype("i4")+rng.integers(-3,4,valid.sum())
    c = valid.astype("u1")*194
    return dict(left=left, right=right, disp_q=q, conf=c)


def evidence(last, first=None):
    # The first and last windows can be deliberately inconsistent to test
    # temporal gates separately from image gates. No truth passed to fit.
    first = first if first is not None else last
    items = (last, first, last)
    med = np.stack([s["disp_q"] for s in items])
    pairs = med > 0
    votes = pairs.astype("u1")*np.array([8,4,4], "u1")[:,None,None]
    for a in (med, pairs, votes, *first.values(), *last.values()):
        a.setflags(write=False)
    return SimpleNamespace(items=items, med=med, pairs=pairs, pool=votes)


class GrazingTests(unittest.TestCase):
    def rejected(self, ev, reason=None, motion=0.):
        log = {"stale": 1}
        with self.assertRaises(ValueError) as caught:
            candidate.fit(ev, CAM, motion, trace=log)
        self.assertNotIn("stale", log)
        self.assertEqual(log["reason"], str(caught.exception))
        if reason:
            self.assertEqual(reason, str(caught.exception), log)

    def test_pitch_sign_roll_and_scale(self):
        for pitch, height, roll in [(-2., 93., 3.), (0., 147., -2.),
                                    (1.5, 115., 1.), (2.4, 81., 0.),
                                    (6., 136., -4.), (11., 281., 2.)]:
            with self.subTest(pitch=pitch, roll=roll):
                ev = evidence(slot(pitch,height,roll), slot(pitch,height,roll,seed=117))
                log = {}
                chart, result = candidate.fit(ev, CAM, .1, trace=log)
                expected = -slopes(pitch,height,roll)[3]
                self.assertLess(abs(result["height_mm"]/height-1.), .005)
                self.assertLess(abs(result["down_deg"]-pitch), .1)
                self.assertLess(np.linalg.norm(result["normal"]-expected), .002)
                self.assertIsInstance(chart, candidate.native.Chart)
                self.assertEqual(len(log["windows"]), 3)
                self.assertGreater(result["common_cells"], 80)
                self.assertLess(result["half_error_px"], .08)

    def test_wall_and_occluded_middle(self):
        mask = SPARSE & ((X<259) | (X>422) | (Y>398))
        p, description = candidate.dense(evidence(slot(mask=mask, wall=True)), 1, CAM)
        self.assertLess(abs(description["height_mm"]-107.), .5)
        self.assertGreater(description["paired_cells"], 50)
        self.assertEqual(p.shape, (3,))

    def test_no_plane(self):
        self.rejected(evidence(slot(mask=BASE & False)), "too_few_floor_returns")

    def test_wall_only(self):
        self.rejected(evidence(slot(mask=BASE & False, wall=True)), "no_ground_direction")

    def test_small_patch(self):
        self.rejected(evidence(slot(mask=BASE & (X>270) & (X<422))), "partial_floor")

    def test_diagonal_stripe(self):
        mask = BASE & (abs(Y-X*.29-260) <= 16)
        self.rejected(evidence(slot(mask=mask)), "thin_floor")

    def test_no_usable_stereo_texture(self):
        for texture in ("flat", "bands", "glare", "island"):
            with self.subTest(texture=texture):
                self.rejected(evidence(slot(texture=texture)))

    def test_nearer_collisions_in_right_view(self):
        # Even a synthetic perfect match in the two views must not rescue
        # background rays with stronger geometric evidence of occlusion.
        item = slot(mask=SPARSE & (X<585))
        y, x = np.nonzero(item["disp_q"])
        item["disp_q"][y,x+24] = item["disp_q"][y,x]+24*64
        item["conf"][y,x+24] = 194
        log = {}
        with self.assertRaisesRegex(ValueError, "unverified_floor_texture"):
            candidate.fit(evidence(item), CAM, 0., trace=log)
        self.assertEqual(log["windows"][0]["occluded_samples"], len(x))

    def test_parallel_and_crossed_supports(self):
        for extra in [(1.7, 166., -1.2), (-3., 99., 4.)]:
            with self.subTest(extra=extra):
                obj = slot(mask=BASE & (X<441), other=(BASE & (X>=469), *extra))
                self.rejected(evidence(obj), "ambiguous_support")

    def test_two_incompatible_half_fits(self):
        self.rejected(evidence(slot(), slot(height=112.)), "inconsistent_floor")

    def test_same_plane_disjoint_footprints(self):
        self.rejected(evidence(slot(), slot(mask=BASE & (PHASE==2))),
                      "inconsistent_support")

    def test_weak_confidence_or_motion(self):
        low = slot()
        low["conf"][:] = 2
        self.rejected(evidence(low), "too_few_floor_returns")
        self.rejected(evidence(slot()), "moved_surface", motion=1.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
