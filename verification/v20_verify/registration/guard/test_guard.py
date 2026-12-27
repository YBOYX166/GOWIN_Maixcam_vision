"""Session-level negative controls with generated printed patterns only."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_registration import view, np
from geometry_v11.v20.registration import guard

session = sha256(b"session").digest()
binding = sha256(b"eye order + calibration + sensor mode").digest()


def shot(i, angle, z, ratio=1., pattern=38):
    local = view(angle,z,ratio,pattern)
    marks = frozenset(sha256(f"{i}-{k}".encode()).digest() for k in range(16))
    local = replace(local,method="facets",exposures=marks)
    return guard.Receipt(session,binding,local)


class SessionCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = shot(1,16.,780.)
        cls.mid = shot(2,36.,880.)
        cls.end = shot(3,60.,960.,1.002)
        cls.group = (cls.first,cls.mid,cls.end)

    def test_no_first_pose(self):
        for missing in ((self.mid,self.end),(None,self.mid,self.end),
                        (replace(self.first,local=None),self.mid,self.end)):
            with self.assertRaisesRegex(ValueError,"missing_visit"):
                guard.diagnostic(missing,confirmed=True)

    def test_no_identity_claim_from_repeated_print(self):
        with self.assertRaisesRegex(ValueError,"same_carton_not_confirmed"):
            guard.diagnostic(self.group,confirmed=False)
        with self.assertRaisesRegex(ValueError,"mixed_session"):
            guard.diagnostic((replace(self.first,session=b"a"*32),self.mid,self.end),confirmed=True)

    def test_unrelated_same_size_artwork(self):
        with self.assertRaisesRegex(ValueError,"missing_print"):
            guard.diagnostic((self.first,shot(4,36.,880.,pattern=17),self.end),confirmed=True)

    def test_uniform_artwork_anisotropic_shape(self):
        p = self.mid.local.pose
        changed = replace(p,side=p.side * np.array([1.,1.,1.12]))
        altered = replace(self.mid,local=replace(self.mid.local,pose=changed))
        with self.assertRaisesRegex(ValueError,"different_shapes"):
            guard.diagnostic((self.first,altered,self.end),confirmed=True)

    def test_reused_image_and_binding(self):
        with self.assertRaisesRegex(ValueError,"shared_exposure"):
            guard.diagnostic((self.first,shot(1,36.,880.),self.end),confirmed=True)
        with self.assertRaisesRegex(ValueError,"mixed_binding"):
            guard.diagnostic((self.first,self.mid,replace(self.end,binding=b"A"*32)),confirmed=True)

    def test_similar_pose(self):
        with self.assertRaisesRegex(ValueError,"repeat_bearing"):
            guard.diagnostic((self.first,shot(4,-18.,880.),self.end),confirmed=True)

    def test_valid_but_not_certified(self):
        out = guard.diagnostic(self.group,confirmed=True)
        self.assertTrue(out["diagnostic_only"])
        self.assertFalse(out["publishable"] or out["accuracy_verified"] or out["current_pixels_rechecked"])
        self.assertFalse({"corners","xyz","dims","rig_range_mm"} & set(out))
        np.testing.assert_allclose(out["candidate_mm"],[260.,105.,162.],rtol=.004)


if __name__=="__main__":
    unittest.main(verbosity=2)
