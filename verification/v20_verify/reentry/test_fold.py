"""Analytic stereo controls. No images from the board or labelled sessions."""
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch

from test_stationary import CAM, d
from geometry_v11.v20.reentry import fold, local
from geometry_v11.v19 import track_seed
from geometry_v11.joint import lines
from precision_scenes import placement, Scene, render

np = d.np


def synthetic():
    scene = Scene(1000, "print", 32, "regular", 810882)
    _, _, _, center, axes = placement(scene)
    v = axes*np.asarray(scene.dims)[:, None]
    c = center - .5*v.sum(0) + lines.COEFFICIENTS@v[[2, 0, 1]]
    l, z = render(scene, 0)
    r, _ = render(scene, 1)
    q = np.rint(64.*(CAM['fx']*CAM['baseline_mm']/z + CAM["d_cx"])).astype("u2")
    values = np.repeat(q[None], 3, axis=0)
    ev = NS(pairs=np.ones_like(values, dtype=bool), med=values, eyes=(l, r))
    return dict(corners=c, dims=scene.dims, xyz=center, ms=1., rig_range_mm=1000.), ev


class PhotometricControls(TestCase):
    def test_analytic_two_walls(self):
        model, ev = synthetic()
        proof = fold.confirm(model, CAM, ev)
        self.assertEqual(len(proof["strips"]), 4)
        self.assertEqual(len(proof["cross_checks"]), 3)
        self.assertFalse(local._opposes(model["corners"], CAM, ev, 4))

    def test_affine_plane_cannot_win_even_with_a_printed_corner(self):
        model, ev = synthetic()
        y, x = np.indices((480, 640))
        for dx in (-.016, 0., .016):
            ev.med[:] = np.rint((19. + dx*(x-300) + .004*y)*64.)
            with self.assertRaisesRegex(ValueError, "single_plane"):
                fold.confirm(model, CAM, ev)

    def test_a_single_good_half_must_not_rescue_a_bad_one(self):
        model, ev = synthetic()
        ev.med[2] = 1100
        with self.assertRaisesRegex(ValueError, "single_plane"):
            fold.confirm(model, CAM, ev)
        self.assertFalse(local._opposes(model["corners"], CAM, ev, 4))
        ev.med[1] = 1100
        self.assertTrue(local._opposes(model["corners"], CAM, ev, 4))
        ev.pairs[2] = False
        self.assertFalse(local._opposes(model["corners"], CAM, ev, 4))
        with self.assertRaisesRegex(ValueError, "sparse_held_face"):
            fold.confirm(model, CAM, ev)

    def test_lid_requires_both_conflict_and_a_weak_rim_on_same_face(self):
        lid, ev = synthetic()
        chart = NS(cam=CAM)
        ev.med[1:] = 1100
        for reason, k, veto in (("right_native_conflict", 3, True),
                                ("left_native_conflict", 1, True),
                                ("left_native_conflict", 3, False),
                                ("right_native_sparse", 3, False),
                                ("invalid_vertices", 3, False)):
            rim = np.ones(7)
            rim[k] = .1
            with patch.object(local.facets, "outlines", return_value=dict(mean=rim)), \
                    patch.object(local.field_solve, "witness", side_effect=ValueError(reason)):
                out = local.inspect_lid(lid, chart, ev, [])
                self.assertEqual(out is lid, not veto)
                if veto:
                    self.assertNotIn("dims", out)
                    self.assertEqual(out["reason"], "lid_" + reason)

    def test_alternative_test_cannot_resolve_a_competing_solid(self):
        model, ev = synthetic()
        proof = dict(score=1., flat_test=dict(gain_px=0.))
        other = dict(model, dims=[150., 150., 150.])
        with patch.object(track_seed.field_solve, "witness", return_value={}):
            with self.assertRaisesRegex(ValueError, "competing_solids"):
                track_seed.adjudicate([(model, proof), (other, proof)], [], CAM,
                                      full_face=lambda box: self.fail("tie reached extra gate"))
            with self.assertRaisesRegex(ValueError, "single_plane_explains_corner"):
                track_seed.adjudicate([(model, proof)], [], CAM)
            result, details, _ = track_seed.adjudicate([(model, proof)], [], CAM,
                                                     full_face=lambda box: fold.confirm(box, CAM, ev))
            self.assertIs(result, model)
            self.assertIn("dense_fold", details)


if __name__ == "__main__":
    main()
