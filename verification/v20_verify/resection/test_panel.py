"""Causal safeguards independent of scene labels and captured imagery."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import np
from geometry_v11.joint import lines
from geometry_v11.v20 import link
from geometry_v11.v20.resection import ends, branch


def observations(mode):
    x = np.arange(-19.0, 19.01, 0.25)
    strength = np.exp(-0.5 * (x / 0.9) ** 2) + 0.68 * np.exp(-0.5 * ((x - 6.0) / 0.7) ** 2)
    near = np.tile((x <= 6.5).astype(float), (2, 1))
    far = np.tile((x >= 9.0).astype(float), (2, 1))
    credit = np.tile(strength, (61, 1))
    front = np.zeros_like(near)
    if mode == "hidden":
        far.fill(0.0)
    elif mode == "no-gap":
        near.fill(1.0)
    elif mode == "conflict":
        near[0, x >= 1.0] = 0.0
    elif mode == "ink":
        credit[20:] = 0.0
    elif mode == "occluder":
        front[:, (x > 6.5) & (x < 10.0)] = 1.0
    elif mode == "only-original":
        strength[x > 2.0] = 0.0
    return dict(
        x=x, near=near, far=far, front=front, gradient=strength, polarity=strength, credit=credit
    )


class Panel(unittest.TestCase):
    def test_two_eyes_but_unknown_exterior(self):
        for why in ("hidden", "no-gap", "conflict", "ink", "occluder", "only-original"):
            with self.subTest(why=why), self.assertRaises(ValueError):
                ends.displaced(SimpleNamespace(length=145.0), observations(why))

    def test_grazing(self):
        with self.assertRaisesRegex(ValueError, "unobservable_extension"):
            ends.displaced(SimpleNamespace(length=18.0), observations("ok"))

    def test_selects_weaker_edge(self):
        shift = ends.displaced(SimpleNamespace(length=145.0), observations("ok"))
        self.assertAlmostEqual(shift, 6.0, places=4)

    def test_only_opposite_edge_can_move(self):
        cam = dict(
            width=1280,
            height=720,
            fx=1143.0,
            fy=1143.0,
            cx=640.0,
            cy=360.0,
            d_cx=0.125,
            baseline_mm=30.4,
        )
        for sign in (-1.0, 1.0):
            basis = np.array([[0.0, -1.0, 0.0], [0.8, 0.0, sign * 0.6], [-sign * 0.6, 0.0, 0.8]])
            v = (
                np.array([0.0, 0.0, 2000.0])
                + ((lines.COEFFICIENTS - 0.5) * [245.0, 390.0, 190.0]) @ basis
            )
            v.flags.writeable = False
            for side in (1, 2):
                wall = ends.side(cam, v, side)
                proposal = ends.extend(v, wall, 2.0)
                uv = lines.projection(proposal, cam)[0]
                old = lines.projection(v, cam)[0]
                delta = np.linalg.norm(proposal - v, axis=1)
                self.assertEqual(np.count_nonzero(delta > 1.0e-6), 4)
                np.testing.assert_allclose(lines.basis(proposal)[0], basis, atol=1.0e-11)
                self.assertAlmostEqual(max(delta), wall.shift(2.0), places=5)
                self.assertTrue(np.array_equal(lines.facing(proposal, cam), lines.facing(v, cam)))
                ends_in_view = [
                    j
                    for j in (0, 2, 4, 6)
                    if delta[j] > 1.0e-6 and (j, j + 1, True) in lines.visible(v, cam)
                ]
                self.assertEqual(len(ends_in_view), 1)
                for j in ends_in_view:
                    self.assertAlmostEqual(abs(uv[j, 0] - old[j, 0]), 2.0, places=6)
                with self.assertRaises(ValueError):
                    ends.extend(v, wall, -1.0)

    def test_no_prior_measurement(self):
        with patch.object(
            branch.joint_turns, "surface_candidates", return_value=(None, {}, ())
        ), patch.object(branch.hd_evidence, "evidence", side_effect=AssertionError):
            slots = tuple(SimpleNamespace(seq=i, pixels=None, tick=1000 * i) for i in range(8))
            m = link.reconstruct(slots, None, 3, "panel")
            self.assertIsNone(m.box)
            self.assertEqual(m.segment, 3)
            self.assertIsNone(m.probe)

    def test_does_not_publish_with_stale_probe(self):
        jt = branch.joint_turns
        original = {"label": "original"}
        proposal = {"label": "updated"}
        observations = (jt.Candidate("primary", original, object()),)
        with patch.object(
            jt, "surface_candidates", return_value=(original, {}, observations)
        ), patch.object(branch.hd_evidence, "evidence", return_value={}), patch.object(
            ends, "switch", return_value=proposal
        ), patch.object(
            branch.hd_probe, "prepare_q6", side_effect=ValueError("unobservable")
        ):
            out, trace, opts = branch.candidates((), {})
            self.assertIs(out, original)
            self.assertIs(opts[0], observations[0])
            self.assertEqual(trace["panel"]["primary"]["reason"], "unobservable")


if __name__ == "__main__":
    unittest.main()
